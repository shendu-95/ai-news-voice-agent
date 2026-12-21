"""Dedupe and rank items coming from many sources.

Score = engagement (normalized per source) + recency + topic match + cross-source bonus.
A story that shows up on HN *and* Reddit *and* a newsletter is probably important,
so duplicates are merged and the merged item gets a bonus.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from urllib.parse import urlparse, urlunparse

from .models import NewsItem
from .sources._filters import matches_topics

_STOP = {"the", "a", "an", "of", "and", "to", "in", "for", "on", "with", "is", "how", "we", "our", "your"}


def normalize_url(url: str) -> str:
    try:
        p = urlparse(url.strip())
    except ValueError:
        return url
    host = p.netloc.lower().removeprefix("www.").removeprefix("m.")
    path = p.path.rstrip("/")
    if host == "arxiv.org":  # /abs/2401.1234v2 and /pdf/2401.1234 are the same paper
        m = re.search(r"(\d{4}\.\d{4,5})", path)
        if m:
            return f"arxiv:{m.group(1)}"
    if host == "huggingface.co" and path.startswith("/papers/"):
        return f"arxiv:{path.split('/')[-1]}"
    return urlunparse(("", host, path, "", "", ""))


def title_tokens(title: str) -> frozenset[str]:
    words = re.findall(r"[a-z0-9]+", title.lower())
    return frozenset(w for w in words if w not in _STOP and len(w) > 1)


def _similar(a: frozenset, b: frozenset) -> bool:
    if not a or not b:
        return False
    return len(a & b) / len(a | b) >= 0.6


def dedupe(items: list[NewsItem]) -> list[NewsItem]:
    """Merge items that point to the same URL or have near-identical titles."""
    groups: list[list[NewsItem]] = []
    by_url: dict[str, int] = {}
    tokens: list[frozenset] = []
    for item in items:
        key = normalize_url(item.url)
        tok = title_tokens(item.title)
        idx = by_url.get(key)
        if idx is None:
            idx = next((i for i, t in enumerate(tokens) if _similar(tok, t)), None)
        if idx is None:
            groups.append([item])
            tokens.append(tok)
            by_url[key] = len(groups) - 1
        else:
            groups[idx].append(item)
            by_url.setdefault(key, idx)

    merged = []
    for group in groups:
        best = max(group, key=lambda i: (i.score, len(i.summary)))
        sources = sorted({i.source for i in group})
        best = best.model_copy(deep=True)
        best.extra["also_on"] = [s for s in sources if s != best.source]
        best.comments = max(i.comments for i in group)
        if not best.summary:
            best.summary = next((i.summary for i in group if i.summary), "")
        merged.append(best)
    return merged


def rank(items: list[NewsItem], topics: list[str] | None = None, half_life_hours: float = 24.0) -> list[NewsItem]:
    topics = topics or []
    # Normalize engagement within each source (HN points and GitHub stars are different scales).
    by_source: dict[str, list[float]] = defaultdict(list)
    for i in items:
        by_source[i.source].append(i.score)
    max_by_source = {s: max(v) or 1.0 for s, v in by_source.items()}

    def score(i: NewsItem) -> float:
        engagement = math.log1p(i.score) / math.log1p(max_by_source[i.source]) if i.score else 0.3
        age = i.age_hours()
        recency = 0.5 if age is None else 0.5 ** (age / half_life_hours)
        topic = 0.5 if topics and matches_topics(f"{i.title} {i.summary}", topics) else 0.0
        cross = 0.4 * len(i.extra.get("also_on", []))
        return engagement + recency + topic + cross

    scored = sorted(items, key=score, reverse=True)
    for i in scored:
        i.extra["rank_score"] = round(score(i), 3)
    return scored


def diversify(items: list[NewsItem], limit: int, max_per_source: int = 3) -> list[NewsItem]:
    """Keep the top items but stop one source from filling the whole briefing."""
    counts: dict[str, int] = defaultdict(int)
    out = []
    for i in items:
        family = i.source  # per feed / per subreddit, so 12 different blogs are 12 sources
        if counts[family] < max_per_source:
            out.append(i)
            counts[family] += 1
        if len(out) >= limit:
            break
    return out
