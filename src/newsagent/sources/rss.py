"""Generic RSS / Atom source: lab blogs, Substack newsletters, DEV.to tags, etc.

All feeds live in config/sources.yaml so you can add sources without code.
"""
from __future__ import annotations

import asyncio
import calendar
import html
import re
from datetime import datetime, timedelta, timezone

import feedparser

from ..config import feeds
from ..http import fetch
from ..models import NewsItem

_TAG_RE = re.compile(r"<[^>]+>")


def strip_html(text: str) -> str:
    return " ".join(html.unescape(_TAG_RE.sub(" ", text or "")).split())


def parse_feed(text: str, key: str, name: str) -> list[NewsItem]:
    parsed = feedparser.parse(text)
    items = []
    for e in parsed.entries:
        stamp = getattr(e, "published_parsed", None) or getattr(e, "updated_parsed", None)
        published = datetime.fromtimestamp(calendar.timegm(stamp), tz=timezone.utc) if stamp else None
        summary = strip_html(getattr(e, "summary", "") or "")
        items.append(NewsItem(
            source=f"feed:{key}",
            title=strip_html(getattr(e, "title", "(untitled)")),
            url=getattr(e, "link", ""),
            summary=summary[:500],
            author=getattr(e, "author", None),
            published_at=published,
            tags=[t.get("term") for t in getattr(e, "tags", []) if t.get("term")][:6],
            extra={"feed_name": name},
        ))
    return items


async def fetch_feed(key: str, hours: int | None = None, limit: int = 10) -> list[NewsItem]:
    cfg = feeds().get(key)
    if not cfg:
        raise KeyError(f"Unknown feed '{key}'. Use list_sources to see valid names.")
    text = await fetch(cfg["url"], as_json=False, ttl=900)
    items = parse_feed(text, key, cfg.get("name", key))
    if hours:
        cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
        items = [i for i in items if i.published_at is None or i.published_at >= cutoff]
    items.sort(key=lambda i: i.published_at or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
    return items[:limit]


def keys_for(category: str | None = None, names: list[str] | None = None) -> list[str]:
    all_feeds = feeds()
    if names:
        return [n for n in names if n in all_feeds]
    if not category or category == "all":
        return list(all_feeds)
    return [k for k, v in all_feeds.items() if v.get("category") == category]


async def fetch_many(keys: list[str], hours: int | None = 72, per_feed: int = 5) -> tuple[list[NewsItem], list[str]]:
    """Fetch several feeds in parallel. Returns (items, errors). One bad feed never breaks the rest."""
    results = await asyncio.gather(*(fetch_feed(k, hours, per_feed) for k in keys), return_exceptions=True)
    items, errors = [], []
    for key, res in zip(keys, results):
        if isinstance(res, Exception):
            errors.append(f"{key}: {res}")
        else:
            items.extend(res)
    items.sort(key=lambda i: i.published_at or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
    return items, errors
