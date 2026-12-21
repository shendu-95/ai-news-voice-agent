"""Hugging Face Daily Papers — community-upvoted trending papers (no key).

Endpoint: https://huggingface.co/api/daily_papers
(Papers with Code was retired; HF Daily Papers is the usual replacement.)
"""
from __future__ import annotations

from datetime import datetime

from ..http import fetch
from ..models import NewsItem


def _parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


async def trending(limit: int = 10, date: str | None = None) -> list[NewsItem]:
    params: dict = {"limit": max(limit, 20)}
    if date:
        params["date"] = date
    data = await fetch("https://huggingface.co/api/daily_papers", params=params, ttl=1800)
    items = []
    for row in data:
        paper = row.get("paper", {})
        pid = paper.get("id", "")
        summary = paper.get("ai_summary") or paper.get("summary") or row.get("summary") or ""
        items.append(NewsItem(
            source="hf_papers",
            title=" ".join((paper.get("title") or row.get("title") or "").split()),
            url=f"https://huggingface.co/papers/{pid}",
            summary=" ".join(summary.split())[:500],
            author=", ".join(a.get("name", "") for a in paper.get("authors", [])[:4]) or None,
            published_at=_parse_dt(row.get("publishedAt") or paper.get("publishedAt")),
            score=float(paper.get("upvotes") or 0),
            comments=int(row.get("numComments") or 0),
            discussion_url=f"https://arxiv.org/abs/{pid}" if pid else None,
            extra={"github": paper.get("githubRepo")} if paper.get("githubRepo") else {},
        ))
    items.sort(key=lambda i: i.score, reverse=True)
    return items[:limit]
