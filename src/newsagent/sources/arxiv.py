"""arXiv via its official Atom API (no key). Please keep request rates low.

Docs: https://info.arxiv.org/help/api/user-manual.html
"""
from __future__ import annotations

from datetime import datetime, timezone

import feedparser

from ..http import fetch
from ..models import NewsItem

BASE = "https://export.arxiv.org/api/query"


def build_query(query: str, categories: list[str]) -> str:
    cats = " OR ".join(f"cat:{c}" for c in categories) if categories else ""
    words = [w for w in query.replace('"', " ").split() if w]
    terms = " AND ".join(f"all:{w}" for w in words)
    if cats and terms:
        return f"({cats}) AND {terms}"
    return cats or terms or "cat:cs.AI"


async def search(query: str = "", categories: list[str] | None = None, limit: int = 10) -> list[NewsItem]:
    categories = categories if categories is not None else ["cs.AI", "cs.CL", "cs.LG"]
    text = await fetch(
        BASE,
        params={
            "search_query": build_query(query, categories),
            "sortBy": "submittedDate",
            "sortOrder": "descending",
            "max_results": limit,
        },
        as_json=False,
        ttl=1800,
    )
    feed = feedparser.parse(text)
    items = []
    for e in feed.entries:
        published = None
        if getattr(e, "published_parsed", None):
            published = datetime(*e.published_parsed[:6], tzinfo=timezone.utc)
        authors = ", ".join(a.get("name", "") for a in getattr(e, "authors", [])[:4])
        items.append(NewsItem(
            source="arxiv",
            title=" ".join(e.title.split()),
            url=e.link,
            summary=" ".join(getattr(e, "summary", "").split())[:500],
            author=authors or None,
            published_at=published,
            tags=[t.get("term") for t in getattr(e, "tags", []) if t.get("term")],
        ))
    return items[:limit]
