"""Hacker News via the free Algolia search API (no key needed).

Docs: https://hn.algolia.com/api
"""
from __future__ import annotations

import time
from datetime import datetime, timezone

from ..http import fetch
from ..models import NewsItem
from ._filters import is_ai_related

BASE = "https://hn.algolia.com/api/v1"


def _to_item(hit: dict) -> NewsItem:
    hn_url = f"https://news.ycombinator.com/item?id={hit.get('objectID')}"
    ts = hit.get("created_at_i")
    return NewsItem(
        source="hackernews",
        title=hit.get("title") or hit.get("story_title") or "(untitled)",
        url=hit.get("url") or hn_url,
        summary=(hit.get("story_text") or "")[:400],
        author=hit.get("author"),
        published_at=datetime.fromtimestamp(ts, tz=timezone.utc) if ts else None,
        score=float(hit.get("points") or 0),
        comments=int(hit.get("num_comments") or 0),
        discussion_url=hn_url,
        tags=[t for t in hit.get("_tags", []) if not t.startswith(("author_", "story_"))],
    )


async def search(query: str, hours: int = 48, limit: int = 10, sort: str = "relevance") -> list[NewsItem]:
    """Stories matching `query` from the last `hours`."""
    endpoint = "search" if sort == "relevance" else "search_by_date"
    since = int(time.time()) - hours * 3600
    data = await fetch(
        f"{BASE}/{endpoint}",
        params={"query": query, "tags": "story", "numericFilters": f"created_at_i>{since}", "hitsPerPage": limit},
    )
    return [_to_item(h) for h in data.get("hits", [])][:limit]


async def front_page(limit: int = 10, ai_only: bool = True) -> list[NewsItem]:
    data = await fetch(f"{BASE}/search", params={"tags": "front_page", "hitsPerPage": 60}, ttl=300)
    items = [_to_item(h) for h in data.get("hits", [])]
    if ai_only:
        items = [i for i in items if is_ai_related(i.title + " " + i.summary)]
    items.sort(key=lambda i: i.score, reverse=True)
    return items[:limit]
