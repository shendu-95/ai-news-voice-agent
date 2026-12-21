"""Lobsters (lobste.rs) — smaller, technical HN-style community with an 'ai' tag."""
from __future__ import annotations

from datetime import datetime

from ..http import fetch
from ..models import NewsItem


async def ai_stories(limit: int = 10, tag: str = "ai") -> list[NewsItem]:
    data = await fetch(f"https://lobste.rs/t/{tag}.json", ttl=600)
    items = []
    for s in data[: limit * 2]:
        items.append(NewsItem(
            source="lobsters",
            title=s.get("title", ""),
            url=s.get("url") or s.get("comments_url", ""),
            summary=(s.get("description_plain") or "")[:400],
            author=(s.get("submitter_user") if isinstance(s.get("submitter_user"), str)
                    else (s.get("submitter_user") or {}).get("username")),
            published_at=datetime.fromisoformat(s["created_at"]) if s.get("created_at") else None,
            score=float(s.get("score") or 0),
            comments=int(s.get("comment_count") or 0),
            discussion_url=s.get("comments_url"),
            tags=s.get("tags", []),
        ))
    return items[:limit]
