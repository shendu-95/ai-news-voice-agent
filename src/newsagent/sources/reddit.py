"""Reddit via OAuth (application-only).

Status as of late 2026:
- Logged-out .json endpoints return 403 (since May 2026).
- RSS feeds were retired on Nov 13, 2026.
- Reddit stopped accepting new Data API applications on Oct 31, 2026.
So this source works only if you already have an approved Reddit API app.
Set REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET in .env.
"""
from __future__ import annotations

import time
from datetime import datetime, timezone

from ..config import env
from ..http import SourceError, USER_AGENT, fetch
from ..models import NewsItem

_token: tuple[str, float] | None = None


def is_configured() -> bool:
    return bool(env("REDDIT_CLIENT_ID") and env("REDDIT_CLIENT_SECRET"))


async def _get_token() -> str:
    global _token
    if _token and _token[1] > time.time() + 60:
        return _token[0]
    if not is_configured():
        raise SourceError(
            "Reddit is not configured. It needs an approved Reddit API app "
            "(REDDIT_CLIENT_ID / REDDIT_CLIENT_SECRET) because Reddit closed logged-out access in 2026."
        )
    data = await fetch(
        "https://www.reddit.com/api/v1/access_token",
        method="POST",
        data={"grant_type": "client_credentials"},
        auth=(env("REDDIT_CLIENT_ID"), env("REDDIT_CLIENT_SECRET")),
        headers={"User-Agent": USER_AGENT},
        ttl=0,
    )
    _token = (data["access_token"], time.time() + float(data.get("expires_in", 3600)))
    return _token[0]


async def posts(subreddit: str, sort: str = "top", time_range: str = "day", limit: int = 10) -> list[NewsItem]:
    token = await _get_token()
    sub = subreddit.removeprefix("r/").strip("/")
    data = await fetch(
        f"https://oauth.reddit.com/r/{sub}/{sort}",
        params={"t": time_range, "limit": limit, "raw_json": 1},
        headers={"Authorization": f"bearer {token}", "User-Agent": USER_AGENT},
        ttl=300,
    )
    items = []
    for child in data.get("data", {}).get("children", []):
        p = child.get("data", {})
        if p.get("stickied"):
            continue
        permalink = "https://www.reddit.com" + p.get("permalink", "")
        items.append(NewsItem(
            source=f"reddit:r/{sub}",
            title=p.get("title", ""),
            url=p.get("url_overridden_by_dest") or permalink,
            summary=(p.get("selftext") or "")[:400],
            author=p.get("author"),
            published_at=datetime.fromtimestamp(p["created_utc"], tz=timezone.utc) if p.get("created_utc") else None,
            score=float(p.get("score") or 0),
            comments=int(p.get("num_comments") or 0),
            discussion_url=permalink,
            tags=[p["link_flair_text"]] if p.get("link_flair_text") else [],
        ))
    return items[:limit]
