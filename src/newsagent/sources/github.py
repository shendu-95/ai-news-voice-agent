"""GitHub: new/trending repos (e.g. MCP servers) and releases of key projects.

Works without a token (60 requests/hour). Set GITHUB_TOKEN for 5,000/hour.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from ..config import env
from ..http import fetch
from ..models import NewsItem

API = "https://api.github.com"


def _headers() -> dict:
    h = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    if env("GITHUB_TOKEN"):
        h["Authorization"] = f"Bearer {env('GITHUB_TOKEN')}"
    return h


def _dt(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value.replace("Z", "+00:00")) if value else None


async def search_repos(query: str = "topic:mcp-server", days: int = 7, limit: int = 10) -> list[NewsItem]:
    since = (datetime.now(timezone.utc) - timedelta(days=days)).date().isoformat()
    data = await fetch(
        f"{API}/search/repositories",
        params={"q": f"{query} created:>={since}", "sort": "stars", "order": "desc", "per_page": limit},
        headers=_headers(),
        ttl=1800,
    )
    return [
        NewsItem(
            source="github",
            title=r.get("full_name", ""),
            url=r.get("html_url", ""),
            summary=r.get("description") or "",
            author=(r.get("owner") or {}).get("login"),
            published_at=_dt(r.get("created_at")),
            score=float(r.get("stargazers_count") or 0),
            tags=r.get("topics", [])[:6],
            extra={"language": r.get("language")},
        )
        for r in data.get("items", [])
    ][:limit]


async def releases(repo: str, limit: int = 3) -> list[NewsItem]:
    data = await fetch(f"{API}/repos/{repo}/releases", params={"per_page": limit}, headers=_headers(), ttl=1800)
    return [
        NewsItem(
            source="github_release",
            title=f"{repo} {r.get('tag_name', '')}".strip(),
            url=r.get("html_url", ""),
            summary=(r.get("body") or "")[:600],
            author=(r.get("author") or {}).get("login"),
            published_at=_dt(r.get("published_at")),
            tags=["prerelease"] if r.get("prerelease") else [],
        )
        for r in data
        if not r.get("draft")
    ][:limit]
