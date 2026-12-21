"""Source registry: one async function per source with the same signature.

The briefing graph fans out over this registry in parallel (LangGraph Send API).
Each fetcher: async (topics: list[str], hours: int, limit: int) -> list[NewsItem]
"""
from __future__ import annotations

from typing import Awaitable, Callable

from ..config import catalog
from ..models import NewsItem
from . import arxiv, github, hackernews, hf_papers, lobsters, reddit, rss
from ._filters import matches_topics

# A fetcher returns items, or (items, partial_errors) when some sub-sources failed.
Fetcher = Callable[[list[str], int, int], Awaitable["list[NewsItem] | tuple[list[NewsItem], list[str]]"]]


def _query(topics: list[str]) -> str:
    specific = [t for t in topics if t.lower() not in ("ai", "all", "everything")]
    return " ".join(specific)


async def _hn(topics, hours, limit):
    q = _query(topics)
    if q:
        return await hackernews.search(q, hours=hours, limit=limit)
    return await hackernews.front_page(limit=limit, ai_only=True)


async def _lobsters(topics, hours, limit):
    items = await lobsters.ai_stories(limit=limit * 2)
    if _query(topics):
        items = [i for i in items if matches_topics(f"{i.title} {i.summary} {' '.join(i.tags)}", topics)]
    return items[:limit]


async def _arxiv(topics, hours, limit):
    cats = catalog().get("arxiv", {}).get("default_categories", ["cs.AI", "cs.CL", "cs.LG"])
    return await arxiv.search(_query(topics), cats, limit)


async def _hf(topics, hours, limit):
    items = await hf_papers.trending(limit=limit * 3)
    if _query(topics):
        items = [i for i in items if matches_topics(f"{i.title} {i.summary}", topics)]
    return items[:limit]


async def _reddit(topics, hours, limit):
    if not reddit.is_configured():
        return []  # skipped quietly in briefings; the reddit tool explains why
    subs = catalog().get("reddit", {}).get("default_subreddits", [])[:4]
    out: list[NewsItem] = []
    for sub in subs:
        out += await reddit.posts(sub, "top", "day", limit=max(3, limit // 2))
    return [i for i in out if matches_topics(f"{i.title} {i.summary}", topics)][:limit]


def _feeds(category: str):
    async def run(topics, hours, limit):
        keys = rss.keys_for(category)
        items, errors = await rss.fetch_many(keys, hours=max(hours, 72), per_feed=4)
        if keys and len(errors) == len(keys):
            raise RuntimeError(f"all {len(keys)} feeds failed")
        if _query(topics):
            items = [i for i in items if matches_topics(f"{i.title} {i.summary}", topics)]
        return items[:limit], errors
    return run


async def _github(topics, hours, limit):
    q = _query(topics)
    query = f"{q} in:name,description,topics" if q else "topic:mcp-server"
    return await github.search_repos(query, days=max(1, hours // 24) + 6, limit=limit)


def build_registry() -> dict[str, Fetcher]:
    return {
        "hackernews": _hn,
        "lobsters": _lobsters,
        "arxiv": _arxiv,
        "hf_papers": _hf,
        "reddit": _reddit,
        "labs": _feeds("labs"),
        "newsletters": _feeds("newsletters"),
        "research_groups": _feeds("research"),
        "mcp_feeds": _feeds("mcp"),
        "github": _github,
    }


SOURCE_NAMES = [
    "hackernews", "lobsters", "arxiv", "hf_papers", "reddit",
    "labs", "newsletters", "research_groups", "mcp_feeds", "github",
]
