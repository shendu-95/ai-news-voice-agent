"""Native tools the LLM can call.

How native tool calling works here:
1. Each function below becomes a LangChain tool via @tool.
2. LangChain reads the type hints + docstring and builds a JSON schema.
3. model.bind_tools(TOOLS) sends those schemas to the provider (Anthropic/OpenAI).
4. The model replies with structured `tool_calls` (name + JSON args), not text.
5. LangGraph's ToolNode runs the matching function and returns a ToolMessage.

response_format="content_and_artifact" means each tool returns (content, artifact):
- content  -> short text the LLM reads (cheap, fast)
- artifact -> full NewsItem dicts kept for the UI cards, never sent to the LLM
"""
from __future__ import annotations

import functools
import json
from typing import Literal

from langchain_core.tools import tool

from .config import catalog, feeds
from .models import NewsItem, items_to_llm_text
from .sources import SOURCE_NAMES, article, arxiv, github, hackernews, hf_papers, lobsters, packages, reddit, rss

SourceName = Literal["hackernews", "lobsters", "arxiv", "hf_papers", "reddit",
                     "labs", "newsletters", "research_groups", "mcp_feeds", "github"]
FeedCategory = Literal["labs", "newsletters", "research", "mcp", "all"]
ArxivCategory = Literal["cs.AI", "cs.CL", "cs.LG", "cs.MA", "cs.CV", "cs.IR", "stat.ML"]


def _pack(items: list[NewsItem], header: str) -> tuple[str, list[dict]]:
    return items_to_llm_text(items, header), [i.model_dump(mode="json") for i in items]


def safe_tool(fn):
    """Turn source failures into a short message the LLM can react to (try another source)."""
    @functools.wraps(fn)
    async def wrapper(*args, **kwargs):
        try:
            return await fn(*args, **kwargs)
        except Exception as exc:
            return f"Source unavailable: {exc}. Tell the user briefly and try another source if useful.", []
    return wrapper


@tool(response_format="content_and_artifact", parse_docstring=True)
@safe_tool
async def search_hacker_news(query: str, hours: int = 48, limit: int = 8,
                             sort: Literal["relevance", "recent"] = "relevance"):
    """Search Hacker News stories by keyword, e.g. 'MCP', 'Claude', 'OpenAI', 'LangGraph'.

    Args:
        query: Keywords to search for.
        hours: Only stories from the last N hours.
        limit: Max stories to return (1-20).
        sort: 'relevance' for best matches, 'recent' for newest first.
    """
    items = await hackernews.search(query, hours=hours, limit=min(limit, 20), sort=sort)
    return _pack(items, f"Hacker News results for '{query}' (last {hours}h):")


@tool(response_format="content_and_artifact", parse_docstring=True)
@safe_tool
async def hacker_news_front_page(ai_only: bool = True, limit: int = 10):
    """Get the current Hacker News front page, optionally only AI-related stories.

    Args:
        ai_only: Keep only AI / ML / LLM stories.
        limit: Max stories to return.
    """
    items = await hackernews.front_page(limit=min(limit, 20), ai_only=ai_only)
    return _pack(items, "Hacker News front page" + (" (AI stories only):" if ai_only else ":"))


@tool(response_format="content_and_artifact", parse_docstring=True)
@safe_tool
async def lobsters_ai_stories(limit: int = 8):
    """Get the latest stories tagged 'ai' on Lobsters, a technical community similar to Hacker News.

    Args:
        limit: Max stories to return.
    """
    items = await lobsters.ai_stories(limit=min(limit, 20))
    return _pack(items, "Lobsters 'ai' stories:")


@tool(response_format="content_and_artifact", parse_docstring=True)
@safe_tool
async def search_arxiv(query: str = "", categories: list[ArxivCategory] | None = None, limit: int = 8):
    """Search the newest arXiv papers. Leave query empty for the latest papers in the categories.

    Args:
        query: Keywords, e.g. 'agents tool use' or 'mixture of experts'.
        categories: arXiv categories to search. Defaults to cs.AI, cs.CL, cs.LG.
        limit: Max papers to return.
    """
    items = await arxiv.search(query, categories or ["cs.AI", "cs.CL", "cs.LG"], min(limit, 20))
    return _pack(items, f"Newest arXiv papers{f' about {query}' if query else ''}:")


@tool(response_format="content_and_artifact", parse_docstring=True)
@safe_tool
async def trending_papers(limit: int = 8, date: str | None = None):
    """Get today's trending AI papers from Hugging Face Daily Papers, ranked by community upvotes.

    Args:
        limit: Max papers to return.
        date: Optional day in YYYY-MM-DD format. Defaults to the latest day.
    """
    items = await hf_papers.trending(limit=min(limit, 20), date=date)
    return _pack(items, "Trending papers on Hugging Face:")


@tool(response_format="content_and_artifact", parse_docstring=True)
@safe_tool
async def reddit_posts(subreddit: str, sort: Literal["hot", "top", "new"] = "top",
                       time_range: Literal["day", "week", "month"] = "day", limit: int = 8):
    """Get posts from an AI subreddit such as LocalLLaMA, MachineLearning, ClaudeAI, OpenAI or mcp.

    Args:
        subreddit: Subreddit name without 'r/'.
        sort: Listing to read.
        time_range: Time window when sort is 'top'.
        limit: Max posts to return.
    """
    items = await reddit.posts(subreddit, sort, time_range, min(limit, 25))
    return _pack(items, f"r/{subreddit} ({sort}, {time_range}):")


@tool(response_format="content_and_artifact", parse_docstring=True)
@safe_tool
async def feed_posts(feeds_to_read: list[str] | None = None, category: FeedCategory = "all",
                     hours: int = 72, limit: int = 8):
    """Read recent posts from AI lab blogs and newsletters (OpenAI, Anthropic, DeepMind, Latent Space, Import AI, ...).

    Call list_sources first if you need the exact feed names.

    Args:
        feeds_to_read: Exact feed names, e.g. ['anthropic_news', 'openai_news']. Overrides category.
        category: 'labs', 'newsletters', 'research', 'mcp' or 'all'.
        hours: Only posts from the last N hours.
        limit: Max posts to return in total.
    """
    keys = rss.keys_for(category, feeds_to_read)
    if not keys:
        return f"No matching feeds. Valid names: {', '.join(feeds())}", []
    items, errors = await rss.fetch_many(keys, hours=hours, per_feed=max(3, limit))
    header = f"Recent posts from {len(keys)} feed(s) (last {hours}h):"
    text, artifact = _pack(items[:limit], header)
    if errors:
        text += f"\n(Unavailable: {'; '.join(e.split(':')[0] for e in errors)})"
    return text, artifact[:limit]


@tool(response_format="content_and_artifact", parse_docstring=True)
@safe_tool
async def github_new_repos(query: str = "topic:mcp-server", days: int = 7, limit: int = 8):
    """Find new GitHub repos with the most stars, e.g. new MCP servers or agent frameworks.

    Args:
        query: GitHub search query, e.g. 'topic:mcp-server', 'topic:ai-agents', 'langgraph in:description'.
        days: Only repos created in the last N days.
        limit: Max repos to return.
    """
    items = await github.search_repos(query, days, min(limit, 20))
    return _pack(items, f"New GitHub repos for '{query}' (last {days} days, by stars):")


@tool(response_format="content_and_artifact", parse_docstring=True)
@safe_tool
async def github_releases(repo: str, limit: int = 3):
    """Get the latest releases of a GitHub repo, e.g. 'modelcontextprotocol/python-sdk' or 'langchain-ai/langgraph'.

    Args:
        repo: Repository as 'owner/name'.
        limit: Max releases to return.
    """
    items = await github.releases(repo, min(limit, 10))
    return _pack(items, f"Latest releases of {repo}:")


@tool(response_format="content_and_artifact", parse_docstring=True)
@safe_tool
async def package_version(package: str, registry: Literal["pypi", "npm"] = "pypi"):
    """Get the latest released version of an SDK or library, e.g. 'langgraph', 'anthropic', 'openai', '@modelcontextprotocol/sdk'.

    Args:
        package: Package name.
        registry: 'pypi' for Python, 'npm' for JavaScript.
    """
    item = await packages.latest_version(package, registry)
    return _pack([item], f"Latest {registry} release:")


@tool(response_format="content_and_artifact", parse_docstring=True)
@safe_tool
async def read_article(url: str):
    """Fetch the main text of an article or blog post so you can summarize it.

    Args:
        url: Full http(s) URL of the page.
    """
    data = await article.read(url)
    text = f"Title: {data['title']}\n\n{data['text']}" + ("\n[truncated]" if data["truncated"] else "")
    return text, []


@tool(response_format="content_and_artifact", parse_docstring=True)
@safe_tool
async def build_briefing(topics: list[str] | None = None, hours: int = 24,
                         sources: list[SourceName] | None = None, limit: int = 10):
    """Build a ranked, de-duplicated briefing across many sources at once (runs them in parallel).

    Use for broad requests like 'what happened in AI today' or 'catch me up on MCP this week'.

    Args:
        topics: Topics to focus on, e.g. ['MCP'] or ['OpenAI', 'Anthropic']. Default is general AI.
        hours: Time window in hours.
        sources: Which sources to include. Default is a broad mix.
        limit: Max stories in the briefing.
    """
    from .graphs.briefing import build_briefing_graph

    graph = build_briefing_graph()
    result = await graph.ainvoke({"topics": topics or ["AI"], "hours": hours, "sources": sources,
                                  "limit": limit, "summarize": False})
    ranked: list[NewsItem] = result.get("ranked", [])
    text, artifact = _pack(ranked, f"Briefing for {', '.join(topics or ['AI'])} (last {hours}h), ranked:")
    for line_item, item in zip(range(len(ranked)), ranked):
        if item.extra.get("also_on"):
            text += f"\n[{line_item + 1}] also discussed on: {', '.join(item.extra['also_on'])}"
    if result.get("errors"):
        text += "\n(Some sources failed: " + "; ".join(e.split(":")[0] for e in result["errors"]) + ")"
    return text, artifact


@tool(parse_docstring=True)
def list_sources(category: FeedCategory = "all") -> str:
    """List every news source and feed name this agent can read.

    Args:
        category: Filter feeds by category, or 'all'.
    """
    rows = [f"{k} ({v.get('category')}): {v.get('name')}" for k, v in feeds().items()
            if category == "all" or v.get("category") == category]
    reddit_status = "configured" if reddit.is_configured() else "disabled (no Reddit credentials)"
    return (
        "Briefing sources: " + ", ".join(SOURCE_NAMES) + "\n"
        f"Reddit: {reddit_status}; default subreddits: {', '.join(catalog().get('reddit', {}).get('default_subreddits', []))}\n"
        "Watched GitHub repos: " + ", ".join(catalog().get("github", {}).get("watched_repos", [])) + "\n"
        "Feeds:\n" + "\n".join(rows)
    )


ALL_TOOLS = [
    build_briefing, search_hacker_news, hacker_news_front_page, lobsters_ai_stories,
    search_arxiv, trending_papers, reddit_posts, feed_posts, github_new_repos,
    github_releases, package_version, read_article, list_sources,
]


def active_tools() -> list:
    """Tools offered to the LLM. Reddit is left out entirely unless credentials are set,
    so the model never tries a source that cannot work."""
    return [t for t in ALL_TOOLS if t is not reddit_posts or reddit.is_configured()]


TOOLS = active_tools()


def tool_schemas_json() -> str:
    """Debug helper: the exact JSON schemas the LLM receives (see docs/GUIDE.md, Lab 1)."""
    from langchain_core.utils.function_calling import convert_to_openai_tool
    return json.dumps([convert_to_openai_tool(t) for t in TOOLS], indent=2)
