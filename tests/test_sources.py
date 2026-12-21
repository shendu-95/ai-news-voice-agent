import httpx
import pytest
import respx

from newsagent.http import SourceError
from newsagent.sources import arxiv, github, hackernews, hf_papers, lobsters, reddit, rss
from newsagent.tools import reddit_posts, search_hacker_news

from conftest import fixture_json, fixture_text


@respx.mock
async def test_hn_search_parses_hits():
    respx.get("https://hn.algolia.com/api/v1/search").mock(return_value=httpx.Response(200, json=fixture_json("hn_search.json")))
    items = await hackernews.search("mcp", hours=24, limit=10)
    assert items[0].title.startswith("Show HN: An MCP server")
    assert items[0].score == 412 and items[0].comments == 133
    assert items[0].discussion_url == "https://news.ycombinator.com/item?id=101"
    ask = next(i for i in items if i.title.startswith("Ask HN"))
    assert ask.url == ask.discussion_url  # no external url -> HN link


@respx.mock
async def test_hn_front_page_keeps_only_ai():
    respx.get("https://hn.algolia.com/api/v1/search").mock(return_value=httpx.Response(200, json=fixture_json("hn_search.json")))
    items = await hackernews.front_page(limit=10, ai_only=True)
    titles = [i.title for i in items]
    assert "The history of the bicycle" not in titles
    assert titles[0] == "Anthropic releases new Claude model"  # sorted by points


@respx.mock
async def test_arxiv_parses_atom():
    route = respx.get("https://export.arxiv.org/api/query").mock(return_value=httpx.Response(200, text=fixture_text("arxiv.xml")))
    items = await arxiv.search("tool use", ["cs.AI"], 5)
    assert items[0].title == "Agentic Tool Use at Scale"
    assert items[0].author == "A. Researcher, B. Scientist"
    assert "cs.CL" in items[0].tags
    q = route.calls[0].request.url.params["search_query"]
    assert q == "(cat:cs.AI) AND all:tool AND all:use"


@respx.mock
async def test_hf_trending_sorted_by_upvotes():
    respx.get("https://huggingface.co/api/daily_papers").mock(return_value=httpx.Response(200, json=fixture_json("hf_daily.json")))
    items = await hf_papers.trending(limit=5)
    assert [i.score for i in items] == [120, 45]
    assert items[1].summary.startswith("A benchmark for agents")  # prefers ai_summary
    assert items[1].extra["github"] == "https://github.com/x/agentic"


@respx.mock
async def test_lobsters():
    respx.get("https://lobste.rs/t/ai.json").mock(return_value=httpx.Response(200, json=fixture_json("lobsters_ai.json")))
    items = await lobsters.ai_stories(limit=5)
    assert items[0].author == "eve" and items[0].comments == 7


def test_rss_parses_real_feed():
    items = rss.parse_feed(fixture_text("anthropic_news.xml"), "anthropic_news", "Anthropic News")
    assert len(items) == 8
    assert all(i.url.startswith("https://www.anthropic.com/") for i in items)
    assert items[0].published_at is not None
    assert items[0].extra["feed_name"] == "Anthropic News"


@respx.mock
async def test_rss_fetch_many_isolates_failures(monkeypatch):
    monkeypatch.setattr(rss, "feeds", lambda: {
        "good": {"url": "https://good.test/feed", "name": "Good", "category": "labs"},
        "bad": {"url": "https://bad.test/feed", "name": "Bad", "category": "labs"},
    })
    respx.get("https://good.test/feed").mock(return_value=httpx.Response(200, text=fixture_text("anthropic_news.xml")))
    respx.get("https://bad.test/feed").mock(return_value=httpx.Response(404))
    items, errors = await rss.fetch_many(["good", "bad"], hours=None, per_feed=3)
    assert len(items) == 3
    assert len(errors) == 1 and errors[0].startswith("bad:")


@respx.mock
async def test_github_search():
    route = respx.get("https://api.github.com/search/repositories").mock(return_value=httpx.Response(200, json=fixture_json("github_search.json")))
    items = await github.search_repos("topic:mcp-server", days=7, limit=5)
    assert items[0].title == "acme/pg-mcp" and items[0].score == 1500
    assert "created:>=" in route.calls[0].request.url.params["q"]


async def test_reddit_requires_credentials(monkeypatch):
    monkeypatch.delenv("REDDIT_CLIENT_ID", raising=False)
    monkeypatch.delenv("REDDIT_CLIENT_SECRET", raising=False)
    with pytest.raises(SourceError, match="approved Reddit API app"):
        await reddit.posts("LocalLLaMA")


async def test_tool_turns_errors_into_friendly_text(monkeypatch):
    monkeypatch.delenv("REDDIT_CLIENT_ID", raising=False)
    out = await reddit_posts.ainvoke({"name": "reddit_posts", "args": {"subreddit": "mcp"}, "id": "1", "type": "tool_call"})
    assert "Source unavailable" in out.content and out.artifact == []


@respx.mock
async def test_tool_returns_content_and_artifact():
    respx.get("https://hn.algolia.com/api/v1/search").mock(return_value=httpx.Response(200, json=fixture_json("hn_search.json")))
    msg = await search_hacker_news.ainvoke({"name": "search_hacker_news", "args": {"query": "mcp"}, "id": "x", "type": "tool_call"})
    assert "[1] Show HN: An MCP server" in msg.content        # what the LLM reads
    assert msg.artifact[0]["url"] == "https://github.com/acme/pg-mcp"  # what the UI gets


def test_reddit_tool_hidden_without_credentials(monkeypatch):
    from newsagent import tools
    monkeypatch.delenv("REDDIT_CLIENT_ID", raising=False)
    monkeypatch.delenv("REDDIT_CLIENT_SECRET", raising=False)
    assert "reddit_posts" not in [t.name for t in tools.active_tools()]
    monkeypatch.setenv("REDDIT_CLIENT_ID", "id")
    monkeypatch.setenv("REDDIT_CLIENT_SECRET", "secret")
    assert "reddit_posts" in [t.name for t in tools.active_tools()]


def test_get_model_sends_no_temperature_by_default(monkeypatch):
    import langchain.chat_models as cm
    from newsagent import config
    seen = {}
    monkeypatch.setattr(cm, "init_chat_model", lambda name, **kw: seen.update(name=name, kw=kw))
    monkeypatch.delenv("NEWSAGENT_TEMPERATURE", raising=False)
    config.get_model("anthropic:claude-haiku-5-5")
    assert "temperature" not in seen["kw"]
    monkeypatch.setenv("NEWSAGENT_TEMPERATURE", "0.3")
    config.get_model("openai:some-model")
    assert seen["kw"]["temperature"] == 0.3
