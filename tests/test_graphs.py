import asyncio
import time

import httpx
import respx
from langchain_core.messages import AIMessage, ToolMessage

from newsagent.graphs.agent import ask, build_agent_graph
from newsagent.graphs.briefing import build_briefing_graph
from newsagent.models import NewsItem

from conftest import ScriptedChatModel, fixture_json, tool_call


# ---------------- briefing graph (Send fan-out) ----------------

def _slow_fetcher(name, titles, delay=0.3, fail=False):
    async def run(topics, hours, limit):
        await asyncio.sleep(delay)
        if fail:
            raise RuntimeError("boom")
        return [NewsItem(source=name, title=t, url=f"https://{name}.test/{n}", score=10 * (n + 1))
                for n, t in enumerate(titles)]
    return run


async def test_briefing_runs_sources_in_parallel_and_survives_failures():
    registry = {
        "hackernews": _slow_fetcher("hackernews", ["MCP spec update", "New Claude model"]),
        "arxiv": _slow_fetcher("arxiv", ["Paper on agents"]),
        "labs": _slow_fetcher("feed:anthropic_news", ["New Claude model"]),
        "reddit": _slow_fetcher("reddit", [], fail=True),
    }
    graph = build_briefing_graph(registry=registry)
    start = time.perf_counter()
    out = await graph.ainvoke({"sources": list(registry), "summarize": False})
    elapsed = time.perf_counter() - start

    assert elapsed < 0.9, "4 sources x 0.3s should run in parallel, not 1.2s in sequence"
    assert out["errors"] == ["reddit: boom"]
    titles = [i.title for i in out["ranked"]]
    assert titles.count("New Claude model") == 1           # deduped across sources
    merged = next(i for i in out["ranked"] if i.title == "New Claude model")
    assert merged.extra["also_on"]                           # cross-source bonus recorded
    assert "briefing" not in out                             # summarize=False -> END


async def test_briefing_template_summary_without_llm():
    registry = {"hackernews": _slow_fetcher("hackernews", ["One", "Two", "Three"], delay=0)}

    class NoModel:
        async def ainvoke(self, *_):
            raise RuntimeError("no key")

    out = await build_briefing_graph(registry=registry, model=NoModel()).ainvoke(
        {"sources": ["hackernews"], "topics": ["AI"]})
    assert out["briefing"].startswith("Here is your AI briefing with 3 stories.")
    assert "Finally, from Hacker News" in out["briefing"]


async def test_briefing_llm_summary():
    registry = {"arxiv": _slow_fetcher("arxiv", ["Paper"], delay=0)}
    model = ScriptedChatModel(responses=[AIMessage("Today one paper stood out.")])
    out = await build_briefing_graph(registry=registry, model=model).ainvoke({"sources": ["arxiv"]})
    assert out["briefing"] == "Today one paper stood out."
    assert "Paper" in model.seen[0][-1].content


# ---------------- agent graph (tool-calling loop) ----------------

@respx.mock
async def test_agent_calls_tool_then_speaks():
    respx.get("https://hn.algolia.com/api/v1/search").mock(
        return_value=httpx.Response(200, json=fixture_json("hn_search.json")))
    model = ScriptedChatModel(responses=[
        AIMessage("", tool_calls=[tool_call("search_hacker_news", {"query": "MCP", "hours": 24})]),
        AIMessage("**Top story:** a Postgres MCP server hit 412 points. See https://github.com/acme/pg-mcp"),
    ])
    graph = build_agent_graph(model=model)
    result = await ask(graph, "What's new about MCP on Hacker News?", thread_id="t1")

    assert result["tool_calls"] == ["search_hacker_news"]
    assert result["spoken"] == "Top story: a Postgres MCP server hit 412 points. See"
    assert result["items"][0]["url"] == "https://github.com/acme/pg-mcp"
    # The 2nd LLM call saw the compact tool text, not the full artifact JSON.
    tool_msg = next(m for m in model.seen[1] if isinstance(m, ToolMessage))
    assert tool_msg.content.startswith("Hacker News results for 'MCP'")
    assert "search_hacker_news" in model.bound_tools


@respx.mock
async def test_agent_parallel_tool_calls_and_memory():
    respx.get("https://hn.algolia.com/api/v1/search").mock(
        return_value=httpx.Response(200, json=fixture_json("hn_search.json")))
    respx.get("https://huggingface.co/api/daily_papers").mock(
        return_value=httpx.Response(200, json=fixture_json("hf_daily.json")))
    model = ScriptedChatModel(responses=[
        AIMessage("", tool_calls=[
            tool_call("hacker_news_front_page", {}, "c1"),
            tool_call("trending_papers", {"limit": 2}, "c2"),
        ]),
        AIMessage("Two big things today."),
        AIMessage("The second one is a speech paper."),   # follow-up turn, answered from memory
    ])
    graph = build_agent_graph(model=model)
    first = await ask(graph, "Catch me up", thread_id="t2")
    assert sorted(first["tool_calls"]) == ["hacker_news_front_page", "trending_papers"]
    assert len(first["items"]) == 5   # 3 AI stories from HN (bicycle filtered out) + 2 papers

    second = await ask(graph, "Tell me about the second one", thread_id="t2")
    assert second["tool_calls"] == []
    # Memory: the follow-up call included the earlier tool results.
    assert any(isinstance(m, ToolMessage) for m in model.seen[-1])

    state = await graph.aget_state({"configurable": {"thread_id": "t2"}})
    assert len(state.values["items"]) == 5


async def test_agent_handles_bad_tool_args():
    model = ScriptedChatModel(responses=[
        AIMessage("", tool_calls=[tool_call("search_hacker_news", {"hours": "lots"})]),  # missing query
        AIMessage("Sorry, I could not search that."),
    ])
    result = await ask(build_agent_graph(model=model), "search", thread_id="t3")
    err = next(m for m in model.seen[1] if isinstance(m, ToolMessage))
    assert err.status == "error"
    assert result["spoken"] == "Sorry, I could not search that."


async def test_briefing_reports_partial_feed_errors_and_caps_per_feed():
    async def multi_feed(topics, hours, limit):
        words = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"]
        items = [NewsItem(source=f"feed:blog{n % 4}", title=f"{w} launches {w}net", url=f"https://b.test/{w}")
                 for n, w in enumerate(words)]
        return items, ["blog_down: HTTP 404"]

    out = await build_briefing_graph(registry={"labs": multi_feed}).ainvoke(
        {"sources": ["labs"], "summarize": False, "limit": 8})
    assert out["errors"] == ["labs/blog_down: HTTP 404"]
    assert len(out["ranked"]) == 8     # 4 different feeds are not capped as one "feed" source
