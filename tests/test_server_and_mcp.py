import json

import httpx
import respx
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from newsagent.graphs.agent import build_agent_graph
from newsagent.graphs.briefing import build_briefing_graph
from newsagent.models import NewsItem
from newsagent.server.app import create_app

from conftest import ScriptedChatModel, fixture_json, tool_call


def parse_sse(body: str) -> list[tuple[str, dict]]:
    events = []
    for block in body.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        events.append((lines["event"], json.loads(lines["data"])))
    return events


@respx.mock
def test_chat_stream_emits_tool_items_and_final():
    respx.get("https://hn.algolia.com/api/v1/search").mock(return_value=httpx.Response(200, json=fixture_json("hn_search.json")))
    respx.route(host="testserver").pass_through()
    model = ScriptedChatModel(responses=[
        AIMessage("", tool_calls=[tool_call("search_hacker_news", {"query": "MCP"})]),
        AIMessage("A **Postgres MCP server** is the top story."),
    ])

    async def no_fetch(topics, hours, limit):
        return []

    app = create_app(graph=build_agent_graph(model=model),
                     briefing_graph=build_briefing_graph(registry={"hackernews": no_fetch}))
    with TestClient(app) as client:
        resp = client.post("/api/chat", json={"message": "MCP news?"})
        events = parse_sse(resp.text)

    kinds = [e for e, _ in events]
    assert kinds[0] == "thread"
    assert kinds.index("tool") < kinds.index("items") < kinds.index("final")
    final = dict(events)["final"]
    assert final["spoken"] == "A Postgres MCP server is the top story."
    assert dict(events)["items"]["items"][0]["title"].startswith("Show HN")


def test_briefing_endpoint():
    async def fake(topics, hours, limit):
        return [NewsItem(source="hackernews", title="Big MCP news", url="https://x.test", score=99)]

    class NoModel:
        async def ainvoke(self, *_):
            raise RuntimeError

    app = create_app(graph=object(), briefing_graph=build_briefing_graph(registry={"hackernews": fake}, model=NoModel()))
    with TestClient(app) as client:
        data = client.post("/api/briefing", json={"sources": ["hackernews"]}).json()
    assert data["items"][0]["source_label"] == "Hacker News"
    assert "Big MCP news" in data["spoken"]


async def test_mcp_server_exposes_all_tools_with_schemas():
    from newsagent.mcp_server import build_server
    from newsagent.tools import TOOLS

    server = build_server()
    tools = await server.list_tools()
    assert {t.name for t in tools} == {t.name for t in TOOLS}
    hn = next(t for t in tools if t.name == "search_hacker_news")
    assert hn.inputSchema["required"] == ["query"]
    assert hn.inputSchema["properties"]["sort"].get("enum") == ["relevance", "recent"] or \
        "relevance" in json.dumps(hn.inputSchema["properties"]["sort"])


@respx.mock
async def test_mcp_tool_call_runs_native_tool():
    respx.get("https://hn.algolia.com/api/v1/search").mock(return_value=httpx.Response(200, json=fixture_json("hn_search.json")))
    from newsagent.mcp_server import build_server
    result = await build_server().call_tool("search_hacker_news", {"query": "mcp"})
    text = json.dumps(result, default=str)
    assert "Show HN: An MCP server" in text


def test_alphaxiv_added_automatically_from_token(monkeypatch):
    from newsagent.mcp_tools import _server_configs
    monkeypatch.delenv("NEWSAGENT_MCP_CONFIG", raising=False)
    monkeypatch.delenv("ALPHAXIV_TOKEN", raising=False)
    assert _server_configs(None) == {}
    monkeypatch.setenv("ALPHAXIV_TOKEN", "abc")
    cfg = _server_configs(None)["alphaxiv"]
    assert cfg["url"] == "https://api.alphaxiv.org/mcp/v1"
    assert cfg["headers"]["Authorization"] == "Bearer abc"
