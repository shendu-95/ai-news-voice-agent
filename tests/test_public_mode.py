"""Tests for the public-demo protections: rate limits, SSRF guard, read-only MCP tools."""
import json
from datetime import date

import pytest
from fastapi.testclient import TestClient
from langchain_core.tools import tool

from newsagent.http import SourceError
from newsagent.mcp_tools import is_read_only
from newsagent.server.app import create_app
from newsagent.server.guard import Limits, RateGuard, client_ip
from newsagent.sources.article import check_public_url


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_per_ip_window_and_reset():
    clock = FakeClock()
    g = RateGuard(Limits(per_ip=2, window_s=600, daily_per_ip=100, daily_total=100, max_chars=50), clock=clock)
    assert g.check("1.1.1.1") is None
    assert g.check("1.1.1.1") is None
    assert "wait" in g.check("1.1.1.1")
    assert g.check("2.2.2.2") is None          # other visitors unaffected
    clock.t = 601
    assert g.check("1.1.1.1") is None          # window passed


def test_daily_caps_and_new_day():
    day = {"d": date(2026, 12, 20)}
    g = RateGuard(Limits(per_ip=100, window_s=60, daily_per_ip=2, daily_total=3, max_chars=50),
                  clock=FakeClock(), today=lambda: day["d"])
    assert g.check("a") is None and g.check("a") is None
    assert "today's limit" in g.check("a")
    assert g.check("b") is None
    assert "daily limit" in g.check("c")       # shared cap reached
    assert g.remaining_today() == 0
    day["d"] = date(2026, 12, 21)
    assert g.check("c") is None                # resets tomorrow


def test_message_length_cap():
    g = RateGuard(Limits(max_chars=10))
    assert "under 10 characters" in g.check("x", "a" * 11)


def test_client_ip_prefers_true_client_ip():
    assert client_ip({"true-client-ip": "9.9.9.9", "x-forwarded-for": "1.2.3.4"}, "10.0.0.1") == "9.9.9.9"
    assert client_ip({"x-forwarded-for": "1.2.3.4, 10.0.0.2"}, "10.0.0.1") == "1.2.3.4"
    assert client_ip({}, "10.0.0.1") == "10.0.0.1"


@pytest.mark.parametrize("url", [
    "http://localhost/admin",
    "http://127.0.0.1:8000/",
    "http://169.254.169.254/latest/meta-data/",   # cloud metadata service
    "http://10.0.0.5/",
    "http://192.168.1.1/",
    "http://[::1]/",
    "file:///etc/passwd",
    "http://example.com:22/",
])
async def test_ssrf_guard_blocks_internal(url):
    with pytest.raises(SourceError):
        await check_public_url(url)


async def test_ssrf_guard_allows_public_ip_literal():
    await check_public_url("https://1.1.1.1/")    # literal public IP needs no DNS


def test_account_tools_filtered_in_public_mode():
    def make(name):
        @tool(name)
        def t(x: str) -> str:
            """doc"""
            return x
        return t

    for name in ["alphaxiv_publish_paper", "alphaxiv_save_papers_to_folder", "alphaxiv_follow_researcher",
                 "alphaxiv_list_library", "alphaxiv_get_paper_notes", "alphaxiv_list_followed_researchers"]:
        assert not is_read_only(make(name)), name
    for name in ["alphaxiv_search_papers", "alphaxiv_get_paper_content"]:
        assert is_read_only(make(name)), name


def test_server_returns_limit_event_and_429():
    class Dummy:
        async def ainvoke(self, *_a, **_k):
            raise AssertionError("must not run when blocked")

    guard = RateGuard(Limits(per_ip=1, window_s=600, daily_per_ip=10, daily_total=10, max_chars=400))
    app = create_app(graph=Dummy(), briefing_graph=Dummy(), guard=guard)
    with TestClient(app) as client:
        assert client.get("/healthz").json() == {"ok": True}
        cfg = client.get("/api/config").json()
        assert cfg["public"] is True and cfg["per_ip"] == 1
        guard.check("testclient")                  # use up this visitor's only request
        body = client.post("/api/chat", json={"message": "hi"}).text
        event, data = body.split("\n")[0], json.loads(body.split("\n")[1][6:])
        assert event == "event: limit" and "wait" in data["message"]
        r = client.post("/api/briefing", json={})
        assert r.status_code == 429 and "wait" in r.json()["limit"]
