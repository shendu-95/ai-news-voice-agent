"""FastAPI server: exposes the LangGraph agent to the browser voice UI.

Endpoints
- GET  /                 voice UI (static/index.html)
- POST /api/chat         Server-Sent Events stream of one agent turn
- POST /api/briefing     run the briefing graph (JSON)
- GET  /api/sources      catalog of sources

Public mode (NEWSAGENT_PUBLIC=1): per-visitor and daily limits from guard.py,
plus only read-only MCP tools. Blocked requests get a `limit` event / HTTP 429.

SSE events sent to the browser during /api/chat:
  tool   -> {"calls": [{"name", "args"}]}   the LLM decided to call tools
  items  -> {"items": [...]}                 news cards found by tools
  token  -> {"text": "..."}                  streamed answer text (as the LLM writes it)
  final  -> {"answer", "spoken"}             full answer + speech-ready text
  error  -> {"message"}
"""
from __future__ import annotations

import json
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from pydantic import BaseModel

from ..graphs.agent import build_agent_graph, message_text
from ..graphs.briefing import build_briefing_graph, source_label
from ..http import close_client
from .guard import RateGuard, client_ip, public_mode

STATIC = Path(__file__).parent / "static"


class ChatRequest(BaseModel):
    message: str
    thread_id: str | None = None


class BriefingRequest(BaseModel):
    topics: list[str] = ["AI"]
    hours: int = 24
    sources: list[str] | None = None
    limit: int = 8


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def create_app(graph: Any = None, briefing_graph: Any = None, guard: RateGuard | None = None) -> FastAPI:
    holder: dict[str, Any] = {"graph": graph, "briefing": briefing_graph}
    is_public = public_mode() or guard is not None
    limiter = guard or (RateGuard() if is_public else None)

    def blocked(request: Request, text: str = "") -> str | None:
        if limiter is None:
            return None
        return limiter.check(client_ip(request.headers, request.client.host if request.client else None), text)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if holder["graph"] is None:
            from ..mcp_tools import load_all_tools
            tools = await load_all_tools(public=is_public)
            holder["graph"] = build_agent_graph(tools=tools)
        if holder["briefing"] is None:
            holder["briefing"] = build_briefing_graph()
        yield
        await close_client()

    app = FastAPI(title="AI News Voice Agent", lifespan=lifespan)

    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/healthz")
    async def healthz():
        return {"ok": True}

    @app.get("/api/config")
    async def ui_config():
        from ..config import env
        return {
            "public": is_public,
            "remaining_today": limiter.remaining_today() if limiter else None,
            "repo_url": env("NEWSAGENT_REPO_URL", ""),
            "per_ip": limiter.limits.per_ip if limiter else None,
            "max_chars": limiter.limits.max_chars if limiter else None,
        }

    @app.get("/api/sources")
    async def sources():
        from ..tools import list_sources
        return {"text": list_sources.invoke({})}

    @app.post("/api/chat")
    async def chat(req: ChatRequest, request: Request):
        reason = blocked(request, req.message)
        if reason:
            async def limited():
                yield _sse("limit", {"message": reason})
            return StreamingResponse(limited(), media_type="text/event-stream", status_code=200)
        thread_id = req.thread_id or uuid.uuid4().hex
        return StreamingResponse(_stream_turn(holder["graph"], req.message, thread_id),
                                 media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Thread-Id": thread_id})

    @app.post("/api/briefing")
    async def briefing(req: BriefingRequest, request: Request):
        reason = blocked(request)
        if reason:
            return JSONResponse({"limit": reason}, status_code=429)
        params = req.model_dump()
        if is_public:  # keep public requests small and cheap
            params["hours"] = min(max(params["hours"], 1), 168)
            params["limit"] = min(max(params["limit"], 1), 10)
            params["topics"] = [t[:60] for t in params["topics"][:5]]
        out = await holder["briefing"].ainvoke(params)
        return {
            "spoken": out.get("briefing", ""),
            "items": [dict(i.model_dump(mode="json"), source_label=source_label(i)) for i in out.get("ranked", [])],
            "errors": out.get("errors", []),
        }

    return app


async def _stream_turn(graph: Any, text: str, thread_id: str) -> AsyncIterator[str]:
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 20}
    yield _sse("thread", {"thread_id": thread_id})
    streamed_any = False
    try:
        # Two stream modes at once:
        #   "updates"  -> {node_name: state_update} after each node finishes
        #   "messages" -> (message_chunk, metadata) as the LLM generates tokens
        async for mode, chunk in graph.astream({"messages": [HumanMessage(text)]}, config,
                                               stream_mode=["updates", "messages"]):
            if mode == "messages":
                msg, meta = chunk
                if meta.get("langgraph_node") == "agent" and isinstance(msg, (AIMessageChunk, AIMessage)):
                    piece = message_text(msg)
                    if piece:
                        streamed_any = True
                        yield _sse("token", {"text": piece})
                continue

            for node, update in (chunk or {}).items():
                if not update:
                    continue
                if node == "agent":
                    last = update["messages"][-1]
                    if isinstance(last, AIMessage) and last.tool_calls:
                        if streamed_any:  # text before tool calls is "thinking out loud"; reset the bubble
                            yield _sse("reset", {})
                            streamed_any = False
                        yield _sse("tool", {"calls": [{"name": c["name"], "args": c["args"]} for c in last.tool_calls]})
                elif node == "collect" and update.get("items"):
                    yield _sse("items", {"items": update["items"]})
                elif node == "voice_format":
                    state = await graph.aget_state(config)
                    yield _sse("final", {"answer": message_text(state.values["messages"][-1]),
                                         "spoken": update.get("spoken", "")})
    except Exception as exc:  # surface errors to the UI instead of a dead stream
        yield _sse("error", {"message": f"{type(exc).__name__}: {exc}"})


app = None  # created by `newsagent serve` (see cli.py) so imports stay side-effect free
