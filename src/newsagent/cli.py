"""Command line entry point.

  newsagent serve     browser voice UI at http://localhost:8000
  newsagent voice     talk in the terminal (mic + speaker)
  newsagent chat      text chat in the terminal
  newsagent brief     print (and optionally speak) a briefing
  newsagent doctor    check which sources answer from your network
  newsagent graph     print Mermaid diagrams of both graphs
  newsagent tools     print the JSON tool schemas the LLM receives
  newsagent mcp       run the tools as an MCP server (stdio)
"""
from __future__ import annotations

import argparse
import asyncio
import os
import time
import uuid


def _print_turn(result: dict, show_tools: bool = True) -> None:
    if show_tools and result["tool_calls"]:
        print(f"  [tools: {', '.join(result['tool_calls'])}]")
    print(f"\nSignal: {result['answer']}\n")
    for n, item in enumerate(result["items"][:8], 1):
        print(f"  {n}. {item['title']}  <{item['url']}>")
    if result["items"]:
        print()


async def _build_graph():
    from .graphs.agent import build_agent_graph
    from .mcp_tools import load_all_tools
    return build_agent_graph(tools=await load_all_tools())


async def cmd_chat(_args) -> None:
    from .graphs.agent import ask
    from .http import close_client
    graph, thread = await _build_graph(), uuid.uuid4().hex
    print("Text chat. Type 'exit' to quit.\n")
    try:
        while True:
            text = await asyncio.to_thread(input, "You: ")
            if text.strip().lower() in ("exit", "quit"):
                break
            if text.strip():
                _print_turn(await ask(graph, text, thread))
    finally:
        await close_client()


async def cmd_voice(_args) -> None:
    from .graphs.agent import ask
    from .http import close_client
    from .voice import audio
    graph, thread = await _build_graph(), uuid.uuid4().hex
    print("Voice mode. Press Enter to start talking, Enter again to stop. Ctrl+C to quit.\n")
    try:
        while True:
            await asyncio.to_thread(input, "[Enter] to talk ")
            print("  listening... (press Enter when done)")
            wav = await asyncio.to_thread(audio.record_until_enter)
            text = await asyncio.to_thread(audio.transcribe, wav)
            if not text:
                print("  (didn't catch that)")
                continue
            print(f"You: {text}")
            t0 = time.perf_counter()
            result = await ask(graph, text, thread)
            print(f"  [{time.perf_counter() - t0:.1f}s]")
            _print_turn(result)
            await asyncio.to_thread(audio.speak, result["spoken"])
    except KeyboardInterrupt:
        pass
    finally:
        await close_client()


async def cmd_brief(args) -> None:
    from .graphs.briefing import build_briefing_graph, source_label
    from .http import close_client
    try:
        out = await build_briefing_graph().ainvoke({"topics": args.topics, "hours": args.hours, "limit": args.limit})
    finally:
        await close_client()
    print("\n" + out.get("briefing", "") + "\n")
    for n, item in enumerate(out.get("ranked", []), 1):
        also = f"  (also on {', '.join(item.extra['also_on'])})" if item.extra.get("also_on") else ""
        print(f"  {n}. [{source_label(item)}] {item.title}{also}\n     {item.url}")
    if out.get("errors"):
        print("\nSkipped sources:\n  " + "\n  ".join(out["errors"]))
    if args.speak:
        from .voice import audio
        audio.speak(out.get("briefing", ""))


async def cmd_doctor(_args) -> None:
    """Hit every source once and report OK / FAIL with timing."""
    from .config import env, feeds
    from .http import close_client
    from .sources import arxiv, github, hackernews, hf_papers, lobsters, packages, reddit, rss

    checks = {
        "Hacker News": hackernews.front_page(limit=3, ai_only=False),
        "Lobsters": lobsters.ai_stories(limit=3),
        "arXiv": arxiv.search("", ["cs.AI"], 3),
        "Hugging Face Papers": hf_papers.trending(limit=3),
        "GitHub search": github.search_repos("topic:mcp-server", 7, 3),
        "PyPI": packages.latest_version("langgraph"),
    }
    if reddit.is_configured():
        checks["Reddit"] = reddit.posts("LocalLLaMA", limit=3)
    checks.update({f"feed:{k}": rss.fetch_feed(k, None, 3) for k in feeds()})

    async def timed(coro):
        t0 = time.perf_counter()
        try:
            res = await coro
            n = len(res) if isinstance(res, list) else 1
            return True, f"{n} items", time.perf_counter() - t0
        except Exception as exc:
            return False, str(exc)[:90], time.perf_counter() - t0

    results = await asyncio.gather(*(timed(c) for c in checks.values()))
    await close_client()
    for name, (ok, detail, secs) in zip(checks, results):
        print(f"  {'OK  ' if ok else 'FAIL'}  {name:<32} {secs:5.1f}s  {detail}")
    if not reddit.is_configured():
        print("  SKIP  Reddit (no REDDIT_CLIENT_ID / REDDIT_CLIENT_SECRET)")
    print(f"\nModel: {env('NEWSAGENT_MODEL') or 'anthropic:claude-haiku-5-5 (default)'}")


def cmd_graph(_args) -> None:
    from .graphs.agent import build_agent_graph
    from .graphs.briefing import build_briefing_graph
    from .tools import TOOLS

    class _Dummy:
        def bind_tools(self, *_a, **_k):
            return self
    print("%% Agent graph\n" + build_agent_graph(model=_Dummy(), tools=TOOLS).get_graph().draw_mermaid())
    print("%% Briefing graph\n" + build_briefing_graph(registry={}).get_graph().draw_mermaid())


def cmd_serve(args) -> None:
    import uvicorn
    from .server.app import create_app
    from .server.guard import public_mode
    mode = "PUBLIC mode (rate limits on)" if public_mode() else "local mode"
    print(f"Starting in {mode}. Open http://localhost:{args.port} in Chrome or Edge.")
    uvicorn.run(create_app(), host=args.host, port=args.port)


def main() -> None:
    p = argparse.ArgumentParser(prog="newsagent", description="Voice-first AI news agent (LangGraph).")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--host", default=os.getenv("HOST", "0.0.0.0" if os.getenv("PORT") else "127.0.0.1"))
    s.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")))
    sub.add_parser("voice"); sub.add_parser("chat"); sub.add_parser("doctor"); sub.add_parser("graph")
    sub.add_parser("tools"); sub.add_parser("mcp")
    b = sub.add_parser("brief")
    b.add_argument("--topics", nargs="*", default=["AI"]); b.add_argument("--hours", type=int, default=24)
    b.add_argument("--limit", type=int, default=10); b.add_argument("--speak", action="store_true")
    args = p.parse_args()

    if args.cmd == "serve":
        cmd_serve(args)
    elif args.cmd == "graph":
        cmd_graph(args)
    elif args.cmd == "tools":
        from .tools import tool_schemas_json
        print(tool_schemas_json())
    elif args.cmd == "mcp":
        from .mcp_server import main as mcp_main
        mcp_main()
    else:
        asyncio.run({"chat": cmd_chat, "voice": cmd_voice, "brief": cmd_brief, "doctor": cmd_doctor}[args.cmd](args))


if __name__ == "__main__":
    main()
