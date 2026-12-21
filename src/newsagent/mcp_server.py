"""Expose the same news tools as an MCP server (for Claude Desktop, Cursor, etc.).

Run:  newsagent mcp            (stdio transport)
Claude Desktop config entry:
  "ai-news": {"command": "newsagent", "args": ["mcp"]}

The MCP tools reuse the exact same functions the LangGraph agent calls,
so you maintain one set of tools for both "voice agent" and "MCP server".
"""
from __future__ import annotations

from langchain_core.messages import ToolMessage

from .tools import TOOLS


def build_server():
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("ai-news")

    for lc_tool in TOOLS:
        schema = lc_tool.args_schema

        def make(t, model):
            async def run(**kwargs) -> str:
                args = model(**kwargs).model_dump() if model else kwargs
                result = await t.ainvoke({"name": t.name, "args": args, "id": "mcp", "type": "tool_call"})
                return result.content if isinstance(result, ToolMessage) else str(result)
            return run

        fn = make(lc_tool, schema)
        fn.__name__ = lc_tool.name
        fn.__doc__ = lc_tool.description
        # Give FastMCP the real parameter list so clients get a proper JSON schema.
        if schema is not None:
            import inspect
            params = [
                inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY,
                                  default=(f.default if not f.is_required() else inspect.Parameter.empty),
                                  annotation=f.annotation)
                for name, f in schema.model_fields.items()
            ]
            fn.__signature__ = inspect.Signature(params, return_annotation=str)
            fn.__annotations__ = {p.name: p.annotation for p in params} | {"return": str}
        server.tool(name=lc_tool.name, description=lc_tool.description)(fn)
    return server


def main() -> None:
    build_server().run()
