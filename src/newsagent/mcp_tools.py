"""Optional: load extra tools from MCP servers and merge them with the native tools.

Two ways to add servers:
- Set ALPHAXIV_TOKEN in .env: alphaXiv is added automatically.
  (Create the key on alphaxiv.org under Settings > MCP/API.)
- Point NEWSAGENT_MCP_CONFIG to a JSON file like config/mcp_servers.example.json for any other server.
Each MCP server's tools become normal LangChain tools, so the same LangGraph
ToolNode runs native tools and MCP tools side by side.

"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from langchain_core.tools import BaseTool

log = logging.getLogger(__name__)


def _expand_env(value):
    if isinstance(value, str):
        return os.path.expandvars(value)
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    return value


ALPHAXIV_URL = "https://api.alphaxiv.org/mcp/v1"


def _server_configs(config_path: str | None) -> dict:
    """Servers from the JSON config file, plus alphaXiv automatically when ALPHAXIV_TOKEN is set."""
    servers: dict = {}
    path = config_path or os.getenv("NEWSAGENT_MCP_CONFIG")
    if path:
        raw = _expand_env(json.loads(Path(path).read_text()))
        servers = {k: {ck: cv for ck, cv in v.items() if not ck.startswith("_")}
                   for k, v in raw.items() if not k.startswith("_") and isinstance(v, dict)}
    token = os.getenv("ALPHAXIV_TOKEN")
    if token and "alphaxiv" not in servers:
        servers["alphaxiv"] = {"transport": "streamable_http", "url": ALPHAXIV_URL,
                               "headers": {"Authorization": f"Bearer {token}"}}
    return servers


# Tools that act on the account owner's behalf. A public visitor must never trigger them.
# (alphaXiv's account tools include list_library, save_papers_to_folder, get_paper_notes,
#  list_followed_researchers, follow_researcher and publish_paper.)
_ACCOUNT_WORDS = ("save", "follow", "publish", "delete", "remove", "create", "update", "upload",
                  "edit", "write", "post", "library", "notes", "folder", "account", "followed")


def is_read_only(tool: BaseTool) -> bool:
    name = tool.name.lower()
    return not any(word in name for word in _ACCOUNT_WORDS)


async def load_mcp_tools(config_path: str | None = None, public: bool = False) -> list[BaseTool]:
    servers = _server_configs(config_path)
    if not servers:
        return []
    try:
        from langchain_mcp_adapters.client import MultiServerMCPClient
    except ImportError:
        log.warning("MCP servers are configured but langchain-mcp-adapters is not installed. "
                    "Run: pip install -e '.[mcp]'")
        return []
    tools: list[BaseTool] = []
    for name, conn in servers.items():
        try:  # one server at a time, so one broken server does not hide the others
            client = MultiServerMCPClient({name: conn}, tool_name_prefix=True)
            found = await client.get_tools()
            if public:
                dropped = [t.name for t in found if not is_read_only(t)]
                found = [t for t in found if is_read_only(t)]
                if dropped:
                    log.info("Public mode: skipped account tools from '%s': %s", name, ", ".join(dropped))
            tools.extend(found)
            log.info("Loaded %d tools from MCP server '%s'", len(found), name)
        except Exception as exc:
            log.warning("MCP server '%s' failed to load: %s", name, exc)
    return tools


async def load_all_tools(public: bool = False) -> list[BaseTool]:
    from .tools import TOOLS
    return [*TOOLS, *await load_mcp_tools(public=public)]
