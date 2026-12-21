"""Settings, the source catalog, and the chat model factory."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

load_dotenv()

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_CATALOG = PACKAGE_DIR.parent.parent / "config" / "sources.yaml"
INSTALLED_CATALOG = PACKAGE_DIR / "sources.yaml"

DEFAULT_MODEL = "anthropic:claude-haiku-5-5"   # fast model = snappy voice replies


@lru_cache(maxsize=1)
def catalog() -> dict[str, Any]:
    path = Path(os.getenv("NEWSAGENT_SOURCES", "")) if os.getenv("NEWSAGENT_SOURCES") else None
    for candidate in (path, REPO_CATALOG, INSTALLED_CATALOG):
        if candidate and candidate.exists():
            return yaml.safe_load(candidate.read_text()) or {}
    return {"feeds": {}}


def feeds() -> dict[str, dict]:
    return catalog().get("feeds", {})


def ai_keywords() -> list[str]:
    return [k.lower() for k in catalog().get("ai_keywords", [])]


def env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def get_model(model: str | None = None, **kwargs):
    """Create the chat model from a "provider:model" string.

    init_chat_model is LangChain's provider-agnostic factory. Every model it
    returns supports .bind_tools(), which is how native tool calling works:
    LangChain converts our Python tools into the provider's JSON tool schema.
    """
    from langchain.chat_models import init_chat_model

    name = model or env("NEWSAGENT_MODEL", DEFAULT_MODEL)
    # Newer Claude models reject `temperature`, so only send it if you set it yourself.
    if env("NEWSAGENT_TEMPERATURE"):
        kwargs.setdefault("temperature", float(env("NEWSAGENT_TEMPERATURE")))
    return init_chat_model(name, **kwargs)
