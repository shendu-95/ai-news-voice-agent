"""Keyword filter that keeps only AI stories from general-purpose sources."""
from __future__ import annotations

import re
from functools import lru_cache

from ..config import ai_keywords


@lru_cache(maxsize=1)
def _pattern() -> re.Pattern:
    words = sorted(set(ai_keywords()), key=len, reverse=True) or ["ai", "llm"]
    return re.compile(r"\b(" + "|".join(re.escape(w) for w in words) + r")\b", re.IGNORECASE)


def is_ai_related(text: str) -> bool:
    return bool(_pattern().search(text or ""))


def matches_topics(text: str, topics: list[str]) -> bool:
    """True if text mentions any topic. The generic topic 'AI' uses the keyword list."""
    if not topics:
        return True
    low = (text or "").lower()
    for topic in topics:
        t = topic.lower().strip()
        if t in ("ai", "artificial intelligence", "all", "everything"):
            if is_ai_related(text):
                return True
        elif t and re.search(r"\b" + re.escape(t) + r"\b", low):
            return True
    return False
