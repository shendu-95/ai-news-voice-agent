"""One shared shape for every news item, whatever source it came from.

Every fetcher converts its source's raw JSON / XML into NewsItem.
That lets ranking, dedupe, the UI and the LLM all treat sources the same way.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field


class NewsItem(BaseModel):
    source: str                      # e.g. "hackernews", "arxiv", "feed:anthropic_news"
    title: str
    url: str
    summary: str = ""
    author: str | None = None
    published_at: datetime | None = None
    score: float = 0.0               # points / upvotes / stars (source-specific scale)
    comments: int = 0
    discussion_url: str | None = None
    tags: list[str] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)

    def age_hours(self, now: datetime | None = None) -> float | None:
        if not self.published_at:
            return None
        now = now or datetime.now(timezone.utc)
        ts = self.published_at
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return max(0.0, (now - ts).total_seconds() / 3600)

    def to_llm_line(self, idx: int) -> str:
        """Compact text the LLM sees. Short on purpose: fewer tokens, faster voice replies."""
        bits = [f"[{idx}] {self.title}", f"({self.source}"]
        age = self.age_hours()
        if age is not None:
            bits[-1] += f", {_human_age(age)}"
        if self.score:
            bits[-1] += f", score {int(self.score)}"
        if self.comments:
            bits[-1] += f", {self.comments} comments"
        bits[-1] += ")"
        line = " ".join(bits)
        if self.summary:
            line += f" — {self.summary[:240].strip()}"
        line += f" <{self.url}>"
        return line


def _human_age(hours: float) -> str:
    if hours < 1:
        return "just now"
    if hours < 48:
        return f"{int(hours)}h ago"
    return f"{int(hours // 24)}d ago"


def items_to_llm_text(items: list[NewsItem], header: str = "") -> str:
    if not items:
        return (header + "\n" if header else "") + "No items found."
    lines = [item.to_llm_line(i + 1) for i, item in enumerate(items)]
    return (header + "\n" if header else "") + "\n".join(lines)
