"""Briefing graph: parallel fan-out over sources, then fan-in to rank and summarize.

    START -> plan --(Send x N)--> fetch_source (runs N times in parallel)
                                        |
                                        v  (all branches finish)
                                  rank_items --(summarize?)--> summarize -> END
                                                    \\-------------------> END

LangGraph concepts shown here:
- Send API: one node returns many Send(...) objects -> parallel "map" step.
- Reducers: `raw` and `errors` use operator.add, so results from parallel
  branches are concatenated instead of overwriting each other.
- Conditional edges: rank_items routes to summarize or END.
- Dependency injection: registry and model are passed in, so tests use fakes.
"""
from __future__ import annotations

import operator
from datetime import datetime
from typing import Annotated, Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from ..models import NewsItem, items_to_llm_text
from ..ranking import dedupe, diversify, rank
from ..sources import SOURCE_NAMES, Fetcher, build_registry
from ..sources.reddit import is_configured as reddit_configured

DEFAULT_SOURCES = ["hackernews", "hf_papers", "arxiv", "labs", "newsletters", "github", "lobsters"]
if reddit_configured():
    DEFAULT_SOURCES.append("reddit")


class BriefingState(TypedDict, total=False):
    # inputs
    topics: list[str]
    hours: int
    sources: list[str]
    per_source: int
    limit: int
    summarize: bool
    # outputs written by parallel branches -> need reducers
    raw: Annotated[list[NewsItem], operator.add]
    errors: Annotated[list[str], operator.add]
    # outputs written once
    ranked: list[NewsItem]
    briefing: str


class FetchTask(TypedDict):
    """Private payload each parallel branch receives via Send."""
    source: str
    topics: list[str]
    hours: int
    per_source: int


def source_label(item: NewsItem) -> str:
    labels = {
        "hackernews": "Hacker News", "lobsters": "Lobsters", "arxiv": "arXiv",
        "hf_papers": "Hugging Face Papers", "github": "GitHub", "github_release": "GitHub",
        "pypi": "PyPI", "npm": "npm",
    }
    if item.source.startswith("feed:"):
        return item.extra.get("feed_name") or item.source[5:]
    if item.source.startswith("reddit:"):
        return item.source.split(":", 1)[1]
    return labels.get(item.source, item.source)


BRIEFING_PROMPT = """You are the host of a short spoken AI news briefing.
Today is {today}. Write what you will SAY out loud, based only on the items below.
Rules:
- 120 to 220 words. Plain sentences. No markdown, no bullet symbols, no URLs.
- Open with one sentence naming the biggest story. Then cover 5 to 8 items, most important first.
- Name the source for each item in natural speech ("on Hacker News", "a new arXiv paper").
- Group related items. Say numbers the way a person would ("about 400 points").
- End with one short sentence inviting a follow-up question."""


def template_briefing(items: list[NewsItem], topics: list[str]) -> str:
    """Used when no LLM is available. Keeps the graph runnable offline."""
    if not items:
        return "I could not find any recent stories for that topic. Try a wider time window."
    topic = ", ".join(topics) if topics else "AI"
    parts = [f"Here is your {topic} briefing with {len(items)} stories."]
    chosen = items[:7]
    ordinals = ["First", "Next", "Also", "Then", "Plus", "And"]
    for n, item in enumerate(chosen):
        word = "Finally" if n == len(chosen) - 1 and n > 0 else ordinals[n]
        parts.append(f"{word}, from {source_label(item)}: {item.title.rstrip('.')}.")
    parts.append("Ask me about any of these for more detail.")
    return " ".join(parts)


def build_briefing_graph(registry: dict[str, Fetcher] | None = None, model: Any = None):
    """Compile the briefing graph. `model=None` means: try the configured model, else use the template."""

    def plan(state: BriefingState) -> BriefingState:
        sources = [s for s in (state.get("sources") or DEFAULT_SOURCES) if s in SOURCE_NAMES]
        return {
            "topics": state.get("topics") or ["AI"],
            "hours": int(state.get("hours") or 24),
            "sources": sources or DEFAULT_SOURCES,
            "per_source": int(state.get("per_source") or 6),
            "limit": int(state.get("limit") or 10),
        }

    def fan_out(state: BriefingState) -> list[Send]:
        # One Send per source = one parallel branch per source.
        return [
            Send("fetch_source", FetchTask(source=s, topics=state["topics"],
                                           hours=state["hours"], per_source=state["per_source"]))
            for s in state["sources"]
        ]

    async def fetch_source(task: FetchTask) -> BriefingState:
        reg = registry if registry is not None else build_registry()
        fetcher = reg.get(task["source"])
        if fetcher is None:
            return {"errors": [f"{task['source']}: unknown source"]}
        try:
            result = await fetcher(task["topics"], task["hours"], task["per_source"])
            if isinstance(result, tuple):  # (items, partial errors) from multi-feed sources
                items, partial = result
                return {"raw": items, "errors": [f"{task['source']}/{e}" for e in partial]}
            return {"raw": result}
        except Exception as exc:  # one failing source must not kill the briefing
            return {"errors": [f"{task['source']}: {exc}"]}

    def rank_items(state: BriefingState) -> BriefingState:
        merged = dedupe(state.get("raw", []))
        ranked = rank(merged, state.get("topics"))
        return {"ranked": diversify(ranked, limit=state.get("limit", 10))}

    def should_summarize(state: BriefingState) -> str:
        return "summarize" if state.get("summarize", True) else END

    async def summarize(state: BriefingState) -> BriefingState:
        items = state.get("ranked", [])
        llm = model
        if llm is None:
            try:
                from ..config import get_model
                llm = get_model()
            except Exception:
                llm = None
        if llm is None or not items:
            return {"briefing": template_briefing(items, state.get("topics", []))}
        try:
            text = items_to_llm_text(items)
            resp = await llm.ainvoke([
                SystemMessage(BRIEFING_PROMPT.format(today=datetime.now().strftime("%A, %B %d, %Y"))),
                HumanMessage(f"Topics: {', '.join(state.get('topics', []))}\n\nItems:\n{text}"),
            ])
            return {"briefing": str(resp.content if isinstance(resp.content, str) else resp.text)}
        except Exception:
            return {"briefing": template_briefing(items, state.get("topics", []))}

    g = StateGraph(BriefingState)
    g.add_node("plan", plan)
    g.add_node("fetch_source", fetch_source)
    g.add_node("rank_items", rank_items)
    g.add_node("summarize", summarize)

    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", fan_out, ["fetch_source"])
    g.add_edge("fetch_source", "rank_items")          # fan-in: waits for every branch
    g.add_conditional_edges("rank_items", should_summarize, ["summarize", END])
    g.add_edge("summarize", END)
    return g.compile(name="briefing")
