"""The main voice agent: an explicit LangGraph tool-calling loop.

    START -> agent --(has tool_calls?)--> tools -> collect -> agent  (loop)
                  \\--(no tool_calls)----> voice_format -> END

We write the loop by hand (instead of a prebuilt agent) so every step is visible:
- agent        : LLM with tools bound (native function calling). Decides what to call.
- tools        : LangGraph ToolNode. Runs every tool call, in parallel, returns ToolMessages.
- collect      : copies tool artifacts (full news items) into state for the UI.
- voice_format : turns the final answer into speakable text.
Memory: a checkpointer saves state per thread_id, so follow-ups ("the second one") work.
"""
from __future__ import annotations

from typing import Annotated, Any, Sequence, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage, trim_messages
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from ..prompts import system_prompt
from ..voice.speech_text import to_speech

MAX_ITEMS_IN_STATE = 80


def merge_items(existing: list[dict] | None, new: list[dict] | None) -> list[dict]:
    """Reducer for `items`: append new items, drop duplicate URLs, keep the newest 80."""
    existing = existing or []
    seen = {i.get("url") for i in (new or [])}
    kept = [i for i in existing if i.get("url") not in seen]
    return (kept + list(new or []))[-MAX_ITEMS_IN_STATE:]


class AgentState(TypedDict, total=False):
    # add_messages is a reducer: new messages are appended (or replaced by id), not overwritten.
    messages: Annotated[list[AnyMessage], add_messages]
    # Every news item shown in this conversation (UI cards). Custom reducer above.
    items: Annotated[list[dict], merge_items]
    # The last answer, cleaned for text-to-speech. Plain overwrite (no reducer).
    spoken: str


def message_text(msg: AnyMessage) -> str:
    content = msg.content
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")


def build_agent_graph(model: Any = None, tools: Sequence[BaseTool] | None = None,
                      checkpointer: Any = "memory", history_messages: int = 40):
    """Compile the agent graph.

    model        : any LangChain chat model. None -> config.get_model().
    tools        : tool list. None -> newsagent.tools.TOOLS (+ MCP tools if you pass them in).
    checkpointer : "memory" (default), None (no memory), or any LangGraph checkpointer.
    """
    if model is None:
        from ..config import get_model
        model = get_model()
    if tools is None:
        from ..tools import TOOLS
        tools = TOOLS

    # Native tool calling: tool schemas are sent with every request.
    model_with_tools = model.bind_tools(list(tools))

    async def agent(state: AgentState) -> AgentState:
        # Keep the context small for speed. trim_messages never splits a tool call from its result
        # because we start the window on a HumanMessage.
        history = trim_messages(
            state["messages"], strategy="last", token_counter=len,
            max_tokens=history_messages, start_on="human", include_system=False,
        )
        response = await model_with_tools.ainvoke([SystemMessage(system_prompt()), *history])
        return {"messages": [response]}

    def route_after_agent(state: AgentState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return "voice_format"

    def collect(state: AgentState) -> AgentState:
        """Pull artifacts from the ToolMessages produced in the latest tools step."""
        new_items: list[dict] = []
        for msg in reversed(state["messages"]):
            if not isinstance(msg, ToolMessage):
                break
            if isinstance(msg.artifact, list):
                new_items.extend(a for a in msg.artifact if isinstance(a, dict))
        return {"items": new_items} if new_items else {}

    def voice_format(state: AgentState) -> AgentState:
        return {"spoken": to_speech(message_text(state["messages"][-1]))}

    g = StateGraph(AgentState)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode(list(tools), handle_tool_errors=True))
    g.add_node("collect", collect)
    g.add_node("voice_format", voice_format)

    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route_after_agent, ["tools", "voice_format"])
    g.add_edge("tools", "collect")
    g.add_edge("collect", "agent")
    g.add_edge("voice_format", END)

    saver = InMemorySaver() if checkpointer == "memory" else checkpointer
    return g.compile(checkpointer=saver, name="news_agent")


def current_turn(state: dict) -> list[AnyMessage]:
    """Messages after the latest HumanMessage."""
    msgs = state.get("messages", [])
    for idx in range(len(msgs) - 1, -1, -1):
        if isinstance(msgs[idx], HumanMessage):
            return msgs[idx + 1:]
    return msgs


def turn_items(state: dict) -> list[dict]:
    """Items produced during the latest user turn (for UI cards)."""
    return [a for m in current_turn(state) if isinstance(m, ToolMessage) and isinstance(m.artifact, list)
            for a in m.artifact if isinstance(a, dict)]


async def ask(graph, text: str, thread_id: str = "default", recursion_limit: int = 20) -> dict:
    """Run one user turn and return answer, spoken text and the items found."""
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": recursion_limit}
    state = await graph.ainvoke({"messages": [HumanMessage(text)]}, config)
    return {
        "answer": message_text(state["messages"][-1]),
        "spoken": state.get("spoken", ""),
        "items": turn_items(state),
        "tool_calls": [tc["name"] for m in current_turn(state) if isinstance(m, AIMessage) for tc in m.tool_calls],
    }
