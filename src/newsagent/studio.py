"""Entry points for LangGraph Studio (`langgraph dev`), referenced by langgraph.json.

Studio shows the graph visually, lets you send messages, and step through
each node's state. The platform adds its own persistence, so no checkpointer here.
"""
from newsagent.graphs.agent import build_agent_graph
from newsagent.graphs.briefing import build_briefing_graph

agent = build_agent_graph(checkpointer=None)
briefing = build_briefing_graph()
