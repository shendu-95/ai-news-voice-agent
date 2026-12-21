# The guide: LangGraph, the blueprint, and every step

This guide has five parts:

1. [LangGraph in 9 concepts](#part-1--langgraph-in-9-concepts), each tied to real code in this repo
2. [The blueprint](#part-2--the-blueprint): both graphs and how they connect
3. [One request, step by step](#part-3--one-request-step-by-step): what happens when you say "What's new with MCP?"
4. [How I built it](#part-4--how-i-built-it-execution-order): the build order and the reason for each phase
5. [Hands-on labs](#part-5--hands-on-labs): 8 exercises on this codebase

---

## Part 1 — LangGraph in 9 concepts

### The one-sentence version

LangGraph runs a **state machine**. You define a **state** (a typed dict), **nodes** (functions that read the state and return updates), and **edges** (which node runs next). An LLM agent is just a graph with a loop in it.

### Concept 1: State

The state is a `TypedDict`. Every node receives the full state and returns **only the keys it wants to change**.

```python
# graphs/agent.py
class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]   # chat history
    items: Annotated[list[dict], merge_items]             # news cards for the UI
    spoken: str                                           # final text for speech
```

### Concept 2: Reducers

A reducer decides **how an update is merged** into the state.

- **No reducer** (`spoken: str`): the new value replaces the old one.
- **`add_messages`**: new messages are appended to the list (or replace a message with the same id).
- **`operator.add`**: lists are concatenated. The briefing graph needs this because several parallel branches write to `raw` at the same time.
- **Custom** (`merge_items`): append, drop duplicate URLs, keep the newest 80.

> **Key point:** without a reducer, parallel branches would overwrite each other's results. Reducers make parallelism safe.

### Concept 3: Nodes

A node is a plain function (sync or async): `state in -> partial update out`.

```python
def voice_format(state: AgentState) -> AgentState:
    return {"spoken": to_speech(message_text(state["messages"][-1]))}
```

Nodes in this project: `agent`, `tools`, `collect`, `voice_format` (agent graph), and `plan`, `fetch_source`, `rank_items`, `summarize` (briefing graph).

### Concept 4: Edges

- **Normal edge:** always go A -> B. `g.add_edge("tools", "collect")`
- **Conditional edge:** a function looks at the state and returns the name of the next node.

```python
def route_after_agent(state) -> str:
    last = state["messages"][-1]
    return "tools" if last.tool_calls else "voice_format"

g.add_conditional_edges("agent", route_after_agent, ["tools", "voice_format"])
```

`START` and `END` are special nodes that mark the entry and exit of the graph.

### Concept 5: Native tool calling (function calling)

This is how the LLM "uses" tools. **The LLM never runs code.** It only *asks* for a tool call.

1. `@tool` turns a Python function into a tool. Type hints + docstring become a **JSON schema**.
2. `model.bind_tools(TOOLS)` sends those schemas with every LLM request.
3. The LLM replies with a structured `tool_calls` list: `[{"name": "search_hacker_news", "args": {"query": "MCP"}, "id": "..."}]`.
4. Your code runs the function and sends the result back as a `ToolMessage` with the same `id`.
5. The LLM reads the result and either calls more tools or answers.

"Native" means we use the provider's built-in tool calling API (structured output), not prompt tricks that parse text like "Action: search[...]".

Run `newsagent tools` to see the exact schemas the LLM receives.

**Content vs. artifact** (`response_format="content_and_artifact"`): each tool returns two things.

- `content`: short numbered text for the LLM (few tokens = faster voice replies).
- `artifact`: the full item dicts for the UI. The LLM never sees these.

### Concept 6: ToolNode

`ToolNode(tools)` is a prebuilt node that:

- reads `tool_calls` from the last AI message,
- runs **all of them in parallel** (when the LLM asks for several at once),
- returns one `ToolMessage` per call,
- with `handle_tool_errors=True`, turns bad arguments into an error message the LLM can read and fix, instead of crashing.

### Concept 7: Checkpointer = memory

```python
graph = g.compile(checkpointer=InMemorySaver())
graph.ainvoke(input, {"configurable": {"thread_id": "abc"}})
```

After every step, the checkpointer saves the full state under the `thread_id`. The next call with the same `thread_id` continues from that state. This is why "tell me about the second one" works.

- `InMemorySaver` is lost on restart. For persistence, use `SqliteSaver` or `PostgresSaver` (see Lab 4).
- Checkpoints also enable **human-in-the-loop** (`interrupt`) and **time travel** (replay from an old step).

### Concept 8: Send API = parallel map-reduce

A conditional edge can return a **list of `Send` objects** instead of a node name. Each `Send` starts one parallel run of a node with its own private input.

```python
def fan_out(state):
    return [Send("fetch_source", {"source": s, ...}) for s in state["sources"]]

g.add_conditional_edges("plan", fan_out, ["fetch_source"])
g.add_edge("fetch_source", "rank_items")   # waits for ALL branches (fan-in)
```

Eight sources at about 1 second each take about 1 second total, not 8. A test (`test_briefing_runs_sources_in_parallel...`) checks this.

### Concept 9: Streaming

```python
async for mode, chunk in graph.astream(input, config, stream_mode=["updates", "messages"]):
```

- `"updates"`: after each node finishes, you get `{node_name: update}`. The server uses this to show "Searching Hacker News..." and to send cards.
- `"messages"`: LLM tokens as they are generated, so text appears while the model writes.

Other modes: `"values"` (full state after each step) and `"custom"` (your own events).

### Extras worth knowing

- **`recursion_limit`** (we use 20): the maximum number of steps per run. It stops endless tool loops.
- **`trim_messages`**: keeps only recent history in the LLM call. `start_on="human"` ensures a tool call is never separated from its result.
- **Subgraphs**: the briefing graph runs *inside* the `build_briefing` tool. A compiled graph can be called anywhere, including from another graph's node or tool.
- **Prebuilt agents** (`create_agent` / `create_react_agent`) build this same loop for you. We wrote it by hand so you can see and change every part.

---

## Part 2 — The blueprint

### Big picture

```mermaid
flowchart LR
    U([You speak]) --> STT[Browser speech-to-text]
    STT -->|text| API[FastAPI /api/chat]
    API --> AG
    subgraph AG [Agent graph]
        A[agent: LLM + tools] -->|tool_calls| T[tools: ToolNode]
        T --> C[collect: artifacts to state]
        C --> A
        A -->|final answer| V[voice_format]
    end
    T -->|build_briefing tool| BG
    subgraph BG [Briefing graph]
        P[plan] -->|Send x N| F[fetch_source x N in parallel]
        F --> R[rank_items: dedupe + score]
        R -->|summarize?| S[summarize]
    end
    T --> SRC[(HN, arXiv, HF Papers, Lobsters, Reddit, RSS feeds, GitHub, PyPI)]
    F --> SRC
    V -->|SSE events| UI[Browser: cards + text]
    UI --> TTS[Browser text-to-speech]
    TTS --> E([You hear the answer])
```

### Agent graph (generated by `newsagent graph`)

```mermaid
graph TD;
    __start__([start]) --> agent;
    agent -.->|has tool_calls| tools;
    agent -.->|no tool_calls| voice_format;
    tools --> collect;
    collect --> agent;
    voice_format --> __end__([end]);
```

### Briefing graph

```mermaid
graph TD;
    __start__([start]) --> plan;
    plan -.->|Send x N| fetch_source;
    fetch_source --> rank_items;
    rank_items -.->|summarize = true| summarize;
    rank_items -.->|summarize = false| __end__([end]);
    summarize --> __end__;
```

### Layers

| Layer | Files | Job |
|---|---|---|
| Voice I/O | `server/static/index.html`, `voice/audio.py` | Speech to text, text to speech |
| Transport | `server/app.py`, `cli.py` | HTTP + Server-Sent Events, terminal |
| Orchestration | `graphs/agent.py`, `graphs/briefing.py` | LangGraph state machines |
| Tools | `tools.py`, `mcp_tools.py` | What the LLM can call |
| Sources | `sources/*.py`, `config/sources.yaml` | Raw APIs -> `NewsItem` |
| Ranking | `ranking.py` | Dedupe, score, diversify |
| Speech text | `voice/speech_text.py` | Markdown -> speakable text |

Each layer only talks to the layer below it. You can swap the voice layer (for example, to a phone call) without touching the graphs.

---

## Part 3 — One request, step by step

You click the mic and say: **"What's new with MCP this week?"**

| # | Where | What happens |
|---|---|---|
| 1 | Browser | `SpeechRecognition` turns your voice into text. Interim words appear in grey. |
| 2 | Browser | `send()` POSTs `{message, thread_id}` to `/api/chat` and starts reading the event stream. |
| 3 | `server/app.py` | `_stream_turn` calls `graph.astream(...)` with `thread_id` and `stream_mode=["updates","messages"]`. |
| 4 | Checkpointer | Loads earlier messages for this `thread_id` (empty on the first turn). `add_messages` appends your new `HumanMessage`. |
| 5 | **agent** node | Trims history, adds the system prompt (with today's date), calls the LLM with all 13 tool schemas. |
| 6 | LLM | Decides this spans sources. Returns **two tool calls at once**: `search_hacker_news({"query":"MCP","hours":168})` and `github_new_repos({"query":"topic:mcp-server","days":7})`. |
| 7 | Router | `route_after_agent` sees `tool_calls` and returns `"tools"`. Server sends a `tool` event; the UI shows "→ Searching Hacker News". |
| 8 | **tools** node | `ToolNode` runs both tools in parallel. Each fetcher calls its API (with cache and retries), converts results to `NewsItem`, and returns `(content, artifact)`. |
| 9 | **collect** node | Copies the artifacts from the new `ToolMessage`s into `state["items"]`. Server sends an `items` event; cards appear on screen. |
| 10 | **agent** node again | The LLM now sees the compact numbered results and writes a short spoken-style answer. No more tool calls. Tokens stream to the UI. |
| 11 | **voice_format** node | `to_speech()` strips markdown, URLs and `[1]` markers, and caps the length. Server sends `final`. |
| 12 | Browser | `speechSynthesis` reads `spoken` aloud. With hands-free on, the mic reopens when speech ends. |
| 13 | Follow-up | "Tell me more about the first one." Same `thread_id`, so the LLM sees step 8's results and calls `read_article(url)` on item [1]. |

If a source fails at step 8, `safe_tool` returns "Source unavailable: ..." as the tool result. The system prompt tells the LLM to say so briefly and try another source. The graph never crashes because of one API.

---

## Part 4 — How I built it (execution order)

| Phase | What | Why this order |
|---|---|---|
| 1. Research | Checked each API's current status | Found that Reddit closed logged-out access in 2026 and Anthropic has no official RSS *before* writing code, so the design handles both. |
| 2. Data model | `NewsItem` | One shape for all sources. Everything later depends on it. |
| 3. HTTP layer | `http.py` | Cache + retry + timeouts written once, used by every source. |
| 4. Sources | `sources/*.py` | Each is a small function: call API -> list of `NewsItem`. Easy to test alone. |
| 5. Ranking | `ranking.py` | Pure functions (no I/O), so they are simple to unit-test. |
| 6. Briefing graph | `graphs/briefing.py` | Built before the agent because the agent uses it as a tool. |
| 7. Tools | `tools.py` | Thin wrappers: sources -> (content, artifact). |
| 8. Agent graph | `graphs/agent.py` | The loop that ties tools to the LLM. |
| 9. Tests | `tests/` | A scripted fake LLM tests the graph logic with no API key. Mocked HTTP tests sources with no network. |
| 10. Voice + server | `server/`, `voice/` | Added last because they only *consume* the graph. |
| 11. MCP | `mcp_tools.py`, `mcp_server.py` | Optional extensions on a working core. |
| 12. Live check | `newsagent doctor` | Ran it against the real feeds that were reachable. This found two bugs (a diversity cap and hidden feed errors), which are now fixed and covered by tests. |

### Design decisions

- **Explicit graph instead of a prebuilt agent:** you can see, test and change every step. The prebuilt version would be about 3 lines, but it would hide the concepts.
- **A fast model by default:** voice needs a quick reply. Tool results are kept compact for the same reason.
- **Deterministic voice formatter:** a regex cleaner adds almost no delay and is fully testable. An extra LLM call to "rewrite for speech" would add about a second.
- **Briefing as both a tool and an endpoint:** the agent uses it for broad questions (`summarize=False`, so the agent narrates). The "Morning briefing" button calls it directly (`summarize=True`). One graph, two uses, chosen by a conditional edge.
- **Errors are data:** failed sources become text the LLM can react to, and `errors` entries in the briefing. One bad API never breaks an answer.

---

## Part 5 — Hands-on labs

Each lab changes the real code. Run `pytest` after each one.

### Lab 1: Read what the LLM sees (15 min)

1. Run `newsagent tools > schemas.json` and open it.
2. Find `search_arxiv`. Note how `list[ArxivCategory]` became an `enum` in JSON.
3. Change the docstring of `trending_papers` to something vague, like "Gets papers."
4. Run `newsagent chat`, ask "what papers are popular today?", and compare tool choice before and after.

**Done when:** you can explain why docstrings are part of your prompt.

### Lab 2: Add a new source — YouTube channels (45 min)

1. Find the channel ID of an AI YouTube channel you watch (in the channel page source, look for `channel_id`).
2. Add it to `config/sources.yaml` under a new category `video`, with URL `https://www.youtube.com/feeds/videos.xml?channel_id=<ID>`.
3. Add `"video"` to `FeedCategory` in `tools.py` and a `"videos": _feeds("video")` entry in `sources/__init__.py`.
4. Run `newsagent doctor`, then ask "any new AI videos this week?"

**Done when:** a video card appears in the browser UI. Bonus: write a test with a saved feed fixture.

### Lab 3: Human-in-the-loop with `interrupt` (45 min)

Goal: before `read_article` fetches a page, ask the user "Should I open this link?"

1. In a new node `approve` placed between `agent` and `tools`, check whether any tool call is `read_article`.
2. If so, call `interrupt({"question": "Open this link?", "url": ...})` from `langgraph.types`.
3. Resume with `graph.ainvoke(Command(resume="yes"), config)`.
4. If the answer is "no", return a `ToolMessage` saying the user declined, and route back to `agent`.

**Done when:** a test shows that the graph pauses and then resumes. Hint: interrupts need a checkpointer, and we already have one.

### Lab 4: Memory that survives restarts (20 min)

1. `pip install langgraph-checkpoint-sqlite`
2. In `cli.py`, build the graph with `checkpointer=SqliteSaver(...)` (or the async version, `AsyncSqliteSaver`).
3. Use a fixed `thread_id` such as your name.
4. Ask something, quit, start again, and say "what did we talk about?"

**Done when:** the agent remembers across restarts.

### Lab 5: Speak faster — stream sentences to TTS (60 min)

Right now the browser waits for `final` before speaking. Instead:

1. In `index.html`, buffer `token` events until you see `. `, `? ` or `! `.
2. Clean each finished sentence (port a few rules from `to_speech` to JS) and queue it with `speechSynthesis.speak`.
3. Skip the `final` speech if you already spoke the sentences.

**Done when:** the first sentence starts playing before the answer is finished. Measure the time to first audio before and after.

### Lab 6: A small eval for tool choice (60 min)

1. Write 15 questions with the tool you expect, e.g. `("latest langgraph version", "package_version")`.
2. For each question, run only the `agent` node once with your real model and record `tool_calls[0]["name"]`.
3. Print accuracy. Then improve the docstrings or the system prompt and run it again.

**Done when:** you have a number, and you changed it on purpose. This is the core skill behind "agent evaluation" in ML Engineer interviews.

### Lab 7: Explore the graph in LangGraph Studio (20 min)

1. `pip install "langgraph-cli[inmem]"`, then run `langgraph dev`.
2. Open the `news_agent` graph and send "catch me up on AI".
3. Click each step and look at the state. Find the `ToolMessage` and its `artifact`.
4. Use **fork / replay** on the step before `tools` and change the tool arguments.

**Done when:** you can point at each node and say which state keys it changed.

### Lab 8: Personal ranking (45 min)

1. Add `followed_topics` and `muted_topics` to `config/sources.yaml`.
2. In `ranking.rank`, boost matches of followed topics and drop muted ones.
3. Add a test in `tests/test_ranking_and_speech.py`.

**Done when:** your morning briefing reflects your interests.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| Mic button does nothing | Use Chrome or Edge, open `http://localhost:8000` (not a file path), and allow microphone access. |
| A source shows FAIL in `doctor` | The feed URL may have changed. Update it in `config/sources.yaml`, or remove it. |
| Reddit always skipped | Expected without an approved Reddit app. See the README. |
| "GraphRecursionError" | The model looped on tools. Check the tool docstrings, or raise `recursion_limit`. |
| Slow answers | Use a faster model in `NEWSAGENT_MODEL`, lower `limit` in tool calls, and ask narrower questions. |
