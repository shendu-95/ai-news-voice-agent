# Signal: a voice AI news agent built with LangGraph

Ask out loud: *"What's new with MCP this week?"* The agent picks the right sources, calls them through **native tool calling**, ranks what it finds, and answers in a short spoken reply. News cards with links appear on screen.

![Signal demo: asking for the top AI stories on Hacker News by voice, then a follow-up question](docs/demo.gif)

*Demo (2x speed): "Top AI stories on Hacker News right now", then a follow-up about the first story. The agent remembers the earlier results, reads the linked page, and answers.*

- **Agent:** an explicit LangGraph `StateGraph` with a tool-calling loop, memory per conversation, and a voice-formatting node.
- **Briefing:** a second graph that fans out to every source **in parallel** (LangGraph `Send` API), then removes duplicates and ranks the results.
- **Voice:** browser UI (Chrome/Edge built-in speech, no extra keys) or terminal mode (OpenAI or free local speech).
- **MCP both ways:** load extra tools *from* MCP servers (e.g. alphaXiv), and expose this agent's tools *as* an MCP server.

New to LangGraph? Read **[docs/GUIDE.md](docs/GUIDE.md)**. It explains every concept, the full blueprint, each step of a request, and has hands-on labs.

---

## Quick start

```bash
cd ai-news-voice-agent
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev,mcp]"
cp .env.example .env                                    # add ANTHROPIC_API_KEY (or OPENAI_API_KEY)

newsagent doctor        # check which sources answer from your network
newsagent serve         # open http://localhost:8000 in Chrome or Edge, click the mic
```

Other commands:

| Command | What it does |
|---|---|
| `newsagent chat` | Text chat in the terminal |
| `newsagent voice` | Talk in the terminal (needs `pip install -e ".[voice]"`) |
| `newsagent brief --topics MCP --hours 48` | Print a ranked briefing (`--speak` to hear it) |
| `newsagent graph` | Print Mermaid diagrams of both graphs |
| `newsagent tools` | Print the JSON tool schemas the LLM receives |
| `newsagent mcp` | Run the tools as an MCP server (stdio) |
| `langgraph dev` | Open both graphs in LangGraph Studio (`pip install "langgraph-cli[inmem]"`) |
| `pytest` | 46 tests, no network or API key needed |

---

## Sources

| Source | Type | Key needed | Notes |
|---|---|---|---|
| Hacker News | Community | No | Algolia API: keyword search + AI-only front page |
| Lobsters (`ai` tag) | Community | No | Smaller, very technical |
| arXiv | Research | No | Newest papers in cs.AI, cs.CL, cs.LG (configurable) |
| Hugging Face Daily Papers | Research | No | Community-upvoted trending papers (replaced Papers with Code) |
| alphaXiv | Research | API key | Set `ALPHAXIV_TOKEN` (alphaxiv.org > Settings > MCP/API). Its MCP tools are added automatically |
| Reddit | Community | **Approved app** | Disabled automatically without credentials. Reddit ended logged-out JSON (May 2026), RSS (Nov 13, 2026) and new API apps (Oct 31, 2026) |
| AI lab blogs | Official | No | Anthropic (news, engineering, research, Claude changelog), OpenAI, Google DeepMind, Google AI, Meta AI, Mistral, Hugging Face, Ollama, Cursor |
| Newsletters / Substack | Analysis | No | Latent Space, Interconnects, Import AI, Ahead of AI, Simon Willison, One Useful Thing, Last Week in AI |
| Research groups | Safety / interp | No | Goodfire, Transluce, FAR.AI |
| MCP & agents | Ecosystem | No | DEV.to `#mcp` and `#aiagents`, GitHub new `topic:mcp-server` repos |
| GitHub releases | Releases | Optional token | MCP spec + SDKs, LangGraph, Anthropic and OpenAI SDKs |
| PyPI / npm | Releases | No | "What's the latest version of X?" |

Anthropic and OpenAI have no official RSS, so their feeds come from the community project [Olshansk/rss-feeds](https://github.com/Olshansk/rss-feeds). All feeds live in `config/sources.yaml`. Add a line there to add a source, no code needed.

### More sources worth adding (ideas for labs)

- **YouTube channels** (RSS per channel: `youtube.com/feeds/videos.xml?channel_id=...`), e.g. AI Explained, Yannic Kilcher, the Latent Space podcast.
- **Podcasts** through their RSS feeds (Latent Space, Dwarkesh, Cognitive Revolution).
- **The official MCP Registry** (`registry.modelcontextprotocol.io`) for newly listed MCP servers.
- **Bluesky** search for AI researcher posts (check current auth rules first).
- **Product Hunt** AI launches (needs an API token).
- **Company engineering blogs** your target employers publish. This is also useful for interview prep.

---

## Configuration (`.env`)

| Variable | Purpose |
|---|---|
| `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` | LLM access (one is required) |
| `NEWSAGENT_MODEL` | `provider:model`, default `anthropic:claude-haiku-5-5` (fast is better for voice) |
| `GITHUB_TOKEN` | Optional, raises GitHub limits |
| `REDDIT_CLIENT_ID` / `REDDIT_CLIENT_SECRET` | Optional, approved Reddit app only |
| `ALPHAXIV_TOKEN` | Optional, adds alphaXiv's MCP tools automatically |
| `NEWSAGENT_MCP_CONFIG` | Optional path to a JSON file for other MCP servers |
| `NEWSAGENT_STT` / `NEWSAGENT_TTS` | Terminal voice providers: `openai`, `faster_whisper`, `pyttsx3`, `none` |

## Public demo (Render, free)

`render.yaml` deploys the app as a public web service with these protections on (`NEWSAGENT_PUBLIC=1`):

| Protection | Default | Why |
|---|---|---|
| Per-visitor limit | 8 questions / 10 min, 30 / day | Fair use |
| Shared daily cap | 300 questions / day | Hard limit on your API spend (about $1/day worst case on Haiku) |
| Question length | 400 characters | Keeps requests cheap |
| `read_article` network guard | Public websites only | Blocks localhost, private networks and cloud metadata addresses (SSRF) |
| MCP tools | Read-only only | Visitors can't trigger account actions (e.g. alphaXiv save/follow/publish) |

Steps: Render dashboard > **New > Blueprint** > pick this repo > enter `ANTHROPIC_API_KEY` (and optionally `GITHUB_TOKEN`, `ALPHAXIV_TOKEN`) > **Apply**. Free services sleep after 15 idle minutes, so the first visit after a quiet period takes about a minute.

Also set a monthly spend limit in the Claude Console as a second safety net.

## Use the tools from Claude Desktop (MCP)

Add this to Claude Desktop's MCP config, then restart it:

```json
{ "mcpServers": { "ai-news": { "command": "newsagent", "args": ["mcp"] } } }
```

(If `newsagent` isn't on Claude Desktop's PATH, use the full path to `.venv/bin/newsagent`.)

## Project layout

```
src/newsagent/
  graphs/agent.py       main voice agent (StateGraph + ToolNode + memory)
  graphs/briefing.py    parallel briefing graph (Send API, reducers)
  tools.py              13 native tools (@tool, content + artifact)
  sources/              one module per source -> NewsItem
  ranking.py            dedupe, scoring, diversity
  voice/speech_text.py  markdown -> speakable text
  voice/audio.py        terminal mic / STT / TTS
  server/app.py         FastAPI + Server-Sent Events
  server/guard.py       public-demo rate limits
  server/static/        browser voice UI
  mcp_tools.py          load tools FROM MCP servers
  mcp_server.py         expose tools AS an MCP server
  cli.py                `newsagent` command
config/sources.yaml     source catalog (edit me)
render.yaml             one-click public deploy on Render
docs/GUIDE.md           concepts, blueprint, step-by-step, labs
tests/                  46 offline tests (fake LLM + mocked HTTP)
```
