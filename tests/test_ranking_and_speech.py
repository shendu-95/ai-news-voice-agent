from datetime import datetime, timedelta, timezone

from newsagent.models import NewsItem
from newsagent.ranking import dedupe, diversify, normalize_url, rank
from newsagent.voice.speech_text import to_speech

NOW = datetime.now(timezone.utc)


def item(title, url, source="hackernews", score=10, hours=1):
    return NewsItem(source=source, title=title, url=url, score=score, published_at=NOW - timedelta(hours=hours))


def test_normalize_url_variants():
    assert normalize_url("https://arxiv.org/abs/2612.01234v2") == "arxiv:2612.01234"
    assert normalize_url("https://arxiv.org/pdf/2612.01234") == "arxiv:2612.01234"
    assert normalize_url("https://huggingface.co/papers/2612.01234") == "arxiv:2612.01234"
    assert normalize_url("https://www.example.com/a/?utm=1") == normalize_url("https://example.com/a")


def test_dedupe_merges_same_story_across_sources():
    items = [
        item("Anthropic releases new Claude model", "https://www.anthropic.com/news/x", "hackernews", 900),
        item("Anthropic Releases New Claude Model!", "https://www.anthropic.com/news/x/", "feed:anthropic_news", 0),
        item("Agentic tool use at scale", "https://arxiv.org/abs/2612.01234v1", "arxiv"),
        item("Agentic Tool Use at Scale", "https://huggingface.co/papers/2612.01234", "hf_papers", 45),
        item("Totally different story", "https://example.com/z"),
    ]
    merged = dedupe(items)
    assert len(merged) == 3
    claude = next(m for m in merged if "Claude" in m.title)
    assert claude.source == "hackernews" and claude.extra["also_on"] == ["feed:anthropic_news"]


def test_rank_prefers_cross_source_and_recent():
    a = item("Old popular", "https://a.test", score=500, hours=72)
    b = item("Fresh", "https://b.test", score=50, hours=1)
    c = item("Everywhere", "https://c.test", score=50, hours=5)
    c.extra["also_on"] = ["reddit:r/LocalLLaMA", "feed:latent_space"]
    ranked = rank([a, b, c])
    assert ranked[0].title == "Everywhere"
    assert ranked.index(b) < ranked.index(a)


def test_diversify_caps_one_source():
    items = [item(f"hn {n}", f"https://h{n}.test") for n in range(5)] + [item("paper", "https://p.test", "arxiv")]
    out = diversify(items, limit=4, max_per_source=2)
    assert [i.source for i in out].count("hackernews") == 2 and out[-1].source == "arxiv"


def test_to_speech_strips_markdown_and_urls():
    text = (
        "## Top stories\n"
        "- **Anthropic** shipped a [new model](https://anthropic.com/x) [1]\n"
        "- A new arXiv paper on agents: https://arxiv.org/abs/1\n"
        "1. `langgraph` 1.3 is out & works w/ MCP"
    )
    spoken = to_speech(text)
    assert "http" not in spoken and "**" not in spoken and "#" not in spoken and "[" not in spoken
    assert "Anthropic shipped a new model." in spoken
    assert "archive paper" in spoken
    assert "langgraph 1.3 is out and works with MCP." in spoken


def test_to_speech_truncates_at_sentence():
    long = " ".join(f"Sentence number {n} is here." for n in range(200))
    spoken = to_speech(long, max_chars=300)
    assert len(spoken) < 360 and spoken.endswith("if you want it.")
