"""Make LLM output safe to speak: no markdown symbols, no URLs, bounded length.

This is deterministic (no LLM call), so it adds ~0 ms latency and is easy to test.
"""
from __future__ import annotations

import re

_REPLACEMENTS = [
    (re.compile(r"```.*?```", re.S), " "),                     # code blocks
    (re.compile(r"`([^`]+)`"), r"\1"),                         # inline code
    (re.compile(r"!\[[^\]]*\]\([^)]*\)"), " "),                # images
    (re.compile(r"\[([^\]]+)\]\([^)]*\)"), r"\1"),             # [text](url) -> text
    (re.compile(r"<https?://[^>]+>"), " "),                    # <url>
    (re.compile(r"https?://\S+"), " "),                        # bare url
    (re.compile(r"^\s{0,3}#{1,6}\s*", re.M), ""),              # headings
    (re.compile(r"(\*\*|__)(.*?)\1"), r"\2"),                  # bold
    (re.compile(r"(?<!\w)[*_](\S[^*_]*?)[*_](?!\w)"), r"\1"),  # italics
    (re.compile(r"^\s*>\s?", re.M), ""),                       # quotes
    (re.compile(r"\[(\d+)\]"), ""),                            # [1] citation markers
    (re.compile(r"\|"), " "),                                  # table pipes
    (re.compile(r"^\s*[-=]{3,}\s*$", re.M), " "),              # rules
]

# Most TTS engines already spell out all-caps acronyms (MCP, LLM), so only fix
# the words they usually get wrong.
_WORDS = {
    "&": " and ", "e.g.": "for example", "i.e.": "that is", "vs.": "versus",
    "arXiv": "archive", "w/": "with ",
}

_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(.*)$", re.M)


def to_speech(text: str, max_chars: int = 1400, expand_acronyms: bool = True) -> str:
    if not text:
        return ""
    out = text
    for pattern, repl in _REPLACEMENTS:
        out = pattern.sub(repl, out)

    # Bullets -> sentences ending in a period, so TTS pauses between items.
    def bullet(m: re.Match) -> str:
        line = m.group(1).strip()
        return line if line.endswith((".", "!", "?", ":")) else line + "."
    out = _BULLET.sub(bullet, out)

    if expand_acronyms:
        for k, v in _WORDS.items():
            out = re.sub(rf"(?<![\w/]){re.escape(k)}(?![\w])", v, out) if k[0].isalnum() else out.replace(k, v)

    out = re.sub(r"\s*\n+\s*", " ", out)
    out = re.sub(r"\s{2,}", " ", out)
    out = re.sub(r"\s+([.,!?;:])", r"\1", out)
    out = re.sub(r"\(\s*\)", "", out).strip()
    return _truncate(out, max_chars)


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    end = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
    return (cut[: end + 1] if end > max_chars * 0.5 else cut.rsplit(" ", 1)[0] + ".") + \
        " There is more on screen if you want it."
