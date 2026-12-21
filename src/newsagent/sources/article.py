"""Read the text of one article so the agent can summarize it on request."""
from __future__ import annotations

from html.parser import HTMLParser
from urllib.parse import urlparse

from ..http import SourceError, fetch

_SKIP = {"script", "style", "nav", "footer", "header", "aside", "noscript", "svg", "form"}


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.title = ""
        self._skip_depth = 0
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in _SKIP:
            self._skip_depth += 1
        if tag == "title":
            self._in_title = True

    def handle_endtag(self, tag):
        if tag in _SKIP and self._skip_depth:
            self._skip_depth -= 1
        if tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip_depth and data.strip():
            self.parts.append(data.strip())


def extract_text(html_text: str) -> tuple[str, str]:
    parser = _TextExtractor()
    parser.feed(html_text)
    # Keep only "sentence-like" chunks; drops menus and button labels.
    body = " ".join(p for p in parser.parts if len(p) > 40 or p.endswith((".", "?", "!")))
    return parser.title.strip(), body


async def read(url: str, max_chars: int = 6000) -> dict:
    if urlparse(url).scheme not in ("http", "https"):
        raise SourceError("Only http(s) URLs can be read.")
    html_text = await fetch(url, as_json=False, ttl=3600)
    title, body = extract_text(html_text)
    return {"url": url, "title": title, "text": body[:max_chars], "truncated": len(body) > max_chars}
