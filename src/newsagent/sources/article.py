"""Read the text of one article so the agent can summarize it on request."""
from __future__ import annotations

import asyncio
import ipaddress
import socket
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse

from ..http import SourceError, get_client

MAX_BYTES = 2_000_000
MAX_REDIRECTS = 4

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


def _is_public_ip(ip: str) -> bool:
    addr = ipaddress.ip_address(ip)
    return not (addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_multicast
                or addr.is_reserved or addr.is_unspecified)


async def check_public_url(url: str) -> None:
    """Block requests to internal networks (SSRF protection).

    This tool fetches URLs that an LLM picked, possibly from a visitor's message,
    so it must never reach localhost, the cloud metadata service or a private LAN.
    """
    parts = urlparse(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise SourceError("Only public http(s) URLs can be read.")
    if parts.port not in (None, 80, 443):
        raise SourceError("Only standard web ports (80/443) are allowed.")
    try:
        infos = await asyncio.to_thread(socket.getaddrinfo, parts.hostname, None)
    except socket.gaierror as exc:
        raise SourceError(f"Cannot resolve {parts.hostname}") from exc
    ips = {info[4][0] for info in infos}
    if not ips or not all(_is_public_ip(ip.split("%")[0]) for ip in ips):
        raise SourceError("That address is not a public website.")


async def _safe_get(url: str) -> str:
    """GET with redirects followed by hand, checking every hop."""
    client = get_client()
    for _ in range(MAX_REDIRECTS + 1):
        await check_public_url(url)
        resp = await client.get(url, follow_redirects=False)
        if resp.is_redirect and resp.headers.get("location"):
            url = urljoin(url, resp.headers["location"])
            continue
        if resp.status_code >= 400:
            raise SourceError(f"{url} returned HTTP {resp.status_code}")
        if "html" not in resp.headers.get("content-type", "text/html"):
            raise SourceError("That link is not a web page.")
        return resp.content[:MAX_BYTES].decode(resp.encoding or "utf-8", errors="replace")
    raise SourceError("Too many redirects.")


async def read(url: str, max_chars: int = 6000) -> dict:
    html_text = await _safe_get(url)
    title, body = extract_text(html_text)
    return {"url": url, "title": title, "text": body[:max_chars], "truncated": len(body) > max_chars}
