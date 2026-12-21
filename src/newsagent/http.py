"""Shared async HTTP client with a small TTL cache and retries.

Why: a voice agent must answer fast. Many questions hit the same endpoint
(e.g. "what's on HN?" then "tell me more about #2"), so caching for a few
minutes makes follow-ups instant and is polite to the APIs.
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import httpx

USER_AGENT = "ai-news-voice-agent/0.1 (+https://github.com/)"
DEFAULT_TTL = 600  # seconds

_cache: dict[str, tuple[float, Any]] = {}
_client: httpx.AsyncClient | None = None


class SourceError(RuntimeError):
    """Raised when a source cannot be reached or returns bad data."""


def get_client() -> httpx.AsyncClient:
    global _client
    if _client is None or _client.is_closed:
        _client = httpx.AsyncClient(
            timeout=httpx.Timeout(15.0, connect=8.0),
            headers={"User-Agent": USER_AGENT},
            follow_redirects=True,
        )
    return _client


async def close_client() -> None:
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None


def clear_cache() -> None:
    _cache.clear()


def _key(method: str, url: str, params: dict | None, headers: dict | None) -> str:
    return json.dumps([method, url, params or {}, sorted((headers or {}).keys())], sort_keys=True, default=str)


async def fetch(
    url: str,
    *,
    params: dict | None = None,
    headers: dict | None = None,
    as_json: bool = True,
    ttl: int = DEFAULT_TTL,
    retries: int = 2,
    method: str = "GET",
    data: dict | None = None,
    auth: tuple[str, str] | None = None,
) -> Any:
    """GET (or POST) with cache + retry. Returns parsed JSON or text."""
    key = _key(method, url, params, headers)
    if ttl and method == "GET":
        hit = _cache.get(key)
        if hit and hit[0] > time.monotonic():
            return hit[1]

    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            resp = await get_client().request(method, url, params=params, headers=headers, data=data, auth=auth)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < retries:
                await asyncio.sleep(0.6 * (attempt + 1))
                continue
            if resp.status_code >= 400:
                raise SourceError(f"{url} returned HTTP {resp.status_code}")
            body = resp.json() if as_json else resp.text
            if ttl and method == "GET":
                _cache[key] = (time.monotonic() + ttl, body)
            return body
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_exc = exc
            if attempt < retries:
                await asyncio.sleep(0.6 * (attempt + 1))
                continue
        except ValueError as exc:  # bad JSON
            raise SourceError(f"{url} returned invalid JSON") from exc
    raise SourceError(f"{url} unreachable: {last_exc}")
