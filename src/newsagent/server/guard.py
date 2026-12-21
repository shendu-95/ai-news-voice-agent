"""Protection for a public demo: every visitor spends YOUR API credit.

Turned on with NEWSAGENT_PUBLIC=1 (the Render config sets it). Locally it is off.

Limits (all configurable in env vars):
- NEWSAGENT_RATE_PER_IP      requests per visitor per window   (default 8)
- NEWSAGENT_RATE_WINDOW_MIN  window length in minutes           (default 10)
- NEWSAGENT_DAILY_PER_IP     requests per visitor per day        (default 30)
- NEWSAGENT_DAILY_LIMIT      requests per day for ALL visitors   (default 300)
- NEWSAGENT_MAX_CHARS        max characters per question          (default 400)

At about $0.001-0.003 per question on Claude Haiku 5.5, the default daily cap
keeps worst-case spend under about $1 per day.
"""
from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import date

from ..config import env


def _int(name: str, default: int) -> int:
    try:
        return int(env(name, str(default)))
    except ValueError:
        return default


def public_mode() -> bool:
    return (env("NEWSAGENT_PUBLIC", "0") or "0").lower() in ("1", "true", "yes")


@dataclass
class Limits:
    per_ip: int = field(default_factory=lambda: _int("NEWSAGENT_RATE_PER_IP", 8))
    window_s: int = field(default_factory=lambda: _int("NEWSAGENT_RATE_WINDOW_MIN", 10) * 60)
    daily_per_ip: int = field(default_factory=lambda: _int("NEWSAGENT_DAILY_PER_IP", 30))
    daily_total: int = field(default_factory=lambda: _int("NEWSAGENT_DAILY_LIMIT", 300))
    max_chars: int = field(default_factory=lambda: _int("NEWSAGENT_MAX_CHARS", 400))


class RateGuard:
    """In-memory limiter. Good enough for one small instance (state resets on restart)."""

    def __init__(self, limits: Limits | None = None, clock=time.monotonic, today=date.today):
        self.limits = limits or Limits()
        self._clock = clock
        self._today = today
        self._recent: dict[str, deque] = defaultdict(deque)
        self._day = today()
        self._day_counts: dict[str, int] = defaultdict(int)
        self._day_total = 0

    def _roll_day(self) -> None:
        if self._today() != self._day:
            self._day = self._today()
            self._day_counts.clear()
            self._day_total = 0
            self._recent.clear()

    def check(self, ip: str, text: str = "") -> str | None:
        """Return None if allowed, else a short reason the UI can show and speak."""
        self._roll_day()
        lim = self.limits
        if len(text) > lim.max_chars:
            return f"Please keep questions under {lim.max_chars} characters."
        if self._day_total >= lim.daily_total:
            return "This public demo has reached its daily limit. Please try again tomorrow."
        if self._day_counts[ip] >= lim.daily_per_ip:
            return "You have reached today's limit for this demo. Please try again tomorrow."
        now = self._clock()
        q = self._recent[ip]
        while q and now - q[0] > lim.window_s:
            q.popleft()
        if len(q) >= lim.per_ip:
            wait = int(lim.window_s - (now - q[0])) // 60 + 1
            return f"Too many questions in a short time. Please wait about {wait} minute(s)."
        q.append(now)
        self._day_counts[ip] += 1
        self._day_total += 1
        return None

    def remaining_today(self) -> int:
        self._roll_day()
        return max(0, self.limits.daily_total - self._day_total)


def client_ip(headers, fallback: str | None) -> str:
    """Best guess at the visitor's IP behind Render's proxy.

    True-Client-IP is set by Render's edge and cannot be supplied by the visitor.
    X-Forwarded-For can be faked by a visitor, so the per-visitor limit is a courtesy;
    the daily total cap is the hard spending limit.
    """
    if headers.get("true-client-ip"):
        return headers["true-client-ip"].strip()
    forwarded = headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return fallback or "unknown"
