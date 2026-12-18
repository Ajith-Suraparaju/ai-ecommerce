"""Usage limits that protect the free Gemini quota on a public, login-free playground.

Only requests that actually call the LLM are counted - saved (cached) answers are always free.
A request is refused when ANY of these is exceeded:

  1. Global daily budget     LIMIT_GLOBAL_PER_DAY   (default 40)  - the one that really protects the quota
  2. Per IP per day          LIMIT_IP_PER_DAY       (default 15)  - higher than per-visitor: offices/schools share IPs
  3. Per visitor per day     LIMIT_VISITOR_PER_DAY  (default 8)   - visitor = browser session ID sent by the UI
  4. Cooldown per visitor    LIMIT_COOLDOWN_SECONDS (default 5)   - stops spam-clicking and scripted loops

Days roll over at midnight US Pacific (UTC-8), when Gemini's free daily quota resets.
Requests from this computer (127.0.0.1 / no visitor IP) skip limits 2-4 so the owner can test freely,
but still count toward the global budget. Counters live in artifacts/usage.sqlite.
Set LIMITS_ENABLED=false in .env to switch everything off.
"""
from __future__ import annotations

import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ecomai.core.config import get_settings, is_public
from ecomai.core.exceptions import BudgetExhaustedError, RateLimitedError
from ecomai.core.logging import get_logger

log = get_logger(__name__)
LOCAL_IPS = {"127.0.0.1", "::1", "localhost", "", None}


@dataclass(frozen=True)
class Visitor:
    id: str
    ip: str | None

    @property
    def is_local(self) -> bool:
        """The owner testing on this computer. Never true in public mode: behind a reverse proxy every
        visitor can appear as 127.0.0.1, and they must not all skip the limits."""
        return self.ip in LOCAL_IPS and not is_public()


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


class UsageLimiter:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or get_settings().artifacts_dir / "usage.sqlite"
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS usage (day TEXT, key TEXT, n INTEGER, PRIMARY KEY (day, key))")
        self._db.commit()
        self._last: dict[str, float] = {}

    # --------------------------------------------------------------- settings
    @property
    def enabled(self) -> bool:
        return os.getenv("LIMITS_ENABLED", "true").strip().lower() not in ("0", "false", "no", "off")

    @property
    def limits(self) -> dict[str, int]:
        return {"global": _int_env("LIMIT_GLOBAL_PER_DAY", 40), "ip": _int_env("LIMIT_IP_PER_DAY", 15),
                "visitor": _int_env("LIMIT_VISITOR_PER_DAY", 8), "cooldown": _int_env("LIMIT_COOLDOWN_SECONDS", 5)}

    @staticmethod
    def today() -> str:
        return (datetime.now(timezone.utc) - timedelta(hours=8)).date().isoformat()  # US Pacific (standard time)

    # ---------------------------------------------------------------- counters
    def _count(self, key: str) -> int:
        row = self._db.execute("SELECT n FROM usage WHERE day = ? AND key = ?", (self.today(), key)).fetchone()
        return row[0] if row else 0

    def _add(self, key: str, cost: int) -> None:
        self._db.execute("INSERT INTO usage (day, key, n) VALUES (?, ?, ?) "
                         "ON CONFLICT (day, key) DO UPDATE SET n = n + excluded.n", (self.today(), key, cost))

    # ------------------------------------------------------------------ public
    def consume(self, visitor: Visitor, cost: int = 1) -> None:
        """Check every limit, then count this LLM request. Raises if any limit is reached."""
        if not self.enabled:
            return
        lim = self.limits
        with self._lock:
            if self._count("global") + cost > lim["global"]:
                raise BudgetExhaustedError("The playground has used today's AI budget. Saved answers (the suggested "
                                           "questions) still work - new questions will be back tomorrow.")
            if not visitor.is_local:
                wait = lim["cooldown"] - (time.time() - self._last.get(visitor.id, 0))
                if wait > 0:
                    raise RateLimitedError(f"Please wait {int(wait) + 1} s before asking another question.")
                if self._count(f"ip:{visitor.ip}") + cost > lim["ip"] or \
                        self._count(f"v:{visitor.id}") + cost > lim["visitor"]:
                    raise RateLimitedError("You've reached today's limit of new AI questions. Suggested questions "
                                           "still answer instantly - come back tomorrow for more!")
                self._add(f"ip:{visitor.ip}", cost)
                self._add(f"v:{visitor.id}", cost)
                self._last[visitor.id] = time.time()
            self._add("global", cost)
            self._db.commit()
        log.info("LLM request counted for %s (%s): global %d/%d", visitor.id[:8], visitor.ip,
                 self._count("global"), lim["global"])

    def status(self, visitor: Visitor) -> dict:
        lim = self.limits
        used_global = self._count("global")
        out = {"enabled": self.enabled, "day": self.today(), "global_used": used_global,
               "global_limit": lim["global"], "global_left": max(lim["global"] - used_global, 0)}
        if visitor.is_local:
            out["visitor_left"] = out["global_left"]  # owner on this computer: only the global budget applies
        else:
            out["visitor_left"] = max(0, min(lim["visitor"] - self._count(f"v:{visitor.id}"),
                                             lim["ip"] - self._count(f"ip:{visitor.ip}"), out["global_left"]))
        out["visitor_limit"] = lim["visitor"]
        return out


_limiter: UsageLimiter | None = None


def get_limiter() -> UsageLimiter:
    global _limiter
    if _limiter is None:
        _limiter = UsageLimiter()
    return _limiter
