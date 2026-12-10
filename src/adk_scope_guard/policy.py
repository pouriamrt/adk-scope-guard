"""Which prefixed state writes may persist, and when a memory earns user scope."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import StrEnum
from fnmatch import fnmatchcase
from typing import Any

APP_PREFIX = "app:"
USER_PREFIX = "user:"
TEMP_PREFIX = "temp:"
MEMORY_NAMESPACE = "memory."
PENDING_KEY = f"{USER_PREFIX}_scope_guard_pending"
# shortcut: oldest candidates are evicted past this size; a per-key TTL would be fairer.
MAX_PENDING = 256


class Verdict(StrEnum):
    ALLOW = "allow"
    DENY = "deny"
    HOLD = "hold"


@dataclass(frozen=True, slots=True)
class ScopePolicy:
    """Rules for state keys under the ``app:`` and ``user:`` prefixes.

    Every other key (session, ``temp:``, and ADK's own ``<owner>:<key>`` names)
    passes through untouched; use ADK's ``state_schema`` for those.

    Attributes:
        app_keys: Glob patterns (without the ``app:`` prefix) that may be written
            under ``app:``. Empty by default: app state is shared by every user,
            so nothing reaches it unless listed.
        user_keys: Glob patterns (without the ``user:`` prefix) that may be
            written under ``user:``, outside the memory namespace.
        promote_after_sessions: Distinct sessions in which the same value must be
            written to a ``user:memory.*`` key before it persists. 1 stores at once.
        max_value_chars: Longest value the ``remember`` tool accepts.
        memory_enabled: When False, every ``user:memory.*`` write is denied,
            whichever tool, callback or ``output_key`` produced it.
    """

    app_keys: tuple[str, ...] = ()
    user_keys: tuple[str, ...] = ("*",)
    promote_after_sessions: int = 2
    max_value_chars: int = 2000
    memory_enabled: bool = True

    def __post_init__(self) -> None:
        if self.promote_after_sessions < 1:
            raise ValueError("promote_after_sessions must be at least 1")
        if self.max_value_chars < 1:
            raise ValueError("max_value_chars must be at least 1")

    def classify(self, key: str) -> Verdict:
        """Verdict for one state key, before promotion bookkeeping."""
        if key == PENDING_KEY:
            return Verdict.DENY
        if key.startswith(APP_PREFIX):
            return _allowed(key.removeprefix(APP_PREFIX), self.app_keys)
        if key.startswith(USER_PREFIX):
            name = key.removeprefix(USER_PREFIX)
            if name.startswith(MEMORY_NAMESPACE):
                return Verdict.HOLD if self.memory_enabled else Verdict.DENY
            return _allowed(name, self.user_keys)
        return Verdict.ALLOW


def _allowed(name: str, patterns: tuple[str, ...]) -> Verdict:
    return Verdict.ALLOW if any(fnmatchcase(name, p) for p in patterns) else Verdict.DENY


def load_pending(raw: Any) -> dict[str, dict[str, Any]]:
    """Reads the stored candidate record, dropping anything malformed."""
    if not isinstance(raw, dict):
        return {}
    return {
        key: {"h": entry["h"], "sessions": list(dict.fromkeys(entry["sessions"]))}
        for key, entry in raw.items()
        if isinstance(key, str)
        and isinstance(entry, dict)
        and isinstance(entry.get("h"), str)
        and isinstance(entry.get("sessions"), list)
        and all(isinstance(s, str) for s in entry["sessions"])
    }


def record_sighting(
    pending: dict[str, dict[str, Any]],
    key: str,
    value: Any,
    session_id: str,
    threshold: int,
) -> tuple[bool, dict[str, dict[str, Any]]]:
    """Counts one write of ``value`` to ``key`` seen in ``session_id``.

    Returns ``(promoted, new_pending)``. Promotion happens once the same value has
    been seen in ``threshold`` distinct sessions; a different value restarts the
    count. ``pending`` is never mutated.
    """
    digest = _digest(value)
    entry = pending.get(key)
    sessions = list(entry["sessions"]) if entry and entry["h"] == digest else []
    if session_id not in sessions:
        sessions.append(session_id)
    remaining = {k: v for k, v in pending.items() if k != key}
    if len(sessions) >= threshold:
        return True, remaining
    remaining[key] = {"h": digest, "sessions": sessions}
    while len(remaining) > MAX_PENDING:
        remaining.pop(next(iter(remaining)))
    return False, remaining


def _digest(value: Any) -> str:
    # Only a hash is kept, so a held candidate never stores the value itself.
    try:
        text = json.dumps(value, sort_keys=True, default=str)
    except TypeError:
        # Dict keys of mixed types cannot be sorted; repr is stable for one insertion order.
        text = repr(value)
    return hashlib.sha256(text.encode()).hexdigest()
