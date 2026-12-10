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
# Everything under this prefix belongs to the guard; no tool may write it.
RESERVED_PREFIX = f"{USER_PREFIX}_scope_guard"
# One key per candidate: ADK merges user: state key by key, so concurrent sessions
# writing different candidates cannot overwrite each other.
PENDING_PREFIX = f"{RESERVED_PREFIX}.pending."
# shortcut: new candidates are refused past this many per user; a TTL would be fairer.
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
        if key.startswith(RESERVED_PREFIX):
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


def pending_key(state_key: str) -> str:
    """Where the candidate record for a ``user:memory.*`` key is stored."""
    return PENDING_PREFIX + state_key.removeprefix(USER_PREFIX)


def load_entry(raw: Any) -> dict[str, Any] | None:
    """Reads one stored candidate record, or None if it is missing or malformed."""
    if not (
        isinstance(raw, dict)
        and isinstance(raw.get("h"), str)
        and isinstance(raw.get("sessions"), list)
        and all(isinstance(s, str) for s in raw["sessions"])
    ):
        return None
    return {"h": raw["h"], "sessions": list(dict.fromkeys(raw["sessions"]))}


def record_sighting(
    entry: dict[str, Any] | None,
    value: Any,
    session_id: str,
    threshold: int,
) -> tuple[bool, dict[str, Any] | None]:
    """Counts one write of ``value`` seen in ``session_id`` against a candidate record.

    Returns ``(promoted, new_entry)``. Promotion happens once the same value has
    been seen in ``threshold`` distinct sessions; ``new_entry`` is then None, and
    the record should be cleared. A different value restarts the count. ``entry``
    is never mutated.
    """
    digest = _digest(value)
    sessions = list(entry["sessions"]) if entry and entry["h"] == digest else []
    if session_id not in sessions:
        sessions.append(session_id)
    if len(sessions) >= threshold:
        return True, None
    return False, {"h": digest, "sessions": sessions}


def judge_memory_write(
    state: dict[str, Any],
    key: str,
    value: Any,
    session_id: str,
    threshold: int,
) -> tuple[Verdict, dict[str, Any] | None]:
    """Decides a ``user:memory.*`` write against the candidate record in ``state``.

    Returns ``(verdict, new_entry)``: ALLOW when the write is promoted, HOLD while it
    waits, DENY when the user already has ``MAX_PENDING`` candidates waiting. For
    ALLOW and HOLD, store ``new_entry`` at ``pending_key(key)`` (None clears it).
    """
    entry = load_entry(state.get(pending_key(key)))
    if entry is None and pending_count(state) >= MAX_PENDING:
        return Verdict.DENY, None
    promoted, new_entry = record_sighting(entry, value, session_id, threshold)
    return (Verdict.ALLOW if promoted else Verdict.HOLD), new_entry


def pending_count(state: dict[str, Any]) -> int:
    """How many candidates are waiting in ``state``."""
    return sum(1 for k, v in state.items() if k.startswith(PENDING_PREFIX) and v is not None)


def _digest(value: Any) -> str:
    # Only a hash is kept, so a held candidate never stores the value itself.
    try:
        text = json.dumps(value, sort_keys=True, default=str)
    except TypeError:
        # Dict keys of mixed types cannot be sorted; repr is stable for one insertion order.
        text = repr(value)
    return hashlib.sha256(text.encode()).hexdigest()
