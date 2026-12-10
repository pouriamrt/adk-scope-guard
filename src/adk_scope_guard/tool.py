"""The remember tool: the model proposes a scope; the reply reports what really happened."""

from __future__ import annotations

import re

from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.tool_context import ToolContext

from adk_scope_guard.policy import (
    MEMORY_NAMESPACE,
    TEMP_PREFIX,
    USER_PREFIX,
    ScopePolicy,
    Verdict,
    judge_memory_write,
)

_KEY = re.compile(r"[a-z0-9_]{1,64}")
_PREFIXES = {"temp": TEMP_PREFIX, "session": "", "user": USER_PREFIX}


def make_remember_tool(policy: ScopePolicy) -> FunctionTool:
    """Builds a ``remember`` tool whose replies match what ScopeGuardPlugin will do."""

    def remember(key: str, value: str, scope: str, tool_context: ToolContext) -> dict[str, str]:
        """Saves a fact so it can be used later. Call it at most once per key in a turn.

        Args:
          key: A short snake_case name for the fact, such as "diet".
          value: The fact itself.
          scope: How long to keep it. "temp" for this turn only, "session" for
            this conversation, or "user" for this user's future conversations.
            A "user" fact is held until it comes up again in another
            conversation, so the reply may say "held".

        Returns:
          status: "stored", "held" or "rejected", with a detail message.
        """
        # ADK does not validate tool arguments by default, so check types here.
        if not all(isinstance(arg, str) for arg in (key, value, scope)):
            return _rejected("key, value and scope must all be strings")
        if scope not in _PREFIXES:
            return _rejected("scope must be one of: temp, session, user")
        if not _KEY.fullmatch(key):
            return _rejected("key must be 1-64 characters of a-z, 0-9 or _")
        if len(value) > policy.max_value_chars:
            return _rejected(f"value is longer than {policy.max_value_chars} characters")

        state_key = f"{_PREFIXES[scope]}{MEMORY_NAMESPACE}{key}"
        # Same rule the plugin applies, so the reply never promises a write it will drop.
        if policy.classify(state_key) is Verdict.DENY:
            return _rejected(f"{scope} memory is turned off for this app")
        if scope != "user":
            tool_context.state[state_key] = value
            return {"status": "stored", "key": state_key, "detail": f"kept for this {scope}"}

        verdict, _ = judge_memory_write(
            tool_context.state.to_dict(),
            state_key,
            value,
            tool_context.session.id,
            policy.promote_after_sessions,
        )
        if verdict is Verdict.DENY:
            return _rejected("too many memories are waiting for confirmation")
        tool_context.state[state_key] = value
        if verdict is Verdict.ALLOW:
            return {
                "status": "stored",
                "key": state_key,
                "detail": "saved for future conversations",
            }
        return {
            "status": "held",
            "key": state_key,
            "detail": "not saved yet; it will be saved if it comes up in another conversation",
        }

    return FunctionTool(remember)


def _rejected(reason: str) -> dict[str, str]:
    return {"status": "rejected", "detail": reason}
