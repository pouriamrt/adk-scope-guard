"""ScopeGuardPlugin: enforces ScopePolicy on every state write before it is persisted."""

from __future__ import annotations

import copy
import logging
from typing import Any

from google.adk.agents.invocation_context import InvocationContext
from google.adk.events.event import Event
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.function_tool import FunctionTool

from adk_scope_guard.policy import ScopePolicy, Verdict, judge_memory_write, pending_key
from adk_scope_guard.tool import make_remember_tool

logger = logging.getLogger("adk_scope_guard")
MAX_TRACKED_INVOCATIONS = 1024


class ScopeGuardPlugin(BasePlugin):
    """Filters ``app:`` and ``user:`` state writes against a ScopePolicy.

    Register it first in ``App(plugins=[...])``: ADK stops running
    ``on_event_callback`` at the first plugin that returns an event, so a plugin
    ahead of this one could skip it. This plugin always returns ``None``.

    Writes the policy denies are removed from the event before it is stored, and
    the in-memory session state is put back to its committed value, so later
    tools in the same invocation cannot read them either.
    """

    def __init__(self, policy: ScopePolicy | None = None, *, name: str = "scope_guard") -> None:
        super().__init__(name=name)
        self.policy = policy or ScopePolicy()
        # Committed state per running invocation, used to undo denied writes.
        self._committed: dict[tuple[str, str, str, str], dict[str, Any]] = {}

    @property
    def remember_tool(self) -> FunctionTool:
        """A tool that lets the model save a fact at temp, session or user scope."""
        return make_remember_tool(self.policy)

    async def before_run_callback(self, *, invocation_context: InvocationContext) -> None:
        self._committed[_run_key(invocation_context)] = copy.deepcopy(
            invocation_context.session.state
        )
        # A cancelled run skips after_run_callback; evict the oldest instead of leaking.
        # Losing a live run's snapshot only means a denied key is dropped, not restored.
        while len(self._committed) > MAX_TRACKED_INVOCATIONS:
            self._committed.pop(next(iter(self._committed)))

    async def after_run_callback(self, *, invocation_context: InvocationContext) -> None:
        self._committed.pop(_run_key(invocation_context), None)

    async def on_run_error_callback(
        self, *, invocation_context: InvocationContext, error: Exception
    ) -> None:
        self._committed.pop(_run_key(invocation_context), None)

    async def on_event_callback(
        self, *, invocation_context: InvocationContext, event: Event
    ) -> Event | None:
        delta = event.actions.state_delta if event.actions else None
        if not delta:
            return None
        session = invocation_context.session
        committed = self._committed.setdefault(_run_key(invocation_context), {})
        # Candidates are judged against committed state: a tool may already have
        # overwritten the live copy in this same event. Updates are applied after
        # the loop, so a forged record in the delta can't delete a real one.
        updates: dict[str, dict[str, Any] | None] = {}

        for key in list(delta):
            verdict = self.policy.classify(key)
            if verdict is Verdict.HOLD:
                # Include this event's earlier updates, so the cap counts them too.
                verdict, entry = judge_memory_write(
                    {**committed, **updates},
                    key,
                    delta[key],
                    session.id,
                    self.policy.promote_after_sessions,
                )
                if verdict is not Verdict.DENY:
                    updates[pending_key(key)] = entry
            if verdict is Verdict.ALLOW:
                committed[key] = copy.deepcopy(delta[key])
                continue
            del delta[key]
            _restore(session.state, committed, key)
            # Keys only: values may be personal data.
            logger.info("scope_guard %s %s (session %s)", verdict, key, session.id)

        # ADK state has no delete, so a promoted candidate is cleared by storing None.
        for pkey, entry in updates.items():
            if committed.get(pkey) != entry:
                delta[pkey] = entry
                session.state[pkey] = copy.deepcopy(entry)
                committed[pkey] = copy.deepcopy(entry)
        return None


def _run_key(ctx: InvocationContext) -> tuple[str, str, str, str]:
    # Callers may choose invocation ids, so an id alone can collide across sessions.
    s = ctx.session
    return (s.app_name, s.user_id, s.id, ctx.invocation_id)


def _restore(state: dict[str, Any], committed: dict[str, Any], key: str) -> None:
    if key in committed:
        state[key] = copy.deepcopy(committed[key])
    else:
        state.pop(key, None)
