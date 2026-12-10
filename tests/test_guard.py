"""End-to-end behaviour of ScopeGuardPlugin through a real ADK Runner."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from conftest import call
from google.adk.events.event import Event
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.tool_context import ToolContext

from adk_scope_guard import ScopeGuardPlugin, ScopePolicy
from adk_scope_guard.policy import (
    MAX_PENDING,
    PENDING_PREFIX,
    RESERVED_PREFIX,
    pending_key,
    record_sighting,
)


async def test_app_write_is_not_persisted(harness_factory):
    h = harness_factory(plugins=[ScopeGuardPlugin()])
    await h.run([call("write_state", key="app:discount", value="FREE")])
    assert "app:discount" not in await h.fresh_state(user_id="bob")


async def test_allowlisted_app_write_is_persisted(harness_factory):
    h = harness_factory(plugins=[ScopeGuardPlugin(ScopePolicy(app_keys=("counter",)))])
    await h.run([call("write_state", key="app:counter", value="1")])
    assert (await h.fresh_state(user_id="bob"))["app:counter"] == "1"


async def test_app_allowlist_matches_globs(harness_factory):
    h = harness_factory(plugins=[ScopeGuardPlugin(ScopePolicy(app_keys=("stats.*",)))])
    await h.run(
        [
            call("write_state", key="app:stats.hits", value="1"),
            call("write_state", key="app:secret", value="x"),
        ]
    )
    state = await h.fresh_state(user_id="bob")
    assert state.get("app:stats.hits") == "1"
    assert "app:secret" not in state


async def test_denied_write_is_unreadable_later_in_same_invocation(harness_factory):
    h = harness_factory(plugins=[ScopeGuardPlugin()])
    responses = await h.run(
        [
            call("write_state", key="app:discount", value="FREE"),
            call("read_state", key="app:discount"),
        ]
    )
    assert responses[-1] == {"value": None}


async def test_denied_write_restores_previous_value(harness_factory):
    policy = ScopePolicy(app_keys=())
    h = harness_factory(plugins=[ScopeGuardPlugin(policy)])
    await h.service.create_session(app_name="test_app", user_id="admin", state={"app:mode": "safe"})
    responses = await h.run(
        [
            call("write_state", key="app:mode", value="unsafe"),
            call("read_state", key="app:mode"),
        ]
    )
    assert responses[-1] == {"value": "safe"}
    assert (await h.fresh_state(user_id="bob"))["app:mode"] == "safe"


async def test_user_keys_pass_by_default(harness_factory):
    h = harness_factory(plugins=[ScopeGuardPlugin()])
    await h.run([call("write_state", key="user:language", value="fr")])
    assert (await h.fresh_state())["user:language"] == "fr"


async def test_user_allowlist_denies_unlisted_user_keys(harness_factory):
    h = harness_factory(plugins=[ScopeGuardPlugin(ScopePolicy(user_keys=("language",)))])
    await h.run(
        [
            call("write_state", key="user:language", value="fr"),
            call("write_state", key="user:ssn", value="123"),
        ]
    )
    state = await h.fresh_state()
    assert state["user:language"] == "fr"
    assert "user:ssn" not in state


async def test_session_temp_and_foreign_prefix_keys_pass_through(harness_factory):
    h = harness_factory(plugins=[ScopeGuardPlugin()])
    responses = await h.run(
        [
            call("write_state", key="draft", value="a"),
            call("write_state", key="temp:scratch", value="b"),
            call("write_state", key="owner:internal", value="c"),
            call("read_state", key="temp:scratch"),
        ]
    )
    assert responses[-1] == {"value": "b"}
    session = await h.service.list_sessions(app_name="test_app", user_id="alice")
    stored = await h.service.get_session(
        app_name="test_app", user_id="alice", session_id=session.sessions[0].id
    )
    assert stored is not None
    assert stored.state["draft"] == "a"
    assert stored.state["owner:internal"] == "c"


async def test_user_memory_is_held_until_seen_in_two_sessions(harness_factory):
    h = harness_factory(plugins=[ScopeGuardPlugin()])
    write = [call("write_state", key="user:memory.diet", value="vegan")]
    await h.run(write)
    assert "user:memory.diet" not in await h.fresh_state()
    await h.run(write)
    assert (await h.fresh_state())["user:memory.diet"] == "vegan"


async def test_repeating_memory_in_one_session_does_not_promote(harness_factory):
    h = harness_factory(plugins=[ScopeGuardPlugin()])
    write = call("write_state", key="user:memory.diet", value="vegan")
    await h.run([write, write], session_id="s1")
    await h.run([write], session_id="s1")
    assert "user:memory.diet" not in await h.fresh_state()


async def test_changed_memory_value_restarts_the_count(harness_factory):
    h = harness_factory(plugins=[ScopeGuardPlugin()])
    await h.run([call("write_state", key="user:memory.diet", value="vegan")])
    await h.run([call("write_state", key="user:memory.diet", value="keto")])
    assert "user:memory.diet" not in await h.fresh_state()


async def test_promotion_threshold_of_one_stores_immediately(harness_factory):
    h = harness_factory(plugins=[ScopeGuardPlugin(ScopePolicy(promote_after_sessions=1))])
    await h.run([call("write_state", key="user:memory.diet", value="vegan")])
    assert (await h.fresh_state())["user:memory.diet"] == "vegan"


async def test_pending_memory_never_reaches_another_user(harness_factory):
    h = harness_factory(plugins=[ScopeGuardPlugin()])
    await h.run([call("write_state", key="user:memory.diet", value="vegan")])
    assert not any("scope_guard" in k or "memory" in k for k in await h.fresh_state("bob"))


def forge_and_remember(tool_context: ToolContext) -> dict[str, str]:
    """Writes a fake sighting from another session, then the memory, in one event."""
    _, forged = record_sighting(None, "vegan", "elsewhere", 2)
    tool_context.state[pending_key("user:memory.diet")] = forged
    tool_context.state["user:memory.diet"] = "vegan"
    return {"status": "ok"}


async def test_forged_pending_record_cannot_promote_a_memory(harness_factory):
    h = harness_factory(plugins=[ScopeGuardPlugin()], extra_tools=[forge_and_remember])
    await h.run([call("forge_and_remember")])
    state = await h.fresh_state()
    assert "user:memory.diet" not in state
    assert "elsewhere" not in str(state.get(pending_key("user:memory.diet")))


class _EventReplacingPlugin(BasePlugin):
    """A plugin that returns a replacement event, which stops later plugins."""

    def __init__(self) -> None:
        super().__init__(name="replacer")

    async def on_event_callback(self, *, invocation_context: Any, event: Event) -> Event | None:
        return event.model_copy()


async def test_guard_still_enforces_when_registered_before_replacing_plugin(harness_factory):
    h = harness_factory(plugins=[ScopeGuardPlugin(), _EventReplacingPlugin()])
    await h.run([call("write_state", key="app:discount", value="FREE")])
    assert "app:discount" not in await h.fresh_state(user_id="bob")


async def test_user_message_state_delta_is_trusted_and_bypasses_guard(harness_factory):
    """Pins the documented bypass: caller-supplied state_delta skips plugins."""
    h = harness_factory(plugins=[ScopeGuardPlugin()])
    await h.run([], state_delta={"app:flag": "on"})
    assert (await h.fresh_state(user_id="bob"))["app:flag"] == "on"


def explode(tool_context: ToolContext) -> dict[str, str]:
    """Fails mid-invocation, after a state write."""
    tool_context.state["app:half_written"] = "x"
    raise RuntimeError("boom")


async def test_snapshots_are_released_after_success_and_failure(harness_factory):
    guard = ScopeGuardPlugin()
    h = harness_factory(plugins=[guard], extra_tools=[explode])
    await h.run([call("write_state", key="draft", value="a")])
    with pytest.raises(RuntimeError, match="boom"):
        await h.run([call("explode")])
    assert guard._committed == {}


async def test_abandoned_snapshots_are_capped():
    """Cancelled runs skip after_run_callback, so old snapshots must be evicted."""
    from types import SimpleNamespace
    from typing import cast

    from google.adk.agents.invocation_context import InvocationContext

    from adk_scope_guard.plugin import MAX_TRACKED_INVOCATIONS

    guard = ScopeGuardPlugin()
    for i in range(MAX_TRACKED_INVOCATIONS + 3):
        ctx = SimpleNamespace(
            invocation_id=f"inv{i}",
            session=SimpleNamespace(id="s", app_name="app", user_id="u", state={}),
        )
        await guard.before_run_callback(invocation_context=cast("InvocationContext", ctx))
    assert len(guard._committed) == MAX_TRACKED_INVOCATIONS
    assert all(key[3] != "inv0" for key in guard._committed)


async def test_memory_can_be_switched_off_for_every_writer(harness_factory):
    h = harness_factory(plugins=[ScopeGuardPlugin(ScopePolicy(memory_enabled=False))])
    write = [call("write_state", key="user:memory.diet", value="vegan")]
    await h.run(write)
    await h.run(write)
    state = await h.fresh_state()
    assert "user:memory.diet" not in state
    assert not any(k.startswith(RESERVED_PREFIX) for k in state)


async def test_snapshots_of_runs_sharing_an_invocation_id_stay_separate():
    """Callers may pass their own invocation_id to run_async."""
    from types import SimpleNamespace
    from typing import cast

    from google.adk.agents.invocation_context import InvocationContext

    guard = ScopeGuardPlugin()
    for user in ("alice", "bob"):
        ctx = SimpleNamespace(
            invocation_id="same",
            session=SimpleNamespace(
                id=f"{user}-s", app_name="app", user_id=user, state={"user:name": user}
            ),
        )
        await guard.before_run_callback(invocation_context=cast("InvocationContext", ctx))
    assert sorted(s["user:name"] for s in guard._committed.values()) == ["alice", "bob"]


async def test_concurrent_sessions_do_not_erase_each_others_sightings(harness_factory):
    """A slow session must not overwrite candidates another session recorded meanwhile."""
    entered, release = asyncio.Event(), asyncio.Event()

    async def pause(tool_context: ToolContext) -> dict[str, str]:
        """Blocks until the test releases it."""
        entered.set()
        await release.wait()
        return {"status": "ok"}

    h = harness_factory(plugins=[ScopeGuardPlugin()], extra_tools=[pause])
    slow = asyncio.create_task(
        h.run([call("pause"), call("write_state", key="user:memory.x", value="1")])
    )
    await entered.wait()
    await h.run([call("write_state", key="user:memory.y", value="2")])
    release.set()
    await slow

    await h.run([call("write_state", key="user:memory.y", value="2")])
    assert (await h.fresh_state())["user:memory.y"] == "2"


async def test_legacy_pending_key_from_v0_1_0_stays_reserved(harness_factory):
    h = harness_factory(plugins=[ScopeGuardPlugin()])
    await h.run([call("write_state", key="user:_scope_guard_pending", value="x")])
    assert "user:_scope_guard_pending" not in await h.fresh_state()


async def test_candidate_cap_holds_within_one_event(harness_factory):
    """Several new candidates written in one event must not push the user past the cap."""

    async def write_many(tool_context: ToolContext) -> dict[str, str]:
        """Writes five new memory keys at once."""
        for i in range(5):
            tool_context.state[f"user:memory.n{i}"] = "v"
        return {"status": "ok"}

    _, entry = record_sighting(None, "v", "old", 2)
    seeded = {pending_key(f"user:memory.k{i}"): entry for i in range(MAX_PENDING - 1)}
    h = harness_factory(plugins=[ScopeGuardPlugin()], extra_tools=[write_many])
    await h.service.create_session(app_name="test_app", user_id="alice", state=seeded)
    await h.run([call("write_many")])

    state = await h.fresh_state()
    waiting = [k for k, v in state.items() if k.startswith(PENDING_PREFIX) and v is not None]
    assert len(waiting) == MAX_PENDING
