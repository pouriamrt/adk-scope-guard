"""The remember tool: the model proposes a scope, and the reply tells it what really happened."""

from __future__ import annotations

from conftest import call

from adk_scope_guard import ScopeGuardPlugin, ScopePolicy
from adk_scope_guard.policy import MAX_PENDING, pending_key, record_sighting


def _harness(harness_factory, policy: ScopePolicy | None = None):
    guard = ScopeGuardPlugin(policy)
    return harness_factory(plugins=[guard], extra_tools=[guard.remember_tool])


async def test_session_scope_is_stored_for_this_session_only(harness_factory):
    h = _harness(harness_factory)
    responses = await h.run(
        [
            call("remember", key="topic", value="tax", scope="session"),
            call("read_state", key="memory.topic"),
        ]
    )
    assert responses[0]["status"] == "stored"
    assert responses[-1] == {"value": "tax"}
    assert "memory.topic" not in await h.fresh_state()


async def test_temp_scope_is_readable_now_and_never_persisted(harness_factory):
    h = _harness(harness_factory)
    responses = await h.run(
        [
            call("remember", key="step", value="2", scope="temp"),
            call("read_state", key="temp:memory.step"),
        ]
    )
    assert responses[0]["status"] == "stored"
    assert responses[-1] == {"value": "2"}


async def test_user_scope_reports_held_then_stored(harness_factory):
    h = _harness(harness_factory)
    remember = [call("remember", key="diet", value="vegan", scope="user")]
    first = await h.run(remember)
    second = await h.run(remember)
    assert first[0]["status"] == "held"
    assert second[0]["status"] == "stored"
    assert (await h.fresh_state())["user:memory.diet"] == "vegan"


async def test_app_scope_is_rejected(harness_factory):
    h = _harness(harness_factory)
    responses = await h.run([call("remember", key="promo", value="FREE", scope="app")])
    assert responses[0]["status"] == "rejected"
    assert "app:memory.promo" not in await h.fresh_state(user_id="bob")


async def test_invalid_key_is_rejected(harness_factory):
    h = _harness(harness_factory)
    responses = await h.run([call("remember", key="../user:x", value="v", scope="session")])
    assert responses[0]["status"] == "rejected"


async def test_oversized_value_is_rejected(harness_factory):
    h = _harness(harness_factory, ScopePolicy(max_value_chars=10))
    responses = await h.run([call("remember", key="note", value="x" * 11, scope="session")])
    assert responses[0]["status"] == "rejected"


async def test_non_string_value_is_rejected(harness_factory):
    """ADK does not validate tool arguments by default, so the tool must."""
    h = _harness(harness_factory, ScopePolicy(max_value_chars=5))
    responses = await h.run(
        [
            call("remember", key="note", value=["x" * 50], scope="session"),
            call("read_state", key="memory.note"),
        ]
    )
    assert responses[0]["status"] == "rejected"
    assert responses[-1] == {"value": None}


async def test_non_string_key_is_rejected_without_crashing(harness_factory):
    h = _harness(harness_factory)
    responses = await h.run([call("remember", key=5, value="v", scope="session")])
    assert responses[0]["status"] == "rejected"


async def test_user_scope_is_rejected_when_memory_is_disabled(harness_factory):
    h = _harness(harness_factory, ScopePolicy(memory_enabled=False, promote_after_sessions=1))
    responses = await h.run([call("remember", key="diet", value="vegan", scope="user")])
    assert responses[0]["status"] == "rejected"
    assert "user:memory.diet" not in await h.fresh_state()


async def test_a_user_at_the_candidate_cap_gets_rejected_not_held(harness_factory):
    _, entry = record_sighting(None, "v", "old", 2)
    full = {pending_key(f"user:memory.k{i}"): entry for i in range(MAX_PENDING)}
    h = _harness(harness_factory)
    await h.service.create_session(app_name="test_app", user_id="alice", state=full)
    responses = await h.run(
        [
            call("remember", key="new", value="v", scope="user"),
            call("write_state", key="user:memory.other", value="v"),
        ]
    )
    assert responses[0]["status"] == "rejected"
    state = await h.fresh_state()
    assert pending_key("user:memory.other") not in state
    assert "user:memory.other" not in state
