"""Properties of the pure promotion bookkeeping."""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from adk_scope_guard import ScopePolicy, Verdict
from adk_scope_guard.policy import (
    MAX_PENDING,
    judge_memory_write,
    load_entry,
    pending_key,
    record_sighting,
)

sessions = st.lists(st.sampled_from(["s1", "s2", "s3", "s4"]), min_size=1, max_size=12)


@given(sessions, st.integers(min_value=1, max_value=4))
def test_promotes_exactly_when_distinct_sessions_reach_threshold(seen, threshold):
    entry = None
    promoted_at = None
    for i, session_id in enumerate(seen):
        promoted, entry = record_sighting(entry, "v", session_id, threshold)
        if promoted:
            promoted_at = i
            break
    distinct_needed = next(
        (i for i in range(len(seen)) if len(set(seen[: i + 1])) >= threshold), None
    )
    assert promoted_at == distinct_needed


@given(st.text(), st.text())
def test_a_different_value_never_inherits_sightings(v1, v2):
    _, entry = record_sighting(None, v1, "s1", 2)
    promoted, _ = record_sighting(entry, v2, "s2", 2)
    assert promoted == (v1 == v2)


def test_does_not_mutate_its_input():
    _, entry = record_sighting(None, "v", "s1", 3)
    assert entry is not None
    before = {"h": entry["h"], "sessions": list(entry["sessions"])}
    record_sighting(entry, "v", "s2", 3)
    assert entry == before


json_values = st.recursive(
    st.none() | st.booleans() | st.integers() | st.text(),
    lambda inner: st.lists(inner) | st.dictionaries(st.text(), inner),
    max_leaves=20,
)


@given(json_values)
def test_load_entry_accepts_any_stored_json(raw):
    loaded = load_entry(raw)
    if loaded is not None:
        assert isinstance(loaded["h"], str)
        assert all(isinstance(s, str) for s in loaded["sessions"])
        assert load_entry(loaded) == loaded


def test_new_candidates_are_refused_past_the_cap():
    _, entry = record_sighting(None, "v", "s1", 2)
    state = {pending_key(f"user:memory.k{i}"): entry for i in range(MAX_PENDING)}
    verdict, _ = judge_memory_write(state, "user:memory.new", "v", "s1", 2)
    assert verdict is Verdict.DENY


def test_existing_candidates_still_count_at_the_cap():
    _, entry = record_sighting(None, "v", "s1", 2)
    state = {pending_key(f"user:memory.k{i}"): entry for i in range(MAX_PENDING)}
    verdict, _ = judge_memory_write(state, "user:memory.k0", "v", "s2", 2)
    assert verdict is Verdict.ALLOW


def test_cleared_records_do_not_count_toward_the_cap():
    state = {pending_key(f"user:memory.k{i}"): None for i in range(MAX_PENDING)}
    verdict, _ = judge_memory_write(state, "user:memory.new", "v", "s1", 2)
    assert verdict is Verdict.HOLD


@pytest.mark.parametrize("kwargs", [{"promote_after_sessions": 0}, {"max_value_chars": 0}])
def test_policy_rejects_nonsense_limits(kwargs):
    with pytest.raises(ValueError, match="at least 1"):
        ScopePolicy(**kwargs)


def test_values_with_mixed_type_dict_keys_do_not_crash():
    promoted, _ = record_sighting(None, {1: "a", "b": 2}, "s1", 1)
    assert promoted


def test_duplicate_session_ids_in_a_stored_record_count_once():
    _, real = record_sighting(None, "v", "s1", 3)
    assert real is not None
    forged = {"h": real["h"], "sessions": ["s1", "s1"]}
    promoted, _ = record_sighting(load_entry(forged), "v", "s2", 3)
    assert not promoted
