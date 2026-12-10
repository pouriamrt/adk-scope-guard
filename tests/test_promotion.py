"""Properties of the pure promotion bookkeeping."""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from adk_scope_guard import ScopePolicy
from adk_scope_guard.policy import MAX_PENDING, load_pending, record_sighting

sessions = st.lists(st.sampled_from(["s1", "s2", "s3", "s4"]), min_size=1, max_size=12)


@given(sessions, st.integers(min_value=1, max_value=4))
def test_promotes_exactly_when_distinct_sessions_reach_threshold(seen, threshold):
    pending: dict = {}
    promoted_at = None
    for i, session_id in enumerate(seen):
        promoted, pending = record_sighting(pending, "k", "v", session_id, threshold)
        if promoted:
            promoted_at = i
            break
    distinct_needed = next(
        (i for i in range(len(seen)) if len(set(seen[: i + 1])) >= threshold), None
    )
    assert promoted_at == distinct_needed


@given(st.text(), st.text())
def test_a_different_value_never_inherits_sightings(v1, v2):
    _, pending = record_sighting({}, "k", v1, "s1", 2)
    promoted, _ = record_sighting(pending, "k", v2, "s2", 2)
    assert promoted == (v1 == v2)


def test_does_not_mutate_its_input():
    pending: dict = {}
    record_sighting(pending, "k", "v", "s1", 2)
    assert pending == {}


json_values = st.recursive(
    st.none() | st.booleans() | st.integers() | st.text(),
    lambda inner: st.lists(inner) | st.dictionaries(st.text(), inner),
    max_leaves=20,
)


@given(json_values)
def test_load_pending_accepts_any_stored_json(raw):
    loaded = load_pending(raw)
    for entry in loaded.values():
        assert isinstance(entry["h"], str)
        assert all(isinstance(s, str) for s in entry["sessions"])
    assert load_pending(loaded) == loaded


def test_oldest_candidates_are_evicted_past_the_cap():
    pending: dict = {}
    for i in range(MAX_PENDING + 5):
        _, pending = record_sighting(pending, f"k{i}", "v", "s1", 2)
    assert len(pending) == MAX_PENDING
    assert "k0" not in pending
    assert f"k{MAX_PENDING + 4}" in pending


@pytest.mark.parametrize("kwargs", [{"promote_after_sessions": 0}, {"max_value_chars": 0}])
def test_policy_rejects_nonsense_limits(kwargs):
    with pytest.raises(ValueError, match="at least 1"):
        ScopePolicy(**kwargs)


def test_values_with_mixed_type_dict_keys_do_not_crash():
    promoted, _ = record_sighting({}, "k", {1: "a", "b": 2}, "s1", 1)
    assert promoted


def test_duplicate_session_ids_in_a_stored_record_count_once():
    _, real = record_sighting({}, "k", "v", "s1", 3)
    forged = {"k": {"h": real["k"]["h"], "sessions": ["s1", "s1"]}}
    promoted, _ = record_sighting(load_pending(forged), "k", "v", "s2", 3)
    assert not promoted
