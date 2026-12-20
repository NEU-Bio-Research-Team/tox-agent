"""H3 through publication: under strict-reviewed-v2 a partly supported claim is repaired or withheld.

Every outcome the policy names is run on the scripted runtime, as `test_strict_release`
does for v1: the verdict, the one bounded repair, and what a reader is and is not shown.
The same `partially_supported` verdict is also run under v1, which publishes it, so the
two policies are pinned against each other rather than against a description.
"""
from __future__ import annotations

import pytest

from tests.e2e.test_release_gate import NARROWED, OVERREACH, SUPPORTED, _script
from tests.e2e.test_strict_release import _part, _run, _text
from toxagent.domain.run_result import ReleasePolicy, policy_sha256

pytestmark = pytest.mark.anyio

PARTLY = {"lit": "supported", "overreach": "partially_supported"}


@pytest.fixture
def strict_v2(monkeypatch):
    monkeypatch.setenv("TOXAGENT_FLAG_ANSWER_DRAFT_V2", "1")
    monkeypatch.setenv("TOXAGENT_FLAG_CLAIM_REVIEWER_V1", "1")
    monkeypatch.setenv("TOXAGENT_RELEASE_POLICY", "strict-reviewed-v2")


async def test_a_partly_supported_claim_narrowed_by_the_repair_is_published(db, strict_v2):
    state: dict = {}
    out = await _run(db, state, _script(
        state, rounds=[PARTLY, {"lit": "supported", "overreach": "supported"}],
        repair={"lit": SUPPORTED, "overreach": NARROWED},
    ))
    result = out["result"]
    assert result["disposition"] == "publish"
    assert result["review_status"] == "repaired_and_passed"
    assert result["release_policy"] == "strict-reviewed-v2"
    assert result["release_policy_sha256"] == policy_sha256(ReleasePolicy.STRICT_REVIEWED_V2)
    text = _text(out["reply"])
    assert NARROWED in text and OVERREACH not in text
    # The original candidate is not what a reader can fetch.
    replaced = result["detail"]["replaced_answer_id"]
    assert out["served"][replaced] == 404 and out["served"][result["public_answer_id"]] == 200
    first = out["lineage"]["reviews"][0]
    assert first["blocking_claim_ids"] and first["counts"].get("partially_supported") == 1


async def test_a_claim_still_partly_supported_after_the_repair_is_withheld(db, strict_v2):
    state: dict = {}
    out = await _run(db, state, _script(
        state, rounds=[PARTLY, PARTLY], repair={"lit": SUPPORTED, "overreach": OVERREACH},
    ))
    result = out["result"]
    assert result["disposition"] == "partial_facts" and result["review_status"] == "blocked"
    assert result["public_answer_id"] is None
    assert len(result["detail"]["unresolved_claim_ids"]) == 1
    text = _text(out["reply"])
    assert OVERREACH not in text and SUPPORTED not in text
    assert _part(out["reply"], "answer_ref") == []
    assert set(out["served"].values()) == {404}
    assert not [e for e in out["events"] if e["type"] == "answer.accepted"]


async def test_a_repair_that_submits_nothing_does_not_publish_the_original(db, strict_v2):
    state: dict = {}
    out = await _run(db, state, _script(state, rounds=[PARTLY], repair=None))
    result = out["result"]
    assert result["disposition"] == "partial_facts" and result["review_status"] == "blocked"
    assert result["detail"]["release_outcome"] == "released_with_unresolved_review"
    assert OVERREACH not in _text(out["reply"])
    assert set(out["served"].values()) == {404}


@pytest.mark.parametrize("rounds, repair, status", [
    ([{"lit": "supported", "overreach": "not_supported"}], None, "blocked"),
    ([{"lit": "supported", "overreach": "cannot_judge"}], None, "incomplete"),
    ([None], None, "not_completed"),
])
async def test_nothing_the_review_did_not_clear_is_published(db, strict_v2, rounds, repair,
                                                              status):
    state: dict = {}
    out = await _run(db, state, _script(state, rounds=rounds, repair=repair))
    result = out["result"]
    assert result["disposition"] == "partial_facts" and result["review_status"] == status
    assert OVERREACH not in _text(out["reply"])
    assert set(out["served"].values()) == {404}


async def test_a_fully_supported_answer_is_published_without_a_repair(db, strict_v2):
    state: dict = {}
    out = await _run(db, state, _script(
        state, rounds=[{"lit": "supported", "overreach": "supported"}], repair=None,
    ))
    result = out["result"]
    assert result["disposition"] == "publish" and result["review_status"] == "passed"
    assert result["detail"]["repair"] is None
    assert state["review_rounds"] == 1


async def test_the_same_verdict_is_published_under_v1_which_study_arms_still_use(db,
                                                                                 monkeypatch):
    monkeypatch.setenv("TOXAGENT_FLAG_ANSWER_DRAFT_V2", "1")
    monkeypatch.setenv("TOXAGENT_FLAG_CLAIM_REVIEWER_V1", "1")
    monkeypatch.setenv("TOXAGENT_RELEASE_POLICY", "strict-reviewed-v1")
    state: dict = {}
    out = await _run(db, state, _script(state, rounds=[PARTLY], repair=None))
    result = out["result"]
    assert result["release_policy"] == "strict-reviewed-v1"
    assert result["disposition"] == "publish" and result["review_status"] == "passed"
    assert OVERREACH in _text(out["reply"])
    assert state["review_rounds"] == 1  # no repair turn was bought
