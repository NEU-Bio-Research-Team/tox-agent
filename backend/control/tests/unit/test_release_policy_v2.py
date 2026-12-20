"""strict-reviewed-v2 (H3): partially_supported blocks, and v1 is exactly what it was.

The shared blocking set used to live in one constant that the legacy gate, the study
arms' strict policy and the evaluator all read. Widening it would have changed the
study protocol silently, so v2 is a successor with its own set, recorded in the
policy's hashed identity, and v1's identity is pinned here.
"""
from __future__ import annotations

import pytest
from evals.reviewer_agreement import agreement

from toxagent.application.investigation import release_gate
from toxagent.domain.provenance import content_sha256
from toxagent.domain.run_result import (
    BLOCKING_VERDICTS_BY_POLICY,
    POLICY_TABLE,
    STRICT_POLICIES,
    ReleasePolicy,
    policy_sha256,
)
from toxagent.harness.gateway.release import ReleaseGateMixin, declared_policy
from toxagent.platform.config import RELEASE_POLICIES, release_policy

#: v1's and hard-only's identities as recorded before v2 existed. A recorded run
#: result names its policy by this hash; it must keep meaning the same table.
V1_SHA256 = "5b4bd98ae9bdf18b2d29b7da21daf66a0ca25fddfd1d11dc9469d1690992ae61"
HARD_ONLY_SHA256 = "42aa27eca27e43d6196eb924f535d78a816d1e2f2e53067b5bf0e501af9698fd"
V2 = "strict-reviewed-v2"


def _reviews(**verdicts: str) -> list[dict]:
    return [{"claim_id": claim, "verdict": verdict, "reason": "r"}
            for claim, verdict in verdicts.items()]


def test_v1_and_hard_only_keep_the_identity_they_were_recorded_under():
    assert policy_sha256(ReleasePolicy.STRICT_REVIEWED_V1) == V1_SHA256
    assert policy_sha256(ReleasePolicy.HARD_ONLY_V1) == HARD_ONLY_SHA256


def test_v1_still_blocks_on_not_supported_only():
    assert release_gate.BLOCKING_VERDICTS == {"not_supported"}
    assert BLOCKING_VERDICTS_BY_POLICY["strict-reviewed-v1"] == {"not_supported"}


def test_v2_identity_names_its_verdict_rules():
    assert BLOCKING_VERDICTS_BY_POLICY[V2] == {"not_supported", "partially_supported"}
    expected = content_sha256({
        "policy": V2, "table": dict(POLICY_TABLE[V2]),
        "rules": {"blocking_verdicts": ["not_supported", "partially_supported"]},
    })
    assert policy_sha256(ReleasePolicy.STRICT_REVIEWED_V2) == expected
    assert expected != V1_SHA256
    # Same dispositions as v1: only the verdict rule differs, and that is in the hash.
    assert POLICY_TABLE[V2] == POLICY_TABLE["strict-reviewed-v1"]


def test_the_policy_is_selectable_and_counts_as_strict(monkeypatch):
    assert V2 in RELEASE_POLICIES
    assert ReleasePolicy.STRICT_REVIEWED_V2 in STRICT_POLICIES
    monkeypatch.setenv("TOXAGENT_RELEASE_POLICY", V2)
    assert release_policy() == V2


def test_an_unknown_policy_is_still_refused(monkeypatch):
    monkeypatch.setenv("TOXAGENT_RELEASE_POLICY", "strict-reviewed-v3")
    with pytest.raises(ValueError):
        release_policy()


@pytest.mark.parametrize("policy", ["strict-reviewed-v1", V2])
def test_a_strict_policy_refuses_to_run_without_the_reviewer_or_the_draft(monkeypatch, policy):
    monkeypatch.setenv("TOXAGENT_RELEASE_POLICY", policy)
    monkeypatch.setenv("TOXAGENT_FLAG_ANSWER_DRAFT_V2", "1")
    monkeypatch.setenv("TOXAGENT_FLAG_CLAIM_REVIEWER_V1", "0")
    with pytest.raises(RuntimeError, match=policy):
        declared_policy()
    monkeypatch.setenv("TOXAGENT_FLAG_CLAIM_REVIEWER_V1", "1")
    monkeypatch.setenv("TOXAGENT_FLAG_ANSWER_DRAFT_V2", "0")
    with pytest.raises(RuntimeError, match=policy):
        declared_policy()
    monkeypatch.setenv("TOXAGENT_FLAG_ANSWER_DRAFT_V2", "1")
    assert declared_policy().value == policy


def test_the_blocking_set_is_the_policys_and_defaults_to_the_legacy_one():
    for_policy = release_gate.blocking_verdicts_for
    assert for_policy(V2) == {"not_supported", "partially_supported"}
    assert for_policy("strict-reviewed-v1") == {"not_supported"}
    assert for_policy("legacy") == for_policy("hard-only-v1") == for_policy(None) \
        == {"not_supported"}


def test_partially_supported_blocks_under_v2_and_not_under_v1():
    reviews = _reviews(a="supported", b="partially_supported")
    v1 = release_gate.release_decision(reviews, reviewed_claim_ids=["a", "b"])
    assert v1.release and v1.blocking_claim_ids == ()
    v2 = release_gate.release_decision(
        reviews, reviewed_claim_ids=["a", "b"],
        blocks=release_gate.blocking_verdicts_for(V2),
    )
    assert not v2.release and v2.blocking_claim_ids == ("b",)
    (violation,) = v2.violations
    assert violation.code == "claim_partially_supported"
    assert "narrow the claim" in violation.message
    assert v2.counts == {"supported": 1, "partially_supported": 1}


def test_a_verdict_outside_the_vocabulary_is_no_verdict_not_a_pass():
    blocks = release_gate.blocking_verdicts_for(V2)
    decision = release_gate.release_decision(
        _reviews(a="supported", b="mostly_supported", c=""),
        reviewed_claim_ids=["a", "b", "c"], blocks=blocks,
    )
    assert decision.release and decision.counts == {"supported": 1, "no_verdict": 2}
    # ...and the gate does not treat that as a cleared review.
    settled = ReleaseGateMixin._settled({"status": "completed"}, decision)
    assert settled is not None and "not judged" in settled[1]


@pytest.mark.parametrize("review, decision_counts", [
    ({"status": "failed", "reason": "RuntimeError"}, {}),
    ({"status": "skipped", "reason": "not enough run budget left"}, {}),
])
def test_a_review_that_did_not_complete_is_never_a_cleared_review(review, decision_counts):
    decision = release_gate.release_decision([], reviewed_claim_ids=["a"],
                                             blocks=release_gate.blocking_verdicts_for(V2))
    settled = ReleaseGateMixin._settled(review, decision)
    assert settled is not None and "did not complete" in settled[1]


def test_the_agreement_evaluator_measures_the_policy_it_is_given():
    verdicts = [
        {"claim_id": "a", "verdict": "partially_supported", "checked_by": "reviewer",
         "claim_type": "scope_relation"},
        {"claim_id": "b", "verdict": "not_supported", "checked_by": "reviewer",
         "claim_type": "scope_relation"},
    ]
    gold = {"a": "supported", "b": "supported"}

    def false_blocks(policy: str) -> int:
        report = agreement(verdicts, gold, policy=policy)
        (row,) = [r for r in report["table"] if r["claim_type"] == "all"]
        return row["false_block"]

    assert false_blocks("strict-reviewed-v1") == 1
    assert false_blocks(V2) == 2
    unsupported = {"a": "not_supported", "b": "not_supported"}
    for policy, accepted in (("strict-reviewed-v1", 1), (V2, 0)):
        rows = agreement(verdicts, unsupported, policy=policy)["table"]
        (row,) = [r for r in rows if r["claim_type"] == "all"]
        assert row["false_accept"] == accepted, policy
    report = agreement(verdicts, gold, policy="strict-reviewed-v1")
    assert report["policy"] == "strict-reviewed-v1"
    assert report["blocking_verdicts"] == ["not_supported"]
    assert agreement(verdicts, gold)["policy"] == V2  # the module's named default
    with pytest.raises(ValueError):
        agreement(verdicts, gold, policy="no-such-policy")


def test_the_evaluator_cli_will_not_guess_a_policy(monkeypatch, tmp_path, capsys):
    from evals import reviewer_agreement

    verdicts = tmp_path / "v.json"
    gold = tmp_path / "g.json"
    verdicts.write_text("[]")
    gold.write_text("{}")
    monkeypatch.delenv("TOXAGENT_RELEASE_POLICY", raising=False)
    with pytest.raises(SystemExit):
        reviewer_agreement.main([str(verdicts), str(gold)])
    assert reviewer_agreement.main([str(verdicts), str(gold), "--policy", V2]) == 0
    assert '"policy": "strict-reviewed-v2"' in capsys.readouterr().out
