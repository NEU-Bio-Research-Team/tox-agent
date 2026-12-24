"""Whether a reviewed answer may be released, and what the repair cost.

The second half is why the first is safe: any support check can be passed by
deleting every claim, and a final pass rate shows the precision that buys
while hiding the content it loses.
"""
from __future__ import annotations

from dataclasses import dataclass

from datetime import datetime, timezone

from toxagent.application.investigation.release_gate import (
    BLOCKING_VERDICTS,
    release_decision,
    repair_answer_view,
    repair_effect,
    submitted_draft_for,
)
from toxagent.domain.answer import (
    Claim,
    ClaimKind,
    GroundedAnswer,
    Limitation,
    LimitationCode,
    RecommendedNextStep,
)
from toxagent.domain.ids import CLAIM, OBSERVATION, RUN, SESSION, new_id
from toxagent.validation.answer.draft_wire import ClaimCandidateV2, RecommendationCandidateV2


@dataclass(frozen=True)
class _Claim:
    claim_id: str
    text: str


@dataclass(frozen=True)
class _Limitation:
    code: LimitationCode


@dataclass(frozen=True)
class _Answer:
    claims: tuple[_Claim, ...]
    limitations: tuple[_Limitation, ...] = ()


def _review(claim_id: str, verdict: str, reason: str = "") -> dict:
    return {"claim_id": claim_id, "verdict": verdict, "reason": reason}


# ── the release decision ──────────────────────────────────────────────────

def test_a_fully_supported_answer_is_released():
    decision = release_decision(
        [_review("c1", "supported"), _review("c2", "supported")],
        reviewed_claim_ids=["c1", "c2"],
    )
    assert decision.release
    assert decision.violations == ()
    assert decision.counts == {"supported": 2}


def test_an_unsupported_claim_blocks_release_and_names_its_exits():
    decision = release_decision(
        [_review("c1", "not_supported", "the paper measures a different endpoint")],
        reviewed_claim_ids=["c1"],
    )
    assert not decision.release
    assert decision.blocking_claim_ids == ("c1",)
    violation = decision.violations[0]
    assert violation.code == "claim_not_supported"
    assert violation.path == "claims[c1]"
    # the three honest exits, and no fourth
    assert "correct it" in violation.message and "remove it" in violation.message
    assert "different endpoint" in violation.message


def test_a_partially_supported_claim_is_recorded_and_no_longer_triggers_a_repair():
    """Latency trade-off: a repair turn plus a second review cost about a minute
    for a claim whose scope was only too wide. The verdict stays on the record."""
    decision = release_decision(
        [_review("c1", "partially_supported")], reviewed_claim_ids=["c1"]
    )
    assert decision.release
    assert decision.blocking_claim_ids == ()
    assert decision.counts == {"partially_supported": 1}


def test_cannot_judge_is_recorded_and_does_not_block():
    """The reviewer has no read tool and judges a bundle, so this is usually a
    fact about the bundle rather than about the claim."""
    decision = release_decision(
        [_review("c1", "cannot_judge"), _review("c2", "supported")],
        reviewed_claim_ids=["c1", "c2"],
    )
    assert decision.release
    assert decision.counts["cannot_judge"] == 1


def test_a_claim_under_review_with_no_verdict_is_counted_not_assumed_supported():
    decision = release_decision(
        [_review("c1", "supported")], reviewed_claim_ids=["c1", "c2"]
    )
    assert decision.counts["no_verdict"] == 1
    assert decision.release


def test_a_verdict_for_a_claim_that_was_not_under_review_is_ignored():
    decision = release_decision(
        [_review("c1", "supported"), _review("c9", "not_supported")],
        reviewed_claim_ids=["c1"],
    )
    assert decision.release
    assert "c9" not in decision.blocking_claim_ids


def test_a_review_that_produced_nothing_releases_but_says_it_was_not_a_gate():
    """A missing reviewer must not silently read as a passing review."""
    decision = release_decision([], reviewed_claim_ids=["c1"])
    assert decision.release
    assert decision.ungated_reason == "the reviewer returned no usable verdict"


def test_an_answer_with_no_reviewable_claim_is_released_and_says_so():
    decision = release_decision([], reviewed_claim_ids=[])
    assert decision.release
    assert decision.ungated_reason == "the answer makes no reviewable claim"


def test_only_an_unsupported_verdict_blocks():
    assert BLOCKING_VERDICTS == {"not_supported"}


# ── what the repair cost ──────────────────────────────────────────────────

def test_a_repair_that_only_deletes_is_reported_as_such():
    """Precision goes up, the answer gets emptier, and the pass rate alone
    shows the first and hides the second."""
    before = _Answer(claims=(_Claim("c1", "IC50 is 1 nM"), _Claim("c2", "it is cardiotoxic")))
    after = _Answer(claims=(_Claim("c1", "IC50 is 1 nM"),))

    effect = repair_effect(before, after)

    assert effect.removed_claim_ids == ("c2",)
    assert effect.added_claim_ids == ()
    assert effect.removal_only
    assert effect.claims_before == 2 and effect.claims_after == 1


def test_a_repair_that_narrows_a_claim_is_not_a_deletion():
    before = _Answer(claims=(_Claim("c1", "the compound blocks hERG in patients"),))
    after = _Answer(claims=(_Claim("c1", "the model predicts hERG block in vitro"),))

    effect = repair_effect(before, after)

    assert effect.reworded_claim_ids == ("c1",)
    assert effect.removed_claim_ids == ()
    assert not effect.removal_only


def test_a_limitation_dropped_during_a_repair_is_named():
    before = _Answer(
        claims=(_Claim("c1", "x"),),
        limitations=(
            _Limitation(LimitationCode.UNCALIBRATED_PROBABILITY),
            _Limitation(LimitationCode.SCREENING_NOT_SAFETY_ASSESSMENT),
        ),
    )
    after = _Answer(
        claims=(_Claim("c1", "x"),),
        limitations=(_Limitation(LimitationCode.UNCALIBRATED_PROBABILITY),),
    )

    effect = repair_effect(before, after)

    assert effect.lost_limitation_codes == ("screening_not_safety_assessment",)
    assert effect.limitations_before == 2 and effect.limitations_after == 1


def test_a_repair_that_adds_a_claim_is_visible_too():
    before = _Answer(claims=(_Claim("c1", "x"),))
    after = _Answer(claims=(_Claim("c1", "x"), _Claim("c2", "y")))
    effect = repair_effect(before, after)
    assert effect.added_claim_ids == ("c2",)
    assert not effect.removal_only


def test_the_relation_counts_travel_with_the_effect():
    before = _Answer(claims=(_Claim("c1", "x"),))
    effect = repair_effect(before, before, relations_before=4, relations_after=1)
    assert effect.relations_before == 4
    assert effect.relations_after == 1
    assert effect.to_dict()["relations_after"] == 1


def test_an_untouched_answer_reports_no_repair():
    answer = _Answer(claims=(_Claim("c1", "x"),))
    effect = repair_effect(answer, answer)
    assert effect.removed_claim_ids == ()
    assert effect.reworded_claim_ids == ()
    assert not effect.removal_only


@dataclass(frozen=True)
class _V2Claim:
    claim_id: str
    text: str
    local_ref: str


def test_a_repaired_answer_is_compared_claim_by_claim_through_local_refs():
    """The audit's case: every submission gets new claim ids, so by id an
    untouched claim reads as one deletion and one addition, and a narrowed
    claim as nothing at all. Lineage follows the draft's own label."""
    before = _Answer(claims=(
        _V2Claim("clm_a1", "IC50 is 1 nM", "potency"),
        _V2Claim("clm_a2", "the compound blocks hERG in patients", "scope"),
        _V2Claim("clm_a3", "it is cardiotoxic", "overreach"),
    ))
    after = _Answer(claims=(
        _V2Claim("clm_b1", "IC50 is 1 nM", "potency"),
        _V2Claim("clm_b2", "the model predicts hERG block in vitro", "scope"),
    ))

    effect = repair_effect(before, after)

    assert effect.removed_claim_ids == ("overreach",)
    assert effect.reworded_claim_ids == ("scope",)
    assert effect.added_claim_ids == ()
    assert not effect.removal_only


# ── what the repair turn is shown ─────────────────────────────────────────

def _derived_answer() -> GroundedAnswer:
    """Two measured values and the difference between them, as committed."""
    obs = new_id(OBSERVATION)
    a, b, diff = new_id(CLAIM), new_id(CLAIM), new_id(CLAIM)
    claims = (
        Claim(claim_id=a, kind=ClaimKind.NUMERIC, text="p is 0.14", observation_id=obs,
              field_path="herg.probability", local_ref="p"),
        Claim(claim_id=b, kind=ClaimKind.NUMERIC, text="threshold is 0.41", observation_id=obs,
              field_path="herg.threshold", local_ref="thr"),
        Claim(claim_id=diff, kind=ClaimKind.COMPARISON, text="p is 0.27 below the threshold",
              transform="difference", input_claim_ids=(a, b), local_ref="gap"),
    )
    return GroundedAnswer.create(
        session_id=new_id(SESSION), run_id=new_id(RUN), answer_markdown="p 0.14; thr 0.41; gap 0.27",
        claims=claims,
        limitations=(Limitation(LimitationCode.UNCALIBRATED_PROBABILITY, "not calibrated"),),
        recommended_next_steps=(RecommendedNextStep("measure it", basis_claim_ids=(diff,)),),
        now=datetime(2026, 12, 24, tzinfo=timezone.utc),
    )


def test_the_repair_view_names_a_difference_claims_inputs_by_the_drafts_own_labels():
    """Observed live (run 8520...): the view dropped the inputs, so a repair that
    kept a difference claim submitted it with none and the hard validator refused
    it, twice. The server's claim ids change on every submission; the draft's
    local_refs are what survive, so they are what the view must show."""
    view = repair_answer_view(_derived_answer())
    by_ref = {claim["local_ref"]: claim for claim in view["claims"]}
    assert by_ref["gap"]["input_local_refs"] == ["p", "thr"]
    assert "input_local_refs" not in by_ref["p"]
    assert view["recommended_next_steps"] == [
        {"text": "measure it", "basis_local_refs": ["gap"]}
    ]


def test_every_claim_and_step_in_the_repair_view_is_a_valid_draft_part():
    """The view is the draft the repair hands back; a field the draft schema
    forbids, or one it requires and the view lacks, fails here and not live."""
    view = repair_answer_view(_derived_answer())
    for claim in view["claims"]:
        parsed = ClaimCandidateV2.model_validate(claim)
        assert parsed.local_ref == claim["local_ref"]
    for step in view["recommended_next_steps"]:
        RecommendationCandidateV2.model_validate(step)
    assert [limitation["code"] for limitation in view["limitations"]] == ["uncalibrated_probability"]


def test_a_repair_is_shown_the_draft_as_sent_not_the_servers_rendering_of_it():
    """The committed answer has {{herg_p}} already replaced by a twelve-digit
    number; a repair shown that types such numbers by hand and is refused for
    them. The draft as sent still has the placeholder, and the links."""
    sent = {"schema_version": "grounded-answer-v2", "answer_markdown": "p is {{p}}, gap {{gap}}",
            "claims": [{"local_ref": "gap", "kind": "comparison", "transform": "difference",
                        "input_local_refs": ["p", "thr"], "text": "g"}]}
    drafts = [
        {"generation": 1, "outcome": "rejected", "answer_id": None, "payload": {"answer_markdown": "x"}},
        {"generation": 2, "outcome": "candidate", "answer_id": "ans_a", "payload": sent},
        {"generation": 3, "outcome": "candidate", "answer_id": "ans_b",
         "payload": {"answer_markdown": "later"}},
    ]
    assert submitted_draft_for("ans_a", drafts) == sent
    assert "{{p}}" in submitted_draft_for("ans_a", drafts)["answer_markdown"]


def test_no_draft_on_record_means_no_view_rather_than_a_wrong_one():
    assert submitted_draft_for("ans_a", []) is None
    assert submitted_draft_for("ans_a", [{"outcome": "rejected", "answer_id": "ans_a",
                                          "payload": {"answer_markdown": "x"}}]) is None
    assert submitted_draft_for("ans_a", [{"outcome": "candidate", "answer_id": "ans_a",
                                          "payload": "not json"}]) is None
    stored_as_text = {"outcome": "candidate", "answer_id": "ans_a",
                      "payload": '{"answer_markdown": "m"}'}
    assert submitted_draft_for("ans_a", [stored_as_text]) == {"answer_markdown": "m"}
