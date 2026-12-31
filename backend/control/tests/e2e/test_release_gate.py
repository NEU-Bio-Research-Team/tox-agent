"""#47 through the product: an answer is reviewed before it is released.

With ``release_gate_v1`` an accepted answer is a candidate. The independent
reviewer judges it; a blocking verdict sends it back for one repair; the
repaired answer is validated and reviewed again; and only then is an answer
released -- with a record of how. Each outcome the gate's policy names is run
here on the scripted runtime, plus the two things that must not change: a
second answer outside a repair is still refused, and without the gate the
reviewer still only observes.
"""
from __future__ import annotations

import json
import re

import pytest

from tests.e2e.test_scientific_case_e2e import _post
from tests.e2e.test_scripted_runtime import _analyse, _install_scripted_runtime, _new_session
from tests.support.api import AUTH, api_client
from tests.support.predictor import StubPredictor
from tests.support.research import ACCEPTED_HIT, StubResearchProvider

pytestmark = pytest.mark.anyio

_BUNDLE = re.compile(r"```json\n(.*?)\n```", re.DOTALL)
SUPPORTED = "A retrieved study reports hERG channel blockade in a screened series."
OVERREACH = "The retrieved study shows that this exact compound blocks hERG."
NARROWED = "A retrieved study reports hERG blockade in a series this compound may belong to."
REPAIR_MARKER = "Repair it once"


def _draft(evidence_id: str, claims: dict[str, str]) -> dict:
    return {
        "schema_version": "grounded-answer-v2",
        "answer_markdown": " ".join(claims.values()),
        "claims": [
            {"local_ref": ref, "kind": "scientific", "text": text, "citation_ids": [evidence_id]}
            for ref, text in claims.items()
        ],
        "limitations": [{"code": "evidence_scope_limited", "text": ""}, {"code": "evidence_full_text_not_read", "text": ""}],
    }


def _script(state: dict, *, rounds: list, repair: dict[str, str] | None,
            submit_twice: bool = False):
    """``rounds``: per review round, a verdict per local_ref (or None for a
    reviewer that submits nothing). ``repair``: the claims the repair turn
    submits, or None for a repair turn that submits nothing."""

    async def script(turn) -> None:
        profile = turn.tool_context.profile
        if profile == "claim_review":
            index = state["review_rounds"] = state.get("review_rounds", 0) + 1
            bundle = json.loads(_BUNDLE.search(turn.system_prompt).group(1))
            state.setdefault("bundles", []).append(bundle)
            verdicts = rounds[index - 1]
            if verdicts is None:
                return
            by_text = {text: ref for ref, text in state["texts"].items()}
            await turn.call_tool("submit_claim_review", {"reviews": [
                {"claim_id": claim["claim_id"],
                 "verdict": verdicts[by_text[claim["text"]]],
                 "reason": "judged from the abstract"}
                for claim in bundle["claims"]
            ]})
            return
        if REPAIR_MARKER in turn.system_prompt:
            state["repair_prompt"] = turn.system_prompt
            state["repair_profile"] = profile
            if repair is not None:
                # The repair names only what it changes: for each claim the prompt lists as
                # blocking, the text ``repair`` gives it, or its removal when ``repair`` drops it.
                brief = json.loads(_BUNDLE.search(turn.system_prompt).group(1))
                state["repair_brief"] = brief
                edits = [
                    ({"local_ref": item["local_ref"], "action": "revise",
                      "text": repair[item["local_ref"]]}
                     if item["local_ref"] in repair
                     else {"local_ref": item["local_ref"], "action": "remove"})
                    for item in brief["blocking"]
                ]
                state["texts"].update(repair)
                state["repair_result"] = await turn.call_tool("submit_answer_repair", {
                    "edits": edits, "answer_markdown": " ".join(repair.values()),
                })
            return
        found = await turn.call_tool("search_toxicology_evidence", {
            "analysis_id": state["analysis_id"], "query": "hERG blockade", "limit": 3,
        })
        evidence_id = state["evidence_id"] = found["model_view"]["results"][0]["evidence_id"]
        await turn.call_tool("get_evidence_record", {"evidence_id": evidence_id})
        claims = {"lit": SUPPORTED, "overreach": OVERREACH}
        state["texts"] = dict(claims)
        state["first_result"] = await turn.call_tool(
            "submit_grounded_answer", _draft(evidence_id, claims)
        )
        if submit_twice:
            state["second_result"] = await turn.call_tool(
                "submit_grounded_answer", _draft(evidence_id, {"lit": SUPPORTED})
            )

    return script


async def _run(db, state, script) -> dict:
    provider = StubResearchProvider(hits=[ACCEPTED_HIT])
    async with api_client(db, StubPredictor(), research_provider=provider) as client:
        await _install_scripted_runtime(client, script)
        session_id = await _new_session(client)
        state["analysis_id"] = await _analyse(client, session_id)
        run = await _post(client, session_id, "Should hERG stop us developing this compound?")
        events = (await client.get(f"/v1/sessions/{session_id}/events:list",
                                   params={"limit": 500}, headers=AUTH)).json()["events"]
        messages = (await client.get(f"/v1/sessions/{session_id}/messages",
                                     headers=AUTH)).json()["messages"]
        answer_ids = [p["content"]["answer_id"] for p in messages[-1]["parts"]
                      if p["type"] == "answer_ref"]
        served = {}
        candidate_ids = {e["entity_id"] for e in events if e["type"] == "answer.candidate"}
        for answer_id in candidate_ids | set(answer_ids):
            response = await client.get(f"/v1/sessions/{session_id}/answers/{answer_id}",
                                        headers=AUTH)
            served[answer_id] = response.json() if response.status_code == 200 else None
        drafts = (await client.get(
            f"/v1/sessions/{session_id}/runs/{run['run_id']}/answer-drafts", headers=AUTH,
        )).json()["drafts"]
        run_result = (await client.get(
            f"/v1/sessions/{session_id}/runs/{run['run_id']}/result", headers=AUTH,
        )).json()
    return {"run": run, "events": events, "answer_ids": answer_ids, "served": served,
            "drafts": drafts, "run_result": run_result}


def _released(result) -> dict:
    (answer_id,) = result["answer_ids"]
    answer = result["served"][answer_id]
    assert answer is not None, "the released answer is served"
    return answer


async def test_a_supported_answer_is_released_as_reviewed(db):
    state: dict = {}
    supported = {"lit": "supported", "overreach": "supported"}
    result = await _run(db, state, _script(state, rounds=[supported], repair=None))

    assert result["run"]["status"] == "completed", result["run"]
    answer = _released(result)
    assert answer["release"]["outcome"] == "reviewed"
    assert answer["release"]["semantically_passed"] is True
    assert "repair_prompt" not in state
    assert state["first_result"]["model_view"]["release"] == "pending_review"

    # Announced as a candidate first, and as the run's answer only after review.
    types = [(e["type"], e["sequence"]) for e in result["events"]]
    candidate = next(seq for t, seq in types if t == "answer.candidate")
    accepted = next(seq for t, seq in types if t == "answer.accepted")
    reviewed = max(seq for t, seq in types if t == "tool.completed")
    assert candidate < reviewed < accepted


async def test_an_unsupported_claim_is_repaired_once_and_reviewed_again(db):
    state: dict = {}
    result = await _run(db, state, _script(
        state,
        rounds=[{"lit": "supported", "overreach": "not_supported"},
                {"lit": "supported"}],
        repair={"lit": SUPPORTED},
    ))

    assert result["run"]["status"] == "completed", result["run"]
    answer = _released(result)
    release = answer["release"]
    assert release["outcome"] == "repaired_and_reviewed"
    assert release["semantically_passed"] is True
    # The repair only deleted, and the lineage says which claim, by its label.
    assert release["repair"]["removed_claim_ids"] == ["overreach"]
    assert release["repair"]["reworded_claim_ids"] == []
    assert release["repair"]["removal_only"] is True
    assert [c["text"] for c in answer["claims"]] == [SUPPORTED]
    assert len(release["reviews"]) == 2
    # Only a claim the repair removed changed, so nothing was left for a reviewer to judge
    # again: the claim it did accept keeps that verdict, and there was no second reviewer turn.
    assert state["review_rounds"] == 1
    assert release["reviews"][1]["scoped"] == {"judged_again": 0, "carried": 1}
    (carried,) = [v for v in release["reviews"][1]["verdicts"] if v.get("carried_from")]
    assert carried["verdict"] == "supported" and carried["checked_by"] == "reviewer"

    # Under the legacy policy no run result is recorded, but the result route
    # still reports the review the gate ran rather than "unknown".
    run_result = result["run_result"]
    assert run_result["recorded"] is False
    assert run_result["release_policy"] == "legacy"
    assert run_result["legacy_release"]["outcome"] == "repaired_and_reviewed"
    assert run_result["legacy_release"]["semantically_passed"] is True
    assert run_result["legacy_release"]["review_rounds"] == 2
    assert run_result["legacy_release"]["repaired"] is True
    assert run_result["legacy_release"]["unresolved_claim_count"] == 0

    # The repair turn was told what to fix, by local_ref, with what the reviewer saw of its
    # sources, and was shown the claims that stand only as a label, a kind and a text.
    brief = state["repair_brief"]
    assert [b["local_ref"] for b in brief["blocking"]] == ["overreach"]
    assert brief["blocking"][0]["sources_the_reviewer_saw"], "the sources it was judged against"
    assert [k["local_ref"] for k in brief["kept"]] == ["lit"]
    assert set(brief["kept"][0]) == {"local_ref", "kind", "text"}
    assert "submit_answer_repair" in state["repair_prompt"]
    assert "submit_grounded_answer" not in state["repair_prompt"]
    # The repair was applied by the server to the draft the model sent, and says what it did.
    applied = state["repair_result"]["model_view"]["repair"]
    assert applied == {"revised": [], "removed": ["overreach"], "removed_with_them": [],
                       "no_longer_in_the_answer": []}
    # ...and ran under the narrow repair profile, not the investigator's.
    assert state["repair_profile"] == "decision_support_repair"
    # ...with a prompt of its own: the question it is answering, no tool it cannot call, and
    # the corrections it really has (cap 2 + 2 repair submissions, 1 already used).
    from toxagent.tools.registry import PROFILES

    assert "Should hERG stop us developing this compound?" in state["repair_prompt"]
    uncallable = set().union(*PROFILES.values()) - PROFILES["decision_support_repair"]
    assert [name for name in sorted(uncallable) if name in state["repair_prompt"]] == []
    assert "You have 2 correction attempts" in state["repair_prompt"]
    # The replaced candidate is not served; only the released answer is.
    replaced = release["replaced_answer_id"]
    assert result["served"][replaced] is None
    assert [d["outcome"] for d in result["drafts"]] == ["candidate", "candidate"]


async def test_a_partially_supported_claim_is_released_without_a_repair(db):
    state: dict = {}
    result = await _run(db, state, _script(
        state, rounds=[{"lit": "supported", "overreach": "partially_supported"}], repair=None,
    ))
    release = _released(result)["release"]
    assert release["outcome"] == "reviewed"
    assert "repair_prompt" not in state
    assert release["reviews"][0]["counts"] == {"supported": 1, "partially_supported": 1}


async def test_a_narrowing_repair_is_a_rewording_not_a_deletion(db):
    state: dict = {}
    result = await _run(db, state, _script(
        state,
        rounds=[{"lit": "supported", "overreach": "not_supported"},
                {"lit": "supported", "overreach": "supported"}],
        repair={"lit": SUPPORTED, "overreach": NARROWED},
    ))
    release = _released(result)["release"]
    assert release["outcome"] == "repaired_and_reviewed"
    assert release["repair"]["reworded_claim_ids"] == ["overreach"]
    assert release["repair"]["removal_only"] is False
    # The reviewer judged the claim the repair changed, and only that one.
    assert state["review_rounds"] == 2
    assert [c["text"] for c in state["bundles"][1]["claims"]] == [NARROWED]
    assert release["reviews"][1]["scoped"] == {"judged_again": 1, "carried": 1}


async def test_a_claim_still_unsupported_after_the_repair_is_released_and_named(db):
    state: dict = {}
    result = await _run(db, state, _script(
        state,
        rounds=[{"lit": "supported", "overreach": "not_supported"},
                {"lit": "supported", "overreach": "not_supported"}],
        repair={"lit": SUPPORTED, "overreach": OVERREACH},
    ))
    answer = _released(result)
    release = answer["release"]
    assert release["outcome"] == "released_with_unresolved_review"
    assert release["semantically_passed"] is False
    (unresolved,) = release["unresolved_claim_ids"]
    assert next(c for c in answer["claims"] if c["claim_id"] == unresolved)["text"] == OVERREACH
    legacy = result["run_result"]["legacy_release"]
    assert legacy["outcome"] == "released_with_unresolved_review"
    assert legacy["semantically_passed"] is False
    assert legacy["unresolved_claim_count"] == 1


async def test_a_repair_that_submits_nothing_releases_the_candidate_unresolved(db):
    state: dict = {}
    result = await _run(db, state, _script(
        state, rounds=[{"lit": "supported", "overreach": "not_supported"}], repair=None,
    ))
    release = _released(result)["release"]
    assert release["outcome"] == "released_with_unresolved_review"
    assert release["ungated_reason"] == "the repair turn submitted no new answer"
    assert len(release["unresolved_claim_ids"]) == 1


async def test_cannot_judge_is_not_a_pass(db):
    state: dict = {}
    result = await _run(db, state, _script(
        state, rounds=[{"lit": "supported", "overreach": "cannot_judge"}], repair=None,
    ))
    release = _released(result)["release"]
    assert release["outcome"] == "ungated"
    assert release["semantically_passed"] is False
    assert "not judged" in release["ungated_reason"]
    assert "repair_prompt" not in state


async def test_a_reviewer_that_submits_nothing_leaves_the_answer_ungated(db):
    state: dict = {}
    result = await _run(db, state, _script(state, rounds=[None], repair=None))
    release = _released(result)["release"]
    assert release["outcome"] == "ungated"
    assert "did not complete" in release["ungated_reason"]
    legacy = result["run_result"]["legacy_release"]
    assert legacy["outcome"] == "ungated"
    assert legacy["review_rounds"] == 0
    assert "did not complete" in legacy["ungated_reason"]


async def test_outside_a_repair_a_second_answer_is_still_refused(db):
    state: dict = {}
    supported = {"lit": "supported", "overreach": "supported"}
    await _run(db, state, _script(state, rounds=[supported], repair=None, submit_twice=True))
    second = state["second_result"]
    assert second["status"] == "error"
    assert second["error"]["code"] == "conflict"

