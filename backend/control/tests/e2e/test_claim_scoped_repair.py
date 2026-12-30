"""The repair turn edits named claims; it does not write a second answer.

Through the product, on the scripted runtime: what the repair may touch, what the server
refuses before anything is submitted, and that a refused edit costs the run nothing it could
not spend again (the answer is untouched until an edit is applied).
"""
from __future__ import annotations

import json
import re

import pytest

from tests.e2e.test_release_gate import (
    ACCEPTED_HIT, NARROWED, OVERREACH, REPAIR_MARKER, SUPPORTED, _draft, _run,
)
from tests.support.research import StubResearchProvider  # noqa: F401  (the fixtures' provider)

pytestmark = pytest.mark.anyio

_BUNDLE = re.compile(r"```json\n(.*?)\n```", re.DOTALL)


def _script(state: dict, *, repair_calls: list[dict], verdicts: list[dict]):
    """The investigator answers with two claims; the reviewer refuses ``overreach``; the repair
    turn makes ``repair_calls`` in order, recording each result."""

    async def script(turn) -> None:
        profile = turn.tool_context.profile
        if profile == "claim_review":
            index = state["review_rounds"] = state.get("review_rounds", 0) + 1
            bundle = json.loads(_BUNDLE.search(turn.system_prompt).group(1))
            state.setdefault("bundles", []).append(bundle)
            by_text = {text: ref for ref, text in state["texts"].items()}
            await turn.call_tool("submit_claim_review", {"reviews": [
                {"claim_id": c["claim_id"], "verdict": verdicts[index - 1][by_text[c["text"]]],
                 "reason": "judged from the abstract"} for c in bundle["claims"]
            ]})
            return
        if REPAIR_MARKER in turn.system_prompt:
            state["repair_profile"] = profile
            state["repair_prompt"] = turn.system_prompt
            state["repair_results"] = []
            for call in repair_calls:
                name, arguments = call["tool"], call["arguments"]
                state["repair_results"].append(await turn.call_tool(name, arguments))
                for edit in arguments.get("edits", ()):
                    if edit["action"] == "revise" and state["repair_results"][-1]["status"] == "completed":
                        state["texts"][edit["local_ref"]] = edit["text"]  # what the reviewer will read
            return
        found = await turn.call_tool("search_toxicology_evidence", {
            "analysis_id": state["analysis_id"], "query": "hERG blockade", "limit": 3,
        })
        evidence_id = state["evidence_id"] = found["model_view"]["results"][0]["evidence_id"]
        await turn.call_tool("get_evidence_record", {"evidence_id": evidence_id})
        claims = {"lit": SUPPORTED, "overreach": OVERREACH}
        state["texts"] = dict(claims)
        state["first_result"] = await turn.call_tool(
            "submit_grounded_answer", _draft(evidence_id, claims))
        # The investigator's profile has no repair tool: it is not a way to answer.
        state["early_repair"] = await turn.call_tool("submit_answer_repair", {
            "edits": [{"local_ref": "overreach", "action": "remove"}]})

    return script


REFUSED_FIRST = {"lit": "supported", "overreach": "not_supported"}


async def test_the_repair_tool_exists_only_in_the_repair_turn(db):
    state: dict = {}
    await _run(db, state, _script(state, repair_calls=[], verdicts=[REFUSED_FIRST]))
    early = state["early_repair"]
    assert early["status"] == "error"
    assert early["error"]["code"] in {"tool_not_found", "unknown_tool", "tool_denied", "not_found"}, early


async def test_the_repair_profile_cannot_resubmit_the_whole_answer(db):
    state: dict = {}
    calls = [{"tool": "submit_grounded_answer",
              "arguments": _draft("evd_x", {"lit": SUPPORTED})}]
    result = await _run(db, state, _script(state, repair_calls=calls, verdicts=[REFUSED_FIRST]))
    (attempt,) = state["repair_results"]
    assert attempt["status"] == "error", attempt
    # Nothing was submitted by it: the candidate stands, released as unresolved.
    assert state["repair_profile"] == "decision_support_repair"
    assert result["run"]["status"] == "completed"
    assert [d["outcome"] for d in result["drafts"]] == ["candidate"]


async def test_an_edit_outside_what_was_refused_is_refused_and_the_answer_is_untouched(db):
    state: dict = {}
    calls = [
        {"tool": "submit_answer_repair", "arguments": {
            "edits": [{"local_ref": "overreach", "action": "remove"},
                      {"local_ref": "lit", "action": "revise", "text": "A different claim."}],
            "answer_markdown": SUPPORTED}},
        {"tool": "submit_answer_repair", "arguments": {
            "edits": [{"local_ref": "overreach", "action": "remove"}],
            "answer_markdown": SUPPORTED}},
    ]
    result = await _run(db, state, _script(
        state, repair_calls=calls, verdicts=[REFUSED_FIRST]))
    refused, applied = state["repair_results"]
    assert refused["status"] == "error"
    assert refused["error"]["code"] == "answer_validation_failed"
    assert refused["error"]["retryable"] is True
    assert [v["code"] for v in refused["error"]["details"]["violations"]] == ["repair_out_of_scope"]
    # A refused edit submitted nothing, so the corrected one is still the run's one repair.
    assert applied["status"] == "completed", applied
    release = _served_release(result)
    assert release["outcome"] == "repaired_and_reviewed"
    assert [d["outcome"] for d in result["drafts"]] == ["candidate", "candidate"]
    # `lit` is the claim the reviewer accepted, and it came through byte for byte.
    (kept,) = [c for c in _served_claims(result)]
    assert kept["text"] == SUPPORTED


async def test_the_prose_must_not_keep_the_placeholder_of_a_removed_claim(db):
    state: dict = {}

    async def with_placeholders(turn) -> None:
        # The same flow, but the first draft writes its prose through placeholders.
        profile = turn.tool_context.profile
        if profile == "claim_review":
            bundle = json.loads(_BUNDLE.search(turn.system_prompt).group(1))
            await turn.call_tool("submit_claim_review", {"reviews": [
                {"claim_id": c["claim_id"],
                 "verdict": "not_supported" if c["text"] == OVERREACH else "supported",
                 "reason": "judged"} for c in bundle["claims"]]})
            return
        if REPAIR_MARKER in turn.system_prompt:
            state["bad"] = await turn.call_tool("submit_answer_repair", {
                "edits": [{"local_ref": "overreach", "action": "remove"}]})  # prose unchanged
            state["good"] = await turn.call_tool("submit_answer_repair", {
                "edits": [{"local_ref": "overreach", "action": "remove"}],
                "answer_markdown": "{{lit}}"})
            return
        found = await turn.call_tool("search_toxicology_evidence", {
            "analysis_id": state["analysis_id"], "query": "hERG blockade", "limit": 3})
        evidence_id = found["model_view"]["results"][0]["evidence_id"]
        await turn.call_tool("get_evidence_record", {"evidence_id": evidence_id})
        draft = _draft(evidence_id, {"lit": SUPPORTED, "overreach": OVERREACH})
        draft["answer_markdown"] = "{{lit}} {{overreach}}"
        await turn.call_tool("submit_grounded_answer", draft)

    result = await _run(db, state, with_placeholders)
    assert state["bad"]["status"] == "error"
    assert [v["code"] for v in state["bad"]["error"]["details"]["violations"]] == [
        "repair_markdown_names_removed_claim"]
    assert state["good"]["status"] == "completed", state["good"]
    assert _served_release(result)["outcome"] == "repaired_and_reviewed"


async def test_a_blocked_claim_left_out_of_the_repair_is_named(db):
    state: dict = {}
    calls = [{"tool": "submit_answer_repair", "arguments": {
        "edits": [{"local_ref": "lit", "action": "revise", "text": SUPPORTED}]}}]
    await _run(db, state, _script(state, repair_calls=calls, verdicts=[REFUSED_FIRST]))
    (attempt,) = state["repair_results"]
    codes = [v["code"] for v in attempt["error"]["details"]["violations"]]
    # `lit` was accepted, so it is out of scope, and `overreach` was blocked and not addressed.
    assert codes == ["repair_out_of_scope", "repair_blocking_unaddressed"]


async def test_a_narrowed_claim_is_the_only_one_the_reviewer_is_shown_again(db):
    state: dict = {}
    calls = [{"tool": "submit_answer_repair", "arguments": {
        "edits": [{"local_ref": "overreach", "action": "revise", "text": NARROWED}],
        "answer_markdown": f"{SUPPORTED} {NARROWED}"}}]
    result = await _run(db, state, _script(
        state, repair_calls=calls,
        verdicts=[REFUSED_FIRST, {"lit": "supported", "overreach": "supported"}]))
    assert [c["text"] for c in state["bundles"][0]["claims"]] == [SUPPORTED, OVERREACH]
    assert [c["text"] for c in state["bundles"][1]["claims"]] == [NARROWED]
    release = _served_release(result)
    assert release["outcome"] == "repaired_and_reviewed"
    assert release["reviews"][1]["counts"] == {"supported": 2}
    # The verdict `lit` carries is the first round's, and says so.
    second = {v["claim_id"]: v for v in release["reviews"][1]["verdicts"]}
    carried = [v for v in second.values() if v.get("carried_from")]
    assert [v["reason"] for v in carried] == ["judged from the abstract"]


def _served_release(result) -> dict:
    (answer_id,) = result["answer_ids"]
    return result["served"][answer_id]["release"]


def _served_claims(result) -> list[dict]:
    (answer_id,) = result["answer_ids"]
    return result["served"][answer_id]["claims"]
