"""The submit_grounded_answer tool (plan section 8.4).

The only path by which a conversational answer becomes canonical. Its input
model *is* the wire candidate — no wrapper, no session id argument, because the
session and run are the token's, not the model's to state (plan section 8.5).
Validation, the correction policy and the deterministic fallback all live in
``application.submit_answer``; this module is only the tool-plane adapter.
"""
from __future__ import annotations

import logging
from typing import Final

from pydantic import ValidationError

from ...application.conversation.submit_answer import SubmitAnswer, release_gated
from ...application.investigation import claim_patch, release_gate, scientific_case_service
from ...application.investigation.investigation_router import LITERATURE_PROFILE, LITERATURE_REPAIR_PROFILE
from ...domain.errors import AnswerValidationFailed, InvalidRequest, Violation
from ...platform.config import PolicySettings
from ...validation.answer.draft_wire import draft_model
from ...validation.answer.repair_wire import AnswerRepairV1
from ..registry import ToolContext, ToolDefinition, ToolOutput

#: Referenced by tools/runner.py so the final-answer tool can be excluded from
#: the per-run tool-call budget (plan section 14.5) without a duplicated
#: string literal.
ANSWER_TOOL_NAME: Final[str] = "submit_grounded_answer"

#: The repair turn's submission: edits to the claims a reviewer blocked, applied by the
#: server to the draft the model first sent. It is a submission like the answer's, so the
#: runner exempts it from the same call caps (tools/runner.py).
REPAIR_TOOL_NAME: Final[str] = "submit_answer_repair"

log = logging.getLogger("toxagent.scientific_case")


#: The v2 surface. Notice what is missing: no identifier format, no worked
#: example of one, and no instruction about decimal commas. The server issues
#: the ids and renders the values, so there is nothing here for a model to
#: imitate wrongly (P1-4).
_V2_DESCRIPTION: Final[str] = (
    "Submit the final answer to this turn's question. Give each claim a short "
    "local_ref label ('herg_p', 'claim_1') unique within this answer; the server "
    "issues the permanent identifier. Every numeric or classification claim names "
    "the observation_id and field_path it comes from — obtained from "
    "get_analysis_slice or get_attribution — and the server reads, renders and "
    "checks the value itself, so do not send the number. Every scientific or "
    "comparison claim needs either such a citation or an accepted evidence "
    "citation_id.\n\n"
    "To show a numeric, classification or comparison claim's value in "
    "answer_markdown, write its local_ref in double braces — '{{herg_p}}' — and the "
    "server inserts the value it rendered (for any other claim it inserts the "
    "claim's text). A number you write into answer_markdown yourself must be the "
    "value of one of your numeric or comparison claims, at any precision you "
    "choose.\n\n"
    "To compare two predictor values ('how much higher is X than Y'): submit each "
    "value as its own numeric claim, then a third with kind=comparison, "
    "transform='difference' (first minus second) or 'ratio', and input_local_refs "
    "naming those two claims in that order. The server computes the result. Do not "
    "write the two source numbers directly into answer_markdown — coverage checking "
    "rejects an unclaimed number.\n\n"
    "A rejected draft returns typed violations naming exactly what to correct; at "
    "most one correction attempt is allowed per run."
)

#: Added under typed_stop_v1 (#46), with the schema that has the field.
_STOP_TOOL_DESCRIPTION: Final[str] = (
    "\n\nSay why the answer stops in stop.reason. When the question turns on something "
    "only the researcher can supply (their exposure, their assay, their constraint), use "
    "needs_user_input and name it in needed_inputs instead of searching for it."
)

#: Added under evidence_full_text_v1 (#43), with the schema that has the field.
_SPANS_DESCRIPTION: Final[str] = (
    "\n\nTo quote a paper's text or table, cite the record in citation_ids and name "
    "each passage in the claim's evidence_spans (evidence_id + a locator "
    "read_evidence_text returned). A number from a passage may appear in "
    "answer_markdown only through such a span."
)


_REPAIR_DESCRIPTION: Final[str] = (
    "Your only way to finish this turn. Send one edit for each claim listed under 'blocking': "
    "'revise' it to what its sources state (saying no more, and no more confidently), or "
    "'remove' it. Claims computed from a claim you remove are removed with it. Everything you do "
    "not edit stays exactly as you submitted it, including its citations and the links between "
    "claims, so there is nothing else to retype. If the answer text restates a claim you "
    "corrected or still has the {{local_ref}} placeholder of one you removed, send "
    "answer_markdown with the fix. The result is validated and reviewed again, only for what "
    "changed. You cannot add a claim. If the server refuses the result, send the whole set of "
    "edits again: each call is applied to your original answer, not to your previous attempt."
)


def build(database, settings: PolicySettings) -> list[ToolDefinition]:
    submit_answer = SubmitAnswer(database, settings)

    async def commit_draft(context: ToolContext, payload) -> ToolOutput:
        outcome = await submit_answer.execute(
            session_id=context.session_id, run_id=context.run_id, candidate=payload,
            language=context.language,
            requires_literature=context.profile in (LITERATURE_PROFILE, LITERATURE_REPAIR_PROFILE),
        )
        async with database.unit_of_work() as uow:
            gated = await release_gated(uow, context.run_id)
        # Under the release gate (#47) the case records the answer that is
        # released, at release, so a candidate a repair replaces never enters it.
        if not outcome.is_fallback and not gated:
            # ADR 0012: an accepted answer's relations (v2) and cited sources
            # (any schema, W9-04) join the case ledger as server entries —
            # after the answer committed, in their own unit of work, so case
            # bookkeeping can never fail or roll back an answer.
            try:
                async with database.unit_of_work() as uow:
                    cited = await scientific_case_service.cited_sources(
                        uow, session_id=context.session_id, answer=outcome.answer,
                    )
            except Exception:  # noqa: BLE001 - bookkeeping must not fail the answer
                log.exception("could not read the answer's cited sources",
                              extra={"run_id": context.run_id})
                cited = []
            await scientific_case_service.advance(
                database, session_id=context.session_id, run_id=context.run_id,
                updates_for=scientific_case_service.answer_ledger_updates(
                    getattr(payload, "evidence_relations", None) or (), cited,
                    run_id=context.run_id,
                ),
            )
        answer_view = outcome.answer.to_dict()
        model_view = {
            "answer_id": outcome.answer.id,
            "accepted": True,
            "is_fallback": outcome.is_fallback,
            "candidate_generation": outcome.answer.candidate_generation,
        }
        if gated and not outcome.is_fallback:
            # Validated; an independent review decides whether it is released.
            model_view["release"] = "pending_review"
        # W6/plan section 12.1: rendered as its own labeled block, never
        # folded into answer_markdown's prose — a posture value like
        # "proceed" sitting unlabeled next to ordinary claim text is exactly
        # the wording ambiguity that let a safety-adjacent reading slip past
        # a human reader even when prohibited_claims.py's gate would have
        # caught the same words inline.
        ui_view = dict(answer_view)
        if outcome.development_posture is not None:
            posture_dict = outcome.development_posture.to_dict()
            model_view["development_posture"] = posture_dict
            ui_view["development_posture"] = posture_dict
        return ToolOutput(
            canonical=answer_view,
            model_view=model_view,
            ui_view=ui_view,
            observation_ids=tuple(outcome.answer.cited_observation_ids),
            provenance={"candidate_generation": outcome.answer.candidate_generation},
        )

    submit = commit_draft

    async def submit_repair(context: ToolContext, payload: AnswerRepairV1) -> ToolOutput:
        async with database.unit_of_work() as uow:
            candidate = await uow.answers.get_for_run(context.run_id)
            drafts = await uow.answer_drafts.list_for_run(context.run_id)
            state = await uow.decision_states.get(context.run_id)
        scope = ((state.claim_review if state is not None else None) or {}).get("repair_scope") or {}
        if candidate is None or scope.get("answer_id") != candidate.id:
            raise InvalidRequest(
                "no repair is open for this run's answer; the repair is the one turn after a "
                "review blocked a claim"
            )
        base = release_gate.submitted_draft_for(candidate.id, drafts)
        if base is None:
            raise InvalidRequest(
                "the draft this repair would edit is not on record, so nothing can be applied to it"
            )
        patch = claim_patch.apply_repair(
            base,
            blocking=scope.get("blocking_local_refs") or (),
            edits=[edit.model_dump(exclude_none=True) for edit in payload.edits],
            answer_markdown=payload.answer_markdown,
            limitations=(
                [item.model_dump() for item in payload.limitations]
                if payload.limitations is not None else None
            ),
        )
        if not patch.ok:
            raise AnswerValidationFailed(
                "the repair was not applied and nothing was submitted; fix what is listed and "
                "send it again", list(patch.violations),
            )
        try:
            draft = draft_model(spans=True, stop=True).model_validate(patch.draft)
        except ValidationError as exc:
            raise AnswerValidationFailed(
                "the repaired draft is not a valid answer; nothing was submitted",
                [Violation("repair_draft_invalid", error["msg"],
                           path=".".join(str(part) for part in error["loc"]))
                 for error in exc.errors()],
            ) from exc
        output = await commit_draft(context, draft)
        applied = {
            "revised": list(patch.revised), "removed": list(patch.removed),
            "removed_with_them": list(patch.cascaded), "no_longer_in_the_answer": list(patch.dropped),
        }
        return ToolOutput(
            canonical={**output.canonical, "repair": applied},
            model_view={**output.model_view, "repair": applied},
            ui_view={**output.ui_view, "repair": applied},
            observation_ids=output.observation_ids,
            provenance={**output.provenance, "repair": applied},
        )

    return [
        ToolDefinition(
            name=ANSWER_TOOL_NAME,
            title="Submit a grounded answer",
            description=_V2_DESCRIPTION + _SPANS_DESCRIPTION + _STOP_TOOL_DESCRIPTION,
            input_model=draft_model(spans=True, stop=True),
            handler=submit,
            profiles=frozenset({"analysis", "report_qa", "evidence_research", "decision_support"}),
            soft_timeout_s=5.0,
            hard_timeout_s=10.0,
            idempotent=False,
        ),
        ToolDefinition(
            name=REPAIR_TOOL_NAME,
            title="Submit the repair of an answer a reviewer blocked",
            description=_REPAIR_DESCRIPTION,
            input_model=AnswerRepairV1,
            handler=submit_repair,
            profiles=frozenset({"decision_support_repair"}),
            soft_timeout_s=5.0,
            hard_timeout_s=10.0,
            idempotent=False,
        ),
    ]
