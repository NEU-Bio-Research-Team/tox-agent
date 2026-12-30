"""The release gate: review before an answer becomes the run's (#47).

Under ``release_gate_v1`` an accepted answer is a candidate. Before the run
commits, the independent reviewer judges it; a blocking verdict gets one
repair turn, the repaired candidate is validated as any submission is and
reviewed again, and only then is an answer released: ``answer.accepted`` is
emitted, the answer route serves it and the assistant message cites it.

Every way this can end is a recorded outcome (domain/answer_release.py). The
policy, locked here so a run cannot drift between two readings of it:

* every claim under review judged ``supported`` -> ``reviewed``;
* a blocking verdict, repaired, then all supported -> ``repaired_and_reviewed``;
* still blocking after the one repair, or the repair gave nothing new ->
  ``released_with_unresolved_review``, with the blocking claims named. The
  answer is released, because withholding it would hide what was found, and
  it is never presented as reviewed;
* nothing blocking but some claims ``cannot_judge`` or without a verdict ->
  ``review_incomplete``-style ``ungated``, with the count -- not a pass;
* the reviewer failed, timed out or had no budget -> ``ungated``, with why;
* the deterministic fallback -> ``fallback``.

The reviewer and the repair turn run in the same run, so their usage is the
run's usage, and the repair's tool calls count against the run's budget.
"""
from __future__ import annotations

import json
from dataclasses import replace
from datetime import timedelta
from typing import Any, Sequence

from ...application.investigation import (
    claim_patch,
    claim_review,
    decision_state_service,
    literature,
    release_gate,
    scientific_case_service,
)
from ...application.conversation.submit_answer import REPAIR_SUBMISSIONS
from ...application.runs.scheduler import RunContext
from ...domain import decision_state
from ...domain.answer_release import AnswerRelease, ReleaseOutcome
from ...domain.events import EventType
from ...domain.provenance import content_sha256
from ...domain.run_result import ReleasePolicy
from ...validation.public_facts import fact_from_claim
from ..context import build_repair_prompt
from ._common import _no_commit, _now, log
from .turn import PreparedTurn

#: A repair is one more turn of the answering agent; it is not started with
#: less than this left on the run's clock.
REPAIR_FLOOR_S = 60

#: The repair of a route whose profile has no ``submit_answer_repair`` (the read routes,
#: a report build): the model hands back the whole answer, as it always did.
REPAIR_INSTRUCTIONS = """\
An independent reviewer judged your answer below against the sources each \
claim cites, and did not accept some of its claims. Repair it once:
- for each claim listed under "blocking", do what its remedy says: correct it \
to what its sources state, narrow it to the scope they carry, or remove it. \
Do not make it sound more certain;
- keep every other claim as it is, with the same local_ref, so the repair can \
be compared claim by claim, and keep its input_local_refs, citations and \
evidence relations;
- where answer_markdown has a {{local_ref}} placeholder, keep it: the server \
inserts that claim's value, and a number you type yourself is refused unless it \
is a claim's value;
- keep the limitations the answer owes.
Then call submit_grounded_answer once with the whole repaired answer. You may \
read a source again if you need to; do not start a new investigation."""

#: The claim-scoped repair (profile ``decision_support_repair``): the model names only what
#: it changes, and the server applies that to the draft the model sent.
SCOPED_REPAIR_INSTRUCTIONS = """\
An independent reviewer judged your answer against the sources each claim cites, and \
did not accept some of its claims. Repair it once, by editing only what was refused:
- the claims under "blocking" are the ones to edit. For each, do what its remedy says: \
'revise' it to what its sources state, or narrow it to the scope they carry, or 'remove' \
it. Do not make it sound more certain. The sources the reviewer was shown are listed \
with it; you may read one again if you need to;
- claims computed from a claim you remove go with it; the ones listed under "kept" \
stay exactly as you submitted them, with their citations and links, and you cannot add \
a claim;
- the answer text is under "answer_markdown". Send answer_markdown only if it has to \
change: a removed claim's {{local_ref}} placeholder must leave it, and a sentence that \
restates a claim you corrected must follow the correction. Keep the placeholder of \
every claim that stays; the server inserts its value, and a number you type yourself is \
refused unless it is a claim's value.
Then call submit_answer_repair once. Do not start a new investigation."""


def declared_policy() -> ReleasePolicy:
    """The release policy this deployment declares (TOXAGENT_RELEASE_POLICY)."""
    from ...platform.config import release_policy

    return ReleasePolicy(release_policy())


def _is_scoped(profile: str) -> bool:
    """Whether a repair under ``profile`` is claim-scoped: the profile has the tool for it."""
    from ...tools.definitions.answer import REPAIR_TOOL_NAME
    from ...tools.registry import PROFILES

    return REPAIR_TOOL_NAME in PROFILES.get(profile, ())


class ReleaseGateMixin:
    """Review, at most one repair, and the release record, for a gated run."""

    def _with_publication(self, commit, *, system_prompt: str,
                          repair_profile: str = "decision_support", prompt_for=None,
                          turn: PreparedTurn | None = None):
        """#47 under a declared policy: the server decides what is published
        and records a run result, then the run commits. strict-reviewed-v1
        reviews (and repairs once) first; hard-only-v1 publishes the
        hard-validated candidate without a review, by design."""
        policy = declared_policy()
        if policy is ReleasePolicy.LEGACY:
            raise RuntimeError("_with_publication is for a declared policy")

        async def published(context: RunContext) -> None:
            try:
                if policy is ReleasePolicy.HARD_ONLY_V1:
                    candidate = await self._latest_answer(context)
                    if candidate is not None:
                        await self._release(
                            context, candidate,
                            outcome=(ReleaseOutcome.FALLBACK if candidate.is_fallback
                                     else ReleaseOutcome.UNGATED),
                            ungated_reason=None if candidate.is_fallback
                            else "hard-only-v1: no semantic review, by design",
                        )
                else:
                    await self._release_through_review(
                        context,
                        system_prompt=prompt_for(context) if prompt_for else system_prompt,
                        repair_profile=repair_profile, turn=turn,
                    )
            except Exception:  # noqa: BLE001 - a result is recorded, whatever the gate did
                log.exception("the release gate failed", extra={"run_id": context.run_id})
                await self._release_latest(
                    context, outcome=ReleaseOutcome.UNGATED,
                    ungated_reason="the release gate failed; no usable review",
                )
            await commit(context)

        return published

    def _with_release_gate(self, commit, *, system_prompt: str,
                           repair_profile: str = "decision_support", prompt_for=None,
                           turn: PreparedTurn | None = None):
        """``prompt_for(context)`` gives the repair turn's base prompt when it
        is only known once the run has started (arm B's synthesis material)."""
        async def gated(context: RunContext) -> None:
            try:
                await self._release_through_review(
                    context,
                    system_prompt=prompt_for(context) if prompt_for else system_prompt,
                    repair_profile=repair_profile, turn=turn,
                )
            except Exception:  # noqa: BLE001 - an answer is released, whatever the gate did
                log.exception("the release gate failed", extra={"run_id": context.run_id})
                await self._release_latest(
                    context, outcome=ReleaseOutcome.UNGATED,
                    ungated_reason="the release gate failed; released without a usable review",
                )
            await commit(context)

        return gated

    async def _latest_answer(self, context: RunContext):
        async with self._db.unit_of_work() as uow:
            return await uow.answers.get_for_run(context.run_id)

    async def _release_through_review(
        self, context: RunContext, *, system_prompt: str,
        repair_profile: str = "decision_support", turn: PreparedTurn | None = None,
    ) -> None:
        async with self._db.unit_of_work() as uow:
            if await uow.answer_releases.get_for_run(context.run_id) is not None:
                return
        candidate = await self._latest_answer(context)
        if candidate is None:
            return  # the commit raises the protocol error it always has
        if candidate.is_fallback:
            await self._release(context, candidate, outcome=ReleaseOutcome.FALLBACK)
            return

        first, decision = await self._review_and_decide(context, candidate, turn=turn)
        reviews = [first]
        settled = self._settled(first, decision)
        if settled is not None:
            outcome, reason, unresolved = settled
            await self._release(context, candidate, outcome=outcome, reviews=reviews,
                                ungated_reason=reason, unresolved=unresolved)
            return

        # A blocking verdict: one repair.
        repaired = await self._repair(context, candidate, decision, system_prompt=system_prompt,
                                      profile=repair_profile, turn=turn)
        if repaired is None or repaired.id == candidate.id:
            await self._release(
                context, candidate, outcome=ReleaseOutcome.RELEASED_WITH_UNRESOLVED_REVIEW,
                reviews=reviews, unresolved=decision.blocking_claim_ids,
                ungated_reason=(
                    "the repair turn submitted no new answer" if repaired is not None
                    else "no run budget left for a repair"
                ),
            )
            return
        async with self._db.unit_of_work() as uow:
            before = await uow.evidence_relations.list_for_run(
                context.run_id, answer_id=candidate.id
            )
            after = await uow.evidence_relations.list_for_run(
                context.run_id, answer_id=repaired.id
            )
        effect = release_gate.repair_effect(
            candidate, repaired, relations_before=len(before), relations_after=len(after),
        ).to_dict()
        if repaired.is_fallback:
            await self._release(context, repaired, outcome=ReleaseOutcome.FALLBACK,
                                reviews=reviews, repair=effect, replaced=candidate.id)
            return

        # A claim-scoped repair left most claims exactly as the reviewer judged them: only what
        # it changed, and what is computed from that, is judged again.
        only, carried = None, ()
        if _is_scoped(repair_profile):
            changed = claim_patch.changed_claims(candidate, repaired)
            if changed is not None:
                only = [c.claim_id for c in repaired.claims if c.local_ref in changed]
                carried = claim_patch.carried_verdicts(
                    first.get("verdicts") or (), candidate, repaired, changed,
                )
        second, decision = await self._review_and_decide(
            context, repaired, phase="review_final", only_claim_ids=only, carried=carried,
            turn=turn,
        )
        reviews.append(second)
        settled = self._settled(second, decision)
        if settled is None:
            outcome, reason, unresolved = (
                ReleaseOutcome.RELEASED_WITH_UNRESOLVED_REVIEW, None, decision.blocking_claim_ids,
            )
        elif settled[0] is ReleaseOutcome.REVIEWED:
            outcome, reason, unresolved = ReleaseOutcome.REPAIRED_AND_REVIEWED, None, ()
        else:
            outcome, reason, unresolved = settled
        await self._release(context, repaired, outcome=outcome, reviews=reviews, repair=effect,
                            replaced=candidate.id, ungated_reason=reason, unresolved=unresolved)

    @staticmethod
    def _settled(review: dict, decision) -> tuple[ReleaseOutcome, str | None, tuple] | None:
        """The outcome when this round ends the gate; ``None`` when it blocks."""
        if review.get("status") != "completed":
            return ReleaseOutcome.UNGATED, (
                f"the review did not complete ({review.get('status')}: "
                f"{review.get('reason', 'no reason given')})"
            ), ()
        if decision.ungated_reason:
            return ReleaseOutcome.UNGATED, decision.ungated_reason, ()
        if not decision.release:
            return None
        unjudged = decision.counts.get("cannot_judge", 0) + decision.counts.get("no_verdict", 0)
        if unjudged:
            return ReleaseOutcome.UNGATED, (
                f"nothing blocked, but {unjudged} claim(s) were not judged "
                "(cannot_judge or no verdict); a partial review is not a pass"
            ), ()
        return ReleaseOutcome.REVIEWED, None, ()

    async def _review_and_decide(self, context: RunContext, answer, *,
                                 phase: str = "review_initial",
                                 only_claim_ids: list[str] | None = None,
                                 carried: Sequence[dict] = (),
                                 turn: PreparedTurn | None = None):
        """One reviewer turn over ``answer``, and what it decides.

        ``only_claim_ids`` puts only those claims in front of the reviewer, and ``carried``
        are the verdicts it already gave the others: after a claim-scoped repair the claims
        it left alone are not judged a second time, and are not counted as unjudged either.
        """
        if only_claim_ids is not None:
            await decision_state_service.advance(
                self._db, context.run_id,
                lambda state: decision_state.scope_review(
                    state, answer_id=answer.id, claim_ids=only_claim_ids),
            )
        review = await self._review_round(context, answer, phase=phase,
                                          only_claim_ids=only_claim_ids, turn=turn)
        from ...application.investigation import claim_verification

        async with self._db.unit_of_work() as uow:
            checks = await claim_verification.plan_checks(
                uow, session_id=context.session_id, answer=answer
            )
        by_code = claim_verification.code_verdicts(checks)
        reviewer = [
            {**item, "checked_by": "reviewer"} for item in review.get("reviews") or ()
        ]
        # What the reviewer was not asked again keeps the verdict it already gave. If this
        # round's review did not complete, its changed claims have none, and the answer is
        # (correctly) not treated as reviewed.
        reviewer.extend(dict(item) for item in carried)
        # A review that did not complete leaves its claims unjudged; code's
        # verdicts stand either way, so a code-only answer is still gated.
        decision = release_gate.release_decision(
            [*reviewer, *by_code],
            reviewed_claim_ids=[
                *claim_verification.review_claim_ids(checks),
                *(item["claim_id"] for item in by_code),
            ],
            # Which verdicts block is the declared policy's rule: v2 blocks on
            # partially_supported, v1 and the legacy gate do not.
            blocks=release_gate.blocking_verdicts_for(declared_policy().value),
        )
        nothing_for_a_reviewer = review.get("nothing_to_review") or (
            not claim_verification.review_claim_ids(checks)
        )
        if review.get("status") == "skipped" and (by_code or carried) and nothing_for_a_reviewer:
            review = {**review, "status": "completed", "reason": (
                "every claim that needs a reviewer kept its earlier verdict; the rest were "
                "checked by code" if carried else "every claim was checked by code")}
        review = {
            **{k: v for k, v in review.items() if k not in ("reviews", "nothing_to_review")},
            "answer_id": answer.id,
            "verdicts": [
                {k: item.get(k) for k in ("claim_id", "verdict", "reason", "checked_by",
                                          "claim_type", "carried_from") if item.get(k) is not None}
                for item in [*reviewer, *by_code]
            ],
            "claim_checks": [c.to_dict() for c in checks],
            "counts": dict(decision.counts),
            "blocking_claim_ids": list(decision.blocking_claim_ids),
            **({"scoped": {"judged_again": len(only_claim_ids), "carried": len(carried)}}
               if only_claim_ids is not None else {}),
        }
        return review, decision

    async def _review_round(self, context: RunContext, answer, *,
                            phase: str = "review_initial",
                            only_claim_ids: list[str] | None = None,
                            turn: PreparedTurn | None = None) -> dict[str, Any]:
        """Dispatch the reviewer over ``answer`` and return what it recorded:
        ``completed`` with its reviews, or ``skipped``/``failed`` with why."""
        async with self._db.unit_of_work() as uow:
            run = await uow.runs.get(context.run_id)
            bundle = await claim_review.review_bundle(
                uow, session_id=context.session_id, answer=answer,
                only_claim_ids=only_claim_ids,
            )
        if not bundle["claims"]:
            return {"status": "skipped", "nothing_to_review": True, "reason": (
                "the repair changed no claim that needs a reviewer"
                if only_claim_ids is not None else "the answer makes no reviewable claim")}
        now = _now()
        remaining = (run.deadline_at - now).total_seconds() if run is not None else 0
        if remaining < self.CLAIM_REVIEW_FLOOR_S:
            return {"status": "skipped", "reason": "not enough run budget left",
                    "remaining_s": int(remaining)}
        budget = turn.budget if turn is not None else {}
        seconds = min(self.CLAIM_REVIEW_BUDGET_S, budget.get("turn_deadline_s", self.CLAIM_REVIEW_BUDGET_S))
        deadline = min(run.deadline_at, now + timedelta(seconds=seconds))
        prompt = (
            claim_review.REVIEW_INSTRUCTIONS
            + "\n\nThe claims under review, each with the sources it cites:\n```json\n"
            + json.dumps(bundle, sort_keys=True, ensure_ascii=False, default=str)
            + "\n```"
        )

        async def reviewed(_context: RunContext) -> bool:
            async with self._db.unit_of_work() as uow:
                state = await uow.decision_states.get(context.run_id)
            review = state.claim_review if state else {}
            return review.get("status") == "completed" and review.get("answer_id") == answer.id

        try:
            await self._dispatch(
                replace(context, text="Review the claims listed in your instructions."),
                system_prompt=prompt, profile="claim_review", deadline=deadline,
                instructions_hash=content_sha256(claim_review.REVIEW_INSTRUCTIONS),
                has_product=reviewed, commit=_no_commit, phase=phase, turn=turn,
            )
        except Exception as exc:  # noqa: BLE001 - a failed review is an outcome, not a crash
            log.exception("claim review turn failed", extra={"run_id": context.run_id})
            return {"status": "failed", "reason": type(exc).__name__}
        async with self._db.unit_of_work() as uow:
            state = await uow.decision_states.get(context.run_id)
        review = dict(state.claim_review) if state else {}
        if review.get("status") == "completed" and review.get("answer_id") == answer.id:
            return review
        return {"status": "failed", "reason": "the reviewer submitted no verdicts"}

    async def _repair(self, context: RunContext, candidate, decision, *, system_prompt: str,
                      profile: str = "decision_support", turn: PreparedTurn | None = None):
        """One more turn of the answering agent, told what the review blocked.
        Returns the run's latest answer afterwards (the candidate itself if
        nothing new was accepted), or ``None`` with no budget for the turn.

        Under a profile that has ``submit_answer_repair`` the turn is claim-scoped: it is
        shown the refused claims with the sources the reviewer saw, and sends edits the server
        applies to the draft the model submitted. Any other profile hands back a whole answer."""
        scoped = _is_scoped(profile)
        async with self._db.unit_of_work() as uow:
            run = await uow.runs.get(context.run_id)
            drafts = await uow.answer_drafts.list_for_run(context.run_id)
        if run is None or (run.deadline_at - _now()).total_seconds() < REPAIR_FLOOR_S:
            return None
        # A repair cannot search for new material. Give it a bounded edit
        # window, not the rest of a potentially half-hour run. Keep the final
        # review's minimum time available even when investigation ran late.
        budget = turn.budget if turn is not None else {}
        deadline = run.deadline_at
        if "repair_deadline_s" in budget:
            deadline = min(
                run.deadline_at - timedelta(seconds=self.CLAIM_REVIEW_FLOOR_S),
                _now() + timedelta(seconds=budget["repair_deadline_s"]),
            )
        by_id = {c.claim_id: c for c in candidate.claims}
        blocking = [
            {"local_ref": getattr(by_id.get(cid), "local_ref", None) or cid,
             "claim": getattr(by_id.get(cid), "text", ""), "review": violation.message}
            for cid, violation in zip(decision.blocking_claim_ids, decision.violations)
        ]
        submitted = release_gate.submitted_draft_for(candidate.id, drafts)
        if scoped and submitted is None:
            # Nothing to apply edits to. The candidate stands, and is released as unresolved.
            log.warning("a claim-scoped repair has no submitted draft to edit",
                        extra={"run_id": context.run_id})
            return candidate
        await decision_state_service.advance(
            self._db, context.run_id,
            lambda state: decision_state.request_repair(
                state, answer_id=candidate.id,
                blocking_local_refs=[b["local_ref"] for b in blocking] if scoped else None),
        )
        if scoped:
            async with self._db.unit_of_work() as uow:
                bundle = await claim_review.review_bundle(
                    uow, session_id=context.session_id, answer=candidate,
                    only_claim_ids=set(decision.blocking_claim_ids),
                )
            sources = {
                getattr(by_id.get(item["claim_id"]), "local_ref", None) or item["claim_id"]:
                    item.get("sources") or ()
                for item in bundle["claims"]
            }
            brief = release_gate.scoped_repair_brief(
                submitted, blocking=blocking, sources=sources,
            )
            prompt = (
                self._repair_base_prompt(context, system_prompt, used=len(drafts), scoped=True,
                                         profile=profile, turn=turn)
                + "\n\n" + SCOPED_REPAIR_INSTRUCTIONS
                + "\n\nYour answer, and what was refused:\n```json\n"
                + json.dumps(brief, sort_keys=True, ensure_ascii=False, default=str)
                + "\n```"
            )
            instructions = SCOPED_REPAIR_INSTRUCTIONS
        else:
            # The draft as the model sent it, not the server's rendering of it.
            answer_view = submitted or release_gate.repair_answer_view(candidate)
            prompt = (
                self._repair_base_prompt(context, system_prompt, used=len(drafts), turn=turn)
                + "\n\n"
                + REPAIR_INSTRUCTIONS
                + "\n\nYour answer:\n```json\n"
                + json.dumps(answer_view, sort_keys=True, ensure_ascii=False, default=str)
                + "\n```\n\nBlocking:\n```json\n"
                + json.dumps(blocking, sort_keys=True, ensure_ascii=False)
                + "\n```"
            )
            instructions = REPAIR_INSTRUCTIONS

        async def repaired(_context: RunContext) -> bool:
            latest = await self._latest_answer(context)
            return latest is not None and latest.id != candidate.id

        try:
            await self._dispatch(
                replace(context, text="Repair your answer as your instructions describe."),
                system_prompt=prompt, profile=profile, deadline=deadline,
                instructions_hash=content_sha256(instructions),
                has_product=repaired, commit=_no_commit, phase="semantic_repair", turn=turn,
            )
        except Exception:  # noqa: BLE001 - a failed repair leaves the candidate
            log.exception("repair turn failed", extra={"run_id": context.run_id})
        return await self._latest_answer(context) or candidate

    def _repair_base_prompt(self, context: RunContext, fallback: str, *, used: int,
                            scoped: bool = False, profile: str = "decision_support_repair",
                            turn: PreparedTurn | None = None) -> str:
        """The repair turn's own prompt, not the investigator's.

        Only a run that prepared one (decision support) has it; a report build keeps the
        prompt it was handed. The corrections left are what the cap allows after what the
        run has already submitted, so the prompt does not promise one that is gone.
        """
        pins = turn.repair_pins if turn is not None else None
        if pins is None and not scoped:
            return fallback
        # A scoped repair never reuses the handed prompt: it names the answer tool the
        # repair profile does not have. With nothing pinned it is built with no references.
        pins = pins or []
        from ...platform.config import PolicySettings

        cap = (self._policy or PolicySettings()).max_answer_candidates_per_run + REPAIR_SUBMISSIONS
        return build_repair_prompt(
            question=context.text or "", pinned=pins, correction_attempts=max(0, cap - used - 1),
            scoped=scoped, capability_profile=profile, language=context.language,
        )

    async def _release_latest(self, context: RunContext, *, outcome, ungated_reason=None) -> None:
        latest = await self._latest_answer(context)
        if latest is None:
            return
        async with self._db.unit_of_work() as uow:
            if await uow.answer_releases.get_for_run(context.run_id) is not None:
                return
        await self._release(context, latest, outcome=outcome, ungated_reason=ungated_reason)

    async def _release(
        self, context: RunContext, answer, *, outcome: ReleaseOutcome,
        reviews: list[dict] | tuple = (), repair: dict | None = None,
        replaced: str | None = None, ungated_reason: str | None = None,
        unresolved: tuple = (),
    ) -> None:
        policy = declared_policy()
        if policy is not ReleasePolicy.LEGACY:
            await self._record_publication(
                context, answer, policy=policy, outcome=outcome, reviews=reviews,
                repair=repair, replaced=replaced, ungated_reason=ungated_reason,
                unresolved=unresolved,
            )
            return
        release = AnswerRelease(
            answer_id=answer.id, run_id=context.run_id, session_id=context.session_id,
            outcome=outcome, released_at=_now(), reviews=tuple(reviews), repair=repair,
            unresolved_claim_ids=tuple(unresolved), ungated_reason=ungated_reason,
            replaced_answer_id=replaced,
        )
        async with self._db.unit_of_work() as uow:
            await uow.answer_releases.add(release)
            if not answer.is_fallback:
                # The fallback was announced when SubmitAnswer built it.
                uow.emit(
                    session_id=context.session_id, type=EventType.ANSWER_ACCEPTED,
                    entity_type="answer", entity_id=answer.id, run_id=context.run_id,
                    payload={"is_fallback": False,
                             "candidate_generation": answer.candidate_generation,
                             "release_outcome": outcome.value},
                )
            await uow.commit()
        if not answer.is_fallback:
            await self._record_released_in_case(context, answer)

    async def _record_publication(
        self, context: RunContext, answer, *, policy: ReleasePolicy, outcome: ReleaseOutcome,
        reviews, repair, replaced, ungated_reason, unresolved,
    ) -> None:
        """The one writer of a run's publication (#47). Decides by the pure
        policy, then in one unit of work records the run result and -- only
        for a published answer -- the compatible release row and
        answer.accepted. Idempotent on run_id: a retried commit rereads."""
        from ...domain.run_result import (
            Disposition,
            ExecutionOutcome,
            RunResultV1,
            decide_publication,
            knowledge_outcome_of,
            review_status_of,
        )

        status = review_status_of(outcome.value, ungated_reason=ungated_reason)
        decision = decide_publication(
            policy, review_status=status, has_candidate=answer is not None,
            is_fallback=bool(answer is not None and answer.is_fallback),
        )
        async with self._db.unit_of_work() as uow:
            if await uow.run_results.get(context.run_id) is not None:
                return
            state = await uow.decision_states.get(context.run_id)
            preview = (
                decision_state.finalize(state, run_status="completed") if state is not None
                else None
            )
            stop = preview.stop_reason if preview is not None else None
            public = (
                answer.id if decision.disposition is Disposition.PUBLISH
                or (answer is not None and answer.is_fallback) else None
            )
            result = RunResultV1(
                run_id=context.run_id, session_id=context.session_id,
                disposition=decision.disposition, review_status=decision.review_status,
                execution_outcome=(
                    ExecutionOutcome.BUDGET_EXHAUSTED if stop == "budget_exhausted"
                    else ExecutionOutcome.PROVIDER_FAILED if stop == "provider_failure"
                    else ExecutionOutcome.COMPLETED
                ),
                knowledge_outcome=knowledge_outcome_of(
                    stop, published=decision.disposition is Disposition.PUBLISH,
                ),
                release_policy=policy, created_at=_now(),
                public_answer_id=public,
                candidate_answer_id=answer.id if answer is not None else None,
                detail={
                    "reason": decision.reason,
                    "release_outcome": outcome.value,
                    "reviews": [dict(r) for r in reviews],
                    "repair": dict(repair) if repair else None,
                    "unresolved_claim_ids": list(unresolved),
                    "ungated_reason": ungated_reason,
                    "replaced_answer_id": replaced,
                    "confirmed_facts": confirmed_facts(answer),
                    **({"research": literature.summary(state)}
                       if state is not None and state.budget_snapshot.get("literature_only") else {}),
                    "needed_inputs": list(
                        (preview.declared_stop if preview is not None else {})
                        .get("needed_inputs") or ()
                    ),
                    "stop_reason": stop,
                },
            )
            stored = await uow.run_results.add_if_absent(result)
            published = stored.disposition is Disposition.PUBLISH
            if published:
                await uow.answer_releases.add(AnswerRelease(
                    answer_id=answer.id, run_id=context.run_id, session_id=context.session_id,
                    outcome=outcome,
                    released_at=_now(), reviews=tuple(reviews), repair=repair,
                    unresolved_claim_ids=tuple(unresolved),
                    ungated_reason=ungated_reason, replaced_answer_id=replaced,
                ))
                if not answer.is_fallback:
                    uow.emit(
                        session_id=context.session_id, type=EventType.ANSWER_ACCEPTED,
                        entity_type="answer", entity_id=answer.id, run_id=context.run_id,
                        payload={"is_fallback": False,
                                 "candidate_generation": answer.candidate_generation,
                                 "release_outcome": outcome.value,
                                 "release_policy": policy.value},
                    )
            uow.emit(
                session_id=context.session_id, type=EventType.RUN_RESULT_RECORDED,
                entity_type="run", entity_id=context.run_id, run_id=context.run_id,
                payload={"disposition": stored.disposition.value,
                         "review_status": stored.review_status.value,
                         "public_answer_id": stored.public_answer_id,
                         "release_policy": policy.value},
            )
            await uow.commit()
        if published and not answer.is_fallback:
            await self._record_released_in_case(context, answer, promote=True)

    async def _record_terminal_result(self, context: RunContext, *, policy: ReleasePolicy,
                                      run_status: str, failure: BaseException | None) -> None:
        """The result of a run that did not commit: withheld, with the typed
        execution outcome. Never raises -- the run's own failure stands."""
        from ...domain.run_result import (
            Disposition,
            KnowledgeOutcome,
            ReviewStatus,
            RunResultV1,
            execution_outcome_of,
        )

        try:
            async with self._db.unit_of_work() as uow:
                if await uow.run_results.get(context.run_id) is not None:
                    return
                candidate = await uow.answers.get_for_run(context.run_id)
                code = getattr(failure, "code", None) if failure is not None else None
                result = RunResultV1(
                    run_id=context.run_id, session_id=context.session_id,
                    disposition=Disposition.WITHHOLD,
                    review_status=ReviewStatus.NOT_COMPLETED,
                    execution_outcome=execution_outcome_of(code, run_status=run_status),
                    knowledge_outcome=KnowledgeOutcome.NONE,
                    release_policy=policy, created_at=_now(),
                    candidate_answer_id=candidate.id if candidate is not None else None,
                    detail={
                        "reason": "the run ended before an answer could be published",
                        "failure_code": code or (
                            "cancelled" if run_status == "cancelled" else type(failure).__name__
                            if failure is not None else None
                        ),
                    },
                )
                stored = await uow.run_results.add_if_absent(result)
                uow.emit(
                    session_id=context.session_id, type=EventType.RUN_RESULT_RECORDED,
                    entity_type="run", entity_id=context.run_id, run_id=context.run_id,
                    payload={"disposition": stored.disposition.value,
                             "review_status": stored.review_status.value,
                             "public_answer_id": None, "release_policy": policy.value},
                )
                await uow.commit()
        except Exception:  # noqa: BLE001 - the run's own outcome is what matters
            log.exception("could not record the run result", extra={"run_id": context.run_id})

    async def _record_released_in_case(self, context: RunContext, answer, *,
                                       promote: bool = False) -> None:
        """The released answer's relations and citations join the case ledger
        -- what submit_grounded_answer does at once without the gate, done here
        so a candidate a repair replaced never enters the case."""
        try:
            async with self._db.unit_of_work() as uow:
                drafts = await uow.answer_drafts.list_for_run(context.run_id)
                cited = await scientific_case_service.cited_sources(
                    uow, session_id=context.session_id, answer=answer,
                )
            payload = next(
                (d["payload"] for d in drafts if d.get("answer_id") == answer.id), {}
            )
            ledger = scientific_case_service.answer_ledger_updates(
                payload.get("evidence_relations") or (), cited, run_id=context.run_id,
            )

            def updates_for(case):
                updates = list(ledger(case))
                if promote:
                    # #47: the run's proposed conclusion becomes the case's
                    # trusted one only now, with the published answer.
                    updates.append(scientific_case_service.update(
                        "promote_conclusion", actor="server", run_id=context.run_id,
                    ))
                return updates

            await scientific_case_service.advance(
                self._db, session_id=context.session_id, run_id=context.run_id,
                updates_for=updates_for,
            )
        except Exception:  # noqa: BLE001 - bookkeeping must not fail the release
            log.exception("could not record the released answer in the case",
                          extra={"run_id": context.run_id})


#: Claim kinds whose value the server read from an artifact itself: a
#: withheld answer may still show these, because no review is needed to
#: trust a value the server resolved.
_SERVER_RESOLVED_KINDS = frozenset({"numeric", "classification", "comparison"})


def confirmed_facts(answer, language: str = "en") -> list[dict[str, Any]]:
    """The facts of a candidate that stand without its review: values the
    server resolved from an observation, each worded by the server.

    Never the claim's own text. A claim's sentence is what a model said about
    the value and may be exactly the part a reviewer refused (audit 2026-12-29,
    case h4-038: a field that read ``unavailable`` carried an interpretation).
    """
    if answer is None:
        return []
    facts = []
    for claim in answer.claims:
        kind = getattr(claim.kind, "value", claim.kind)
        if kind not in _SERVER_RESOLVED_KINDS:
            continue
        fact = fact_from_claim(claim, language)
        if fact is not None:
            facts.append({"label": fact.label, "value": fact.rendered,
                          "observation_id": fact.observation_id,
                          "field_path": fact.field_path})
    return facts
