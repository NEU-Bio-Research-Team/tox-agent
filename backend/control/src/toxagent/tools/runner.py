"""Tool execution: policy first, then the handler.

Everything a tool call must satisfy before any work happens lives here, in one
order, for every tool: visibility, per-run budget, duplicate detection, argument
validation, deadline. A handler is only reached once all of that has passed, so
no handler needs to re-implement any of it and none of them can forget.

Timeouts are enforced against both the tool's own hard timeout and the run
deadline, whichever is nearer. A tool that outlives its run would be writing
into a run that has already reported an outcome.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import datetime, timezone
from typing import Any

from pydantic import ValidationError

from ..application.report.submit_draft import (
    SUBMIT_SAVED_TOOL_NAME,
)
from ..application.report.submit_draft import (
    SUBMIT_TOOL_NAME as REPORT_SUBMIT_TOOL_NAME,
)
from ..application.runs.budget import MAX_IDENTICAL_CALLS
from ..domain.errors import ToolDenied, ToxAgentError
from ..domain.events import EventType
from ..domain.ids import TOOL_CALL, new_id
from ..domain.provenance import content_sha256
from ..domain.run import Intent
from ..platform.config import run_budget_preset, total_call_accounting
from . import envelope
from .activities import activity_for_tool
from .definitions.answer import ANSWER_TOOL_NAME
from .definitions.claim_review import CLAIM_REVIEW_TOOL_NAME
from .registry import ToolContext, ToolRegistry

#: The submissions a run must always be able to make: under total accounting
#: they may use the reserved slots of the call budget.
_SUBMISSION_TOOLS = frozenset({ANSWER_TOOL_NAME, CLAIM_REVIEW_TOOL_NAME})

log = logging.getLogger("toxagent.tools")



def _now() -> datetime:
    return datetime.now(timezone.utc)


class ToolRunner:
    def __init__(
        self,
        registry: ToolRegistry,
        database,
        *,
        max_calls_per_run: int = 12,
        max_calls_per_report_build: int | None = None,
    ) -> None:
        self._registry = registry
        self._db = database
        self._max_calls = max_calls_per_run
        # A report build is a different size of job from a chat answer: eleven
        # sections over one slice per Tox21 assay and one explanation package
        # per target. Sharing one number meant the smaller job's budget bounded
        # the larger one, and the larger one ran out before it could submit.
        self._max_calls_report = max_calls_per_report_build or max_calls_per_run

    async def call(
        self, context: ToolContext, tool_name: str, arguments: dict[str, Any]
    ) -> dict[str, Any]:
        call_id = new_id(TOOL_CALL)
        context = ToolContext(**{**context.__dict__, "call_id": call_id})
        started = time.perf_counter()

        definition = self._registry.get(tool_name)
        if definition is None or not self._registry.is_visible(tool_name, context.profile):
            # Same answer for "no such tool" and "not in your profile": a model
            # that can tell them apart can enumerate the tools it is denied.
            return envelope.failed(
                call_id=call_id, tool_name=tool_name, code="tool_denied",
                message=f"{tool_name} is not available to this run",
            )

        arguments_hash = content_sha256({"tool": tool_name, "arguments": arguments})

        try:
            payload = definition.input_model.model_validate(arguments)
        except ValidationError as exc:
            if total_call_accounting() and context.intent == Intent.DECISION_SUPPORT.value:
                # #46: an invalid call is recorded and counts against the
                # invalid-call cap, so a model cannot spend a run on free
                # malformed calls.
                capped = await self._record_invalid(context, tool_name, arguments_hash,
                                                    _schema_errors(exc))
                if capped is not None:
                    return capped
            return envelope.failed(
                call_id=call_id, tool_name=tool_name, code="invalid_request",
                message="the arguments do not match this tool's schema",
                # ``ctx`` carries the raw ValueError raised by a field
                # validator, and ``url`` is noise for a model. Both must go:
                # the MCP envelope is JSON, and an exception object is not
                # serializable, which would turn a correctable validation
                # failure into a dead tool call.
                details={
                    "errors": exc.errors(include_url=False, include_context=False)[:5]
                },
            )

        try:
            await self._reserve(context, tool_name, arguments_hash,
                                arguments_preview=_arguments_preview(arguments))
        except ToxAgentError as exc:
            return envelope.failed(
                call_id=call_id, tool_name=tool_name, code=exc.code, message=exc.message,
                retryable=exc.retryable, details=exc.detail,
            )

        timeout = self._budget(context, definition.hard_timeout_s)
        try:
            output = await asyncio.wait_for(definition.handler(context, payload), timeout)
        except asyncio.TimeoutError:
            return await self._finish_error(
                context, tool_name, started, "tool_timeout",
                f"{tool_name} exceeded its {definition.hard_timeout_s:g}s budget", retryable=True,
            )
        except asyncio.CancelledError:
            await self._finish_error(
                context, tool_name, started, "cancelled", "the run was cancelled"
            )
            raise
        except ToxAgentError as exc:
            return await self._finish_error(
                context, tool_name, started, exc.code, exc.message,
                retryable=exc.retryable, details=exc.detail,
                retry_after_ms=getattr(exc, "retry_after_ms", None),
            )
        except Exception as exc:  # noqa: BLE001 — never leaks as a success body
            log.exception("tool %s failed unexpectedly", tool_name)
            return await self._finish_error(
                context, tool_name, started, "internal_error", type(exc).__name__
            )

        duration_ms = int((time.perf_counter() - started) * 1000)
        result = envelope.completed(
            call_id=call_id, tool_name=tool_name, canonical=output.canonical,
            model_view=output.model_view, ui_view=output.ui_view,
            observation_ids=output.observation_ids, provenance=output.provenance,
            attachments=output.attachments, duration_ms=duration_ms,
        )
        await self._record_finish(context, tool_name, output.observation_ids, duration_ms)
        await self._observe_decision_state(
            context, tool_name, status="completed", observation_ids=output.observation_ids,
            found_evidence_ids=tuple(
                item["evidence_id"] for item in (output.model_view or {}).get("results", ())
                if isinstance(item, dict) and item.get("evidence_id")
            ),
        )
        return result

    # --- admission -----------------------------------------------------

    async def _reserve(self, context: ToolContext, tool_name: str, arguments_hash: str,
                       *, arguments_preview: str | None = None) -> None:
        """Atomically admit and reserve one call, or deny it with an audit
        trail (plan section 14.5).

        The budget check and the reservation happen as one statement
        (``SqlToolCallStore.try_reserve``) so several concurrent calls cannot
        each observe room under the budget before any of them has actually
        taken a slot — the exact race a separate "count, then insert" allows.
        ``submit_grounded_answer`` is exempt from the call-count budget
        (``max_calls=None``): a run that spent its budget on read tools must
        still be able to attempt the answer it's required to submit. Every
        denial — terminal run, cancelled run, budget, or duplicate — leaves an
        audit row and a ``TOOL_FAILED`` event, not just a response the model
        sees and the database never records.
        """
        max_calls = self._budget_for(context, tool_name)
        total = total_call_accounting() and context.intent == Intent.DECISION_SUPPORT.value
        phase = await self._phase_of(context, tool_name) if context.phase else None
        denial: ToolDenied | None = None
        async with self._db.unit_of_work() as uow:
            run = await uow.runs.get(context.run_id)
            prior = await self._chain_calls(uow, run) if total and run is not None else 0
            invalid_cap = run_budget_preset()[1].get("max_invalid_calls") if total else None
            if run is None or run.is_terminal:
                denial = ToolDenied(
                    "this run is no longer accepting tool calls", run_id=context.run_id
                )
            elif await uow.runs.cancel_requested(context.run_id):
                denial = ToolDenied("this run has been cancelled", run_id=context.run_id)
            elif invalid_cap is not None and tool_name not in _SUBMISSION_TOOLS \
                    and await uow.tool_calls.count_denied_for_run(context.run_id) >= invalid_cap:
                denial = ToolDenied(
                    f"this run has made {invalid_cap} invalid or refused tool calls; no further "
                    "call is admitted. Submit the answer you have.",
                    reason="invalid_call_budget",
                )
            else:
                reserved = await uow.tool_calls.try_reserve(
                    call_id=context.call_id, session_id=context.session_id,
                    run_id=context.run_id, tool_name=tool_name,
                    arguments_sha256=arguments_hash, now=_now(),
                    max_calls=(max(0, max_calls - prior) if max_calls is not None else None),
                    max_identical=MAX_IDENTICAL_CALLS, phase=phase,
                )
                if reserved:
                    uow.emit(
                        session_id=context.session_id, type=EventType.TOOL_STARTED,
                        entity_type="tool_call", entity_id=context.call_id,
                        run_id=context.run_id,
                        payload={"tool_name": tool_name, "arguments_preview": arguments_preview},
                    )
                    uow.emit(
                        session_id=context.session_id, type=EventType.ACTIVITY_STARTED,
                        entity_type="activity", entity_id=context.call_id,
                        run_id=context.run_id,
                        payload=activity_for_tool(tool_name, status="started", intent=context.intent),
                    )
                    await uow.commit()
                    return

                used = await uow.tool_calls.count_for_run(context.run_id)
                repeats = await uow.tool_calls.duplicate_count(
                    context.run_id, tool_name, arguments_hash
                )
                if max_calls is not None and used + prior >= max_calls:
                    # Name the exempt tool. A live report build reached this
                    # message holding one correctable violation and an exempt
                    # submit path, kept trying to re-read instead, and ended
                    # with no report: the denial said what was closed and never
                    # said what was still open.
                    exempt = (
                        SUBMIT_SAVED_TOOL_NAME
                        if context.intent == Intent.BUILD_REPORT.value
                        else ANSWER_TOOL_NAME
                    )
                    denial = ToolDenied(
                        f"this run has reached its budget of {max_calls} tool calls. "
                        f"{exempt} is exempt from this budget and can still be called: "
                        "submit what you already have rather than gathering more."
                        if not total else
                        f"this run has used the {max_calls} tool calls it may spend on "
                        f"gathering. {exempt} still has its reserved calls: submit what you "
                        "already have.",
                        tool_calls=used + prior, max_calls=max_calls, remaining_calls=0,
                        still_available=exempt,
                    )
                else:
                    denial = ToolDenied(
                        f"{tool_name} has already been called {repeats} times with these exact "
                        "arguments in this run",
                        tool_name=tool_name,
                    )

            await uow.tool_calls.record_denied(
                call_id=context.call_id, session_id=context.session_id,
                run_id=context.run_id, tool_name=tool_name, arguments_sha256=arguments_hash,
                error_code=denial.code, now=_now(), phase=phase,
            )
            uow.emit(
                session_id=context.session_id, type=EventType.TOOL_FAILED,
                entity_type="tool_call", entity_id=context.call_id, run_id=context.run_id,
                payload={"tool_name": tool_name, "error_code": denial.code},
            )
            await uow.commit()
        await self._observe_decision_state(context, tool_name, status="denied", error_code=denial.code)
        raise denial

    def _budget_for(self, context: ToolContext, tool_name: str) -> int | None:
        """This call's ceiling, or ``None`` when the tool is exempt.

        The two submit tools are exempt for the same reason: a run that spent
        its budget on reads must still be able to attempt the product it is
        required to submit — and, having been handed typed violations, must be
        able to submit the correction those violations describe.

        Under total accounting (#46, investigator-pilot-v2) nothing is exempt:
        the submissions may use the whole total, everything else the total
        less the reserved submission slots -- so gathering can never spend
        the calls the answer, its review and its one repair need.
        """
        if total_call_accounting() and context.intent == Intent.DECISION_SUPPORT.value:
            _, preset = run_budget_preset()
            total = int(preset.get("max_tool_calls", self._max_calls))
            if tool_name in _SUBMISSION_TOOLS:
                return total
            return max(0, total - int(preset.get("reserved_submission_slots") or 0))
        if tool_name in {ANSWER_TOOL_NAME, REPORT_SUBMIT_TOOL_NAME, SUBMIT_SAVED_TOOL_NAME,
                         CLAIM_REVIEW_TOOL_NAME}:
            return None
        if context.intent == Intent.BUILD_REPORT.value:
            return self._max_calls_report
        return self._max_calls

    async def _chain_calls(self, uow, run) -> int:
        """Calls the runs this one recovers spent (#46): a recovery continues
        the original's budget rather than starting a new one."""
        spent, seen = 0, set()
        parent_id = getattr(run, "recovery_of_run_id", None)
        while parent_id and parent_id not in seen:
            seen.add(parent_id)
            spent += await uow.tool_calls.count_for_run(parent_id)
            parent = await uow.runs.get(parent_id)
            parent_id = getattr(parent, "recovery_of_run_id", None) if parent else None
        return spent

    async def _phase_of(self, context: ToolContext, tool_name: str) -> str:
        """The phase a call is recorded under. A second answer submission in
        the answering phase is its hard correction."""
        if tool_name == ANSWER_TOOL_NAME and context.phase in ("investigator",
                                                               "workflow_synthesis"):
            async with self._db.unit_of_work() as uow:
                submitted = await uow.tool_calls.count_for_run_and_tool(
                    context.run_id, ANSWER_TOOL_NAME
                )
            if submitted:
                return "hard_correction"
        return context.phase

    async def _record_invalid(self, context: ToolContext, tool_name: str,
                              arguments_hash: str,
                              schema_errors: list[dict[str, str]] | None = None,
                              ) -> dict[str, Any] | None:
        """Record an invalid call. Past the run's invalid-call cap the call is
        refused for the cap instead -- returned as the denial envelope -- so a
        model told its arguments are wrong cannot keep spending free calls.
        The submissions are never capped this way: the run can still answer."""
        phase = context.phase or None
        cap = run_budget_preset()[1].get("max_invalid_calls")
        async with self._db.unit_of_work() as uow:
            over = (
                cap is not None and tool_name not in _SUBMISSION_TOOLS
                and await uow.tool_calls.count_denied_for_run(context.run_id) >= cap
            )
            code = "tool_denied" if over else "invalid_request"
            failed_payload: dict[str, Any] = {"tool_name": tool_name, "error_code": code}
            if schema_errors:
                failed_payload["schema_errors"] = schema_errors
            await uow.tool_calls.record_denied(
                call_id=context.call_id, session_id=context.session_id,
                run_id=context.run_id, tool_name=tool_name, arguments_sha256=arguments_hash,
                error_code=code, now=_now(), phase=phase,
            )
            uow.emit(
                session_id=context.session_id, type=EventType.TOOL_FAILED,
                entity_type="tool_call", entity_id=context.call_id, run_id=context.run_id,
                payload=failed_payload,
            )
            await uow.commit()
        if not over:
            return None
        return envelope.failed(
            call_id=context.call_id, tool_name=tool_name, code="tool_denied",
            message=f"this run has made {cap} invalid or refused tool calls; no further call "
                    "is admitted. Submit the answer you have.",
            details={"reason": "invalid_call_budget"},
        )

    def _budget(self, context: ToolContext, hard_timeout_s: float) -> float:
        remaining = (context.deadline_at - _now()).total_seconds()
        return max(0.1, min(hard_timeout_s, remaining))

    # --- bookkeeping -------------------------------------------------------

    async def _observe_decision_state(
        self, context: ToolContext, tool_name: str, *, status: str,
        observation_ids: tuple[str, ...] = (), error_code: str | None = None,
        found_evidence_ids: tuple[str, ...] = (),
    ) -> None:
        """Advance the run's DecisionSupportStateV1 (TAB-Suite Wave 2).

        Only decision_support runs keep one. Recorded after the tool call's own
        commit and never raised: the state observes the run, it cannot fail it.
        """
        # The reviewer's turn (W9-12) is not the answering agent's work, so
        # it does not count in the run's usage.
        if context.intent != Intent.DECISION_SUPPORT.value or context.profile == "claim_review":
            return
        from ..application.investigation import decision_state_service
        from ..domain import decision_state as ds

        await decision_state_service.advance(
            self._db, context.run_id,
            lambda state: ds.apply_tool_result(
                state, tool_name=tool_name, status=status,
                observation_ids=observation_ids, error_code=error_code,
                found_evidence_ids=found_evidence_ids,
            ),
        )

    async def _record_finish(
        self, context: ToolContext, tool_name: str, observation_ids: tuple[str, ...], duration_ms: int
    ) -> None:
        async with self._db.unit_of_work() as uow:
            await uow.tool_calls.finish(
                context.call_id, status="completed", error_code=None,
                observation_ids=list(observation_ids), duration_ms=duration_ms, now=_now(),
            )
            uow.emit(
                session_id=context.session_id, type=EventType.TOOL_COMPLETED,
                entity_type="tool_call", entity_id=context.call_id, run_id=context.run_id,
                payload={
                    "tool_name": tool_name, "observation_ids": list(observation_ids),
                    "duration_ms": duration_ms,
                },
            )
            uow.emit(
                session_id=context.session_id, type=EventType.ACTIVITY_COMPLETED,
                entity_type="activity", entity_id=context.call_id, run_id=context.run_id,
                payload=activity_for_tool(tool_name, status="completed", intent=context.intent),
            )
            await uow.commit()

    async def _finish_error(
        self,
        context: ToolContext,
        tool_name: str,
        started: float,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        details: dict[str, Any] | None = None,
        retry_after_ms: int | None = None,
    ) -> dict[str, Any]:
        duration_ms = int((time.perf_counter() - started) * 1000)
        async with self._db.unit_of_work() as uow:
            await uow.tool_calls.finish(
                context.call_id, status="error", error_code=code, observation_ids=[],
                duration_ms=duration_ms, now=_now(),
            )
            uow.emit(
                session_id=context.session_id, type=EventType.TOOL_FAILED,
                entity_type="tool_call", entity_id=context.call_id, run_id=context.run_id,
                # The message the model was shown, so a refused call can be
                # diagnosed after the runtime session is gone (live e2e,
                # 2026-09-26: four invalid_request case updates, no trace why).
                payload={"tool_name": tool_name, "error_code": code, "message": message[:600]},
            )
            uow.emit(
                session_id=context.session_id, type=EventType.ACTIVITY_FAILED,
                entity_type="activity", entity_id=context.call_id, run_id=context.run_id,
                payload=activity_for_tool(tool_name, status="failed", intent=context.intent),
            )
            await uow.commit()
        await self._observe_decision_state(context, tool_name, status="error", error_code=code)
        return envelope.failed(
            call_id=context.call_id, tool_name=tool_name, code=code, message=message,
            retryable=retryable, details=details, retry_after_ms=retry_after_ms,
            duration_ms=duration_ms,
        )


def _schema_errors(exc: ValidationError, limit: int = 8) -> list[dict[str, str]]:
    """Where a call's arguments broke the schema, and how -- never the values.

    Recorded on the failure event because a live run (2026-10-29, arm E) had
    17 answer submissions refused at the schema and no record of why: the
    model is told, and nobody reading the run afterwards could be.
    """
    return [
        {"loc": ".".join(str(part) for part in error.get("loc", ())), "type": error.get("type", "")}
        for error in exc.errors(include_input=False)[:limit]
    ]


#: How much of a call's arguments the chat's live log shows.
ARGUMENTS_PREVIEW_CHARS = 240


def _arguments_preview(arguments: dict[str, Any]) -> str | None:
    """A one-line, bounded rendering of what the model asked for.

    For the live log only: the full arguments are hashed for the audit and are
    the model's own request, never a credential (those are server-injected and
    never pass through here).
    """
    if not arguments:
        return None
    try:
        text = json.dumps(arguments, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return None
    if len(text) > ARGUMENTS_PREVIEW_CHARS:
        text = text[: ARGUMENTS_PREVIEW_CHARS - 1] + "…"
    return text
