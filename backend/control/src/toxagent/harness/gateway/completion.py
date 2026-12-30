"""After dispatch: consuming runtime events, recording usage, committing the turn, cleaning up."""
from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Awaitable, Callable

from ...application.investigation import decision_state_service, literature
from ...application.runs.scheduler import RunContext
from ...application.runs.spend import day_of
from ...application.runs.transitions import advance
from ...domain import decision_state
from ...domain.errors import (
    AiCredentialRejected,
    Conflict,
    DeadlineExceeded,
    ModelNotSupported,
    ProviderRateLimited,
    RunBudgetExhausted,
    RuntimeProtocolError,
    RuntimeUnavailable,
)
from ...domain.events import EventType
from ...domain.message import Message, PartType, Role
from ...domain.run import Intent, RunStatus
from ...domain.runtime import BindingStatus, RuntimeBinding
from ...domain.usage import RuntimeUsageEvent
from ..provider import (
    RuntimeEvent,
    RuntimeEventType,
    RuntimeSession,
)
from ..usage_normalizer import RuntimeUsageNormalizer
from ._common import _DIAGNOSTIC_DELTA_PREVIEW_CHARS, _now, log

_TERMINAL_EVENTS = frozenset({
    RuntimeEventType.TURN_IDLE, RuntimeEventType.TURN_FAILED, RuntimeEventType.SESSION_LOST,
})
#: A reasoning part is mirrored at most this often while it streams, and
#: once more when it ends: a live log, not a row per token.
REASONING_EMIT_INTERVAL_S = 1.0
#: The tail of a reasoning part kept in an event. A part longer than this is
#: shown from its end, which is the part a reader watching it needs.
REASONING_MAX_CHARS = 6000


def _turn_failure(payload: dict) -> Exception:
    """The typed failure for a turn the runtime reported as failed.

    ``payload["error"]`` is ``model_errors.ModelFailure`` as a dict. A provider
    that says something specific is believed: each kind a user or operator can
    act on has its own code and keeps the provider's sentence. Anything else
    stays ``runtime_protocol_error`` with the runtime's own payload.
    """
    error = payload.get("error")
    if not isinstance(error, dict):
        return RuntimeProtocolError("the runtime turn failed", **payload)
    kind, message = error.get("kind"), str(error.get("message") or "the model turn failed")
    status = error.get("status_code")
    if kind == "model_not_supported":
        return ModelNotSupported(message, provider_status=status)
    if kind == "credential_rejected":
        return AiCredentialRejected(message, provider_status=status)
    if kind == "rate_limited":
        return ProviderRateLimited(message, provider_status=status)
    if kind == "provider_unavailable":
        return RuntimeUnavailable(message, provider_status=status)
    if kind == "budget_exhausted":
        return RunBudgetExhausted(message)
    return RuntimeProtocolError("the runtime turn failed", **payload)


class CompletionMixin:
    """Consuming a turn's events and committing its outcome."""

    async def _persist_started_run(self, context: RunContext, binding: RuntimeBinding) -> None:
        async with self._db.unit_of_work() as uow:
            current = await uow.runs.get(context.run_id)
            if current is None or current.session_id != context.session_id or current.is_terminal:
                raise RuntimeProtocolError("the run changed before runtime binding could be stored")
            await uow.runtime_bindings.add(binding)
            if current.status is RunStatus.RUNNING:
                # An orchestrated build started its run before any runtime was
                # involved: the deterministic stages are work too. Attach the
                # binding without pretending the run started a second time —
                # and attach it, because recovery after a lost runtime is only
                # permitted for a run that demonstrably had one.
                from dataclasses import replace
                await uow.runs.update(
                    replace(
                        current, runtime_binding_id=binding.id, version=current.version + 1
                    ),
                    expected_version=current.version,
                )
                await uow.commit()
                return
            await advance(
                uow,
                current,
                RunStatus.RUNNING,
                runtime_binding_id=binding.id,
                payload={"runtime": binding.manifest()},
            )
            await uow.commit()

    async def _consume_events(
        self,
        runtime_session: RuntimeSession,
        context: RunContext,
        binding: RuntimeBinding,
        deadline: datetime,
        has_product: Callable[[RunContext], Awaitable[bool]] | None = None,
    ) -> bool:
        """Wait for a normalized terminal event; return whether the binding was lost.

        Tool lifecycle is already persisted by ToolRunner.  MESSAGE_DELTA is
        deliberately not mirrored into product state — persisting it before
        ``submit_grounded_answer`` would let an ungrounded number survive in
        the transcript even when the validator correctly refuses the final
        candidate. A short, bounded tail of it is kept in memory only for the
        diagnostic log below; it is never written to the database or exposed
        over the API.
        """
        has_product = has_product or self._has_answer
        stream = self._provider.events(runtime_session, after=None)
        # One normalizer per runtime session. It is the fast path only: the
        # partial unique index on (runtime_binding_id, source_event_id) is what
        # holds when a worker is replaced mid-run and the replacement re-reads
        # the stream from the beginning.
        normalizer = RuntimeUsageNormalizer(
            runtime_session.runtime_session_id, provider=self._provider.kind
        )
        lost = False
        delta_tail = ""
        reasoning = _ReasoningMirror()
        while True:
            remaining = (deadline - _now()).total_seconds()
            if remaining <= 0:
                if await has_product(context):
                    return lost
                raise DeadlineExceeded("the runtime turn exceeded its deadline")
            try:
                event = await asyncio.wait_for(anext(stream), timeout=remaining)
            except asyncio.TimeoutError:
                # `remaining` bounds this one wait, not the whole turn — the
                # deadline itself is re-checked at the top of the loop, which
                # is where DeadlineExceeded actually gets raised. Found live
                # (2026-09-05): letting this propagate raw meant the run
                # scheduler's catch-all logged a turn that simply ran out of
                # time as failure_code "internal_error" instead of the typed
                # "deadline_exceeded" this exact case exists for.
                continue
            except StopAsyncIteration:
                if await has_product(context):
                    return lost
                raise RuntimeProtocolError(  # noqa: B904 - the stream end is the cause
                    "the runtime event stream ended without a final answer"
                )

            if event.type is RuntimeEventType.REASONING_DELTA:
                pending = reasoning.accept(event.payload)
                if pending is not None:
                    await self._emit_reasoning(context, pending)
                continue
            if event.type in _TERMINAL_EVENTS:
                # Whatever reasoning was held back by the throttle is still
                # what the model thought; flush it before the turn ends.
                for pending in reasoning.flush():
                    await self._emit_reasoning(context, pending)
            if event.type is RuntimeEventType.MESSAGE_DELTA:
                delta_tail = (delta_tail + str(event.payload.get("text", "")))[
                    -_DIAGNOSTIC_DELTA_PREVIEW_CHARS:
                ]
                continue
            if event.type is RuntimeEventType.USAGE_REPORTED:
                await self._record_usage_event(context, binding, event, normalizer)
                continue
            if event.type is RuntimeEventType.TURN_IDLE:
                if delta_tail and not await has_product(context):
                    log.warning(
                        "run %s reached TURN_IDLE with no submit_grounded_answer call; "
                        "last %d chars the runtime wrote instead: %r",
                        context.run_id, len(delta_tail), delta_tail,
                    )
                return lost
            if event.type is RuntimeEventType.SESSION_LOST:
                lost = True
                # A persisted, validated answer is sufficient product state.
                # Do not turn it into a failed report merely because the
                # provider died after the authoritative tool call completed.
                if await has_product(context):
                    return lost
                raise RuntimeUnavailable("the runtime session was lost", **event.payload)
            if event.type is RuntimeEventType.TURN_FAILED:
                if await has_product(context):
                    return lost
                raise _turn_failure(event.payload)

    async def _emit_trace(self, context: RunContext, kind: str, payload: dict) -> None:
        """One line of the run's live log (``agent.trace``): never state."""
        try:
            async with self._db.unit_of_work() as uow:
                uow.emit(
                    session_id=context.session_id,
                    type=EventType.AGENT_TRACE,
                    entity_type="trace",
                    entity_id=context.run_id,
                    run_id=context.run_id,
                    payload={"kind": kind, **payload},
                )
                await uow.commit()
        except Exception:  # noqa: BLE001 - a log line, not product state
            log.warning("could not record a %s trace for run %s", kind, context.run_id,
                        exc_info=True)

    async def _emit_reasoning(self, context: RunContext, payload: dict) -> None:
        """Mirror a reasoning part into the session's event log.

        Unlike MESSAGE_DELTA (see ``_consume_events``) this is safe to keep:
        it is a separate event type the UI shows only as the model's thinking,
        never as an answer, and no validator or projection reads it. A failure
        here must never fail the turn it describes.
        """
        try:
            async with self._db.unit_of_work() as uow:
                uow.emit(
                    session_id=context.session_id,
                    type=EventType.AGENT_REASONING,
                    entity_type="reasoning",
                    entity_id=str(payload["part_id"])[:120],
                    run_id=context.run_id,
                    payload=payload,
                )
                await uow.commit()
        except Exception:  # noqa: BLE001 - a log line, not product state
            log.warning("could not record reasoning for run %s", context.run_id, exc_info=True)

    async def _record_usage_event(
        self,
        context: RunContext,
        binding: RuntimeBinding,
        event: RuntimeEvent,
        normalizer: "RuntimeUsageNormalizer | None" = None,
    ) -> None:
        """Persist a report as a fact, without inventing a total.

        A zero is faithfully retained; an absent/malformed field is ``None``.
        With normalization on, a report that restates a total already held
        establishes no new fact, and nothing is written or emitted — which is
        the difference between 21 rows and the 7 the audit's Q&A run actually
        measured (P1-1). Providers disagree on whether a later report is a
        delta or a cumulative snapshot, so the row says which this one is
        rather than leaving a reader to assume.
        """
        normalized = None
        if normalizer is not None:
            normalized = normalizer.accept(event.payload)
            if normalized is None:
                return
        usage = RuntimeUsageEvent.from_provider_payload(
            session_id=context.session_id,
            run_id=context.run_id,
            runtime_binding_id=binding.id,
            provider_id=binding.provider_id,
            model_id=binding.model_id,
            payload=event.payload,
            reported_at=event.occurred_at,
            source_event_id=normalized.source_event_id if normalized else None,
            source_event_type=normalized.source_event_type if normalized else None,
            provider_message_id=normalized.provider_message_id if normalized else None,
            provider_step_id=normalized.provider_step_id if normalized else None,
            semantics=normalized.semantics.value if normalized else "unknown",
            is_normalized=normalized is not None,
            raw_payload_hash=normalized.raw_payload_hash if normalized else None,
        )
        async with self._db.unit_of_work() as uow:
            await uow.runtime_usage.add(usage)
            if usage.total_tokens:
                # In the same transaction as the row, so the day's ledger and
                # the audit cannot disagree about what was spent.
                await uow.spend.add_tokens(
                    context.actor.subject_id, day_of(event.occurred_at), usage.total_tokens
                )
            uow.emit(
                session_id=context.session_id,
                type=EventType.RUNTIME_USAGE_REPORTED,
                entity_type="runtime_usage",
                entity_id=usage.id,
                run_id=context.run_id,
                payload={
                    "usage_event_id": usage.id,
                    "provider_id": usage.provider_id,
                    "model_id": usage.model_id,
                },
            )
            await uow.commit()

    async def _has_answer(self, context: RunContext) -> bool:
        async with self._db.unit_of_work() as uow:
            return await uow.answers.get_for_run(context.run_id) is not None

    async def _commit_answer_and_complete(self, context: RunContext) -> None:
        async with self._db.unit_of_work() as uow:
            run = await uow.runs.get(context.run_id)
            if run is None:
                raise RuntimeProtocolError("the runtime run disappeared before completion")
            answer = await uow.answers.get_for_run(context.run_id)
            if answer is None:
                raise RuntimeProtocolError(
                    "the runtime reached a terminal event without submit_grounded_answer"
                )
            if run.status is not RunStatus.RUNNING:
                raise RuntimeProtocolError(
                    "the run changed before its accepted answer could be committed",
                    status=run.status.value,
                )
            result = await uow.run_results.get(context.run_id)
            if result is not None and not result.published:
                # #47: nothing the review did not clear reaches the message.
                # The reader is told what the server could confirm, what is
                # still open and why -- never the candidate's prose, which
                # stays in the audit view.
                session = await uow.sessions.get_unscoped(context.session_id)
                language = session.preferred_language.value if session is not None else "en"
                # The reader of a text transcript and the reader of answer_ref
                # must get the same coverage report, never the rejected draft.
                text = (answer.answer_markdown if answer.is_fallback and result.detail.get("research")
                        else incomplete_result_text(result, language))
                parts = [(PartType.TEXT, {"text": text})]
                if result.public_answer_id:
                    parts.append((PartType.ANSWER_REF, {"answer_id": result.public_answer_id}))
            else:
                parts = [
                    (PartType.TEXT, {"text": answer.answer_markdown}),
                    (PartType.ANSWER_REF, {"answer_id": answer.id}),
                ]
            if result is not None:
                parts.append((PartType.RESULT_REF, {
                    "run_id": context.run_id, "disposition": result.disposition.value,
                    "review_status": result.review_status.value,
                }))
            if context.intent is Intent.DECISION_SUPPORT:
                # Stored before the run completes (_commit_with_case), so it
                # exists here for every completed case run.
                dossier = await uow.scientific_cases.get_dossier(
                    context.run_id, session_id=context.session_id
                )
                if dossier is not None:
                    parts.append((PartType.DOSSIER_REF, {
                        "case_id": dossier["case_id"], "run_id": context.run_id,
                        "case_revision": dossier.get("case_revision"),
                    }))
            sequence = await uow.messages.next_sequence(context.session_id)
            reply = Message.create(
                context.session_id,
                Role.ASSISTANT,
                sequence,
                now=_now(),
                parts=tuple(parts),
            )
            await uow.messages.add(reply)
            uow.emit(
                session_id=context.session_id,
                type=EventType.MESSAGE_CREATED,
                entity_type="message",
                entity_id=reply.id,
                run_id=context.run_id,
                payload={"role": "assistant",
                         "answer_id": (result.public_answer_id if result is not None
                                       else answer.id)},
            )
            if context.intent is Intent.DECISION_SUPPORT:
                # In the transaction that completes the run, so a client that
                # sees it completed also sees why it stopped. Finalized after
                # the commit instead, a poll landing in between read a
                # completed run with no stop reason. The post-run finalize is
                # idempotent and still covers every other way a run ends.
                try:
                    await decision_state_service.advance_in(
                        uow, context.run_id,
                        lambda state: decision_state.finalize(state, run_status="completed"),
                    )
                except Conflict:
                    log.warning("decision state changed during completion; finalized after",
                                extra={"run_id": context.run_id})
            await advance(
                uow,
                run,
                RunStatus.COMPLETED,
                payload={
                    "answer_id": result.public_answer_id if result is not None else answer.id,
                    "is_fallback": answer.is_fallback,
                    **({"disposition": result.disposition.value} if result is not None else {}),
                },
            )
            await uow.commit()

    async def _close_quietly(self, runtime_session: RuntimeSession) -> bool:
        try:
            return (await self._provider.close(runtime_session)).closed
        except Exception:  # noqa: BLE001 - status below records that the state is unknown
            return False

    async def _cancel_quietly(self, runtime_session: RuntimeSession, receipt) -> None:
        try:
            await self._provider.cancel(runtime_session, receipt)
        except Exception:  # noqa: BLE001 - scheduler records the exact terminal state
            return

    async def _set_binding_status_quietly(self, binding_id: str, status: BindingStatus) -> None:
        try:
            async with self._db.unit_of_work() as uow:
                await uow.runtime_bindings.set_status(binding_id, status.value, now=_now())
                await uow.commit()
        except Exception:
            # The worker will already have written a typed run failure if this
            # operation was reached on an error path.  Do not replace it with
            # a secondary persistence exception that says less.
            return

    async def _mark_potentially_billed_quietly(self, run_id: str) -> None:
        """Read-then-write, deliberately separate from the terminal
        ``advance()`` call the scheduler makes right after this (plan section
        6.6 / remaining-plan W2-12/15): this runs from ``execute()``'s own
        ``finally``, before the exception that triggered it has even reached
        the scheduler's exception handler, and a terminal transition is not
        this method's job. ``Run.mark_potentially_billed`` bumps version, so
        the scheduler's own fresh ``uow.runs.get()`` immediately afterward
        sees it and its transition preserves the flag (nothing in
        ``advance()``/``transition()`` touches it)."""
        try:
            async with self._db.unit_of_work() as uow:
                run = await uow.runs.get(run_id)
                if run is None:
                    return
                await uow.runs.update(run.mark_potentially_billed(), expected_version=run.version)
                await uow.commit()
        except Exception:
            # Best-effort audit enrichment; never let it mask the real
            # terminal failure the scheduler is about to record.
            return


_INCOMPLETE = {
    "en": {
        "head": "The answer could not be released: {reason}.",
        "facts": "What the server confirmed from the run's artifacts:",
        "unresolved": "{n} claim(s) were not supported by their sources and are not shown.",
        "needed": "To go further, the following is needed: {needed}.",
        "audit": "The draft and its review are kept in the run's audit view.",
        "no_reason": "it was not cleared",
    },
    "vi": {
        "head": "Câu trả lời chưa được công bố: {reason}.",
        "facts": "Những gì máy chủ xác nhận được từ dữ liệu của lượt này:",
        "unresolved": "{n} nhận định chưa được nguồn của chúng ủng hộ nên không hiển thị.",
        "needed": "Để đi tiếp cần có: {needed}.",
        "audit": "Bản nháp và kết quả rà soát được giữ trong phần kiểm toán của lượt này.",
        "no_reason": "chưa vượt qua bước kiểm tra",
    },
}


def incomplete_result_text(result, language: str = "en") -> str:
    """What a reader is shown when the answer was not published (#47).

    The facts are listed by the server's own label for each field and the value
    the server read. A claim's sentence is never copied: it is what the model
    said *about* the value, and that is the part a review may have refused.
    """
    from ...validation.public_facts import field_label

    words = _INCOMPLETE.get(language, _INCOMPLETE["en"])
    detail = result.detail or {}
    status = getattr(getattr(result, "review_status", None), "value", None)
    reason = str(detail.get("reason") or words["no_reason"])
    if language == "vi":
        reason = {
            "blocked": "vẫn còn nhận định chưa được nguồn trích dẫn hỗ trợ đầy đủ",
            "incomplete": "chỉ kiểm chứng được một phần các nhận định",
            "not_completed": "bước kiểm chứng chưa hoàn tất",
            "not_applicable": "chỉ có dữ kiện được hệ thống xác nhận",
        }.get(status, words["no_reason"])
    lines = [words["head"].format(reason=reason)]
    if detail.get("research"):
        lines.append(literature.coverage_message(detail["research"], language))
    facts = [f for f in detail.get("confirmed_facts") or [] if f.get("field_path") and f.get("value")]
    if facts:
        lines.append(words["facts"])
        lines += [f"- {field_label(str(f['field_path']), language)}: {f['value']}" for f in facts]
    unresolved = detail.get("unresolved_claim_ids") or []
    if unresolved:
        lines.append(words["unresolved"].format(n=len(unresolved)))
    needed = detail.get("needed_inputs") or []
    if needed:
        lines.append(words["needed"].format(needed="; ".join(needed)))
    lines.append(words["audit"])
    return "\n".join(lines)


class _ReasoningMirror:
    """Which reasoning updates are worth an event: the first, then at most one
    per ``REASONING_EMIT_INTERVAL_S`` per part, and the final one."""

    def __init__(self, *, clock: Callable[[], float] | None = None) -> None:
        import time

        self._clock = clock or time.monotonic
        self._last_emit: dict[str, float] = {}
        self._held: dict[str, dict] = {}
        self._done: set[str] = set()

    @staticmethod
    def _shape(payload: dict) -> dict | None:
        part_id = payload.get("part_id")
        if not isinstance(part_id, str) or not part_id:
            return None
        text = str(payload.get("text") or "")
        truncated = len(text) > REASONING_MAX_CHARS
        return {
            "part_id": part_id,
            "text": text[-REASONING_MAX_CHARS:],
            "truncated": truncated,
            "chars": len(text),
            "done": bool(payload.get("done")),
        }

    def accept(self, payload: dict) -> dict | None:
        shaped = self._shape(payload)
        if shaped is None or shaped["part_id"] in self._done:
            return None
        part_id = shaped["part_id"]
        now = self._clock()
        last = self._last_emit.get(part_id)
        if shaped["done"] or last is None or now - last >= REASONING_EMIT_INTERVAL_S:
            self._last_emit[part_id] = now
            self._held.pop(part_id, None)
            if shaped["done"]:
                self._done.add(part_id)
            return shaped
        self._held[part_id] = shaped
        return None

    def flush(self) -> list[dict]:
        held = [{**item, "done": True} for item in self._held.values()]
        self._done.update(self._held)
        self._held.clear()
        return held
