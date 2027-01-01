"""Admission: from a client message to a queued run (plan sections 6.2, 7).

Admission control happens before anything expensive: size caps, ownership,
idempotency, the concurrency cap, and routing. A request that the router cannot
resolve produces a clarification message and a completed run — not a queued one
that later fails — because a clarification is an answer, not an error.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping

from ...domain.attachment import Attachment, RetentionClass
from ...domain import figure_spec
from ...domain.ids import ANSWER_FIGURE, new_id
from ...domain.errors import (
    AnalysisNotFound,
    AttachmentUnavailable,
    Conflict,
    InvalidRequest,
    SessionNotFound,
)
from ...domain.events import EventType
from ...domain.message import Message, PartType, Role
from ...domain.run import Intent, Lane, Run, RunStatus
from ...domain.session import Session, TitleSource
from ...domain.subject import SubjectKind
from ...persistence.object_store import ObjectStore
from ...platform.config import PolicySettings, SpendSettings
from ..capabilities import CONVERSATIONAL, CapabilityResolver
from ..policy import Actor
from ..runs.scheduler import RunContext, RunScheduler
from ..runs.spend import reserve_agent_run
from ..runs.transitions import advance
from . import research_scope
from .clarification_text import say
from .figure_commands import (
    figure_edit_part,
    latest_answer_id,
    parse_figure_command,
    reply_text,
)
from .figures import add_figure, remove_figure
from .lookup import answer_for as lookup_answer_for
from .lookup import endpoints_of, names_are_known, parse_lookup, prediction_of
from .intent_router import Clarification, Route, RouteRequest, clarify_subject, route
from .subject_resolution import SubjectChoice, SubjectRequest, bind_subject, choose_subject


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _deterministic_title(submission: "MessageSubmission", language: str = "en") -> str | None:
    """A useful title immediately, without waiting for a model or an analysis.

    This intentionally uses only the durable first-message input. A later model
    refinement may improve it, but it must compare-and-set and never overwrite
    a manual title. The wording follows the session's language.
    """
    vi = language == "vi"
    if submission.batch_smiles:
        count = len(submission.batch_smiles)
        if vi:
            return f"Phân tích batch · {count} phân tử"
        return f"Batch analysis · {count} {'molecule' if count == 1 else 'molecules'}"
    if submission.image_mime_type:
        return "Phân tích cấu trúc từ ảnh" if vi else "Analysis from image"
    if submission.smiles:
        endpoints = " + ".join(endpoint.upper() if endpoint == "herg" else endpoint.title() for endpoint in (submission.endpoints or ("herg", "tox21")))
        short_smiles = " ".join(submission.smiles.split())[:36]
        return f"Phân tích {endpoints} · {short_smiles}" if vi else f"{endpoints} analysis · {short_smiles}"
    text = " ".join(submission.text.split())
    return text[:80] if text else None


#: One `capability_unavailable` answer per gated intent. Keyed by `Intent`
#: rather than inlined at each call site, so a new gated capability adds one
#: entry here instead of another branch in `_answer_without_a_runtime`.
#: The intents a deployment can lack the means to answer. I02: this was
#: ungated for the intents it replaces (report_qa, attribution): a
#: predictor-only stack accepted them, created a run, and failed it inside the
#: scheduler. The notice itself is written in ``clarification_text`` in the
#: session's language (``capability_unavailable.<intent>``).
_CAPABILITY_UNAVAILABLE_INTENTS: frozenset[Intent] = frozenset(
    {Intent.DECISION_SUPPORT, Intent.STRUCTURE_RECOGNITION, Intent.BUILD_REPORT}
)


def _capability_notice(intent: Intent) -> str:
    """Which notice an unavailable ``intent`` gets; anything else gets the agent's."""
    return intent.value if intent in _CAPABILITY_UNAVAILABLE_INTENTS else Intent.DECISION_SUPPORT.value


@dataclass(frozen=True)
class MessageSubmission:
    text: str = ""
    client_message_id: str | None = None
    intent_hint: str = "auto"
    smiles: str | None = None
    batch_smiles: tuple[str, ...] = ()
    endpoints: tuple[str, ...] | None = None
    model_selection: Mapping[str, str] | None = None
    threshold_overrides: Mapping[str, Any] | None = None
    include_attribution: bool = False
    explanation_mode: str = "on_demand"
    explanation_targets: tuple[tuple[str, str | None], ...] = ()
    analysis_id: str | None = None
    #: #44 (flag subject_binding_v1): the subject the client selected, by
    #: reference only -- ``{"kind": "activity_screening", "screening_id": ...}``
    #: or ``{"kind": "analysis", "analysis_id": ...}``.
    subject_ref: Mapping[str, Any] | None = None
    #: Set by the API layer, which decodes and size-checks the upload before
    #: this dataclass is built. `SubmitMessage.execute` persists these bytes
    #: to the object store (remaining-plan W4-07) and hands the run only an
    #: `attachment_id` — they never ride `RunContext` in memory. Only
    #: `image_mime_type`/`image_size_bytes` end up in the stored `image_ref`
    #: message part; the bytes themselves are addressed by the attachment
    #: row, never inlined into product state a client reads back.
    image_mime_type: str | None = None
    image_size_bytes: int = 0
    image_bytes: bytes | None = None
    report_language: str = "en"
    report_audience: str = "technical_r_and_d"
    include_external_evidence: bool = True
    report_output_formats: tuple[str, ...] = ("markdown", "html")


@dataclass(frozen=True)
class Accepted:
    message_id: str
    run_id: str
    run_status: RunStatus
    selected_intent: Intent
    lane: Lane
    events_url: str
    clarification: Clarification | None = None
    duplicate_of: str | None = None

    def to_dict(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            "message_id": self.message_id,
            "run_id": self.run_id,
            "run_status": self.run_status.value,
            "selected_intent": self.selected_intent.value,
            "lane": self.lane.value,
            "events_url": self.events_url,
        }
        if self.clarification is not None:
            body["clarification"] = self.clarification.to_dict()
        if self.duplicate_of is not None:
            body["duplicate_of_message_id"] = self.duplicate_of
        return body


@dataclass(frozen=True)
class _Routed:
    """What admission decided about a message, before anything is written for it."""

    choice: SubjectChoice
    route_request: RouteRequest
    decision: Route
    #: The sequence number the user's message will take.
    sequence: int
    #: A stored-field lookup the server can answer itself, or ``None``.
    lookup: Any | None
    #: A figure command the server can apply itself, or ``None``.
    command: Any | None
    capability_unavailable: bool

    @property
    def spends_a_model_run(self) -> bool:
        """Whether this request will call a model, and so counts against the day."""
        return (
            self.decision.intent in CONVERSATIONAL and not self.capability_unavailable
            and self.lookup is None and self.command is None
        )


class SubmitMessage:
    def __init__(
        self,
        database,
        settings: PolicySettings,
        scheduler: RunScheduler,
        *,
        capabilities: CapabilityResolver | None = None,
        evidence_research_available: bool = False,
        structure_recognition_available: bool = False,
        object_store: ObjectStore | None = None,
        runtime_settings=None,
        activity_replay_getter=None,
        spend: SpendSettings | None = None,
    ) -> None:
        self._db = database
        #: Daily caps on the workspace's model key (ADR 0015).
        self._spend = spend or SpendSettings()
        # #50: the deployment's pinned replay file, read through a getter
        # because the app loads it after this object exists. A message may
        # name a frozen analysis it holds as its subject.
        self._activity_replay_getter = activity_replay_getter or (lambda: None)
        self._settings = settings
        #: Only read to state the run's EffectiveRunBudgetV1 (step caps, turn
        #: deadlines); None falls back to the defaults the gateway would use.
        self._runtime_settings = runtime_settings
        self._scheduler = scheduler
        # I02: the shared resolver. The two booleans below remain for tests
        # that construct this directly with no deployment around them; when a
        # resolver is present it decides, because it is the only thing that
        # also knows whether a *handler* exists. Gating on "a research
        # provider object exists" admitted requests into a scheduler with
        # nothing registered, which created a run and then failed it.
        self._capabilities = capabilities
        # Only ever needed when an image is actually about to be queued for a
        # real STRUCTURE_RECOGNITION run (never in the capability_unavailable
        # branch below — nothing would ever read it back) — but the object
        # store must exist whenever OCR itself is configured, so this is
        # asserted at construction, not discovered as a crash mid-request.
        if structure_recognition_available and object_store is None:
            raise ValueError(
                "structure_recognition_available requires an object_store to persist uploads into"
            )
        self._object_store = object_store
        # A deployment with no research provider configured (plan Phase 5;
        # ``TOXAGENT_RESEARCH_PROVIDER=""``) must say so deterministically
        # instead of dispatching a runtime turn a model has no tool to
        # actually fulfil it with.
        self._evidence_research_available = evidence_research_available
        # Same shape as evidence_research: a deployment with no OCR service
        # configured (TOXAGENT_OCR_URL unset — see config.OcrSettings and
        # api/app.py) must say so deterministically rather than queuing a run
        # whose registered handler doesn't exist.
        self._structure_recognition_available = structure_recognition_available

    async def execute(
        self, *, actor: Actor, session_id: str, submission: MessageSubmission
    ) -> Accepted:
        """Admit one message: decide what it is, write what it needs, hand the run over.

        One transaction writes everything -- the message, the run, its subject
        binding, its configuration record and its job -- and the run reaches the
        scheduler only after that transaction has committed. A message that can be
        answered here (a clarification, a refusal, a stored-field lookup, a figure
        command) is answered in the same transaction and never reaches a worker.
        The order of the writes below is the order of the events they emit.
        """
        self._validate_envelope(submission)

        async with self._db.unit_of_work() as uow:
            session = await self._admit_session(uow, actor, session_id)

            # The user may override predictor bindings for one submitted run,
            # but an omitted binding always comes from durable session settings.
            # This is read before run creation and copied into an immutable run
            # snapshot below; historical runs never query settings again.
            saved_settings = await uow.session_settings.get(session_id)
            resolved_model_selection = {
                **dict(saved_settings.get("predictor_bindings") or {}),
                **dict(submission.model_selection or {}),
            }
            ai_model_id = saved_settings.get("ai_model_id")

            if submission.client_message_id:
                existing = await uow.messages.find_by_client_id(
                    session_id, submission.client_message_id
                )
                if existing is not None:
                    return await self._replay(uow, session, existing)

            if submission.analysis_id:
                target = await uow.analyses.get(submission.analysis_id, session_id=session_id)
                if target is None:
                    raise AnalysisNotFound(
                        "no such analysis in this session", analysis_id=submission.analysis_id
                    )

            await self._enforce_concurrency(uow, session_id)

            routed = await self._route(uow, session, submission)

            # A run that will call a model is counted against the day before
            # anything is written; a replayed request returned above and is
            # not counted twice.
            if routed.spends_a_model_run:
                await reserve_agent_run(
                    uow, owner_id=actor.subject_id, caps=self._spend, now=_now()
                )

            attachment_id = await self._store_upload(uow, actor, session_id, submission, routed)
            message, session = await self._record_user_message(
                uow, session, submission, routed.sequence, attachment_id
            )
            run, binding = await self._create_run(
                uow, session, message, routed,
                ai_model_id=ai_model_id, predictor_bindings=resolved_model_selection,
            )

            answered = await self._answer_in_place(uow, session, message, run, routed)
            if answered is not None:
                await uow.commit()
                return answered

            context = self._run_context(
                actor, session, submission, run, routed, binding,
                attachment_id=attachment_id, model_selection=resolved_model_selection,
                ai_model_id=ai_model_id,
            )
            if binding is not None:
                uow.emit(
                    session_id=session_id, type=EventType.RUN_SUBJECT_BOUND, entity_type="run",
                    entity_id=run.id, run_id=run.id,
                    payload={
                        "kind": binding.kind.value, "subject_ref": dict(binding.subject_ref),
                        "binding_sha256": binding.binding_sha256,
                        "resolved_by": binding.resolved_by,
                    },
                )
            # I18: the run row and the record of what the run is *for* commit
            # together. Accepting a request and then holding its only copy in
            # this process's memory is what made a `kill -9` unrecoverable --
            # there was a run id and nothing to execute it with.
            epoch = await self._enqueue(uow, context)
            await uow.commit()

        if epoch is None:
            self._scheduler.submit(context)
        else:
            self._scheduler.submit(context, epoch=epoch)
        return Accepted(
            message.id, run.id, RunStatus.QUEUED, routed.decision.intent, routed.decision.lane,
            self._events_url(session_id),
        )

    # --- admission ---------------------------------------------------------

    async def _admit_session(self, uow, actor: Actor, session_id: str) -> Session:
        """The caller's writable session, held until this transaction ends."""
        # This database lock is the multi-instance admission authority.
        # In-memory scheduler tasks cannot prevent two API processes from
        # both observing an empty run list for the same session. A session
        # held by another admission past the timeout raises AdmissionBusy,
        # which the client retries with the same idempotency key.
        session = await uow.sessions.get_for_admission(
            session_id,
            owner_id=actor.subject_id,
            lock_timeout_ms=self._settings.admission_lock_timeout_ms,
        )
        if session is None:
            raise SessionNotFound("no such session", session_id=session_id)
        if not session.is_writable:
            raise Conflict(f"session is {session.status.value}", session_id=session_id)
        return session

    async def _route(self, uow, session: Session, submission: MessageSubmission) -> "_Routed":
        """Decide what the message is, before anything is written for it."""
        session_id = session.id
        has_screening = bool(await uow.screenings.list_for_session(session_id))
        # #44: the subject is chosen now, from what the session holds, and
        # frozen into the run -- never re-read from the session at dispatch.
        choice = await choose_subject(
            uow, session=session,
            requested=SubjectRequest.from_wire(submission.subject_ref),
            analysis_id=submission.analysis_id,
            new_molecule_smiles=(
                submission.smiles if submission.smiles and not submission.batch_smiles
                else None
            ),
            replay_store=self._activity_replay_getter(),
        )
        route_request = RouteRequest(
            text=submission.text,
            molecule_smiles=submission.smiles,
            batch_smiles=submission.batch_smiles,
            has_image=submission.image_mime_type is not None,
            intent_hint=submission.intent_hint,
            has_active_analysis=session.active_analysis_id is not None,
            analysis_id=submission.analysis_id,
            requested_endpoints=submission.endpoints or (),
            include_attribution=submission.include_attribution,
            has_attached_screening=has_screening,
            language=session.preferred_language.value,
        )
        if choice.is_screening:
            # A selected screening is the subject even when the session
            # also has an active analysis: it is routed as a screening
            # question, and the analysis is not consulted.
            route_request = replace(
                route_request, has_attached_screening=True, has_active_analysis=False,
                analysis_id=None,
            )
        elif choice.kind is SubjectKind.ANALYSIS and choice.subject_id:
            route_request = replace(route_request, analysis_id=choice.subject_id)
        elif choice.is_frozen_analysis:
            # #50: the analysis exists once the run is bound; it is routed
            # as a question about an analysis, never as a new molecule.
            route_request = replace(route_request, has_active_analysis=True,
                                    has_attached_screening=False, analysis_id=None)
        # Resume only an explicit reply to the immediately preceding scope
        # question. Keep the message exactly as typed in the transcript;
        # the job envelope carries the resolved question for replay.
        selection = research_scope.scope_choice(submission.text)
        sequence = await uow.messages.next_sequence(session_id)
        resumed = None
        if (selection is not None and sequence >= 3 and not choice.is_ambiguous
                and route_request.intent_hint in ("auto", "", "research_evidence")
                and not (route_request.has_active_analysis or route_request.analysis_id
                         or route_request.has_attached_screening or route_request.has_image
                         or route_request.molecule_smiles or route_request.batch_smiles)):
            previous = await uow.messages.list_for_session(
                session_id, after_sequence=sequence - 3, limit=2,
            )
            resumed = research_scope.resume_scope(previous, selection, route_request.language)
            if resumed:
                route_request = replace(route_request, text=resumed)
        decision = route(route_request)
        if resumed and decision.decision:
            reason_codes = (*decision.decision.reason_codes, "research_scope_selected")
            decision = replace(decision, decision=replace(decision.decision, reason_codes=reason_codes))
        if choice.is_ambiguous and decision.intent is Intent.DECISION_SUPPORT:
            decision = clarify_subject(choice.ambiguous_options,
                                       intent_hint=submission.intent_hint,
                                       language=route_request.language)

        # A question that only asks for a stored field is answered by the
        # server, from the snapshot, with no model: it works when no model
        # is configured and it is not counted against the day's runs.
        lookup = None
        if (decision.intent is Intent.DECISION_SUPPORT and choice.kind is SubjectKind.ANALYSIS
                and choice.subject_id and not choice.is_frozen_analysis):
            lookup = await self._plan_lookup(uow, submission.text, choice.subject_id, session_id)
        command = None
        if lookup is None and decision.intent is Intent.DECISION_SUPPORT:
            command = parse_figure_command(submission.text)
            if command is not None and await latest_answer_id(uow, session_id) is None:
                command = None   # nothing to change yet: the investigator reads it as a question
        capability_unavailable = self._unavailable(decision.intent) and lookup is None \
            and command is None
        return _Routed(
            choice=choice, route_request=route_request, decision=decision, sequence=sequence,
            lookup=lookup, command=command, capability_unavailable=capability_unavailable,
        )

    async def _store_upload(
        self, uow, actor: Actor, session_id: str, submission: MessageSubmission, routed: "_Routed"
    ) -> str | None:
        """Persist an uploaded image, if one is about to be queued for OCR.

        Do not accept a queued OCR run unless its source image has already made
        it to durable byte storage. The object write is intentionally before
        message/run creation: if storage is down, the request fails without
        leaving a queued run that no worker can ever fulfil. The attachment row,
        message and run then commit in this one database transaction. A database
        rollback after a successful object write can leave a transient orphan;
        W4-10's idempotent TTL cleanup owns that recoverable case.
        """
        if submission.image_bytes is None or routed.capability_unavailable:
            return None
        # `has_image` always routes to STRUCTURE_RECOGNITION.  Keep the intent
        # assertion explicit so a future router change cannot silently persist
        # an upload for an unrelated lane.
        assert routed.decision.intent is Intent.STRUCTURE_RECOGNITION
        assert self._object_store is not None
        return await self._persist_attachment(uow, actor, session_id, submission)

    async def _record_user_message(
        self, uow, session: Session, submission: MessageSubmission, sequence: int,
        attachment_id: str | None,
    ) -> tuple[Message, Session]:
        """Write the user's message, and the session's title when this is the first.

        Returns the session as it now stands: a title is set in the same
        transaction as the first durable user message, so a reload never exposes
        a raw id between accepted-message and title-update states.
        """
        session_id = session.id
        message = Message.create(
            session_id, Role.USER, sequence, now=_now(),
            client_message_id=submission.client_message_id,
            parts=self._user_parts(submission, attachment_id=attachment_id),
        )
        await uow.messages.add(message)
        uow.emit(
            session_id=session_id, type=EventType.MESSAGE_CREATED,
            entity_type="message", entity_id=message.id,
            payload={"role": "user", "sequence": sequence},
        )

        # A title is a session convenience, not model output. `title is None`
        # also protects a title sent at session creation and any manual rename
        # from this auto path.
        if session.title is None:
            title = _deterministic_title(submission, session.preferred_language.value)
            if title:
                titled_session = session.with_title(title, source=TitleSource.DETERMINISTIC, now=_now())
                await uow.sessions.update(titled_session, expected_version=session.version)
                session = titled_session
                uow.emit(
                    session_id=session_id, type=EventType.SESSION_TITLE_UPDATED,
                    entity_type="session", entity_id=session_id,
                    entity_version=session.version,
                    payload={"title": session.title, "title_source": session.title_source.value},
                )
        return message, session

    async def _create_run(
        self, uow, session: Session, message: Message, routed: "_Routed", *,
        ai_model_id: str | None, predictor_bindings: Mapping[str, str],
    ) -> tuple[Run, Any]:
        """Create the run, bind its subject, and record the configuration it runs under."""
        session_id = session.id
        decision, choice = routed.decision, routed.choice
        # Measured ~1-2s per image on CPU (toxocr/), so this would already
        # fit run_deadline_s — the separate, larger deadline exists only
        # as a margin against a cold model load or a contended host.
        deadline_s = (
            self._settings.structure_recognition_deadline_s
            if decision.intent is Intent.STRUCTURE_RECOGNITION
            else self._settings.report_build_deadline_s
            if decision.intent is Intent.BUILD_REPORT
            else self._settings.run_deadline_s
        )
        run = Run.create(
            session_id, message.id, decision.lane, decision.intent, now=_now(),
            deadline=timedelta(seconds=deadline_s),
        )
        await uow.runs.add(run)
        # #44: bound in the transaction that creates the run, so the run
        # and the subject it is about commit together. A replayed
        # screening's toxicity snapshot gets its session-local copy here.
        binding = (
            await bind_subject(uow, choice, session_id=session_id, run_id=run.id, now=_now())
            if decision.intent is Intent.DECISION_SUPPORT
            and not routed.capability_unavailable else None
        )
        await uow.run_configuration_snapshots.add(
            run.id, ai_model_id=ai_model_id,
            predictor_bindings=predictor_bindings, now=_now(),
            intent_decision=(
                decision.decision.to_dict() if decision.decision else None
            ),
            effective_budget=self._effective_budget(
                decision.intent, question=routed.route_request.text,
                subjectless=choice.kind is None,
                local=routed.lookup is not None or routed.command is not None,
            ),
            subject_binding=binding.to_dict() if binding is not None else None,
        )
        uow.emit(
            session_id=session_id, type=EventType.RUN_QUEUED, entity_type="run",
            entity_id=run.id, run_id=run.id,
            payload={"intent": decision.intent.value, "lane": decision.lane.value},
        )
        return run, binding

    async def _answer_in_place(
        self, uow, session: Session, message: Message, run: Run, routed: "_Routed"
    ) -> Accepted | None:
        """Answer, in the admitting transaction, a request that needs no worker.

        ``None`` means the request needs one. The caller commits.
        """
        decision = routed.decision
        clarification = None
        if routed.command is not None:
            await self._apply_figure_command(uow, session, run, routed.command)
        elif routed.lookup is not None:
            await self._answer_from_lookup(uow, session, run, routed.lookup)
        elif (
            decision.intent in (Intent.CLARIFICATION_REQUIRED, Intent.OUT_OF_SCOPE)
            or routed.capability_unavailable
        ):
            await self._answer_without_a_runtime(
                uow, session, run, decision, capability_unavailable=routed.capability_unavailable
            )
            clarification = decision.clarification
        else:
            return None
        return Accepted(
            message.id, run.id, RunStatus.COMPLETED, decision.intent, decision.lane,
            self._events_url(session.id), clarification,
        )

    def _run_context(
        self, actor: Actor, session: Session, submission: MessageSubmission, run: Run,
        routed: "_Routed", binding, *, attachment_id: str | None,
        model_selection: Mapping[str, str], ai_model_id: str | None,
    ) -> RunContext:
        """What the run executes with: the request as admitted, frozen."""
        decision = routed.decision
        # An explicit analysis_id always wins. Otherwise, when this request
        # is about to snapshot a *new* molecule, leave the target
        # unresolved here — session.active_analysis_id still names the
        # *old* one until that snapshot commits, and pinning it now would
        # answer against the molecule this run is about to replace. The
        # gateway resolves the eventual target itself once the snapshot (if
        # any) has landed.
        if binding is not None and binding.kind is SubjectKind.ACTIVITY_SCREENING:
            # The screening is the subject; the session's active analysis
            # must not become it by default at dispatch.
            target_analysis_id: str | None = None
        elif binding is not None and binding.analysis_id:
            target_analysis_id = binding.analysis_id
        elif submission.analysis_id:
            target_analysis_id = submission.analysis_id
        elif decision.needs_snapshot_first:
            target_analysis_id = None
        else:
            target_analysis_id = session.active_analysis_id

        return RunContext(
            actor=actor,
            session_id=session.id,
            run_id=run.id,
            intent=decision.intent,
            text=routed.route_request.text,
            smiles=submission.smiles,
            batch_smiles=submission.batch_smiles,
            endpoints=submission.endpoints,
            model_selection=model_selection,
            ai_model_id=ai_model_id,
            threshold_overrides=submission.threshold_overrides,
            explanation_mode=submission.explanation_mode,
            explanation_targets=submission.explanation_targets,
            analysis_id=target_analysis_id,
            needs_snapshot_first=decision.needs_snapshot_first,
            language=session.preferred_language.value,
            attachment_id=attachment_id,
            report_language=submission.report_language,
            report_audience=submission.report_audience,
            include_external_evidence=submission.include_external_evidence,
            report_output_formats=submission.report_output_formats,
            subject=binding.to_dict() if binding is not None else None,
        )

    def _validate_envelope(self, submission: MessageSubmission) -> None:
        size = len(submission.text.encode("utf-8"))
        if size > self._settings.max_message_bytes:
            raise InvalidRequest(
                f"message of {size} bytes exceeds the {self._settings.max_message_bytes}-byte limit"
            )
        if len(submission.batch_smiles) > self._settings.max_batch_size:
            raise InvalidRequest(
                f"batch of {len(submission.batch_smiles)} exceeds the "
                f"{self._settings.max_batch_size}-molecule limit"
            )
        if submission.image_size_bytes > self._settings.max_image_bytes:
            raise InvalidRequest(
                f"image of {submission.image_size_bytes} bytes exceeds the "
                f"{self._settings.max_image_bytes}-byte limit"
            )

    async def _enforce_concurrency(self, uow, session_id: str) -> None:
        runs = await uow.runs.list_for_session(session_id, limit=20)
        active = [r for r in runs if not r.is_terminal]
        if len(active) >= self._settings.max_concurrent_runs_per_session:
            raise Conflict(
                "a run is already in flight for this session",
                active_run_ids=[r.id for r in active],
            )

    async def _persist_attachment(
        self, uow, actor: Actor, session_id: str, submission: MessageSubmission
    ) -> str:
        """Persist the bytes before an OCR run can be queued.

        The key is content-addressed, so byte-identical re-uploads reuse the
        same object.  The database row is staged in the caller's transaction
        only after ``put`` succeeds; hence no committed attachment can point
        to an object that was never stored.
        """
        assert submission.image_bytes is not None and submission.image_mime_type is not None
        digest = hashlib.sha256(submission.image_bytes).hexdigest()
        try:
            ref = await self._object_store.put(  # type: ignore[union-attr]
                f"attachments/{digest}", submission.image_bytes, content_type=submission.image_mime_type
            )
        except OSError as exc:
            raise AttachmentUnavailable("could not persist the uploaded image") from exc
        attachment = Attachment.create(
            owner_id=actor.subject_id,
            session_id=session_id,
            media_type=submission.image_mime_type,
            object_uri=ref.key,
            sha256=digest,
            size_bytes=submission.image_size_bytes,
            retention_class=RetentionClass.TRANSIENT,
            now=_now(),
        )
        await uow.attachments.add(attachment)
        return attachment.id

    @staticmethod
    def _user_parts(submission: MessageSubmission, *, attachment_id: str | None = None):
        parts: list[tuple[PartType, dict[str, Any]]] = []
        if submission.text.strip():
            parts.append((PartType.TEXT, {"text": submission.text}))
        if submission.smiles:
            parts.append((PartType.ANALYSIS_REF, {"smiles": submission.smiles}))
        if submission.batch_smiles:
            parts.append((PartType.ANALYSIS_REF, {"batch_smiles": list(submission.batch_smiles)}))
        if submission.image_mime_type:
            image_ref: dict[str, Any] = {
                "mime_type": submission.image_mime_type,
                "size_bytes": submission.image_size_bytes,
            }
            if attachment_id is not None:
                # This is an opaque product id, not an ObjectStore key or a
                # fetchable URL.  It lets recovery/audit locate the metadata
                # without exposing blob storage to a normal message reader.
                image_ref["attachment_id"] = attachment_id
            parts.append(
                (
                    PartType.IMAGE_REF,
                    image_ref,
                )
            )
        return tuple(parts)

    async def _replay(self, uow, session: Session, existing: Message) -> Accepted:
        """An idempotency key that has been seen returns the original run.

        Re-submitting must never buy a second prediction; a client retrying
        after a dropped response is the common case, not an error.
        """
        run = await uow.runs.find_admitted_for_message(session.id, existing.id)
        if run is None:
            raise Conflict("the original run for this message id is missing", message_id=existing.id)
        return Accepted(
            existing.id, run.id, run.status, run.intent, run.lane,
            self._events_url(session.id), duplicate_of=existing.id,
        )

    def _unavailable(self, intent: Intent) -> bool:
        """Would this intent reach a handler that can actually fulfil it?

        I02: `report_qa` and `attribution` were never gated at all. In a
        predictor-only stack they passed admission, created a message and a
        run, and the scheduler then failed the run with "no handler is
        registered" — a request the deployment could have refused before
        touching the database.
        """
        if intent not in _CAPABILITY_UNAVAILABLE_INTENTS:
            return False
        if self._capabilities is not None:
            return not self._capabilities.available(intent)
        # decision_support does not hard-gate on a research provider (ADR
        # 0010 / plan section 9.1): unlike the old evidence_research, a
        # missing provider narrows what it can search rather than making the
        # whole capability unavailable, so `_evidence_research_available` is
        # not consulted here any more.
        if intent is Intent.STRUCTURE_RECOGNITION:
            return not self._structure_recognition_available
        # No resolver injected: only the scheduler can answer for the
        # conversational intents, and it is always present.
        return not self._scheduler.handles(intent)

    def _effective_budget(
        self, intent: Intent, *, question: str, subjectless: bool, local: bool,
    ) -> dict:
        from ...platform.config import RuntimeSettings
        from ..investigation import effort
        from ..runs.budget import effective_run_budget

        budget = effective_run_budget(
            intent.value, self._settings, self._runtime_settings or RuntimeSettings()
        ).to_dict()
        if intent is not Intent.DECISION_SUPPORT:
            return budget
        if local:
            return {**budget, "research_effort": "local", "requested_step_cap": 0,
                    "max_tool_calls": 0, "max_searches": 0, "max_evidence_reads": 0,
                    "max_full_text_reads": 0}
        return effort.for_question(budget, question, subjectless=subjectless)

    @staticmethod
    async def _plan_lookup(uow, text: str, analysis_id: str, session_id: str):
        """``(request, prediction)`` when the question is a plain read of a
        stored field and the snapshot holds it; otherwise ``None``."""
        prediction = prediction_of(list(await uow.observations.list_for_analysis(analysis_id)))
        if prediction is None:
            return None
        request = parse_lookup(text, endpoints_held=endpoints_of(prediction))
        if request is None:
            return None
        if request.names:
            # A compound named in the question must be one the user has already named here;
            # otherwise the session's analysis may not be what they mean.
            earlier = await uow.messages.list_for_session(session_id, limit=200)
            said = [m.text() for m in earlier if m.role is Role.USER]
            if not names_are_known(request, said):
                return None
        return request, prediction

    async def _apply_figure_command(self, uow, session: Session, run: Run, command) -> None:
        """Change the figures of the session's latest answer, in the transaction that admits the run."""
        from ...domain.errors import InvalidRequest, NotFound

        language = session.preferred_language.value
        answer_id = await latest_answer_id(uow, session.id)
        answer = await uow.answers.get(answer_id, session_id=session.id)
        figure_ids: list[str] = []
        try:
            if command.action == "show":
                hidden = [row for row in await uow.answer_figures.list_for_answer(answer_id)
                          if row["kind"] == "hide_figure"]
                for row in hidden:
                    await remove_figure(uow, answer_id=answer_id, figure_id=row["id"])
                    figure_ids.append(row["id"])
                text = reply_text(language, "show" if hidden else "nothing")
            else:
                made = await add_figure(
                    uow, session_id=session.id, answer=answer, kind=command.kind,
                    spec=command.spec_dict, created_by="user", now=_now(), packs=())
                figure_ids.append(made["figure_id"])
                text = reply_text(language, command.action if made["created"] else "same")
        except (InvalidRequest, NotFound) as exc:
            text = reply_text(language, "refused", reason=getattr(exc, "message", str(exc)))
        sequence = await uow.messages.next_sequence(session.id)
        reply = Message.create(session.id, Role.ASSISTANT, sequence, now=_now(),
                               parts=(figure_edit_part(text, answer_id, figure_ids),))
        await self._complete_with_reply(uow, session, run, reply)

    async def _answer_from_lookup(self, uow, session: Session, run: Run, lookup) -> None:
        """Answer from the stored prediction, in the transaction that admits the run."""
        request, prediction = lookup
        answer = lookup_answer_for(
            request, prediction, session_id=session.id, run_id=run.id,
            language=session.preferred_language.value, now=_now(),
        )
        await uow.answers.add(answer)
        if request.draw and answer.claims:
            # "Vẽ cho tôi xem": a score bar, from the two stored numbers. The spec
            # names the observation; the server draws it whenever the answer is read.
            await uow.answer_figures.add(
                figure_id=new_id(ANSWER_FIGURE), session_id=session.id, answer_id=answer.id,
                kind=figure_spec.KIND_SCORE_BAR,
                spec=figure_spec.validate(figure_spec.KIND_SCORE_BAR, {
                    "endpoint": request.endpoint, "task": request.task,
                    "observation_id": prediction.id}),
                created_by="server", now=_now(),
            )
        uow.emit(
            session_id=session.id, type=EventType.ANSWER_ACCEPTED, entity_type="answer",
            entity_id=answer.id, run_id=run.id,
            payload={"is_fallback": False, "candidate_generation": answer.candidate_generation,
                     "source": "stored_field_lookup"},
        )
        sequence = await uow.messages.next_sequence(session.id)
        reply = Message.create(
            session.id, Role.ASSISTANT, sequence, now=_now(),
            parts=((PartType.TEXT, {"text": answer.answer_markdown}),
                   (PartType.ANSWER_REF, {"answer_id": answer.id})),
        )
        await self._complete_with_reply(uow, session, run, reply)

    async def _answer_without_a_runtime(
        self, uow, session: Session, run: Run, decision, *, capability_unavailable: bool = False
    ) -> None:
        """Clarifications, out-of-scope requests, and a capability this
        deployment hasn't wired yet are all deterministic answers — none of
        them should spend a runtime turn a model has no way to fulfil."""
        content: dict[str, Any] = {"reason": decision.reason}
        if capability_unavailable:
            content.update(
                {
                    "code": "capability_unavailable",
                    # Lets clients explain which optional capability is
                    # absent without inferring it from prose. This remains a
                    # deployment fact rather than a permanent product limit.
                    "capability": decision.intent.value,
                    "question": "",
                    "message": say(
                        f"capability_unavailable.{_capability_notice(decision.intent)}",
                        session.preferred_language.value,
                    ),
                }
            )
        elif decision.clarification is not None:
            content.update(decision.clarification.to_dict())
        else:
            content.update(
                {
                    "code": "out_of_scope",
                    "question": "",
                    "message": say("out_of_scope", session.preferred_language.value),
                }
            )
        sequence = await uow.messages.next_sequence(session.id)
        reply = Message.create(
            session.id, Role.ASSISTANT, sequence, now=_now(),
            parts=((PartType.TEXT, content),),
        )
        await self._complete_with_reply(uow, session, run, reply)

    async def _complete_with_reply(
        self, uow, session: Session, run: Run, reply: Message
    ) -> None:
        """Finish a run that is answered in the transaction that admits it.

        The one place these runs end, so that they end like every other run:
        through ``advance``, which stamps the version it wrote on the event. The
        reply is announced first and the run completes after it; the run never
        reaches a worker, so no ``run.started`` is emitted for it.
        """
        await uow.messages.add(reply)
        uow.emit(
            session_id=session.id, type=EventType.MESSAGE_CREATED, entity_type="message",
            entity_id=reply.id, run_id=run.id, payload={"role": "assistant"},
        )
        await advance(uow, run, RunStatus.COMPLETED, payload={"intent": run.intent.value})

    async def _enqueue(self, uow, context: RunContext) -> int | None:
        """Ask the scheduler to record this run durably, if it can.

        A scheduler without `enqueue` is a test double or an embedded worker
        that owns its own execution; such a run still executes and still
        reaches a terminal state, it just cannot be adopted by another worker
        if this process dies. Returning None says so rather than pretending an
        epoch exists.
        """
        enqueue = getattr(self._scheduler, "enqueue", None)
        if enqueue is None:
            return None
        return await enqueue(uow, context)

    @staticmethod
    def _events_url(session_id: str) -> str:
        return f"/v1/sessions/{session_id}/events"
