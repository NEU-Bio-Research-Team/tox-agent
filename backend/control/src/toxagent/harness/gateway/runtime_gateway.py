"""``AgentRuntimeGateway``: the entry points and the dispatch; the rest is in the mixins."""
from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path
from typing import Awaitable, Callable

from ...application.conversation.submit_answer import finish_literature_on_limit
from ...application.investigation import decision_state_service, effort, scientific_case_service
from ...application.investigation import router as investigation_router
from ...application.investigation.skill_catalog import load_catalog
from ...application.prediction.create_analysis import CreateAnalysis
from ...application.runs.scheduler import RunContext
from ...domain import decision_state
from ...domain.errors import (
    DeadlineExceeded,
    PhaseBudgetExhausted,
    RunBudgetExhausted,
    RuntimeProtocolError,
    RuntimeUnavailable,
)
from ...domain.provenance import content_sha256
from ...domain.run import Intent
from ...domain.run_result import ReleasePolicy
from ...domain.runtime import AuthMode, BindingStatus, RuntimeBinding, RuntimeKind
from ...platform.config import RuntimeSettings
from ...tools.registry import ToolContext, ToolRegistry
from ..prompt_budget import measure as measure_prompt
from ..prompt_budget import split_system_prompt
from ..provider import (
    AgentRuntimeProvider,
    RuntimeSession,
    RuntimeSessionSpec,
    RuntimeTurn,
)
from ._common import _now, log
from .case import ScientificCaseMixin
from .completion import CompletionMixin
from .context import ContextMixin
from .health import HealthMixin
from .release import ReleaseGateMixin, declared_policy
from .reports import ReportsMixin


class AgentRuntimeGateway(
    ReleaseGateMixin, ScientificCaseMixin, ContextMixin, ReportsMixin,
    CompletionMixin, HealthMixin,
):
    """Run one product turn through one pinned runtime provider.

    A provider is injected rather than selected by an import side effect.  The
    composition root decides which adapter is deployed; this gateway verifies
    its reported kind and records the corresponding manifest. The in-process
    adapter and the scripted fixtures use the same state machine and tool
    boundary.
    """

    def __init__(
        self,
        database,
        registry: ToolRegistry,
        provider: AgentRuntimeProvider,
        settings: RuntimeSettings,
        *,
        create_analysis: CreateAnalysis | None = None,
        profiles_dir: Path | None = None,
        policy=None,
        tool_runner=None,
    ) -> None:
        self._db = database
        #: The server's own reads (an orchestrated report) go through the
        #: same runner a model's calls do; built on first use when none was injected.
        self._tool_runner = tool_runner
        #: #69/#68: the contract and the route decision of each in-flight run,
        #: stashed by _prepare_context so _begin_decision_state records the
        #: ones the turn actually read rather than rebuilding them.
        self._contracts: dict[str, dict] = {}
        self._routes: dict[str, object] = {}
        #: What the repair turn is built from (the pins it can act on), stashed by
        #: _prepare_context for the same reason: the repair runs after the prompt is gone.
        self._repair_pins: dict[str, tuple] = {}
        #: Read only to state a decision_support run's budget snapshot.
        self._policy = policy
        self._registry = registry
        self._provider = provider
        self._settings = settings
        self._create_analysis = create_analysis
        self._profiles_dir = profiles_dir
        # Loaded once and validated: a malformed skill package fails start-up
        # rather than a run whose record would claim instructions it never got.
        from ...platform.config import PACKAGE_ROOT

        self._skill_catalog = load_catalog(profiles_dir or PACKAGE_ROOT / "agent_profiles")
    async def execute(self, context: RunContext) -> None:
        """Drive an admitted agentic/mixed run until product completion.

        The scheduler owns the outer exception-to-failed-run policy.  Raising a
        typed error here is intentional: it prevents an unavailable or
        malformed runtime from looking like a completed conversation.
        """
        if context.intent is not Intent.DECISION_SUPPORT:
            raise RuntimeProtocolError(
                "the runtime gateway only accepts conversational intents",
                intent=context.intent.value,
            )

        if context.needs_snapshot_first:
            await self._snapshot_before_runtime(context)
            context = await self._resolve_pending_subject(context)

        # Before the prompt is built, so the turn sees its own case.
        await self._begin_scientific_case(context)
        try:
            system_prompt, profile, deadline, instructions_hash = await self._prepare_context(
                context
            )
        except Exception as exc:
            if context.intent is Intent.DECISION_SUPPORT \
                    and declared_policy() is not ReleasePolicy.LEGACY:
                # Failed before dispatch -- e.g. no time left before the
                # review's reserve -- and still a run with a typed result.
                await self._record_terminal_result(
                    context, policy=declared_policy(), run_status="failed", failure=exc,
                )
            raise
        if context.intent is not Intent.DECISION_SUPPORT:
            await self._dispatch(
                context,
                system_prompt=system_prompt,
                profile=profile,
                deadline=deadline,
                instructions_hash=instructions_hash,
                has_product=self._has_answer,
                commit=self._commit_answer_and_complete,
            )
            return

        await self._begin_decision_state(context)
        mode, offered = self._skills_for(profile)
        if mode != "off":
            await decision_state_service.advance(
                self._db, context.run_id,
                lambda state: decision_state.record_skills_offered(
                    state, mode=mode, offered=[skill.pin() for skill in offered],
                ),
            )
            # static: composed into the prompt; dynamic: an index the model
            # reads from with read_scientific_skill, which shows as a tool call.
            await self._emit_trace(context, "skills", {
                "mode": mode,
                "skills": [
                    {"skill_id": skill.skill_id, "version": skill.version,
                     "description": (skill.description or "")[:200]}
                    for skill in offered
                ],
            })
        run_status = "failed"
        failure: BaseException | None = None
        commit = self._commit_with_case
        policy = declared_policy()

        def gated(base_commit, **repair):
            # #47: a declared policy decides what is published and records a
            # run result; without one the gate releases with a label.
            if policy is not ReleasePolicy.LEGACY:
                return self._with_publication(base_commit, system_prompt=system_prompt, **repair)
            return self._with_release_gate(base_commit, system_prompt=system_prompt, **repair)

        publish = gated(commit, repair_profile=investigation_router.repair_profile_for(profile))
        try:
            try:
                await self._dispatch(
                    context,
                    system_prompt=system_prompt,
                    profile=profile,
                    deadline=deadline,
                    instructions_hash=instructions_hash,
                    has_product=self._has_answer,
                    # The repair turn reuses the investigator's prompt, so
                    # it never runs under a wider profile than the
                    # investigator's: a read route's repair is told the read
                    # tools exist and must not be handed the full set (§4.1).
                    # The full loop's repair is narrowed further, to the
                    # reads that re-check a source and the way to finish.
                    commit=publish,
                    phase="investigator",
                )
            except (DeadlineExceeded, RunBudgetExhausted) as exc:
                if (profile == investigation_router.LITERATURE_PROFILE
                        and await finish_literature_on_limit(
                            self._db, session_id=context.session_id,
                            run_id=context.run_id, language=context.language)):
                    await publish(context)
                elif type(exc) is DeadlineExceeded and self._review_reserve_s(context):
                    # #46: the investigator ran into the review's reserve.
                    raise PhaseBudgetExhausted(
                        "the investigation used its time; the rest was kept for the review",
                        phase="investigator",
                    ) from exc
                else:
                    raise
            run_status = "completed"
        except asyncio.CancelledError:
            run_status = "cancelled"
            raise
        except Exception as exc:
            failure = exc
            raise
        finally:
            if policy is not ReleasePolicy.LEGACY and run_status != "completed":
                # A run that ended without committing still has a result:
                # nothing was published, and why is typed -- a candidate
                # under review is never released by a cancellation.
                await self._record_terminal_result(
                    context, policy=policy, run_status=run_status, failure=failure,
                )
            self._contracts.pop(context.run_id, None)
            self._routes.pop(context.run_id, None)
            self._repair_pins.pop(context.run_id, None)
            await decision_state_service.advance(
                self._db, context.run_id,
                lambda state: decision_state.finalize(state, run_status=run_status),
            )
            if run_status != "completed":
                # A run that ended without committing its answer: the case
                # records how it ended and the dossier says so. A completed
                # run did this in _commit_with_case, before it completed.
                await scientific_case_service.finish_run(
                    self._db, session_id=context.session_id, run_id=context.run_id,
                )

    async def _dispatch(
        self,
        context: RunContext,
        *,
        system_prompt: str,
        profile: str,
        deadline: datetime,
        instructions_hash: str | None,
        has_product: Callable[[RunContext], Awaitable[bool]],
        commit: Callable[[RunContext], Awaitable[None]],
        phase: str = "",
    ) -> None:
        """One runtime turn: bind, authorize, send, consume, commit, close.

        ``phase`` (#46/#53) names which part of the run this turn is -- the
        investigator, B's synthesis, a review round, the repair -- and is
        recorded on the binding and on every tool call the turn makes."""
        health = await self._health()
        if not health.healthy:
            raise RuntimeUnavailable("the selected runtime is not healthy", detail=health.detail)
        capabilities = await self._provider.capabilities()
        kind = self._runtime_kind()

        model_id = self._resolve_model(context)
        provider_id = self._settings.provider_id
        auth_mode = AuthMode.API_KEY if kind is RuntimeKind.IN_PROCESS else AuthMode.NONE
        admitted = self._contracts.get(context.run_id, {}).get("budget", {})
        step_cap = effort.step_cap(
            self._settings.step_cap(context.intent.value), admitted, phase=phase,
            read=profile == investigation_router.READ_PROFILE,
        )
        tool_schema = tuple(self._registry.descriptors(profile))
        tool_schema_hash = self._registry.schema_hash(profile)
        profile_hash = content_sha256(
            {
                "profile": profile,
                "visible_tools": [tool["name"] for tool in tool_schema],
                "instructions_sha256": instructions_hash,
            }
        )
        # What this dispatch actually costs, by component. Recorded on the
        # binding rather than logged: "the report used 28,408 tokens" is not
        # actionable, and the audit had no way to say which part of the prompt
        # they were (P1-10).
        policy_prefix, pinned_facts, history = split_system_prompt(system_prompt)
        budget = measure_prompt(
            profile=profile,
            policy_prefix=policy_prefix,
            tool_schemas=tool_schema,
            pinned_facts=pinned_facts,
            history=history,
            user_message=context.text,
            context={"model_id": model_id, "intent": context.intent.value},
        )
        if budget.over_budget_by:
            log.info(
                "prompt is over its component budget",
                extra={
                    "run_id": context.run_id,
                    "profile": profile,
                    "total_tokens": budget.total_tokens,
                    "target_tokens": budget.target_tokens,
                    "largest_component": (
                        budget.largest_component.name if budget.largest_component else None
                    ),
                },
            )
        tool_context = ToolContext(
            session_id=context.session_id,
            run_id=context.run_id,
            actor=context.actor,
            profile=profile,
            deadline_at=deadline,
            language=context.language,
            intent=context.intent.value,
            # Server-injected, alongside session_id and run_id and for the
            # same reason: a tool must inherit the run's predictor binding
            # rather than let the model choose one (I10).
            model_selection=context.model_selection,
            subject=context.subject,
            phase=phase,
            budget=admitted or None,
        )
        spec = RuntimeSessionSpec(
            session_id=context.session_id,
            run_id=context.run_id,
            provider_id=provider_id,
            model_id=model_id,
            profile=profile,
            system_prompt=system_prompt,
            max_steps=step_cap,
            deadline_at=deadline,
            tool_context=tool_context,
        )

        runtime_session: RuntimeSession | None = None
        binding: RuntimeBinding | None = None
        binding_lost = False
        completed = False
        provider_turn_accepted = False
        receipt = None
        try:
            runtime_session = await self._provider.create_session(spec)
            binding = RuntimeBinding.create(
                session_id=context.session_id,
                runtime_kind=kind,
                runtime_version=self._runtime_version(),
                runtime_session_id=runtime_session.runtime_session_id,
                provider_id=runtime_session.provider_id,
                model_id=runtime_session.model_id,
                auth_mode=auth_mode,
                profile_hash=profile_hash,
                tool_schema_hash=tool_schema_hash,
                system_prompt_hash=content_sha256(system_prompt),
                capabilities=capabilities,
                now=_now(),
                selection_reason="deployment-pinned runtime provider",
                runtime_manifest={
                    "capability_profile": profile,
                    "step_cap": step_cap,
                    "research_effort": admitted.get("research_effort"),
                    "prompt_budget": budget.to_manifest(),
                    **({"phase": phase, "parent_run_id": context.run_id} if phase else {}),
                },
            )
            await self._persist_started_run(context, binding)
            await self._emit_trace(context, "turn", {
                "phase": phase or None,
                "profile": profile,
                "provider_id": binding.provider_id,
                "model_id": binding.model_id,
                "auth_mode": auth_mode.value,
                "tool_count": len(tool_schema),
                "prompt_tokens": budget.total_tokens,
                "step_cap": step_cap,
                "research_effort": admitted.get("research_effort"),
            })

            receipt = await self._provider.send(
                runtime_session,
                RuntimeTurn(
                    turn_id=context.run_id,
                    user_message=context.text,
                    deadline_at=deadline,
                ),
            )
            if not receipt.accepted:
                raise RuntimeUnavailable(
                    "the runtime refused the turn", detail=receipt.detail or "no detail"
                )
            # From here on, the runtime has confirmed it received this turn —
            # whatever happens next, we no longer know the charge outcome was
            # nothing. A receipt this side never distinguishes "queued" from
            # "the provider was actually called"; treating acceptance as the
            # line is the conservative, honest reading of plan section 6.6 /
            # remaining-plan W2-12, not a claim about the provider's own
            # billing, which we cannot see.
            provider_turn_accepted = True
            if receipt.turn_id != context.run_id:
                raise RuntimeProtocolError(
                    "the runtime receipt names a different turn",
                    expected_turn_id=context.run_id,
                    actual_turn_id=receipt.turn_id,
                )

            binding_lost = await self._consume_events(
                runtime_session, context, binding, deadline, has_product
            )
            await commit(context)
            completed = True
        except asyncio.CancelledError:
            # Scheduler cancellation only becomes an honest terminal state
            # after the runtime has stopped its turn; an adapter that cannot
            # says so through its CancelOutcome.
            if runtime_session is not None and receipt is not None:
                await self._cancel_quietly(runtime_session, receipt)
            raise
        finally:
            if provider_turn_accepted and not completed:
                await self._mark_potentially_billed_quietly(context.run_id)
            if runtime_session is not None:
                closed = await self._close_quietly(runtime_session)
                if binding is not None:
                    status = BindingStatus.LOST if binding_lost or not closed else BindingStatus.CLOSED
                    await self._set_binding_status_quietly(binding.id, status)
            elif binding is not None and not completed:
                # A failure after the binding was written but before a runtime
                # session can be closed has unknown external state; never
                # advertise it as reusable.
                await self._set_binding_status_quietly(binding.id, BindingStatus.LOST)
