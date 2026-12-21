"""Report builds driven through the gateway, and committing a report turn."""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Awaitable, Callable

from ...application.runs.scheduler import RunContext
from ...domain.errors import DeadlineExceeded, RuntimeProtocolError
from ...domain.events import EventType
from ...domain.report import ReportBuild, ReportBuildRequest
from ..synthesis_profile import PROFILE_NAME as SYNTHESIS_PROFILE
from ..synthesis_profile import compose_synthesis_profile
from ._common import _no_commit, _now


class ReportsMixin:
    """Report builds and report completion."""

    async def ensure_report_build(self, context: RunContext) -> str:
        """Create the build manifest without walking any stage (WS05).

        The orchestrator emits a stage event when a stage actually starts; the
        old path's walk through five stages at one timestamp is exactly what it
        replaces, so it must not happen on the way in either.
        """
        return await self._ensure_report_build(context)

    async def run_report_synthesis(
        self,
        context: RunContext,
        *,
        report_build_id: str,
        fact_view: dict,
        deadline_at: datetime | None,
        has_synthesis: Callable[[RunContext], Awaitable[bool]],
    ) -> None:
        """Dispatch the one LLM turn of an orchestrated report build (PR-12).

        The prompt is the synthesis brief and the fact bundle, nothing else: no
        answer-format guide, no required-limitations guide and no transcript,
        because none of them describe work this turn can do. The capability
        token names ``report_synthesis``, so the runtime sees one tool.

        Completion is not this method's business. The turn ends, and the
        orchestrator's synthesizing handler decides from the stored build
        whether a synthesis was accepted.
        """
        if self._profiles_dir is None:
            raise RuntimeProtocolError("the report synthesis profile directory is not configured")
        import json
        from dataclasses import replace

        composed = compose_synthesis_profile(self._profiles_dir)
        profile = SYNTHESIS_PROFILE
        system_prompt = "\n\n".join(
            (
                composed.instructions,
                f"Capability profile for this turn: {profile}. Only the tools listed by "
                "the MCP server for this connection exist.",
                "Pinned references:\n"
                f"- report_build {report_build_id}: the fact bundle below is the only "
                "source of values for this report.\n"
                "```json\n"
                + json.dumps(fact_view, sort_keys=True, ensure_ascii=False, default=str)
                + "\n```",
            )
        )
        now = _now()
        deadline = now + timedelta(seconds=self._settings.report_turn_deadline_s)
        if deadline_at is not None:
            deadline = min(deadline, deadline_at)
        if deadline <= now:
            raise DeadlineExceeded("the report build deadline elapsed before synthesis")
        await self._dispatch(
            replace(
                context,
                report_build_id=report_build_id,
                text=f"Write and submit the synthesis for report build {report_build_id}.",
            ),
            system_prompt=system_prompt,
            profile=profile,
            deadline=deadline,
            instructions_hash=composed.content_sha256,
            has_product=has_synthesis,
            commit=_no_commit,
        )

    async def _ensure_report_build(self, context: RunContext) -> str:
        """Create the durable build manifest after an optional new snapshot exists.

        No stage is walked here: the orchestrator emits a stage event when a stage actually
        starts.
        """
        now = _now()
        async with self._db.unit_of_work() as uow:
            existing = await uow.reports.list_builds_for_session(context.session_id, limit=50)
            current = (
                next((item for item in existing if item.id == context.report_build_id), None)
                if context.report_build_id
                else next((item for item in existing if item.run_id == context.run_id), None)
            )
            if current is not None:
                return current.id
            session = await uow.sessions.get_unscoped(context.session_id)
            analysis_id = context.analysis_id or (session.active_analysis_id if session else None)
            snapshot = (
                await uow.analyses.get(analysis_id, session_id=context.session_id)
                if analysis_id else None
            )
            if snapshot is None:
                raise RuntimeProtocolError("a report build requires an immutable analysis snapshot")
            selected = tuple(context.endpoints or snapshot.served_endpoints)
            unavailable = sorted(set(selected) - set(snapshot.served_endpoints))
            if unavailable:
                raise RuntimeProtocolError(
                    "selected report endpoints are not served by this analysis",
                    unavailable_endpoints=unavailable,
                )
            request = ReportBuildRequest(
                session_id=context.session_id,
                analysis_id=snapshot.id,
                selected_endpoints=selected,
                selected_tox21_tasks=tuple(
                    task for endpoint, task in context.explanation_targets
                    if endpoint == "tox21" and task
                ),
                report_language=context.report_language,
                audience=context.report_audience,
                include_explanations=context.explanation_mode != "none",
                include_external_evidence=context.include_external_evidence,
                output_formats=context.report_output_formats,
            )
            build = ReportBuild.start(
                session_id=context.session_id, run_id=context.run_id, request=request,
                now=now,
                deadline_at=now + timedelta(seconds=self._settings.report_turn_deadline_s),
            )
            await uow.reports.add_build(build)
            uow.emit(
                session_id=context.session_id, type=EventType.REPORT_BUILD_STARTED,
                entity_type="report_build", entity_id=build.id, run_id=context.run_id,
                payload={"analysis_id": snapshot.id, "selected_endpoints": list(selected)},
            )
            await uow.commit()
            return build.id
