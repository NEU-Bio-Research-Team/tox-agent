"""``SubmitReportDraft``: the entry points and the dispatch; the rest is in the mixins."""
from __future__ import annotations

from typing import Any

from ....domain.report import (
    BuildStage,
)
from ._common import _now
from .assembly import ReportAssemblyMixin


class SubmitReportDraft(ReportAssemblyMixin):
    """``predictor`` is optional and used for exactly one thing: the neutral
    structure drawing (REP-02). A deployment without it produces a report whose
    substance profile has no picture — a visible absence, not a heat map
    standing in for an identity figure."""

    def __init__(self, database, object_store=None, predictor=None) -> None:
        self._db = database
        self._objects = object_store
        self._predictor = predictor


    @staticmethod
    def _walk_to(build, stage: BuildStage, **changes: Any):
        """Move a build to ``stage`` through the transition table.

        A submission can arrive at several legal stages, and the alternative to
        walking is a ``replace()`` that sets ``stage`` directly — which is how
        a state machine quietly stops being one.
        """
        now = _now()
        route = {
            BuildStage.COMPLETED: (BuildStage.VALIDATING, BuildStage.RENDERING),
            BuildStage.COMPLETED_WITH_GAPS: (BuildStage.VALIDATING, BuildStage.RENDERING),
            BuildStage.SYNTHESIZING: (BuildStage.VALIDATING,),
            BuildStage.FAILED: (),
        }.get(stage, ())
        for intermediate in route:
            if build.stage is intermediate:
                continue
            try:
                build = build.advance(intermediate, now=now)
            except Exception:
                # Already past it (a resumed build), which is not an error:
                # the destination transition below is still checked.
                pass
        return build.advance(stage, now=now, **changes)
