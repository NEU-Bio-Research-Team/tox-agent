from datetime import datetime, timezone

import pytest
from toxagent.domain.ids import new_id
from toxagent.domain.report import (
    BuildStage,
    BuildTransitionError,
    ReportBuild,
    ReportBuildRequest,
)

NOW = datetime(2026, 9, 9, tzinfo=timezone.utc)


def test_report_build_correction_is_bounded_and_persistable():
    request = ReportBuildRequest(
        session_id=new_id("ses"), analysis_id=new_id("ana"),
        selected_endpoints=("herg",),
    )
    build = ReportBuild.start(
        session_id=request.session_id, run_id=new_id("run"), request=request, now=NOW
    )
    for stage in (
        BuildStage.PREPARING_ANALYSIS, BuildStage.ASSEMBLING_SUBSTANCE,
        BuildStage.ASSEMBLING_PREDICTIONS, BuildStage.SYNTHESIZING,
        BuildStage.VALIDATING, BuildStage.SYNTHESIZING,
    ):
        build = build.advance(stage, now=NOW)
    assert build.correction_attempts == 1
    build = build.advance(BuildStage.VALIDATING, now=NOW)
    with pytest.raises(BuildTransitionError):
        build.advance(BuildStage.SYNTHESIZING, now=NOW)
