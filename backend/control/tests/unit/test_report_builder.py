from datetime import datetime, timezone

import pytest
from toxagent.domain.ids import new_id
from toxagent.domain.report import (
    REQUIRED_SECTION_IDS,
    BuildStage,
    BuildTransitionError,
    ReportBuild,
    ReportBuildRequest,
)
from toxagent.validation.report.draft_wire import ReportDraftCandidate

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


def test_report_draft_requires_every_stable_section_id():
    sections = [
        {
            "section_id": section_id,
            "heading": section_id,
            "body_markdown": "Recorded content.",
        }
        for section_id in REQUIRED_SECTION_IDS
    ]
    draft = ReportDraftCandidate.model_validate({
        "report_build_id": new_id("rpb"),
        "title": "Toxicity Screening Report",
        "sections": sections,
    })
    assert tuple(section.section_id for section in draft.sections) == REQUIRED_SECTION_IDS

    with pytest.raises(ValueError):
        ReportDraftCandidate.model_validate({
            "report_build_id": new_id("rpb"),
            "title": "Incomplete",
            "sections": sections[:-1],
        })


# --- why no report exists ----------------------------------------------------


def _failed_build() -> ReportBuild:
    request = ReportBuildRequest(
        session_id=new_id("ses"), analysis_id=new_id("ana"), selected_endpoints=("herg",),
    )
    build = ReportBuild.start(
        session_id=request.session_id, run_id=new_id("run"), request=request, now=NOW
    )
    for stage in (
        BuildStage.PREPARING_ANALYSIS, BuildStage.ASSEMBLING_SUBSTANCE,
        BuildStage.ASSEMBLING_PREDICTIONS, BuildStage.SYNTHESIZING, BuildStage.VALIDATING,
    ):
        build = build.advance(stage, now=NOW)
    return build.advance(
        BuildStage.FAILED, now=NOW,
        failure_code="report_validation_failed",
        failure_detail="2 violation(s) survived the one permitted correction attempt",
    )





