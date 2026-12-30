"""One statement of what a run may spend (EffectiveRunBudgetV1).

A run's limits used to be scattered: the tool-call ceiling in
``PolicySettings``, the decision-support search/read ceilings as constants in
``tools/definitions/evidence.py``, step caps in ``RuntimeSettings``, deadlines
in two places, and the identical-call loop guard in ``tools/runner.py``.

Nothing here changes what is *enforced* — every limit is still enforced where
it was. This module reads those same sources and states them once, per intent,
so a run manifest, an eval manifest and the decision-support state can all
record the budget the run actually had rather than a number restated by hand.
If an enforcement site changes its constant, the snapshot changes with it.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from ...domain.run import Intent
from ...platform.config import PolicySettings, RuntimeSettings

#: Identical arguments to the same tool this many times in one run is a loop,
#: not a retry (plan section 14.5). Enforced by ``tools/runner.py``.
MAX_IDENTICAL_CALLS = 2

#: Per-run caps on a ``decision_support`` run's evidence tools, enforced by
#: ``tools/definitions/evidence.py``: a bound on the unbounded search loop the
#: motivating run's postmortem worried about, not a limit every profile shares.
#: A starting point to tune against eval (plan section 9.2), not a permanent
#: constant. Defined here so the published budget and the enforcing tool read
#: one number.
DECISION_SUPPORT_MAX_SEARCHES_PER_RUN = 4
DECISION_SUPPORT_MAX_EVIDENCE_READS_PER_RUN = 8
#: read_evidence_text calls (pages of a document's text), #43. Separate from
#: record reads: one paper's results and its table are two pages, not two papers.
DECISION_SUPPORT_MAX_FULL_TEXT_READS_PER_RUN = 4

_DEFAULTS = {
    "max_searches": DECISION_SUPPORT_MAX_SEARCHES_PER_RUN,
    "max_evidence_reads": DECISION_SUPPORT_MAX_EVIDENCE_READS_PER_RUN,
    "max_full_text_reads": DECISION_SUPPORT_MAX_FULL_TEXT_READS_PER_RUN,
}


def decision_support_limit(name: str) -> int:
    """A decision_support read/search ceiling: the run budget preset's when one
    is set (#46), else the module default. Read at call time, so the tool that
    enforces it and the budget that publishes it agree."""
    from ...platform.config import run_budget_preset

    _, preset = run_budget_preset()
    return int(preset.get(name, _DEFAULTS[name]))

SCHEMA_VERSION = "effective-run-budget-v1"


@dataclass(frozen=True, slots=True)
class EffectiveRunBudgetV1:
    intent: str
    #: Wall clock for the whole run, in seconds.
    deadline_s: int
    #: Runtime turn deadline (one model turn), in seconds; ``None`` for a lane
    #: that never dispatches a model.
    turn_deadline_s: int | None
    #: What the control plane asks the runtime for. The effective cap the
    #: deployed profile enforces is recorded separately by the gateway.
    requested_step_cap: int | None
    #: Read/search tool calls; the submit tools are exempt (tools/runner.py).
    max_tool_calls: int | None
    #: ``None`` means the lane does not bound searches separately.
    max_searches: int | None
    max_evidence_reads: int | None
    #: Identical arguments to the same tool more than this is a loop.
    max_identical_calls: int | None
    #: Answer candidates, including the one correction attempt.
    max_answer_candidates: int | None
    #: Correction turns a refused submission may spend.
    max_correction_turns: int | None
    #: Pages of full text (read_evidence_text); ``None`` where not bounded.
    max_full_text_reads: int | None = None
    #: The named run budget preset in force (#46), or ``None`` for defaults.
    preset: str | None = None
    #: How tool calls are counted: ``action-read-ceiling-v1`` (submissions
    #: exempt) or ``total-logical-invocations-v2`` (every call counts).
    call_accounting: str = "action-read-ceiling-v1"
    #: v2: calls of the total only the submissions may use (initial/correction,
    #: review, repair, correction, review again).
    reserved_submission_slots: int | None = None
    #: v2: invalid or denied calls admitted before every further call is
    #: refused -- recorded and capped, never free.
    max_invalid_calls: int | None = None
    #: v2: seconds of the run deadline kept for the review and the repair.
    review_reserve_s: int | None = None
    max_repairs: int | None = None
    max_hard_submissions_per_phase: int | None = None
    #: Declared limits on tokens and cost, and whether anything enforces them.
    #: ``observed_only``: measured after each response, never a hard cap.
    token_limits: dict[str, Any] | None = None
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def sha256(self) -> str:
        """The budget as a hash, for arms that must share it (#50)."""
        from ...domain.provenance import content_sha256

        return content_sha256(self.to_dict())


_DETERMINISTIC = {
    Intent.ANALYSIS.value, Intent.ANALYSIS_BATCH.value,
    Intent.STRUCTURE_RECOGNITION.value,
    Intent.CLARIFICATION_REQUIRED.value, Intent.OUT_OF_SCOPE.value,
}


def effective_run_budget(
    intent: str, policy: PolicySettings, runtime: RuntimeSettings
) -> EffectiveRunBudgetV1:
    """The budget a run of ``intent`` gets under these settings."""
    if intent in _DETERMINISTIC:
        deadline = (
            policy.structure_recognition_deadline_s
            if intent == Intent.STRUCTURE_RECOGNITION.value
            else policy.run_deadline_s
        )
        return EffectiveRunBudgetV1(
            intent=intent, deadline_s=deadline, turn_deadline_s=None,
            requested_step_cap=None, max_tool_calls=None, max_searches=None,
            max_evidence_reads=None, max_identical_calls=None,
            max_answer_candidates=None, max_correction_turns=None,
        )
    if intent == Intent.BUILD_REPORT.value:
        return EffectiveRunBudgetV1(
            intent=intent,
            deadline_s=policy.report_build_deadline_s,
            turn_deadline_s=runtime.report_turn_deadline_s,
            requested_step_cap=runtime.max_steps_report,
            max_tool_calls=policy.max_tool_calls_per_report_build,
            max_searches=None, max_evidence_reads=None,
            max_identical_calls=MAX_IDENTICAL_CALLS,
            max_answer_candidates=None,
            # report_synthesis.py: one refused submission may be corrected.
            max_correction_turns=1,
        )
    decision_support = intent == Intent.DECISION_SUPPORT.value
    return EffectiveRunBudgetV1(
        intent=intent,
        deadline_s=policy.run_deadline_s,
        turn_deadline_s=runtime.turn_deadline_s,
        requested_step_cap=(
            runtime.max_steps_research
            if intent in (Intent.EVIDENCE_RESEARCH.value, Intent.DECISION_SUPPORT.value)
            else runtime.max_steps_qa
        ),
        max_tool_calls=policy.max_tool_calls_per_run,
        max_searches=decision_support_limit("max_searches") if decision_support else None,
        max_evidence_reads=(
            decision_support_limit("max_evidence_reads") if decision_support else None
        ),
        max_identical_calls=MAX_IDENTICAL_CALLS,
        max_answer_candidates=policy.max_answer_candidates_per_run,
        max_correction_turns=max(0, policy.max_answer_candidates_per_run - 1),
        max_full_text_reads=(
            decision_support_limit("max_full_text_reads") if decision_support else None
        ),
        preset=_preset_name(),
        **(_v2_fields() if decision_support else {}),
    )


def _v2_fields() -> dict[str, Any]:
    from ...platform.config import run_budget_preset

    _, preset = run_budget_preset()
    accounting = str(preset.get("call_accounting") or "action-read-ceiling-v1")
    return {
        "call_accounting": accounting,
        "reserved_submission_slots": preset.get("reserved_submission_slots"),
        "max_invalid_calls": preset.get("max_invalid_calls"),
        "review_reserve_s": preset.get("review_reserve_s"),
        "max_repairs": preset.get("max_repairs"),
        "max_hard_submissions_per_phase": preset.get("max_hard_submissions_per_phase"),
        "token_limits": {
            "max_total_tokens_per_run": preset.get("max_total_tokens_per_run"),
            "max_output_tokens_per_turn": preset.get("max_output_tokens_per_turn"),
            "max_cost_per_run": preset.get("max_cost_per_run"),
            "enforcement": "observed_only",
        },
    }


def budget_matrix(policy: PolicySettings, runtime: RuntimeSettings) -> dict[str, dict[str, Any]]:
    """Every live intent's budget, for a manifest."""
    from ..investigation import effort

    matrix = {
        intent.value: effective_run_budget(intent.value, policy, runtime).to_dict()
        for intent in Intent
        if intent not in (Intent.REPORT_QA, Intent.EVIDENCE_RESEARCH, Intent.ATTRIBUTION)
    }
    decision = matrix[Intent.DECISION_SUPPORT.value]
    decision["adaptive_limits"] = effort.policy_summary(decision)
    return matrix


def _preset_name() -> str | None:
    from ...platform.config import run_budget_preset

    return run_budget_preset()[0]
