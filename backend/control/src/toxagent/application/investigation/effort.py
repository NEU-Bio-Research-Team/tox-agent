"""Cost and evidence obligations, separate from intent and tool permissions.

Select the envelope once at admission. A named study preset is a hard upper
bound, never a number a phrase like 'deep research' can override. Depth is
about distinct records actually read, not a minimum number of tool calls.
"""
from __future__ import annotations

from typing import Any, Mapping

from ..conversation.intent_matching import mentions
from ..conversation.intent_router import RESEARCH_TERMS

VERSION = "research-effort-v1"
_SYNTHESIS = (
    "deep research", "in depth", "comprehensive", "systematic review", "meta analysis",
    "counterevidence", "counter evidence", "conflicting", "contradictory", "reconcile",
    "independent sources", "primary studies", "multiple sources", "all three", "all contexts",
    "chuyên sâu", "nghiên cứu sâu", "nghiên cứu kỹ", "nghiên cứu kĩ", "thật kỹ", "thật kĩ",
    "toàn diện", "có hệ thống", "phản chứng",
    "phân tích gộp", "phản biện", "mâu thuẫn", "bằng chứng trái chiều", "đối chiếu",
    "nhiều nguồn", "nguồn độc lập", "nghiên cứu gốc", "cả ba", "cả 3", "all 3", "mọi khía cạnh",
)
_COMPARISON = ("compare", "comparison", "versus", "vs", "contrast", "so sánh", "khác nhau")
_SOURCES = (*RESEARCH_TERMS, "review", "tổng hợp", "tổng quan")
_QUICK = ("briefly", "quickly", "short answer", "one sentence", "ngắn gọn", "trả lời nhanh",
          "tóm tắt ngắn", "một câu")

# The deployment and the per-run manifest both expose the selected limits.
# Tool calls and model requests are different: one request can batch reads.
_LITERATURE_LIMITS = {
    "focused": dict(max_searches=2, max_evidence_reads=3, max_full_text_reads=1,
                    max_tool_calls=8, requested_step_cap=8, turn_deadline_s=90),
    "standard": dict(max_searches=4, max_evidence_reads=6, max_full_text_reads=3,
                     max_tool_calls=16, requested_step_cap=14, turn_deadline_s=180),
    "deep": dict(max_searches=6, max_evidence_reads=12, max_full_text_reads=6,
                 max_tool_calls=30, requested_step_cap=26, turn_deadline_s=420),
}
_EVIDENCE_LIMITS = ("max_searches", "max_evidence_reads", "max_full_text_reads")
_REPAIR_SECONDS = {"focused": 45, "standard": 60, "deep": 90}
_PHASE_STEPS = {"review_initial": 3, "review_final": 3, "semantic_repair": 4}
_READ_STEPS = 6


def stall_limit(budget: Mapping[str, Any]) -> int:
    return 3 if budget.get("research_effort") == "deep" else 2


def _select(question: str, *, subjectless: bool) -> tuple[str, str]:
    if mentions(question, _SYNTHESIS):
        return "deep", "synthesis_or_disagreement"
    if mentions(question, _COMPARISON) and (subjectless or mentions(question, _SOURCES)):
        return "deep", "compare_evidence"
    if not subjectless:
        return "standard", "bound_case"
    if mentions(question, _QUICK) or not mentions(question, _SOURCES):
        return "focused", "focused_question"
    return "standard", "literature_request"


def _limits(base: Mapping[str, Any], level: str, *, subjectless: bool) -> dict[str, int]:
    caps = _LITERATURE_LIMITS[level]
    chosen: dict[str, int] = {}
    for key, value in caps.items():
        if not subjectless and (level != "deep" or key not in _EVIDENCE_LIMITS):
            continue
        # Only the unpreset evidence defaults are tiered. Operator limits on
        # time, steps, total calls and tokens always win.
        if key == "max_tool_calls":
            # v2 counts submissions too. Do not let its six reserved slots
            # silently reduce a focused search to two gathering calls.
            reserved = int(base.get("reserved_submission_slots") or 0)
            chosen[key] = min(value + reserved, base[key])
        elif key in _EVIDENCE_LIMITS and not base.get("preset"):
            chosen[key] = value
        else:
            chosen[key] = min(value, base[key])
    return chosen


def for_question(base: Mapping[str, Any], question: str, *, subjectless: bool) -> dict[str, Any]:
    level, reason = _select(question, subjectless=subjectless)
    return {
        **base, **_limits(base, level, subjectless=subjectless),
        "effort_policy": VERSION, "research_effort": level, "effort_reason": reason,
        "literature_only": subjectless,
        "repair_deadline_s": min(_REPAIR_SECONDS[level], base["turn_deadline_s"]),
    }


def policy_summary(base: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "version": VERSION,
        "literature": {level: _limits(base, level, subjectless=True)
                       for level in _LITERATURE_LIMITS},
        "deep_bound": _limits(base, "deep", subjectless=False),
        "phase_step_caps": dict(_PHASE_STEPS), "read_step_cap": _READ_STEPS,
        "repair_deadlines_s": {k: min(v, base["turn_deadline_s"]) for k, v in _REPAIR_SECONDS.items()},
    }


def step_cap(configured: int, budget: Mapping[str, Any], *, phase: str, read: bool) -> int:
    if not budget:
        return configured
    admitted = min(configured, int(budget.get("requested_step_cap", configured)))
    return min(admitted, _PHASE_STEPS.get(phase, _READ_STEPS if read else admitted))
