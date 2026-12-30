"""Prefixed identifiers.

Every entity id carries its type in the string itself: ``obs_9f2c...``. The
alternative — bare UUIDs — costs nothing until the day a claim cites an
``evidence_id`` where an ``observation_id`` belongs, and the lookup returns
nothing rather than telling you the reference was the wrong kind of thing. Here
that is a ``ValueError`` at the boundary.

The prefix is part of the stored primary key, so an id read out of a database
row, a log line, or a model-authored answer is self-describing without a
schema to consult.
"""
from __future__ import annotations

import re
from typing import Final
from uuid import uuid4

SESSION: Final = "ses"
MESSAGE: Final = "msg"
PART: Final = "prt"
RUN: Final = "run"
ANALYSIS: Final = "ana"
OBSERVATION: Final = "obs"
EVIDENCE: Final = "evd"
ANSWER: Final = "ans"
CLAIM: Final = "clm"
EVENT: Final = "evt"
RUNTIME_BINDING: Final = "rtb"
ATTACHMENT: Final = "att"
TOOL_CALL: Final = "call"
CAPABILITY: Final = "cap"
RUNTIME_USAGE: Final = "use"
CASE: Final = "case"
PLAN: Final = "plan"
STEP: Final = "step"
CONFLICT: Final = "con"
GAP: Final = "gap"
CONNECTION: Final = "conn"
#: Report builder (spec docs/spec/TOXAGENT_REPORT_BUILDER_PLAN.md sections 5.2, 5.5).
REPORT: Final = "rpt"
REPORT_BUILD: Final = "rpb"
FIGURE: Final = "fig"
EXPLANATION: Final = "xpl"
SYNTHESIS: Final = "syn"
RENDERING: Final = "rnd"
#: Adaptive decision support (docs/spec/TOXAGENT_ADAPTIVE_DECISION_SUPPORT_PLAN_VI.md
#: section 9.3, ADR 0010). A proposition is the question one turn is
#: answering; an evidence relation is one source's assessed bearing on one
#: proposition. Distinct from REPORT's SYNTHESIS/CONFLICT, which are the
#: report-build capability's own, narrower types (report.py::EvidenceRelation,
#: EvidenceSynthesis) — this is the decision_support capability's.
PROPOSITION: Final = "prop"
EVIDENCE_RELATION: Final = "evr"
#: A durable, cross-turn investigation (domain/scientific_case.py, ADR 0012).
#: Deliberately not CASE: that prefix belongs to the superseded kernel's
#: CaseState, and an id of one must never resolve as the other.
SCIENTIFIC_CASE: Final = "scase"
#: A proposed skill awaiting expert review (domain/skill_draft.py, W9-11).
SKILL_DRAFT: Final = "skd"
#: Activity-guided screening. Activity remains a separate measurement from the
#: toxicity analysis (`ANALYSIS`); the workflow links the two without merging
#: their scientific semantics.
ACTIVITY_SNAPSHOT: Final = "act"
PRIORITISATION: Final = "pri"
SCREENING: Final = "scr"
#: A figure drawn beside an answer (domain/figure_spec.py). Distinct from FIGURE,
#: which is the report builder's: an answer's figure is a spec the server draws
#: from stored values, never an image somebody supplied.
ANSWER_FIGURE: Final = "afg"

PREFIXES: Final[frozenset[str]] = frozenset(
    {
        SESSION, MESSAGE, PART, RUN, ANALYSIS, OBSERVATION, EVIDENCE, ANSWER,
        CLAIM, EVENT, RUNTIME_BINDING, ATTACHMENT, TOOL_CALL, CAPABILITY, RUNTIME_USAGE,
        CASE, PLAN, STEP, CONFLICT, GAP, CONNECTION,
        REPORT, REPORT_BUILD, FIGURE, EXPLANATION, SYNTHESIS, RENDERING,
        PROPOSITION, EVIDENCE_RELATION, SCIENTIFIC_CASE, SKILL_DRAFT,
        ACTIVITY_SNAPSHOT, PRIORITISATION, SCREENING, ANSWER_FIGURE,
    }
)

_PATTERN: Final = re.compile(r"^([a-z]{3,5})_([0-9a-f]{32})$")


def new_id(prefix: str) -> str:
    """Mint an identifier. ``prefix`` must be one of the declared kinds."""
    if prefix not in PREFIXES:
        raise ValueError(f"unknown id prefix {prefix!r}; declare it in domain.ids")
    return f"{prefix}_{uuid4().hex}"


def is_id(value: object, prefix: str | None = None) -> bool:
    if not isinstance(value, str):
        return False
    match = _PATTERN.match(value)
    if match is None:
        return False
    return prefix is None or match.group(1) == prefix


def require_id(value: object, prefix: str, *, field: str = "id") -> str:
    """Validate an identifier's kind, naming the field for the error message."""
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string, got {type(value).__name__}")
    match = _PATTERN.match(value)
    if match is None:
        raise ValueError(f"{field} is not a ToxAgent identifier: {value!r}")
    actual = match.group(1)
    if actual != prefix:
        raise ValueError(
            f"{field} must be a {prefix!r} identifier, got a {actual!r} one: {value!r}"
        )
    return value
