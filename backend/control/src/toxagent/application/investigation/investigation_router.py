"""The four serving routes (#68, §4.1 and §4.2).

§4.1 splits what one product surface was doing into four routes with
different costs: reading an artifact, investigating a question, updating an
assessment after new input, and comparing candidates. The product already
routes by *intent* -- analysis, decision support, report -- which is a
different axis: it says which pipeline runs, not how much investigation the
question deserves. A value lookup and a contradiction assessment are both
`decision_support` today, and they were both paying for the full loop.

The rules, in §4.2's order, and the reasons they are in that order:

* **Explicit subject and artifact first.** A question about a bound screening
  with a named artifact is answerable from what the run already holds, and a
  router that reaches for a classifier before checking that spends a model
  call to learn something the binding already stated.
* **A classifier only for the ambiguous rest, and it may return
  "undetermined".** §4.2 requires that route to exist: asking the researcher
  which subject they mean is a better answer than guessing between two
  compounds.
* **Keywords never decide a research question.** §4.2 names this directly --
  "Không dùng keyword 'safe' để tự quyết toàn bộ câu hỏi nghiên cứu". So the
  lookup markers here can only route a question whose subject and artifact are
  *already* bound, and any comparison, assessment or source marker in the text
  takes the question out of the lookup route regardless of what else it
  contains. The source markers are the guard against the costlier mistake: the
  read route has no search, so a literature question sent there cannot be
  answered, only declined.
* **Every decision carries reason codes.** Routing errors and the classifier's
  own cost have to be reported separately from task success (§4.2), and a
  decision nobody can attribute cannot be counted as an error.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from ..conversation.intent_matching import matched_terms, normalize
from ..conversation.intent_router import RESEARCH_TERMS

ROUTE_SCHEMA_VERSION = "serving-route-v1"

#: Read or explain what the run already holds.
READ_EXPLAIN = "read_explain"
#: Investigate a question against sources.
INVESTIGATE = "investigate"
#: Re-assess after new input or a changed premise.
UPDATE = "update"
#: Compare several candidates under declared criteria.
COMPARE_BATCH = "compare_batch"
#: The subject or the task is not determined; ask rather than guess.
UNDETERMINED = "undetermined"

ROUTES = (READ_EXPLAIN, INVESTIGATE, UPDATE, COMPARE_BATCH, UNDETERMINED)

# Every list below is matched as whole words and phrases after NFC
# normalisation (``conversation.intent_matching``, the matcher the message
# router has used since P1-9), so a list spells out the forms it means:
# "safe" is not "safety", and a decomposed Vietnamese "là gì" is the same
# phrase as a composed one. This router used ``marker in text``: a question
# typed with decomposed diacritics matched no Vietnamese marker at all.

#: Phrases that mark a question as reading a value, label or status. They may
#: only move a question that is already bound to a subject and an artifact,
#: and never one that also carries an assessment or a source marker.
_LOOKUP_MARKERS = (
    "what is", "what's", "what was", "show me", "which stage", "did it run",
    "has it run", "what does the model say", "what did the model",
    "là gì", "bao nhiêu", "đã chạy", "đã có chưa", "trạng thái", "cho tôi xem",
    "cho mình xem",
)

#: The shapes of a question that asks what an artifact says, rather than the
#: literal phrases above. Live (2026-10-29, arm E) the literal list matched
#: none of "What does the predictor say about hERG", "What did the activity
#: model estimate" or "What does the screening say", and every read went
#: down the full loop. Same rule as the markers: these only move a question
#: whose subject and artifact are bound and that asks for no judgement.
_LOOKUP_PATTERNS = tuple(re.compile(p) for p in (
    r"\bwhat (?:does|did|do) (?:[\w-]+ ){0,5}?(?:say|says|estimate|predict|report|show|give)\b",
    r"\bwhat (?:is|was|are|were) (?:[\w-]+ ){0,4}?(?:label|score|status|probability|"
    r"estimate|value|decision|threshold|interval)s?\b",
    r"\b(?:did|has|was) (?:[\w-]+ ){0,4}?(?:stage|step) (?:run|ran|fail|failed|complete|completed)\b",
    # "Mô hình dự đoán gì cho Tox21?" -- what does the model predict.
    r"\b(?:mô hình|model|predictor) (?:[\w-]+ ){0,3}?(?:dự đoán|ước tính) (?:[\w-]+ ){0,2}?gì\b",
))

#: Asking which of an artifact's readings stand out: "which Tox21 signals are notable". It is a
#: read of what the run holds -- every assay of the analysis, listed -- not a judgement about what
#: they mean, and it used to fall to the full loop, which then read the twelve assays one call at a
#: time (four live runs of one such question, 2026-12-28/29: 13 to 15 reads, 17 to 25 tool calls).
#: Same rule as the other lookup shapes: it only moves a question whose subject and artifact are
#: bound and that asks for no judgement and names no outside source.
_SCAN_PATTERNS = tuple(re.compile(p) for p in (
    r"\b(?:which|what) (?:[\w-]+ ){0,3}?(?:signals?|assays?|flags?) (?:[\w-]+ ){0,3}?"
    r"(?:notable|noteworthy|stand out|stands out|active|flagged|positive|fired|triggered)\b",
    r"\b(?:any|are there (?:any )?) ?(?:[\w-]+ ){0,2}?(?:notable|noteworthy) (?:[\w-]+ ){0,3}?"
    r"(?:signals?|assays?|flags?)\b",
    # "Có tín hiệu Tox21 nào đáng chú ý?" -- which signals stand out.
    r"\b(?:tín hiệu|assay) (?:[\w-]+ ){0,3}?nào (?:[\w-]+ ){0,3}?"
    r"(?:đáng chú ý|đáng lưu ý|nổi bật|dương tính|hoạt động|active)\b",
))

#: Asking for a named field of an artifact: an ask-verb and a field noun
#: together ("give me the decision threshold", "cho tôi biết nhãn hERG"). Either
#: alone is not a lookup -- "tell me about the literature" has the verb, and
#: "is the probability reliable" has the noun.
_ASK_VERBS = (
    "give me", "tell me", "report", "show", "list", "state",
    "cho tôi biết", "cho mình biết", "nêu", "liệt kê",
)
_FIELD_NOUNS = (
    "probability", "label", "threshold", "applicability", "status", "score", "interval",
    "prediction", "xác suất", "nhãn", "ngưỡng", "trạng thái", "điểm", "dự đoán",
    "khoảng tin cậy",
)

#: Phrases that mean the researcher is asking for a judgement, not a field.
#: Any of these outranks every lookup marker: a question that asks whether two
#: things disagree is not answered by printing one of them.
_ASSESSMENT_MARKERS = (
    "contradict", "contradicts", "contradicted", "contradicting", "contradiction",
    "contradictions", "contradictory", "disagree", "disagrees", "disagreement",
    "conflict", "conflicts", "conflicting", "safe", "safety", "unsafe", "safely",
    "risk", "risks", "risky", "should we", "why", "explain why", "is it consistent",
    "margin", "margins", "recommend", "recommends", "recommended", "recommendation",
    "recommendations", "interpret", "interprets", "interpretation", "interpreting",
    "reliable", "trust", "trustworthy", "confident",
    "mâu thuẫn", "bất đồng", "có nên", "vì sao", "tại sao", "giải thích",
    "khuyến nghị", "an toàn", "rủi ro", "nguy cơ", "đáng tin",
)

#: Phrases that mean the answer is in sources outside the run's artifacts. The
#: read route has no search, so a question that asks what the literature says
#: cannot be answered there, whatever else its wording looks like ("What does
#: the literature say about caffeine and hERG?" matches a lookup pattern).
#: Outranks every lookup marker, like the assessment markers.
_SOURCE_MARKERS = (
    *RESEARCH_TERMS, "search", "mechanism", "mechanisms",
    "tìm kiếm", "cơ chế", "đối chiếu", "phản biện", "phản chứng", "chuyên sâu",
)

#: Phrases that mean the researcher just supplied something new.
_UPDATE_MARKERS = (
    "i measured", "i have a", "i found", "now that", "update", "updated", "updates",
    "recompute", "recomputed", "instead of", "correction", "corrected",
    "tôi đo", "tôi có", "tôi tìm thấy", "cập nhật", "tính lại", "sửa lại",
)

_COMPARE_MARKERS = (
    "compare", "compares", "compared", "comparing", "comparison", "rank", "ranked",
    "ranking", "which of", "versus", "vs", "shortlist", "candidates",
    "so sánh", "xếp hạng", "ứng viên",
)


@dataclass(frozen=True, slots=True)
class RouteDecision:
    route: str
    #: ``high`` when a declared fact decided it, ``low`` when wording did.
    confidence: str = "low"
    reason_codes: tuple[str, ...] = ()
    #: What the researcher has to answer before a route can be chosen.
    clarification: str = ""
    #: True when a model call was spent deciding. Measured separately from
    #: task success, per §4.2.
    classifier_used: bool = False
    schema_version: str = ROUTE_SCHEMA_VERSION
    detail: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "schema_version": self.schema_version, "route": self.route,
            "confidence": self.confidence, "reason_codes": list(self.reason_codes),
            "classifier_used": self.classifier_used,
        }
        if self.clarification:
            data["clarification"] = self.clarification
        if self.detail:
            data["detail"] = dict(self.detail)
        return data


def _has(text: str, markers: Sequence[str]) -> str | None:
    """The first marker present as whole words, else ``None``. No negation: a
    marker that asks for judgement or sources counts even after "do not"."""
    found = matched_terms(text, markers, negators=None)
    return found[0] if found else None


def _matches(text: str, patterns: Sequence[re.Pattern]) -> str | None:
    normalised = normalize(text)
    for pattern in patterns:
        found = pattern.search(normalised)
        if found:
            return found.group(0)
    return None


def _asks_for_field(text: str) -> str | None:
    verb, noun = _has(text, _ASK_VERBS), _has(text, _FIELD_NOUNS)
    return f"{verb} + {noun}" if verb and noun else None


def classify(
    *,
    question: str,
    has_subject: bool,
    artifact_refs: Sequence[str] = (),
    stale_claims: Sequence[str] = (),
    new_researcher_input: bool = False,
    candidate_count: int = 1,
) -> RouteDecision:
    """Which route this turn takes, from what the server already knows.

    Deterministic, and deliberately so: it is the cheap check §4.2 puts before
    any classifier. ``classifier_used`` stays false here, so a deployment that
    adds a model-backed fallback for the undetermined case can report its cost
    without this function's decisions being counted into it.
    """
    text = question or ""
    codes: list[str] = []

    # A premise moved, or the researcher supplied something: the question is
    # about what changes, whatever else its wording suggests. This outranks
    # the lookup route because a value read from a stale claim is wrong.
    if stale_claims:
        codes.append("stale_claims_present")
        return RouteDecision(UPDATE, confidence="high", reason_codes=tuple(codes),
                             detail={"stale_claims": list(stale_claims)})
    if new_researcher_input or _has(text, _UPDATE_MARKERS):
        codes.append("researcher_supplied_input" if new_researcher_input else "update_wording")
        return RouteDecision(
            UPDATE, confidence="high" if new_researcher_input else "low",
            reason_codes=tuple(codes),
        )

    # Comparing published studies with no bound molecule is not a request
    # to compare the session's (nonexistent) candidate analyses.
    if not has_subject:
        return RouteDecision(
            INVESTIGATE, confidence="high", reason_codes=("subjectless_research",),
        )

    compare = _has(text, _COMPARE_MARKERS)
    if compare:
        # Wording asks for a comparison; the session decides whether one can
        # be served. Several subjects in a session is not, on its own, a
        # request to compare them -- that would send every question asked in
        # a multi-compound session down the batch route.
        if candidate_count > 1:
            codes.extend(["compare_wording", "several_candidates"])
            return RouteDecision(
                COMPARE_BATCH, confidence="high", reason_codes=tuple(codes),
                detail={"candidates": candidate_count, "marker": compare},
            )
        if _has(text, RESEARCH_TERMS):
            # The comparison is between sources, or a prediction and the
            # literature. A second molecule would not answer this question.
            return RouteDecision(
                INVESTIGATE, confidence="medium", reason_codes=("compare_sources",),
                detail={"marker": compare},
            )
        return RouteDecision(
            UNDETERMINED, confidence="high",
            reason_codes=("compare_wording", "one_candidate"),
            clarification="This session holds one candidate. Which others should it be "
                          "compared with?",
            detail={"candidates": candidate_count, "marker": compare},
        )

    assessment = _has(text, _ASSESSMENT_MARKERS)
    if assessment:
        codes.append("assessment_wording")
        return RouteDecision(INVESTIGATE, confidence="low", reason_codes=tuple(codes),
                             detail={"marker": assessment})

    sourcing = _has(text, _SOURCE_MARKERS)
    if sourcing:
        codes.append("source_wording")
        return RouteDecision(INVESTIGATE, confidence="low", reason_codes=tuple(codes),
                             detail={"marker": sourcing})

    lookup = (_has(text, _LOOKUP_MARKERS) or _matches(text, _LOOKUP_PATTERNS)
              or _matches(text, _SCAN_PATTERNS) or _asks_for_field(text))
    if lookup and has_subject and artifact_refs:
        # Only here: subject bound, artifact in hand, and nothing in the text
        # asking for a judgement.
        codes.extend(["subject_bound", "artifact_available", "lookup_wording"])
        return RouteDecision(READ_EXPLAIN, confidence="high", reason_codes=tuple(codes),
                             detail={"marker": lookup, "artifacts": list(artifact_refs)})

    codes.append("default_investigate")
    return RouteDecision(INVESTIGATE, confidence="low", reason_codes=tuple(codes))


#: Routes whose turn must not open hypotheses or load skills (§4.2): a value
#: read does not need eight competing explanations.
LIGHT_ROUTES: frozenset[str] = frozenset({READ_EXPLAIN, UNDETERMINED})

#: The capability profile each route runs under (§4.1 "Cách chạy"). A light
#: route gets the reads and the answer and nothing else: no search, no case
#: writes, no skills -- which is what makes it cheaper rather than merely
#: labelled cheaper.
READ_PROFILE = "decision_support_read"
FULL_PROFILE = "decision_support"
LITERATURE_PROFILE = "decision_support_literature"
LITERATURE_REPAIR_PROFILE = "decision_support_literature_repair"


#: What a repair turn runs under when the investigator ran under FULL_PROFILE.
#: A repair rewrites one answer; it does not investigate (REPAIR_INSTRUCTIONS
#: says so). Offering it the full loop's 23 tool schemas was most of the
#: turn's prompt and let it do what it was told not to. It keeps the reads that
#: re-check a source and the way to finish, nothing else.
REPAIR_PROFILE = "decision_support_repair"


def opens_hypotheses(route: str) -> bool:
    return route not in LIGHT_ROUTES


def profile_for(route: str, *, subjectless: bool = False) -> str:
    if subjectless:
        return LITERATURE_PROFILE
    return READ_PROFILE if route in LIGHT_ROUTES else FULL_PROFILE


def repair_profile_for(profile: str) -> str:
    """The profile a repair turn runs under, given the investigator's.

    Only the full loop is narrowed. A read route's repair already runs under
    the read profile, which has no search, writes or skills to take away.
    """
    if profile == LITERATURE_PROFILE:
        return LITERATURE_REPAIR_PROFILE
    return REPAIR_PROFILE if profile == FULL_PROFILE else profile


_WORD = re.compile(r"[a-z0-9]+")


def query_signature(query: str) -> str:
    """A query's identity for "have I already searched this" (§5.4, §6.2).

    Word set, not the string: a turn that reorders two words has not asked a
    new question, and letting it count as one is how a run spends its search
    budget three times on one query.
    """
    return " ".join(sorted(set(_WORD.findall((query or "").casefold()))))
