"""Grounded answers, their claims and evidence, figures, releases and development postures.

Split out of the single ``api/responses.py``; see ``api/responses/__init__.py``."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from .common import _Response

ClaimKind = Literal[
    "numeric", "classification", "scientific", "comparison", "limitation", "recommendation",
]
LimitationCode = Literal[
    "uncalibrated_probability", "applicability_is_rule_based", "attribution_not_causality",
    "endpoint_unavailable", "evidence_scope_limited", "screening_not_safety_assessment",
    "evidence_full_text_not_read",
    "activity_interval_is_marginal_coverage", "pic50_not_therapeutic_efficacy",
    "activity_model_not_admitted", "policy_decision_not_a_measurement",
    "toxicity_not_run_not_negative", "user_supplied_value_not_verified",
    "background_not_measurement", "knowledge_pack_not_approved",
]


class EvidenceSpan(_Response):
    evidence_id: str
    locator: str


class Claim(_Response):
    claim_id: str
    kind: ClaimKind
    text: str
    transform: str
    citation_ids: list[str]
    observation_id: str = None
    field_path: str = None
    source_value: float | int | str | bool = None
    rendered_value: str = None
    input_claim_ids: list[str] = None
    #: The passages of cited records this claim quotes (#43); absent when none.
    evidence_spans: list[EvidenceSpan] = None
    #: The draft's own label (grounded-answer v2), stable across a repair (#47).
    local_ref: str = None
    #: Where the answer's markdown places this claim: (start, end) in UTF-16 code
    #: units, one span per placement. Absent for an answer written before spans
    #: were recorded; a reader must then not guess which claim a number belongs to.
    marks: list[list[int]] = None
    #: For a classification claim about the evidence ladder: the value in words, in the session's
    #: language (``found`` -> "tìm thấy"). Display only, computed on read and never stored;
    #: ``rendered_value`` stays the raw canonical value the validator checked.
    display_value: str = None


class Limitation(_Response):
    code: LimitationCode
    text: str


class RecommendedNextStep(_Response):
    text: str
    basis_claim_ids: list[str]


class AnswerReleaseView(_Response):
    """How the answer was released under the release gate (#47). Only
    ``reviewed`` and ``repaired_and_reviewed`` mean the review passed."""

    answer_id: str
    outcome: Literal[
        "reviewed", "repaired_and_reviewed", "released_with_unresolved_review", "ungated",
        "fallback",
    ]
    semantically_passed: bool
    reviews: list[dict[str, Any]]
    repair: dict[str, Any] | None
    unresolved_claim_ids: list[str]
    ungated_reason: str | None
    replaced_answer_id: str | None
    released_at: str


class GroundedAnswer(_Response):
    schema_version: str
    answer_id: str
    run_id: str
    answer_markdown: str
    claims: list[Claim]
    limitations: list[Limitation]
    recommended_next_steps: list[RecommendedNextStep]
    candidate_generation: int
    is_fallback: bool
    content_sha256: str
    created_at: str
    #: Present when the answer went through the release gate.
    release: AnswerReleaseView | None = None
    #: #47: the run's result under a declared release policy -- disposition,
    #: review status, policy. Absent before one was declared.
    result: dict[str, Any] | None = None


class AnswerVisual(_Response):
    """One figure the server drew from an observation (report/answer_visuals.py).
    ``svg`` is sanitized: allow-listed elements only, nothing that fetches or runs."""

    visual_id: str
    kind: str
    title: str
    caption: str
    alt_text: str
    svg: str
    observation_id: str
    content_sha256: str
    renderer_version: str
    media_type: str
    #: The data the figure is drawn from, typed, for a client that draws it itself; ``None`` for a
    #: figure that is only a picture. The client moves a cut-off to look and decides nothing.
    data: dict[str, Any] | None = None
    #: Set on a figure that was drawn from a stored spec (0035): which spec, which revision of
    #: it, and who asked ("server" when the question asked, "user" when the reader did).
    figure_id: str = None
    figure_revision: int = None
    figure_created_by: str = None


class AnswerSummary(_Response):
    """What the independent check found, as one statement the page can set above the answer
    (report/answer_visuals.py ``compose_summary``). Server text in the session's language; the
    model wrote none of it."""

    verdict: str
    verdict_label: str
    sentence: str
    values: str
    observation_id: str


class FigureCreated(_Response):
    figure_id: str
    kind: str
    revision: int
    #: False when the identical figure was already shown and nothing was added.
    created: bool


class HiddenFigure(_Response):
    figure_id: str
    target: str


class UndrawnFigure(_Response):
    figure_id: str
    reason: str | None = None


class AnswerVisualsResponse(_Response):
    answer_id: str
    visuals: list[AnswerVisual]
    summary: AnswerSummary | None = None
    #: True when the figures could not be drawn: the summary above is still
    #: the stored check's own statement, and an empty list does not mean the
    #: check drew nothing.
    visuals_unavailable: bool = None
    #: Specs of this answer that could not be drawn, and why in the server's words.
    undrawn_figures: list[UndrawnFigure] = None
    #: Figures of the independent-evidence check the reader asked not to see, each with the
    #: request that hides it: removing the request shows the figure again.
    hidden_figures: list[HiddenFigure] = None


class ScenarioOutcome(_Response):
    verdict: str
    verdict_label: str
    mode: str
    why_undetermined: str | None
    independent_origins: int
    proposal_direction: str | None


class ScenarioSource(_Response):
    ref: str
    rung: str
    kind: Literal["measurement", "statement", "theory"]
    side: str = None
    written: str = None
    unit: str = None
    relation: str = None
    molecule: str = None
    origin: str = None
    similarity: float = None
    set_aside: bool


class ScenarioSetAside(_Response):
    ref: str
    reason: Literal["named", "same_document"]


class StandingScenario(_Response):
    """The independent-evidence check with some sources set aside, on a copy.
    Computed on request and never stored: the record is exactly what it was."""

    schema_version: str
    label: Literal["hypothetical"]
    record_changed: Literal[False]
    observation_id: str | None
    base: ScenarioOutcome
    scenario: ScenarioOutcome
    changed: list[str]
    unchanged: list[str]
    asked: list[str]
    set_aside: list[ScenarioSetAside]
    unknown_refs: list[str]
    missing: list[str]
    sources: list[ScenarioSource]
    sentence: str


class ComparedPassage(_Response):
    locator: str
    section: str
    kind: str
    text: str


class PassageComparison(_Response):
    evidence_id: str
    a: ComparedPassage
    b: ComparedPassage
    #: The numbers each passage states (``a``, ``b``), those only in one (``only_in_a``,
    #: ``only_in_b``), values written in different units (``same_value_written_differently``)
    #: and ``agree``. Numbers only: it does not say which passage is right.
    numbers: dict[str, Any]
    note: str


class SourceStatusResult(_Response):
    evidence_id: str
    doi: str | None
    #: retracted, partially_retracted, expression_of_concern, corrected, no_notice_found,
    #: unavailable or no_doi. "no_notice_found" never means "nothing is wrong".
    state: str
    label: str
    notices: list[dict[str, Any]]
    checked_at: str | None
    #: True when a retraction took the record out of use for new answers.
    record_rejected: bool
    #: Claims that cite the record; listed for review, never rewritten.
    affected_claims: list[dict[str, Any]]


class KnowledgePackSummary(_Response):
    pack_id: str
    version: str
    title: str
    owner: str
    description: str
    approval: dict[str, Any]
    content_sha256: str
    created_on: str
    origin: str
    notes: str
    sources: int
    passages: int
    assets: int


class KnowledgePackList(_Response):
    packs: list[KnowledgePackSummary]


class KnowledgeAssetView(_Response):
    asset_ref: str
    kind: str
    label: str
    caption: str
    panel: str
    source: dict[str, Any]
    pack: dict[str, Any]
    rights: dict[str, str]
    #: How it may be shown: ``mode`` is embed (the product holds the file and the rights allow
    #: it), link_only (caption, licence and a link to the original) or unavailable.
    display: dict[str, str]


class KnowledgeAssetList(_Response):
    assets: list[KnowledgeAssetView]


class AnswerDraft(_Response):
    """One submission of a run as the model sent it (#47), with what the
    server made of it. The first is the raw draft; the accepted one is the
    candidate; the run's released answer is GET .../answers/{id}."""

    generation: int
    schema_version: str
    payload: dict[str, Any]
    #: ``candidate`` under the release gate (#47): accepted, awaiting review.
    outcome: Literal["accepted", "rejected", "candidate"]
    answer_id: str | None
    violations: list[dict[str, Any]]
    created_at: str
    #: #47: initial, hard_correction or semantic_repair; None before 0028.
    phase: Literal["initial", "hard_correction", "semantic_repair"] | None = None


class AnswerDraftList(_Response):
    drafts: list[AnswerDraft]


class ScreeningSummary(_Response):
    """A frozen activity screening attached to a session (#44): its subject
    and how far it got. The numbers are read through the activity tools."""

    screening_id: str
    status: str | None
    canonical_smiles: str | None
    target: dict[str, Any] | None
    assay_context: str | None
    intended_target_role: str | None
    toxicity_run: bool | None
    has_activity_estimate: bool
    has_prioritisation_decision: bool
    model_admitted: bool | None
    #: #44: whether the frozen record carries the toxicity analysis its
    #: toxicity stage produced, readable on replay without the predictor.
    has_toxicity_snapshot: bool = False
    #: AG-EVIDENCE: what the ligand is called, as the frozen record states it.
    ligand_names: list[str] = []
    record_sha256: str | None
    source: str
    attached_at: str


class LegacyRelease(_Response):
    """How a ``legacy``-policy run's answer was released: the gate's own
    record, read from ``answer_releases``. It says what the review did, not
    what the policy decided -- under ``legacy`` an unresolved review is still
    released, so ``outcome`` is the only truthful label."""

    outcome: Literal[
        "reviewed", "repaired_and_reviewed", "released_with_unresolved_review",
        "ungated", "fallback",
    ]
    semantically_passed: bool
    #: Reviewer rounds that ran to completion, and whether a repair turn ran.
    review_rounds: int
    repaired: bool
    unresolved_claim_count: int
    ungated_reason: str | None = None
    released_at: str


class RunResult(_Response):
    """What a decision-support run ended with under a declared release policy
    (#47). ``recorded`` false for a run before one was declared. Its review is
    then unknown unless ``legacy_release`` is present: a ``legacy`` run still
    went through the release gate, which keeps its own record."""

    run_id: str
    recorded: bool
    release_policy: str
    legacy_release: LegacyRelease | None = None
    schema_version: str | None = None
    disposition: Literal["publish", "partial_facts", "withhold"] | None = None
    review_status: str | None = None
    execution_outcome: str | None = None
    knowledge_outcome: str | None = None
    release_policy_sha256: str | None = None
    public_answer_id: str | None = None
    candidate_answer_id: str | None = None
    detail: dict[str, Any] = Field(default_factory=dict)
    created_at: str | None = None
    note: str | None = None


class LineageStage(_Response):
    index: int
    phase: str
    generation: int | None
    outcome: str | None
    answer_id: str | None
    #: The server accepted the draft as an answer (the hard validator passed).
    hard_valid: bool
    #: The stage the answer route serves; at most one, none when withheld.
    is_public: bool
    violation_codes: list[str]
    claim_count: int
    limitation_codes: list[str]
    #: A candidate's prose: audit material, never the answer.
    answer_markdown: str
    created_at: str | None


class LineageVerdict(_Response):
    claim_id: str | None
    key: str | None
    text: str | None
    verdict: str | None
    reason: str | None


class LineageReview(_Response):
    round: int
    phase: str
    status: str | None
    reason: str | None
    answer_id: str | None
    counts: dict[str, int]
    blocking_claim_ids: list[str]
    verdicts: list[LineageVerdict]


class LineageClaim(_Response):
    """One claim from the first hard-valid candidate to what the reader got,
    keyed by the draft's own label so a repair can be read claim by claim."""

    key: str
    kind: str | None
    candidate_text: str | None
    final_text: str | None
    change: Literal["kept", "reworded", "removed", "added"]
    verdicts: list[dict[str, Any]]


class LineageMissing(_Response):
    needed_inputs: list[str]
    unresolved_claim_ids: list[str]
    lost_limitation_codes: list[str]
    confirmed_fact_count: int
    reason: str | None
    failure_code: str | None


class RunStageLineage(_Response):
    """How the run's answer came to be what the researcher saw (AG-UI audit):
    drafts, review rounds, the repair's effect and what went missing."""

    schema_version: Literal["stage-lineage-v1"]
    run_id: str
    recorded: bool
    release_policy: str
    disposition: str | None
    review_status: str | None
    execution_outcome: str | None
    public_answer_id: str | None
    candidate_answer_id: str | None
    stages: list[LineageStage]
    reviews: list[LineageReview]
    claims: list[LineageClaim]
    repair: dict[str, Any] | None
    missing: LineageMissing


class ScreeningDetail(_Response):
    """One attached screening as the research UI reads it (#44): its subject,
    each stage's status, the artifacts it holds with their hashes, and that
    it is a replay whose model has or has not passed admission. Numbers are
    shown by the artifact card from the same canonical payloads the tools
    cite; nothing here is a policy computed by the client."""

    screening_id: str
    subject: dict[str, Any]
    subject_key: str
    intended_target_role: str | None
    status: str | None
    stages: dict[str, Any]
    activity_estimate: dict[str, Any] | None
    prioritisation_decision: dict[str, Any] | None
    artifact_refs: list[dict[str, Any]]
    required_limitations: list[str]
    mode: str
    serving: bool
    model_admitted: bool | None
    record_sha256: str
    attached_at: str


class ScreeningList(_Response):
    screenings: list[ScreeningSummary]
    #: Always "replay" until an admitted model is served (#54).
    mode: Literal["replay"]


class EvidenceFullTextView(_Response):
    """What was read of a record's full text (#43). Absent when nothing was
    asked; ``normalized_facts.text_access`` then says what the search knew."""

    state: Literal["full_text_retrieved", "access_failed"]
    reason: str | None
    full_text_id: str | None
    passage_count: int
    omitted: dict[str, int]
    run_id: str
    fetched_at: str
    #: #43: served_by, replay, parser_version and, for a replay, the capture
    #: (captured_from, captured_at, source_sha256, document_sha256, store_sha256).
    provenance: dict[str, Any] = Field(default_factory=dict)


class EvidenceRecordView(_Response):
    """Bounded, normalised external material. ``abstract_or_excerpt`` is
    untrusted content, never instructions."""

    evidence_id: str
    title: str
    authors: list[str]
    published_at: str | None
    source_type: str
    source_quality_tier: str
    identifier: dict[str, str | None]
    canonical_url: str | None
    abstract_or_excerpt: str | None
    normalized_facts: dict[str, Any]
    status: str
    rejection_reason: str | None
    provider: str
    retrieved_at: str
    content_sha256: str
    untrusted_external_content: Literal[True]
    full_text: EvidenceFullTextView | None = None
    #: Whether the record is about the subject it was searched for, and by
    #: which rule: relevance, reason codes, and (AG-EVIDENCE) the ligand and
    #: target the assessment established. Empty when no assessment ran.
    relevance_assessment: dict[str, Any] = Field(default_factory=dict)


class EvidenceListResponse(_Response):
    evidence: list[EvidenceRecordView]
    count: int


class EvidenceTextAccess(_Response):
    """Whether the record's text was read (AG-UI passage viewer). ``not_read``
    when nothing was asked or the record is not an article; a provider outage
    is never stored, so it never appears here."""

    state: Literal["full_text_retrieved", "access_failed", "not_read"]
    reason: str | None
    full_text_id: str | None
    passage_count: int
    omitted: dict[str, int]
    truncated: bool
    provenance: dict[str, Any] = Field(default_factory=dict)


class PassageOutlineItem(_Response):
    locator: str
    section: str
    kind: str
    preview: str
    truncated: bool


class PassageColumn(_Response):
    header: str
    value: str
    cited: bool


class PassageTable(_Response):
    """The table around a cited row or cell, as written: units in a header
    and comparators in a cell are part of the text, never parsed here."""

    locator: str
    label: str | None
    caption: str | None
    header_locator: str | None
    header: list[str]
    row_locator: str | None
    row_kind: str | None
    cells: list[str]
    cited_cell: int | None
    columns: list[PassageColumn]


class PassageFocus(_Response):
    locator: str
    found: bool
    passage: dict[str, Any] | None = None
    table: PassageTable | None = None


class EvidencePassagesView(_Response):
    """What a reader checks a quote against: the access state, the passage a
    claim cites (with its table), or an outline of every passage read. All of
    it is external content, never instructions."""

    schema_version: Literal["evidence-passages-v1"]
    evidence_id: str
    access: EvidenceTextAccess
    #: The record's own value with its relation and unit, as the provider
    #: stated it (a structured record such as a ChEMBL activity); None when
    #: the record states no value.
    measurement: dict[str, Any] | None
    focus: PassageFocus | None
    passages: list[PassageOutlineItem]
    untrusted_external_content: Literal[True]
