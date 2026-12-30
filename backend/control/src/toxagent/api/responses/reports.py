"""Reports and report builds.

Split out of the single ``api/responses.py``; see ``api/responses/__init__.py``."""
from __future__ import annotations

from typing import Any, Literal

from .common import _Open, _Response

ReportSourceClass = Literal[
    "structure_fact", "predictor_fact", "explanation_fact",
    "external_evidence", "agent_synthesis", "recommendation",
]


class ReportSection(_Response):
    section_id: str
    heading: str
    body_markdown: str
    claim_ids: list[str]
    figure_ids: list[str]
    table_ids: list[str]
    gap_ids: list[str]
    source_classes: list[ReportSourceClass] = None


class ReportClaim(_Open):
    claim_id: str
    kind: str
    text: str
    observation_id: str | None
    field_path: str | None
    rendered_value: str | None
    transform: str = None
    citation_ids: list[str]


class ReportFigure(_Open):
    figure_id: str
    attachment_id: str
    media_type: str
    caption: str
    alt_text: str
    content_sha256: str
    renderer_version: str
    endpoint: str | None
    task: str | None
    observation_id: str | None


class ReportTable(_Open):
    table_id: str
    title: str
    columns: list[str]
    rows: list[list[str]]
    source_class: ReportSourceClass
    row_claim_ids: list[list[str]] = None


class ReportReference(_Open):
    """REP-01: the immutable snapshot of one cited source."""

    evidence_id: str
    number: int
    title: str
    provider: str
    canonical_url: str | None
    link_url: str | None
    authors: list[str]
    published_at: str | None
    identifier: dict[str, str]
    source_type: str | None
    source_quality_tier: str | None
    retrieved_at: str | None
    unresolved_reason: str | None
    short_form: str


class ExtractedHighlights(_Open):
    positive_contributors: list[dict[str, Any]]
    negative_contributors: list[dict[str, Any]]
    unmapped_importance: float | None


class ReportExplanation(_Open):
    explanation_id: str
    observation_id: str
    endpoint: str
    task: str | None
    method: str | None
    status: Literal["completed", "partial", "failed"]
    figure: ReportFigure | None
    extracted_highlights: ExtractedHighlights
    failure_reason: str | None


class ReportSubstanceProfile(_Open):
    canonical_smiles: str
    structure_figure_id: str | None
    preferred_name: str | None
    synonyms: list[str]
    identifiers: dict[str, Any]
    properties: list[dict[str, Any]]
    source_refs: dict[str, str]


class ReportEvidenceSynthesis(_Open):
    synthesis_id: str
    proposition: str
    relation: Literal["supports", "contradicts", "contextualizes", "insufficient"]
    evidence_ids: list[str]
    endpoint: str | None
    assay: str | None
    organism: str | None
    dose_context: str | None
    quality_notes: list[str]
    conflict_id: str | None


class ReportConclusion(_Open):
    conclusion_id: str
    text: str
    basis_claim_ids: list[str]
    endpoint: str | None
    task: str | None
    is_integrated: bool


class ReportRecommendation(_Open):
    recommendation_id: str
    text: str
    basis_claim_ids: list[str]
    action_category: str
    priority: str
    rationale: str
    conditions: str


class ReportGap(_Open):
    gap_id: str
    reason: str
    detail: str
    section_id: str
    endpoint: str | None = None
    task: str | None = None


class ReportLimitation(_Open):
    code: str
    text: str


class ReportRenderingRef(_Open):
    format: Literal["markdown", "markdown_bundle", "html", "pdf"]
    size_bytes: int
    media_type: str = None


class ReportArtifact(_Open):
    """The report (``domain/report/artifact.py``). v1-v3 are all served; the
    fields every version carries are named, the rest pass through."""

    schema_version: Literal["toxagent-report-v1", "toxagent-report-v2", "toxagent-report-v3"]
    report_id: str
    report_build_id: str
    analysis_id: str
    title: str
    status: Literal["completed", "completed_with_gaps"]
    version: int
    subject: ReportSubstanceProfile
    sections: list[ReportSection]
    #: Empty in a v3 report, which is compiled from a fact bundle.
    tables: list[ReportTable]
    figures: list[ReportFigure]
    #: Empty in a v3 report.
    claims: list[ReportClaim]
    explanations: list[ReportExplanation]
    evidence_synthesis: list[ReportEvidenceSynthesis]
    conclusions: list[ReportConclusion]
    recommendations: list[ReportRecommendation]
    #: v2 and later.
    references: list[ReportReference] = None
    gaps: list[ReportGap]
    limitations: list[ReportLimitation]
    provenance: dict[str, Any]
    renderings: list[ReportRenderingRef]
    content_sha256: str
    created_at: str


class ReportListItem(_Response):
    """Metadata only; the full artifact is one ``GET`` away."""

    report_id: str
    report_build_id: str
    analysis_id: str
    title: str
    status: str
    report_language: str | None
    content_sha256: str
    version: int
    supersedes_report_id: str | None
    created_at: str


class ReportListResponse(_Response):
    reports: list[ReportListItem]
    count: int


class ReportBuildView(_Response):
    report_build_id: str
    session_id: str
    run_id: str
    analysis_id: str
    request: dict[str, Any]
    stage: str
    report_id: str | None
    correction_attempts: int
    failure_code: str | None
    failure_detail: str | None
    deadline_at: str | None
    created_at: str
    updated_at: str
