"""Analyses and quick predictions: the stored prediction, its explanations and attributions, the model catalogue.

Split out of the single ``api/responses.py``; see ``api/responses/__init__.py``."""
from __future__ import annotations

from typing import Any, Literal

from .common import Endpoint, PreferredLanguage, _Open, _Response
from .sessions import RunProjection


class Applicability(_Open):
    status: str
    method: str
    reasons: list[str]


class AnalysisProvenance(_Open):
    content_sha256: str


class HergSection(_Open):
    measurement: str
    label: str
    threshold: float
    threshold_source: str
    model_id: str
    probability_blocker: float


class ClintoxSection(_Open):
    measurement: str
    label: str
    threshold: float
    threshold_source: str
    model_id: str
    probability_clinical_toxicity: float


class Tox21Assay(_Open):
    probability_activity: float
    active: bool
    threshold: float
    threshold_source: str


class Tox21Section(_Open):
    measurement: str
    task_order_version: str
    model_id: str
    #: A mapping, never a count (SCI-05).
    assays: dict[str, Tox21Assay]


class AnalysisSections(_Response):
    herg: HergSection | None = None
    clintox: ClintoxSection | None = None
    tox21: Tox21Section | None = None


class _AnalysisBody(_Response):
    input_smiles: str
    canonical_smiles: str
    requested_endpoints: list[Endpoint]
    served_endpoints: list[Endpoint]
    unavailable_endpoints: list[Endpoint]
    sections: AnalysisSections
    applicability: Applicability
    provenance: AnalysisProvenance
    policy_snapshot: dict[str, Any]
    required_limitations: list[str]
    created_at: str


class AnalysisProjection(_AnalysisBody):
    analysis_id: str


class QuickPredictResult(_AnalysisBody):
    """``POST /v1/predict``: the session path's analysis shape, never persisted."""

    analysis_id: None
    persisted: Literal[False]
    attributions: list[Any] = None


class QuickPredictBatchError(_Response):
    index: int
    input_smiles: str
    error: str
    detail: str


class QuickPredictBatchResult(_Response):
    results: list[QuickPredictResult]
    errors: list[QuickPredictBatchError]
    count: int


class QuickPredictComparison(_Response):
    endpoint: Endpoint
    model_id: str
    result: QuickPredictResult


class QuickPredictCompareResult(_Response):
    persisted: Literal[False]
    input_smiles: str
    comparisons: list[QuickPredictComparison]


class PredictModelInfo(_Open):
    model_id: str
    capabilities: list[str]
    loaded: bool
    required: bool
    detail: str
    blocked_reason: str | None
    #: Human name, a one-line description of how the release was trained and
    #: evaluated, and the endpoints it answers when no model is named.
    display_name: str = ""
    notes: str = ""
    default_for: list[str] = []
    #: Whether an explanation can be asked of this model (per-token attribution).
    supports_attribution: bool = False


class PredictEndpointCapability(_Open):
    id: Endpoint
    display_name: str
    enabled: bool
    model_id: str | None
    supports_explanation: bool
    explanation_target_required: bool
    tasks: list[str]
    blocked_reason: str | None
    models: list[PredictModelInfo] = None


class PredictCapabilities(_Open):
    capability_version: str = None
    default_endpoints: list[Endpoint] = None
    served_endpoints: list[Endpoint]
    endpoints: list[PredictEndpointCapability] = None
    models: list[PredictModelInfo]
    predictor_id: str
    ocr_available: bool


class AtomImportance(_Open):
    atom_index: int
    symbol: str
    importance: float
    relative_importance: float


class BondImportance(_Open):
    bond_index: int
    begin_atom_index: int
    end_atom_index: int
    bond_type: str
    importance: float
    relative_importance: float
    display_importance: float = None
    source: Literal["explicit_token", "adjacent_atom_derived"]


class ExplainToken(_Open):
    token: str
    position: int = None
    importance: float
    relative_importance: float = None
    offsets: tuple[int, int] = None


class Depiction(_Open):
    numeric_content_sha256: str
    renderer_version: str
    palette_version: str


class AtomAttribution(_Open):
    """``POST /v1/predict/explain``: token attribution projected onto atoms."""

    status: Literal["completed", "partial", "failed"]
    endpoint: Endpoint
    task: str | None
    input_smiles: str
    canonical_smiles: str | None
    atom_order_version: str | None
    probability: float | None
    atoms: list[AtomImportance]
    bonds: list[BondImportance] = None
    structure_order_version: str | None = None
    depiction_svg: str | None = None
    depiction: Depiction | None = None
    unmapped_importance: float | None
    tokens: list[ExplainToken]
    method: str | None
    metadata: dict[str, Any]
    limitations: list[str]


class AttributionToken(_Response):
    token: str
    score: float


class AttributionProjection(_Response):
    observation_id: str
    run_id: str
    created_at: str
    content_sha256: str
    required_limitations: list[str]
    analysis_id: str
    endpoint: Endpoint
    task: str | None
    status: Literal["completed", "partial"]
    method: str | None
    model_id: str | None
    top_tokens: list[AttributionToken]


class AttributionListResponse(_Response):
    attributions: list[AttributionProjection]


class ObservationResponse(_Response):
    observation_id: str
    run_id: str
    producer: str
    kind: str
    schema_version: str
    model_projection: dict[str, Any]
    provenance: dict[str, Any]
    required_limitations: list[str]
    content_sha256: str
    created_at: str
    canonical_payload: dict[str, Any] | None = None


class SessionProjection(_Response):
    session_id: str
    status: str
    preferred_language: PreferredLanguage
    title: str | None
    title_source: Literal["deterministic", "model", "manual"] | None = None
    title_status: Literal["pending", "ready", "failed"] | None = None
    version: int
    created_at: str
    updated_at: str
    latest_event_sequence: int
    active_run: RunProjection | None
    recent_runs: list[RunProjection]
    active_analysis: AnalysisProjection | None
