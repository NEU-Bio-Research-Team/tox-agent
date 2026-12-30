"""Analysis tools: snapshot, slice, attribution.

Each of these is the *only* way a model can obtain the corresponding facts, and
each returns field paths alongside values so that a claim written from the
result is a claim the validator can resolve. None of them accepts an owner or a
subject from the model: the session and run come from the capability token, and
an argument that disagrees with the token is a denial, not a preference (plan
section 8.5).
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ...application.conversation import projections
from ...application.prediction.create_analysis import CreateAnalysis
from ...domain import explainer_validation
from ...domain.explanation_binding import ExplanationBinding, assess_binding
from ...domain.analysis import AnalysisSnapshot
from ...domain.errors import AnalysisNotFound, InvalidRequest, ToolDenied
from ...domain.events import EventType
from ...domain.observation import Observation, ObservationKind, Producer
from ...domain.provenance import idempotency_key
from ...predictor.client import PredictorClient
from ...predictor.contract import TOX21_TASKS
from ..registry import ToolContext, ToolDefinition, ToolOutput

Endpoint = Literal["clintox", "herg", "tox21"]


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _validated(view: dict[str, Any], observation: Observation, *, ui: bool = False) -> dict[str, Any]:
    """``view`` plus what the explainer behind ``observation`` was measured to do.

    Added when the tool answers rather than stored with the observation, so an
    attribution persisted before a benchmark ran carries today's statement and
    a new measurement never needs a data migration (RETHINK §2, §4.3).
    """
    return {**view, "explainer_validation": explainer_validation.for_observation(observation, ui=ui)}


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CreateSnapshotInput(_Input):
    session_id: str = Field(description="Must match the session this run belongs to.")
    smiles: str = Field(min_length=1, max_length=4000)
    endpoints: list[Endpoint] | None = Field(
        default=None,
        description="Endpoints to evaluate. An endpoint this deployment does not serve fails; "
                    "nothing is substituted for it.",
    )
    threshold_overrides: dict[str, Any] | None = Field(
        default=None,
        description="Only permitted for callers holding the expert role; usually null.",
    )


class SliceInput(_Input):
    analysis_id: str
    section: Literal["clintox", "herg", "tox21", "applicability", "provenance"]
    fields: list[str] | None = Field(
        default=None, description="Declared field names for this section. Omit for all of them."
    )
    task: str | None = Field(
        default=None,
        description="Required to read Tox21. One assay, e.g. 'SR-p53', or 'all' to read every "
                    "assay in this one call (score and whether it crossed its threshold unless "
                    "you name fields), each value with its own field_path. The twelve assays are "
                    "independent measurements: do not read them one by one to scan them, and do "
                    "not report a count of active ones as a severity.",
    )


class AttributionInput(_Input):
    analysis_id: str
    endpoint: Endpoint
    task: str | None = Field(
        default=None, description="Required when endpoint is 'tox21'."
    )


class BundleInput(_Input):
    analysis_id: str
    include: list[Literal["prediction_summary", "explanation_summary", "provenance"]] = Field(
        default_factory=lambda: ["prediction_summary", "explanation_summary", "provenance"]
    )


class ExplanationSliceInput(_Input):
    analysis_id: str
    endpoint: Endpoint
    task: str | None = None
    fields: list[Literal["atoms", "bonds", "tokens", "metadata", "method", "status"]] | None = None
    top_k: int = Field(default=12, ge=1, le=50)


def _require_own_session(context: ToolContext, claimed: str) -> None:
    if claimed != context.session_id:
        raise ToolDenied(
            "the session in these arguments is not the session this run belongs to",
            run_id=context.run_id,
        )


async def _load(database, context: ToolContext, analysis_id: str) -> AnalysisSnapshot:
    async with database.unit_of_work() as uow:
        snapshot = await uow.analyses.get(analysis_id, session_id=context.session_id)
    if snapshot is None:
        # Scoped to the session, so a foreign analysis id is indistinguishable
        # from a nonexistent one.
        raise AnalysisNotFound("no such analysis in this session", analysis_id=analysis_id)
    return snapshot



def _binding_of(snapshot: AnalysisSnapshot, observations, item: Observation,
                endpoint: str, task: str | None) -> ExplanationBinding:
    """Whether one stored explanation belongs to this analysis's prediction."""
    prediction = next((o for o in observations if o.kind is ObservationKind.PREDICTION), None)
    section = (((prediction.canonical_payload or {}).get("predictions") or {}).get(endpoint) or {}
               ) if prediction is not None else {}
    return assess_binding(
        analysis_id=snapshot.id, canonical_smiles=snapshot.canonical_smiles,
        endpoint=endpoint, task=task,
        prediction_model_id=section.get("model_id"),
        prediction_artifact_hashes=(prediction.provenance or {}).get("artifact_hashes")
        if prediction is not None else None,
        explanation_payload=item.canonical_payload, explanation_provenance=item.provenance,
    )

def build(
    database,
    predictor: PredictorClient,
    create_analysis: CreateAnalysis,
) -> list[ToolDefinition]:
    async def create_snapshot(context: ToolContext, payload: CreateSnapshotInput) -> ToolOutput:
        _require_own_session(context, payload.session_id)
        result = await create_analysis.execute(
            actor=context.actor,
            session_id=context.session_id,
            run_id=context.run_id,
            smiles=payload.smiles,
            endpoints=tuple(payload.endpoints) if payload.endpoints else None,
            # From the run, never from the payload (I10). CreateSnapshotInput
            # deliberately has no model field: a tool that let the model pick
            # its own predictor would hand scientific model selection to the
            # thing whose output is being explained.
            model_selection=context.model_selection,
            threshold_overrides=payload.threshold_overrides,
            # The run belongs to the turn that called this tool, not to the
            # snapshot; the answer still has to be written and validated.
            owns_run=False,
        )
        return ToolOutput(
            canonical=result.snapshot.predictor_response,
            model_view=result.model_view,
            ui_view=result.display,
            observation_ids=(result.observation.id,),
            provenance=result.snapshot.provenance.to_dict(),
        )

    async def analysis_slice(context: ToolContext, payload: SliceInput) -> ToolOutput:
        snapshot = await _load(database, context, payload.analysis_id)
        view = projections.slice_analysis(
            snapshot, payload.section, payload.fields, task=payload.task
        )
        async with database.unit_of_work() as uow:
            observations = await uow.observations.list_for_analysis(snapshot.id)
        source = next(
            (o for o in observations if o.kind is ObservationKind.PREDICTION), None
        )
        if source is None:
            raise AnalysisNotFound(
                "this analysis has no stored observation to cite", analysis_id=snapshot.id
            )
        # The slice cites the prediction observation rather than minting a new
        # one: the values are the same bytes, and a second observation of the
        # same fact would let two claims disagree about the same number.
        view["observation_id"] = source.id
        for entry in view["values"].values():
            entry["observation_id"] = source.id
        return ToolOutput(
            canonical=view, model_view=view, ui_view=view, observation_ids=(source.id,),
            provenance={"analysis_id": snapshot.id, "content_sha256": snapshot.content_sha256},
        )

    async def attribution(context: ToolContext, payload: AttributionInput) -> ToolOutput:
        snapshot = await _load(database, context, payload.analysis_id)
        if payload.endpoint == "tox21" and not payload.task:
            raise InvalidRequest(
                "attributing tox21 requires a task: the twelve assays are independent and a "
                "combined attribution would not mean anything",
                allowed=list(TOX21_TASKS),
            )
        if payload.endpoint != "tox21" and payload.task:
            raise InvalidRequest(f"task is only meaningful for tox21, not {payload.endpoint}")
        if payload.endpoint not in snapshot.served_endpoints:
            raise InvalidRequest(
                f"this analysis has no {payload.endpoint} section",
                served=list(snapshot.served_endpoints),
            )

        # The model that produced this snapshot's numbers for this endpoint —
        # the only one an attribution about them can be computed with (I10).
        model_id = snapshot.model_for(payload.endpoint)
        # `model_id` is part of the key: without it, an attribution cached for
        # model A would be served for a request about model B, since every
        # other component of the key is identical (I11).
        cache_key = idempotency_key(
            "attribution", snapshot.canonical_smiles, payload.endpoint, payload.task,
            model_id or "unknown-model",
            sorted(snapshot.provenance.artifact_hashes),
        )
        async with database.unit_of_work() as uow:
            for existing in await uow.observations.list_for_analysis(snapshot.id):
                if (
                    existing.kind is ObservationKind.ATTRIBUTION
                    and existing.provenance.get("cache_key") == cache_key
                ):
                    return ToolOutput(
                        canonical=existing.canonical_payload,
                        model_view=_validated(existing.model_projection, existing),
                        ui_view=_validated(existing.canonical_payload, existing, ui=True),
                        observation_ids=(existing.id,),
                        provenance={**existing.provenance, "cached": True},
                    )

        response = await predictor.attribution(
            snapshot.canonical_smiles, payload.endpoint, payload.task, model_id=model_id
        )
        if response.status == "failed":
            raise InvalidRequest(
                f"attribution failed: {response.message or response.error}",
                endpoint=payload.endpoint, task=payload.task,
            )

        canonical = response.model_dump(mode="json")
        model_view = {
            "analysis_id": snapshot.id,
            "endpoint": payload.endpoint,
            "task": payload.task,
            "status": response.status,
            "method": response.metadata.get("method"),
            "model_id": response.metadata.get("model_id"),
            # Top contributions only. The full token list is unbounded and the
            # tail is noise a model would spend budget reading.
            "top_tokens": sorted(
                response.tokens, key=lambda t: abs(float(t.get("importance", t.get("score", 0.0)))), reverse=True
            )[:12],
            "required_limitations": ["attribution_not_causality"],
        }
        observation = Observation.create(
            session_id=context.session_id,
            run_id=context.run_id,
            producer=Producer.ATTRIBUTION,
            kind=ObservationKind.ATTRIBUTION,
            schema_version="toxpred-attribution-v1",
            canonical_payload=canonical,
            model_projection=model_view,
            provenance={
                "analysis_id": snapshot.id,
                "cache_key": cache_key,
                "method": response.metadata.get("method"),
                "model_id": response.metadata.get("model_id"),
                **snapshot.provenance.to_dict(),
            },
            now=_now(),
            required_limitations=("attribution_not_causality",),
        )
        async with database.unit_of_work() as uow:
            await uow.observations.add(observation, analysis_id=snapshot.id)
            uow.emit(
                session_id=context.session_id, type=EventType.OBSERVATION_CREATED,
                entity_type="observation", entity_id=observation.id, run_id=context.run_id,
                payload={"kind": "attribution", "endpoint": payload.endpoint},
            )
            await uow.commit()

        return ToolOutput(
            canonical=canonical, model_view=_validated(observation.model_projection, observation),
            ui_view=_validated(canonical, observation, ui=True),
            observation_ids=(observation.id,), provenance=observation.provenance,
        )

    async def analysis_bundle(context: ToolContext, payload: BundleInput) -> ToolOutput:
        snapshot = await _load(database, context, payload.analysis_id)
        async with database.unit_of_work() as uow:
            observations = await uow.observations.list_for_analysis(snapshot.id)
        prediction = next((item for item in observations if item.kind is ObservationKind.PREDICTION), None)
        if prediction is None:
            raise AnalysisNotFound("this analysis has no stored prediction observation", analysis_id=snapshot.id)
        attributions = [item for item in observations if item.kind is ObservationKind.ATTRIBUTION]
        include = set(payload.include)
        view: dict[str, Any] = {"analysis_id": snapshot.id, "canonical_smiles": snapshot.canonical_smiles}
        if "prediction_summary" in include:
            view["prediction_summary"] = projections.model_projection(snapshot)
            view["prediction_observation_id"] = prediction.id
        if "explanation_summary" in include:
            view["explanation_summary"] = [
                {
                    "observation_id": item.id, "endpoint": item.model_projection.get("endpoint"),
                    "task": item.model_projection.get("task"), "status": item.model_projection.get("status"),
                    "method": item.model_projection.get("method"),
                    "required_limitations": list(item.required_limitations),
                    "explainer_validation": _validated({}, item)["explainer_validation"],
                    "binding": _binding_of(
                        snapshot, observations, item, item.model_projection.get("endpoint") or "",
                        item.model_projection.get("task")).to_dict(),
                }
                for item in attributions
            ]
        if "provenance" in include:
            view["provenance"] = {**snapshot.provenance.to_dict(), "content_sha256": snapshot.content_sha256}
        return ToolOutput(
            canonical=view, model_view=view, ui_view=view,
            observation_ids=tuple(item.id for item in [prediction, *attributions]),
            provenance={"analysis_id": snapshot.id, "content_sha256": snapshot.content_sha256},
        )

    async def explanation_slice(context: ToolContext, payload: ExplanationSliceInput) -> ToolOutput:
        snapshot = await _load(database, context, payload.analysis_id)
        async with database.unit_of_work() as uow:
            observations = await uow.observations.list_for_analysis(snapshot.id)
        matching = [
            item for item in observations
            if item.kind is ObservationKind.ATTRIBUTION
            and item.model_projection.get("endpoint") == payload.endpoint
            and item.model_projection.get("task") == payload.task
        ]
        if not matching:
            raise AnalysisNotFound("no persisted explanation for this target", analysis_id=snapshot.id)
        item = matching[-1]
        allowed = set(payload.fields or ["atoms", "bonds", "tokens", "metadata", "method", "status"])
        binding = _binding_of(snapshot, observations, item, payload.endpoint, payload.task)
        canonical: dict[str, Any] = {
            "analysis_id": snapshot.id, "observation_id": item.id, "endpoint": payload.endpoint,
            "task": payload.task, "required_limitations": list(item.required_limitations),
            "binding": binding.to_dict(),
        }
        if not binding.matches_prediction:
            # An explanation of another result is not shown beside this one, and
            # it is not called a predictor error: it does not match, that is all.
            canonical["withheld"] = (
                "this explanation does not belong to this analysis's prediction; "
                + "; ".join(binding.reasons)
            )
            return ToolOutput(
                canonical=canonical, model_view=canonical, ui_view=canonical,
                observation_ids=(item.id,), provenance=item.provenance,
            )
        for name in allowed:
            value = item.canonical_payload.get(name)
            if isinstance(value, list):
                value = sorted(value, key=lambda entry: abs(float(entry.get("relative_importance", entry.get("importance", entry.get("score", 0))))), reverse=True)[:payload.top_k]
            canonical[name] = value
        return ToolOutput(
            canonical=canonical, model_view=_validated(canonical, item),
            ui_view=_validated(canonical, item, ui=True),
            observation_ids=(item.id,), provenance=item.provenance,
        )

    return [
        ToolDefinition(
            name="create_analysis_snapshot",
            title="Create an analysis snapshot",
            description=(
                "Run the toxicity predictor on one SMILES and store the result as an immutable "
                "snapshot. Returns which sections exist and which limitations any answer using "
                "them must carry. Does not perform attribution or literature search."
            ),
            input_model=CreateSnapshotInput,
            handler=create_snapshot,
            profiles=frozenset({"analysis"}),
            soft_timeout_s=60.0,
            hard_timeout_s=120.0,
            max_retries=1,
        ),
        ToolDefinition(
            name="get_analysis_slice",
            title="Read declared fields of an analysis",
            description=(
                "Return specific fields of one section of a stored analysis, each with the field "
                "path and observation id needed to cite it. hERG, Tox21 and ClinTox are separate "
                "measurements and are never interchangeable."
            ),
            input_model=SliceInput,
            handler=analysis_slice,
            profiles=frozenset(
                {
                    "analysis", "report_qa", "evidence_research", "decision_support",
                    "audit_readonly", "report_build",
                }
            ),
            soft_timeout_s=2.0,
            hard_timeout_s=5.0,
        ),
        ToolDefinition(
            name="get_analysis_bundle",
            title="Read the whole analysis at once",
            description=(
                "Return one compact bundle for a stored analysis: the prediction summary for "
                "every served endpoint, the explanations that already exist, and full "
                "provenance — each with the observation id needed to cite it. Use this once at "
                "the start of a report build, or once at the start of a decision-support turn "
                "instead of slicing each endpoint separately; use get_analysis_slice "
                "afterwards for the exact field paths a numeric or classification claim must "
                "name. Values are the predictor's; nothing here is interpolated or filled in "
                "for an endpoint this analysis does not serve."
            ),
            input_model=BundleInput,
            handler=analysis_bundle,
            profiles=frozenset({"report_build", "decision_support"}),
            soft_timeout_s=3.0,
            hard_timeout_s=8.0,
        ),
        ToolDefinition(
            name="get_explanation_slice",
            title="Read a stored explanation's declared fields",
            description=(
                "Return the atom, bond or token importances of one already-computed "
                "explanation for exactly one endpoint, and for Tox21 exactly one assay, ranked "
                "by magnitude. Reads what is stored; it never asks the predictor for a new "
                "explanation. Attribution shows what moved the model's score and is not "
                "evidence of a chemical mechanism."
            ),
            input_model=ExplanationSliceInput,
            handler=explanation_slice,
            profiles=frozenset({"audit_readonly", "decision_support"}),
            soft_timeout_s=2.0,
            hard_timeout_s=5.0,
        ),
        ToolDefinition(
            name="get_attribution",
            title="Explain one endpoint's score",
            description=(
                "Return per-token importance for exactly one endpoint, and for Tox21 exactly one "
                "assay. Attribution shows what moved the model's score; it is not evidence of a "
                "chemical mechanism."
            ),
            input_model=AttributionInput,
            handler=attribution,
            profiles=frozenset({"report_qa", "decision_support"}),
            soft_timeout_s=90.0,
            hard_timeout_s=180.0,
            cost_class="expensive",
        ),
    ]
