"""Attributing one analysis's prediction to its input tokens (plan section 8.4, I10, I11).

An attribution is computed once per molecule, endpoint, task and model, and kept as an
observation a claim can cite. That is this workflow: check the request against the
analysis, return the observation that already exists for the same key, or ask the
predictor and store what it says. The tool in ``tools/definitions/analysis.py`` is an
adapter over it: it owns the input schema and adds the explainer's measured reliability
to the views it hands back, which is shaping for the model and not part of the fact.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from ...domain.errors import AnalysisNotFound, InvalidRequest
from ...domain.events import EventType
from ...domain.observation import Observation, ObservationKind, Producer
from ...domain.provenance import idempotency_key
from ...predictor.client import PredictorClient
from ...predictor.contract import TOX21_TASKS


def _now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class AttributionResult:
    observation: Observation
    #: What the predictor returned, as stored; for a cached result, the stored payload.
    canonical: dict[str, Any]
    #: ``True`` when an observation for the same key already existed and the predictor was not asked.
    cached: bool


class GetAttribution:
    def __init__(self, database, predictor: PredictorClient) -> None:
        self._db = database
        self._predictor = predictor

    async def execute(
        self, *, session_id: str, run_id: str, analysis_id: str, endpoint: str, task: str | None,
    ) -> AttributionResult:
        async with self._db.unit_of_work() as uow:
            snapshot = await uow.analyses.get(analysis_id, session_id=session_id)
        if snapshot is None:
            # Scoped to the session, so a foreign analysis id is indistinguishable
            # from a nonexistent one.
            raise AnalysisNotFound("no such analysis in this session", analysis_id=analysis_id)
        if endpoint == "tox21" and not task:
            raise InvalidRequest(
                "attributing tox21 requires a task: the twelve assays are independent and a "
                "combined attribution would not mean anything",
                allowed=list(TOX21_TASKS),
            )
        if endpoint != "tox21" and task:
            raise InvalidRequest(f"task is only meaningful for tox21, not {endpoint}")
        if endpoint not in snapshot.served_endpoints:
            raise InvalidRequest(
                f"this analysis has no {endpoint} section",
                served=list(snapshot.served_endpoints),
            )

        # The model that produced this snapshot's numbers for this endpoint —
        # the only one an attribution about them can be computed with (I10).
        model_id = snapshot.model_for(endpoint)
        # `model_id` is part of the key: without it, an attribution cached for
        # model A would be served for a request about model B, since every
        # other component of the key is identical (I11).
        cache_key = idempotency_key(
            "attribution", snapshot.canonical_smiles, endpoint, task,
            model_id or "unknown-model",
            sorted(snapshot.provenance.artifact_hashes),
        )
        async with self._db.unit_of_work() as uow:
            for existing in await uow.observations.list_for_analysis(snapshot.id):
                if (
                    existing.kind is ObservationKind.ATTRIBUTION
                    and existing.provenance.get("cache_key") == cache_key
                ):
                    return AttributionResult(existing, existing.canonical_payload, cached=True)

        response = await self._predictor.attribution(
            snapshot.canonical_smiles, endpoint, task, model_id=model_id
        )
        if response.status == "failed":
            raise InvalidRequest(
                f"attribution failed: {response.message or response.error}",
                endpoint=endpoint, task=task,
            )

        canonical = response.model_dump(mode="json")
        model_view = {
            "analysis_id": snapshot.id,
            "endpoint": endpoint,
            "task": task,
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
            session_id=session_id,
            run_id=run_id,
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
        async with self._db.unit_of_work() as uow:
            await uow.observations.add(observation, analysis_id=snapshot.id)
            uow.emit(
                session_id=session_id, type=EventType.OBSERVATION_CREATED,
                entity_type="observation", entity_id=observation.id, run_id=run_id,
                payload={"kind": "attribution", "endpoint": endpoint},
            )
            await uow.commit()
        return AttributionResult(observation, canonical, cached=False)
