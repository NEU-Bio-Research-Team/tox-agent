"""Read access to a session's analyses, attributions, answers, observations and evidence."""
from __future__ import annotations

from typing import Any

from fastapi import Depends, Query, Request

from ...application.policy import Actor
from ...domain.errors import (
    AnalysisNotFound,
    NotFound,
)
from ...domain.evidence import EvidenceStatus
from ...domain import standing_words
from ...domain.observation import ObservationKind
from ...report.answer_visuals import STANDING_SCHEMA, compose_answer_visuals, compose_summary, standing_observation
from ..responses import (
    AnalysisProjection,
    AnswerVisualsResponse,
    AttributionListResponse,
    EvidenceListResponse,
    EvidencePassagesView,
    EvidenceRecordView,
    GroundedAnswer,
    ObservationResponse,
)
from ._common import _services, actor, router


@router.get("/sessions/{session_id}/analyses/{analysis_id}", responses={200: {"model": AnalysisProjection}})
async def get_analysis(
    request: Request,
    session_id: str,
    analysis_id: str,
    include_raw: bool = Query(False),
    principal: Actor = Depends(actor),
):
    from ...application.conversation.projections import display_projection

    services = _services(request)
    await services.sessions.get(principal, session_id)
    async with services.database.unit_of_work() as uow:
        snapshot = await uow.analyses.get(analysis_id, session_id=session_id)
    if snapshot is None:
        raise AnalysisNotFound("no such analysis", analysis_id=analysis_id)
    projection = display_projection(snapshot)
    if include_raw and principal.has_role("auditor"):
        # The lossless payload is audit material, not a default response body.
        projection["predictor_response"] = snapshot.predictor_response
    return projection


@router.get("/sessions/{session_id}/analyses/{analysis_id}/attributions", responses={200: {"model": AttributionListResponse}})
async def list_attributions(
    request: Request,
    session_id: str,
    analysis_id: str,
    principal: Actor = Depends(actor),
):
    """List bounded attribution observations for one immutable analysis.

    The projection is intentionally the same top-token view supplied to the
    model, rather than canonical/raw provider output. An attribution belongs
    to exactly one endpoint (and one Tox21 task when applicable), so the UI
    cannot construct an aggregate explanation from this endpoint.
    """
    services = _services(request)
    await services.sessions.get(principal, session_id)
    async with services.database.unit_of_work() as uow:
        snapshot = await uow.analyses.get(analysis_id, session_id=session_id)
        if snapshot is None:
            raise AnalysisNotFound("no such analysis", analysis_id=analysis_id)
        observations = await uow.observations.list_for_analysis(analysis_id)
    return {
        "attributions": [
            {
                "observation_id": observation.id,
                "run_id": observation.run_id,
                "created_at": observation.created_at.isoformat(),
                "content_sha256": observation.content_sha256,
                "required_limitations": list(observation.required_limitations),
                **observation.model_projection,
            }
            for observation in observations
            if observation.kind is ObservationKind.ATTRIBUTION
        ]
    }


async def _served_answer(uow, session_id: str, answer_id: str):
    """The answer a reader may be served, with its release and run result, or
    ``None``.

    #47: a candidate the release gate has not released is not the run's answer
    yet -- or ever, if a repair replaced it -- so it is not served. Under a
    declared policy the run result names the one answer a reader is served; every
    other candidate of the run is audit-only. Everything derived from an answer
    (its figures too) goes through this one gate.
    """
    answer = await uow.answers.get(answer_id, session_id=session_id)
    if answer is None:
        return None
    release = await uow.answer_releases.get(answer_id)
    result = await uow.run_results.get(answer.run_id)
    held = release is None and any(
        d.get("answer_id") == answer_id and d.get("outcome") == "candidate"
        for d in await uow.answer_drafts.list_for_run(answer.run_id)
    )
    if result is not None and result.public_answer_id != answer_id:
        held = True
    if held:
        return None
    return answer, release, result


def _add_display_values(body: dict, observations, language: str) -> None:
    """Give a classification claim about the evidence ladder the words for its value.

    Display only, computed on every read and never stored: the claim's ``rendered_value`` is still
    the raw canonical value, which is what the validator checked and what the researcher can trace.
    """
    standing = {o.id: o for o in observations if o.schema_version == STANDING_SCHEMA}
    for claim in body.get("claims") or ():
        observation = standing.get(claim.get("observation_id") or "")
        if observation is None or claim.get("kind") != "classification":
            continue
        words = standing_words.display_value(
            claim.get("field_path"), claim.get("rendered_value"),
            observation.canonical_payload.get("language") or language)
        if words and words != claim.get("rendered_value"):
            claim["display_value"] = words


@router.get("/sessions/{session_id}/answers/{answer_id}", responses={200: {"model": GroundedAnswer}})
async def get_answer(
    request: Request, session_id: str, answer_id: str, principal: Actor = Depends(actor)
):
    services = _services(request)
    session = await services.sessions.get(principal, session_id)
    async with services.database.unit_of_work() as uow:
        served = await _served_answer(uow, session_id, answer_id)
        observations = await uow.observations.list_for_run(served[0].run_id) if served is not None else []
    if served is None:
        raise NotFound("no such answer", answer_id=answer_id)
    answer, release, result = served
    body = answer.to_dict()
    _add_display_values(body, observations, session.preferred_language.value)
    if release is not None:
        body["release"] = release.to_dict()
    if result is not None:
        body["result"] = {"disposition": result.disposition.value,
                          "review_status": result.review_status.value,
                          "release_policy": result.release_policy.value}
    return body


@router.get("/sessions/{session_id}/answers/{answer_id}/visuals",
            responses={200: {"model": AnswerVisualsResponse}})
async def get_answer_visuals(
    request: Request, session_id: str, answer_id: str, principal: Actor = Depends(actor)
):
    """The figures drawn for a released answer from the observations its run holds.

    A projection of stored observations, not of the answer's prose: the same
    observation gives the same bytes, nothing is stored, and a fallback answer
    shows them as well as a narrative one. An answer whose run never ran the
    independent-evidence check has none, which is an empty list and not an error.
    """
    services = _services(request)
    session = await services.sessions.get(principal, session_id)
    async with services.database.unit_of_work() as uow:
        served = await _served_answer(uow, session_id, answer_id)
        if served is None:
            raise NotFound("no such answer", answer_id=answer_id)
        answer = served[0]
        observations = await uow.observations.list_for_run(answer.run_id)
        chosen = standing_observation(observations, answer.cited_observation_ids)
        analysis = (
            await uow.analyses.get(chosen.canonical_payload.get("analysis_id"), session_id=session_id)
            if chosen is not None and chosen.canonical_payload.get("analysis_id") else None
        )
    if chosen is None:
        return {"answer_id": answer.id, "visuals": [], "summary": None}

    async def depict(smiles: str) -> str | None:
        return await _depiction(services.predictor, smiles)

    drawn = await compose_answer_visuals(
        chosen.canonical_payload, chosen.id, session.preferred_language.value,
        query_smiles=analysis.canonical_smiles if analysis is not None else None, depict=depict,
    )
    summary = compose_summary(chosen.canonical_payload, chosen.id, session.preferred_language.value)
    return {"answer_id": answer.id, "visuals": [visual.to_dict() for visual in drawn],
            "summary": summary.to_dict()}


#: Structures drawn for the neighbour panel, by SMILES. A drawing is a pure
#: function of the SMILES and the renderer, so a repeat costs the predictor nothing.
_DEPICTIONS: dict[str, str] = {}
_DEPICTION_CACHE_LIMIT = 512


async def _depiction(predictor, smiles: str) -> str | None:
    if smiles in _DEPICTIONS:
        return _DEPICTIONS[smiles]
    if predictor is None:
        return None
    response = await predictor.depict(smiles)
    svg = response.depiction_svg
    if svg:
        if len(_DEPICTIONS) >= _DEPICTION_CACHE_LIMIT:
            _DEPICTIONS.clear()
        _DEPICTIONS[smiles] = svg
    return svg


@router.get("/sessions/{session_id}/observations/{observation_id}", responses={200: {"model": ObservationResponse}})
async def get_observation(
    request: Request,
    session_id: str,
    observation_id: str,
    principal: Actor = Depends(actor),
):
    """The other end of every claim's ``observation_id`` (plan section 5.5).

    Without this, ``field_path`` and ``source_value`` on a claim are citations
    to nothing a client can open. The lossless ``canonical_payload`` stays
    audit-only, same gate as ``analyses`` ``include_raw``: a claim only ever
    needed the bounded ``model_projection`` to be valid.
    """
    services = _services(request)
    await services.sessions.get(principal, session_id)
    async with services.database.unit_of_work() as uow:
        observation = await uow.observations.get(observation_id, session_id=session_id)
    if observation is None:
        raise NotFound("no such observation", observation_id=observation_id)
    body: dict[str, Any] = {
        "observation_id": observation.id,
        "run_id": observation.run_id,
        "producer": observation.producer.value,
        "kind": observation.kind.value,
        "schema_version": observation.schema_version,
        "model_projection": observation.model_projection,
        "provenance": observation.provenance,
        "required_limitations": list(observation.required_limitations),
        "content_sha256": observation.content_sha256,
        "created_at": observation.created_at.isoformat(),
    }
    if principal.has_role("auditor"):
        body["canonical_payload"] = observation.canonical_payload
    return body


def _full_text_view(full_text) -> dict | None:
    """#43: whether the record's text was read, so a run record shows
    access_failed / full_text_retrieved rather than leaving it to inference."""
    if full_text is None:
        return None
    return {
        "state": full_text.state,
        "reason": full_text.reason,
        "full_text_id": full_text.full_text_id,
        "passage_count": len(full_text.passages),
        "omitted": dict(full_text.omitted),
        "run_id": full_text.run_id,
        "fetched_at": full_text.fetched_at.isoformat(),
        # #43: live or replayed from a frozen store, and from which capture.
        "provenance": {
            k: full_text.provenance.get(k)
            for k in ("served_by", "replay", "parser_version", "captured_from", "captured_at",
                      "source_sha256", "document_sha256", "store_sha256")
            if full_text.provenance.get(k) is not None
        },
    }


@router.get("/sessions/{session_id}/evidence", responses={200: {"model": EvidenceListResponse}})
async def list_evidence(
    request: Request,
    session_id: str,
    status: str = Query("accepted"),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    principal: Actor = Depends(actor),
):
    services = _services(request)
    await services.sessions.get(principal, session_id)
    async with services.database.unit_of_work() as uow:
        records = await uow.evidence.list_for_session(
            session_id,
            status=EvidenceStatus(status) if status != "all" else None,
            limit=limit, offset=offset,
        )
        full_texts = {
            record.id: await uow.evidence_text.get(record.id, session_id=session_id)
            for record in records
        }
    return {
        "evidence": [
            {
                **record.model_view(),
                "status": record.status.value,
                "provider": record.provider,
                "retrieved_at": record.retrieved_at.isoformat(),
                "content_sha256": record.content_sha256,
                "full_text": _full_text_view(full_texts[record.id]),
                "relevance_assessment": dict(record.relevance_assessment or {}),
            }
            for record in records
        ],
        "count": len(records),
    }


@router.get("/sessions/{session_id}/evidence/{evidence_id}", responses={200: {"model": EvidenceRecordView}})
async def get_evidence(
    request: Request,
    session_id: str,
    evidence_id: str,
    principal: Actor = Depends(actor),
):
    """Return the bounded, normalized evidence projection for its owner.

    This deliberately mirrors the model-visible view, plus audit-safe
    transport metadata. ``raw_payload_ref`` remains object-store/auditor
    material (W4-09) and is never a browser URL or a model capability.
    """
    services = _services(request)
    await services.sessions.get(principal, session_id)
    async with services.database.unit_of_work() as uow:
        record = await uow.evidence.get(evidence_id, session_id=session_id)
        full_text = (
            await uow.evidence_text.get(evidence_id, session_id=session_id)
            if record is not None else None
        )
    if record is None:
        raise NotFound("no such evidence", evidence_id=evidence_id)
    return {
        **record.model_view(),
        "status": record.status.value,
        "provider": record.provider,
        "retrieved_at": record.retrieved_at.isoformat(),
        "content_sha256": record.content_sha256,
        "full_text": _full_text_view(full_text),
        "relevance_assessment": dict(record.relevance_assessment or {}),
    }


@router.get(
    "/sessions/{session_id}/evidence/{evidence_id}/passages",
    responses={200: {"model": EvidencePassagesView}},
)
async def get_evidence_passages(
    request: Request,
    session_id: str,
    evidence_id: str,
    locator: str | None = Query(None, max_length=200),
    principal: Actor = Depends(actor),
):
    """What a claim's quote can be checked against (AG-UI passage viewer).

    With ``locator``: that passage, and for a table row or cell the table
    around it -- caption, header row, cells, the cited cell. Without: an
    outline of every passage read. Either way the access state (read,
    refused with the provider's reason, or never read) and, for a structured
    record, its stated value with relation and unit.
    """
    from ...application.investigation.evidence_text import (
        passage_focus,
        passage_not_found,
        passage_outline,
    )
    from ...research.measurement import is_measured_value, normalised_record

    services = _services(request)
    await services.sessions.get(principal, session_id)
    async with services.database.unit_of_work() as uow:
        record = await uow.evidence.get(evidence_id, session_id=session_id)
        full_text = (
            await uow.evidence_text.get(evidence_id, session_id=session_id)
            if record is not None else None
        )
    if record is None:
        raise NotFound("no such evidence", evidence_id=evidence_id)
    read = full_text is not None and full_text.was_read
    view = _full_text_view(full_text) or {}
    return {
        "schema_version": "evidence-passages-v1",
        "evidence_id": evidence_id,
        "access": {
            "state": full_text.state if full_text is not None else "not_read",
            "reason": full_text.reason if full_text is not None else None,
            "full_text_id": full_text.full_text_id if full_text is not None else None,
            "passage_count": len(full_text.passages) if full_text is not None else 0,
            "omitted": dict(full_text.omitted) if full_text is not None else {},
            "truncated": bool(full_text.truncated) if full_text is not None else False,
            "provenance": view.get("provenance") or {},
        },
        "measurement": (
            normalised_record(record.normalized_facts)
            if is_measured_value(record.normalized_facts) else None
        ),
        "focus": passage_focus(full_text, locator) if (read and locator) else (
            passage_not_found(locator) if locator else None
        ),
        "passages": passage_outline(full_text) if (read and not locator) else [],
        "untrusted_external_content": True,
    }
