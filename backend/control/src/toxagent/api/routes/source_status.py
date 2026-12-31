"""Has a cited source been corrected, flagged or retracted? (M3, U22)"""
from __future__ import annotations

from fastapi import Depends, Request

from ...application.policy import Actor
from ...domain.errors import Conflict, EvidenceNotFound
from ...domain.evidence import EvidenceStatus
from ..responses import SourceStatusResult
from ._common import _services, actor, router

_LABELS = {
    "en": {
        "retracted": "A retraction notice names this paper.",
        "partially_retracted": "A notice partly retracts this paper.",
        "expression_of_concern": "An expression of concern names this paper.",
        "corrected": "A correction or erratum names this paper.",
        "no_notice_found": "No notice was found in Crossref. Notices are incomplete: this does not show "
                           "that nothing is wrong with the paper.",
        "unavailable": "Crossref could not be asked. Nothing is known either way; ask again later.",
        "no_doi": "This record has no DOI to check.",
    },
    "vi": {
        "retracted": "Có thông báo rút bài nêu tên bài báo này.",
        "partially_retracted": "Có thông báo rút một phần bài báo này.",
        "expression_of_concern": "Có thông báo bày tỏ quan ngại về bài báo này.",
        "corrected": "Có đính chính hoặc erratum nêu tên bài báo này.",
        "no_notice_found": "Không tìm thấy thông báo nào trong Crossref. Dữ liệu thông báo chưa đầy đủ: "
                           "điều này không chứng minh bài báo không có vấn đề.",
        "unavailable": "Chưa hỏi được Crossref. Chưa biết có hay không; hãy hỏi lại sau.",
        "no_doi": "Bản ghi này không có DOI để kiểm tra.",
    },
}


@router.post("/sessions/{session_id}/evidence/{evidence_id}/status-check",
             responses={200: {"model": SourceStatusResult}})
async def check_source_status(request: Request, session_id: str, evidence_id: str,
                              principal: Actor = Depends(actor)):
    """Ask Crossref which notices name this record's DOI.

    A retraction takes the record out of use for *new* answers (it is rejected, with the notice as
    the reason); a correction or a concern is reported and changes nothing. Either way the claims
    that already cite the record are listed for review. An answer already given is not rewritten.
    """
    services = _services(request)
    session = await services.sessions.get(principal, session_id)
    provider = services.source_status
    if provider is None:
        raise Conflict("the source-status check is not enabled on this deployment",
                       setting="TOXAGENT_SOURCE_STATUS_ENABLED")
    language = session.preferred_language.value
    async with services.database.unit_of_work() as uow:
        record = await uow.evidence.get(evidence_id, session_id=session_id)
        if record is None:
            raise EvidenceNotFound("no such evidence in this session", evidence_id=evidence_id)
    doi = record.identifier.doi
    if not doi:
        return {"evidence_id": evidence_id, "doi": None, "state": "no_doi", "label": _LABELS[language]["no_doi"],
                "notices": [], "checked_at": None, "record_rejected": False, "affected_claims": []}
    status = await provider.check(doi)
    rejected = False
    async with services.database.unit_of_work() as uow:
        if status.state == "retracted" and record.status is EvidenceStatus.ACCEPTED:
            latest = status.notices[0] if status.notices else {}
            await uow.evidence.set_status(
                evidence_id, EvidenceStatus.REJECTED,
                reason=f"retracted: Crossref notice {latest.get('notice_doi')} ({latest.get('date')}), "
                       f"checked {status.checked_at}")
            rejected = True
        affected = await uow.answers.claims_citing_evidence(evidence_id, session_id=session_id)
        await uow.commit()
    return {"evidence_id": evidence_id, "doi": doi, "state": status.state,
            "label": _LABELS.get(language, _LABELS["en"])[status.state], "notices": list(status.notices),
            "checked_at": status.checked_at, "record_rejected": rejected,
            "affected_claims": affected if status.state in ("retracted", "partially_retracted",
                                                            "expression_of_concern", "corrected") else []}
