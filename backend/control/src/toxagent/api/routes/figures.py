"""Asking for a figure beside an answer, and taking it back (M3)."""
from __future__ import annotations

from datetime import datetime, timezone

from fastapi import Depends, Request

from ...application.conversation.figures import add_figure, remove_figure
from ...application.policy import Actor
from ...domain.errors import NotFound
from ..responses import FigureCreated
from ..schemas import FigureRequest
from ._common import _services, actor, router
from .artifacts import _served_answer


@router.post("/sessions/{session_id}/answers/{answer_id}/figures",
             responses={200: {"model": FigureCreated}})
async def create_answer_figure(
    request: Request, session_id: str, answer_id: str, body: FigureRequest,
    principal: Actor = Depends(actor),
):
    """Add a figure -- a score bar, a table of the check's sources, a figure of a paper,
    or a request to leave one out. The spec names what to show; the server draws it from the
    stored values the answer rests on, and refuses what it does not."""
    services = _services(request)
    await services.sessions.get(principal, session_id)
    packs = await services.knowledge.all_packs()
    async with services.database.unit_of_work() as uow:
        served = await _served_answer(uow, session_id, answer_id)
        if served is None:
            raise NotFound("no such answer", answer_id=answer_id)
        created = await add_figure(
            uow, session_id=session_id, answer=served[0], kind=body.kind, spec=body.spec,
            created_by="user", now=datetime.now(timezone.utc), packs=packs,
            replace_figure_id=body.replace_figure_id)
        await uow.commit()
    return created


@router.delete("/sessions/{session_id}/answers/{answer_id}/figures/{figure_id}", status_code=204)
async def delete_answer_figure(
    request: Request, session_id: str, answer_id: str, figure_id: str,
    principal: Actor = Depends(actor),
):
    """Take a figure back. The row is marked removed, not deleted: what was shown stays on record."""
    services = _services(request)
    await services.sessions.get(principal, session_id)
    async with services.database.unit_of_work() as uow:
        served = await _served_answer(uow, session_id, answer_id)
        if served is None:
            raise NotFound("no such answer", answer_id=answer_id)
        await remove_figure(uow, answer_id=answer_id, figure_id=figure_id)
        await uow.commit()
