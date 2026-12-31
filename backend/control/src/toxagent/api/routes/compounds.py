"""Look a substance name up, for a person who will choose among the answers."""
from __future__ import annotations

from fastapi import Depends, Request

from ...application.policy import Actor
from ...domain.errors import CapabilityUnavailable
from ..responses import CompoundNameResult
from ..schemas import ResolveNameRequest
from ._common import _services, actor, router


@router.post("/compounds/resolve-name", responses={200: {"model": CompoundNameResult}})
async def resolve_compound_name(
    request: Request, body: ResolveNameRequest, principal: Actor = Depends(actor)
):
    """Name in, candidate structures out. Stateless: nothing is stored and no run is made.

    Two-step by design, like ``/predict/recognize``: this returns every record PubChem
    holds under the name, with its structure, and the person reads them and chooses one
    into the SMILES field before anything is analysed. The server never chooses, because a
    name does not say which structure is meant. Only the name is sent to PubChem; anything
    shaped like a structure is refused first.
    """
    services = _services(request)
    resolver = services.compound_names
    if resolver is None:
        raise CapabilityUnavailable("no compound database is configured to look names up in")
    async with services.predict_limits.slot(principal.subject_id):
        resolution = await resolver.execute(body.name)
    lookup = resolution.lookup
    return {
        "query": resolution.query,
        "terms": list(resolution.terms),
        "status": resolution.status,
        "candidates": [candidate.to_dict() for candidate in resolution.candidates],
        "not_found": list(lookup.not_found) if lookup else [],
        "truncated": bool(lookup and lookup.truncated),
        "source": (
            {"provider": lookup.provider, "retrieved_at": lookup.retrieved_at.isoformat()}
            if lookup else None
        ),
    }
