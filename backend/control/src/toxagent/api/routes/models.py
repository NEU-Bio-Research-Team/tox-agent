"""The models a session can be set to run on (ADR 0015).

The provider, the key and the list are the deployment's. Nothing here takes a
credential or an endpoint from a request.
"""
from __future__ import annotations

from typing import Any

from fastapi import Depends, Request

from ...application.policy import Actor
from ..responses import WorkspaceModels
from ._common import _services, actor, router


@router.get("/models", response_model=None, responses={200: {"model": WorkspaceModels}})
async def list_workspace_models(
    request: Request, principal: Actor = Depends(actor)
) -> dict[str, Any]:
    del principal
    services = _services(request)
    runtime = services.settings.runtime
    if services.runtime_gateway is None:
        return {"available": False, "provider_id": None, "default_model_id": None, "models": []}
    return {
        "available": True,
        "provider_id": runtime.provider_id,
        "default_model_id": runtime.model_id or None,
        "models": list(runtime.allowed_models()),
    }
