"""The workspace's models.

Split out of the single ``api/responses.py``; see ``api/responses/__init__.py``."""
from __future__ import annotations

from .common import _Response


class WorkspaceModels(_Response):
    """What the deployment's model key can be asked to run (ADR 0015).

    ``available`` is false on a deployment with no agent runtime; then there is
    nothing to choose.
    """

    available: bool
    provider_id: str | None
    default_model_id: str | None
    models: list[str]
