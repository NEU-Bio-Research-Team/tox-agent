"""An app factory for a benchmark deployment: ``uvicorn evals.ladder.serve:create --factory``.

The schema is created on a fresh SQLite file; everything else comes from the environment,
exactly as in a deployment."""
from __future__ import annotations


def create():
    from toxagent.api.app import create_app
    from toxagent.platform.config import Settings

    return create_app(Settings.from_env(), create_schema=True)
