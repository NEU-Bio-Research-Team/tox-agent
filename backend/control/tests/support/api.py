"""An in-process control plane for end-to-end tests.

Runs the real app — real routes, real workflows, real database — with the
predictor swapped for a stub and a static development token for auth. Lifespan
is entered explicitly so the app assembles exactly as it does under uvicorn.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

import httpx
from toxagent.api.app import create_app
from toxagent.persistence.sql.database import Database
from toxagent.platform.config import (
    CompoundSettings,
    IndependentEvidenceSettings,
    OcrSettings,
    PolicySettings,
    PredictorSettings,
    PredictSettings,
    ResearchSettings,
    RuntimeSettings,
    SecuritySettings,
    Settings,
    WorkerSettings,
)

USER_TOKEN = "dev-user-token"
EXPERT_TOKEN = "dev-expert-token"
OTHER_TOKEN = "dev-other-token"
#: An expert who is not user-1, for reviews that must not be self-reviews.
REVIEWER_TOKEN = "dev-reviewer-token"
AUTH = {"authorization": f"Bearer {USER_TOKEN}"}
OTHER_AUTH = {"authorization": f"Bearer {OTHER_TOKEN}"}
EXPERT_AUTH = {"authorization": f"Bearer {EXPERT_TOKEN}"}
REVIEWER_AUTH = {"authorization": f"Bearer {REVIEWER_TOKEN}"}


def settings(**overrides) -> Settings:
    policy = overrides.pop("policy", None) or PolicySettings()
    return Settings(
        database_url="sqlite+aiosqlite:///:memory:",
        predictor=PredictorSettings(base_url="http://predictor.test"),
        policy=policy,
        predict=overrides.pop("predict", None) or PredictSettings(),
        # `scripted`, not the production default `none`: almost every suite
        # here injects the in-process scripted provider, and the gateway
        # refuses a provider whose kind disagrees with the configured one —
        # which is the guard that catches I01's class of mismatch. Declaring
        # it here keeps the harness an honest deployment rather than one whose
        # config says one thing and whose wiring does another.
        runtime=overrides.pop("runtime", None) or RuntimeSettings(kind="scripted"),
        research=overrides.pop("research", None) or ResearchSettings(),
        compound=overrides.pop("compound", None) or CompoundSettings(),
        # Off unless a test asks: the ladder reaches ChEMBL and openFDA, and a
        # suite that did so by default would be slow, flaky and a roster change
        # for every test that lists tools.
        independent_evidence=overrides.pop("independent_evidence", None)
        or IndependentEvidenceSettings(enabled=False),
        ocr=overrides.pop("ocr", None) or OcrSettings(),
        # No drain grace: a test that leaves a run in flight at teardown should
        # hand it off at once rather than wait out a production grace window.
        worker=overrides.pop("worker", None) or WorkerSettings(drain_grace_s=0),
        security=overrides.pop("security", None)
        or SecuritySettings(
            static_tokens=(
                f"{USER_TOKEN}:user-1",
                f"{EXPERT_TOKEN}:user-1:expert",
                f"{OTHER_TOKEN}:user-2",
                f"{REVIEWER_TOKEN}:user-3:expert",
            ),
        ),
        **overrides,
    )


@asynccontextmanager
async def api_client(
    database: Database,
    predictor,
    *,
    config: Settings | None = None,
    research_provider=None,
    ocr_client=None,
    object_store=None,
    pubchem_assay_provider=None,
    independent_evidence_providers=None,
    compound_provider=None,
    source_status_provider=None,
) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(
        config or settings(),
        database=database,
        predictor=predictor.client(),
        research_provider=research_provider,
        ocr_client=ocr_client,
        object_store=object_store,
        pubchem_assay_provider=pubchem_assay_provider,
        independent_evidence_providers=independent_evidence_providers,
        compound_provider=compound_provider,
        source_status_provider=source_status_provider,
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://control.test"
        ) as client:
            client.app = app  # tests occasionally need the scheduler
            yield client


async def wait_for_run(client: httpx.AsyncClient, session_id: str, run_id: str, *, timeout: float = 60.0):
    """Poll the run until it is terminal.

    Runs are asynchronous by design (202 + a run id), so a test that asserts on
    the outcome has to wait for it the same way a client would. The budget is
    wall-clock, not a count of polls: a count of 200 was ~2 s, and the longer
    runs (dossier, orchestrated report) crossed it when the full suite loaded
    the host.
    """
    import asyncio
    import time

    deadline = time.monotonic() + timeout
    while True:
        response = await client.get(f"/v1/sessions/{session_id}/runs/{run_id}", headers=AUTH)
        response.raise_for_status()
        body = response.json()
        if body["status"] in ("completed", "failed", "cancelled"):
            return body
        if time.monotonic() >= deadline:
            raise AssertionError(f"run {run_id} never reached a terminal state in {timeout:g} s")
        await asyncio.sleep(0.01)
