"""The service itself: health, readiness, capabilities and the effective product.

Split out of the single ``api/responses.py``; see ``api/responses/__init__.py``."""
from __future__ import annotations

from typing import Any, Literal

from .common import _Open, _Response


class ServiceInfo(_Response):
    name: str
    version: str
    docs: str


class LiveStatus(_Response):
    status: str


class Capability(_Open):
    """One capability's state (``application/capabilities.py``). Gate UI on
    ``available``; ``configured`` is only what the wiring declared."""

    configured: bool
    available: bool
    checked_at: str
    reason: str | None = None


class HealthReady(_Open):
    ready: bool
    mode: Literal["predictor_only", "agent_enabled"] | None = None
    database: dict[str, Any] | None = None
    predictor: dict[str, Any] | None = None
    explainer: dict[str, Any] | None = None
    runtime: dict[str, Any] | None = None
    capabilities: dict[str, Capability] | None = None


class EffectiveProduct(_Open):
    """What this deployment actually composes (``api/effective_product.py``);
    secret-free by construction."""

    schema_version: str
    toxagent_version: str
    flags: dict[str, Any]
    expired_flags: list[Any]
    intents: dict[str, Any]
    tool_profiles: dict[str, Any]
    runtime: dict[str, Any]
    topology: dict[str, Any]
    providers: dict[str, Any]
    scientific_skills: dict[str, Any]
    hashes: dict[str, Any]
    capabilities: dict[str, Any]
    effective_product_hash: str
