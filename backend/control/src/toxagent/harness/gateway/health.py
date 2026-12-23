"""Runtime health, identity and limits as the gateway reports them."""
from __future__ import annotations

import asyncio

from ...domain.errors import RuntimeUnavailable
from ...domain.runtime import RuntimeKind
from ..provider import (
    RuntimeHealth,
)


class HealthMixin:
    """Runtime health and identity."""

    async def health(self) -> bool:
        """Public readiness probe (used by ``GET /health/ready``) — the same
        check ``execute`` makes before dispatching a turn, so readiness
        reflects what a real request would actually hit rather than merely
        naming a configured runtime kind."""
        try:
            health = await self._health()
        except RuntimeUnavailable:
            return False
        return health.healthy

    async def _health(self) -> RuntimeHealth:
        try:
            return await self._provider.health()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - adapter errors must stay typed
            raise RuntimeUnavailable(
                "the selected runtime could not be probed", reason=type(exc).__name__
            ) from exc

    def _runtime_kind(self) -> RuntimeKind:
        try:
            kind = RuntimeKind(self._provider.kind)
        except ValueError as exc:
            raise RuntimeUnavailable(
                "the configured runtime adapter reports an unknown kind",
                kind=self._provider.kind,
            ) from exc
        if self._settings.kind != kind.value:
            raise RuntimeUnavailable(
                "the configured runtime kind does not match its injected adapter",
                configured=self._settings.kind,
                adapter=kind.value,
            )
        return kind

    def _runtime_version(self) -> str:
        return getattr(self._provider, "version", "in-process-scripted-v1")
