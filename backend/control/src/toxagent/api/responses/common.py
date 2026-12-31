"""Response types shared by every group: the two base models and the small enums."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

Endpoint = Literal["clintox", "herg", "tox21"]
RunStatus = Literal["queued", "running", "validating", "completed", "failed", "cancelled"]
Lane = Literal["deterministic", "agentic", "mixed"]
PreferredLanguage = Literal["vi", "en"]


class _Response(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Open(BaseModel):
    """A shape that carries fields beyond the ones named here, by design."""

    model_config = ConfigDict(extra="allow")
