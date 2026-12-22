"""Turn provider usage reports into facts that can be added up.

A usage report is only addable if its meaning is known. The in-process adapter
reports one **delta** per model response: what that request consumed. Each must
be counted exactly once, which is what the source identity is for -- the
database's unique index on ``(runtime_binding_id, source_event_id)`` enforces
it. A report from anything this module has no contract with is **unknown**: the
row stays readable and stays out of every total.

Rows stored by the runtime used before ADR 0015 are **cumulative** (a running
total restated per message). Nothing produces them any more; the value stays so
those rows can be read.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping

#: Field names this module reads out of a runtime event payload. The adapter is
#: responsible for filling them; anything it cannot determine stays absent
#: rather than being invented.
SOURCE_EVENT_TYPE = "source_event_type"
PROVIDER_MESSAGE_ID = "provider_message_id"
PROVIDER_STEP_ID = "provider_step_id"


class UsageSemantics(str, Enum):
    CUMULATIVE = "cumulative"
    DELTA = "delta"
    UNKNOWN = "unknown"


#: Which report types each runtime kind states as deltas.
_DELTA_TYPES: Mapping[str, frozenset[str]] = {
    "in_process": frozenset({"model.response"}),
}

_TOKEN_FIELDS = (
    "input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "total_tokens",
)


@dataclass(frozen=True, slots=True)
class UsageCounts:
    input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    total_tokens: int | None = None

    @property
    def is_all_zero(self) -> bool:
        """True when every reported field is zero: not a measurement of zero
        usage but the absence of one."""
        values = [getattr(self, name) for name in _TOKEN_FIELDS]
        reported = [value for value in values if value is not None]
        return bool(reported) and all(value == 0 for value in reported)

    @property
    def is_empty(self) -> bool:
        return all(getattr(self, name) is None for name in _TOKEN_FIELDS)


@dataclass(frozen=True, slots=True)
class NormalizedUsage:
    """One usage fact, addressable by its source so it cannot be stored twice."""

    #: Stable identity of the provider report this came from. Derived when the
    #: provider does not supply one, from the report's own fields -- never from
    #: arrival order or wall-clock time.
    source_event_id: str
    source_event_type: str
    semantics: UsageSemantics
    counts: UsageCounts
    provider_message_id: str | None = None
    provider_step_id: str | None = None
    raw_payload_hash: str = ""


def _counts_from_payload(payload: Mapping[str, Any]) -> UsageCounts:
    tokens = payload.get("tokens")
    tokens = tokens if isinstance(tokens, Mapping) else {}
    cache = tokens.get("cache")
    cache = cache if isinstance(cache, Mapping) else {}

    def count(*candidates: Any) -> int | None:
        for value in candidates:
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                return value
        return None

    return UsageCounts(
        input_tokens=count(tokens.get("input"), tokens.get("input_tokens")),
        output_tokens=count(tokens.get("output"), tokens.get("output_tokens")),
        reasoning_tokens=count(tokens.get("reasoning"), tokens.get("reasoning_tokens")),
        cache_read_tokens=count(cache.get("read"), tokens.get("cache_read_tokens")),
        cache_write_tokens=count(cache.get("write"), tokens.get("cache_write_tokens")),
        total_tokens=count(tokens.get("total"), tokens.get("total_tokens")),
    )


def payload_hash(payload: Mapping[str, Any]) -> str:
    return "sha256:" + hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:32]


def derive_source_event_id(
    *, runtime_session_id: str, source_event_type: str,
    provider_message_id: str | None, provider_step_id: str | None, counts: UsageCounts,
) -> str:
    """A stable id for a report that did not carry one."""
    material = "|".join(
        str(part)
        for part in (
            runtime_session_id, source_event_type,
            provider_message_id or "", provider_step_id or "",
            *[getattr(counts, name) for name in _TOKEN_FIELDS],
        )
    )
    return "usg_" + hashlib.sha256(material.encode("utf-8")).hexdigest()[:32]


class RuntimeUsageNormalizer:
    """Per runtime session. Not thread-safe; one turn, one instance."""

    def __init__(self, runtime_session_id: str, *, provider: str) -> None:
        self._runtime_session_id = runtime_session_id
        self._delta_types = _DELTA_TYPES.get(provider, frozenset())
        self._seen: set[str] = set()

    def semantics_for(self, source_event_type: str) -> UsageSemantics:
        if source_event_type in self._delta_types:
            return UsageSemantics.DELTA
        return UsageSemantics.UNKNOWN

    def accept(self, payload: Mapping[str, Any]) -> NormalizedUsage | None:
        """Return the fact this report establishes, or ``None`` when it carries
        no counts, only zeroes, or repeats a report already taken."""
        counts = _counts_from_payload(payload)
        if counts.is_empty or counts.is_all_zero:
            return None
        source_event_type = str(payload.get(SOURCE_EVENT_TYPE) or "unknown")
        message_id = payload.get(PROVIDER_MESSAGE_ID)
        step_id = payload.get(PROVIDER_STEP_ID)
        message_id = message_id if isinstance(message_id, str) else None
        step_id = step_id if isinstance(step_id, str) else None
        source_event_id = str(payload.get("source_event_id") or derive_source_event_id(
            runtime_session_id=self._runtime_session_id,
            source_event_type=source_event_type,
            provider_message_id=message_id,
            provider_step_id=step_id,
            counts=counts,
        ))
        if source_event_id in self._seen:
            return None
        self._seen.add(source_event_id)
        return NormalizedUsage(
            source_event_id=source_event_id,
            source_event_type=source_event_type,
            semantics=self.semantics_for(source_event_type),
            counts=counts,
            provider_message_id=message_id,
            provider_step_id=step_id,
            raw_payload_hash=payload_hash(payload),
        )
