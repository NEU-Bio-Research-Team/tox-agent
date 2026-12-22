"""A usage report is addable only when its meaning is known (P1-1).

The in-process runtime states one delta per model response. Anything else is
stored and kept out of totals rather than guessed at.
"""
from __future__ import annotations

import pytest
from toxagent.harness.usage_normalizer import (
    RuntimeUsageNormalizer,
    UsageCounts,
    UsageSemantics,
    derive_source_event_id,
)

SESSION = "rs_1"


def _report(response: str = "gen-1", **tokens) -> dict:
    return {
        "source_event_type": "model.response",
        "source_event_id": response,
        "provider_message_id": response,
        "tokens": tokens or {"input": 100, "output": 10, "total": 110},
    }


def _normalizer(provider: str = "in_process") -> RuntimeUsageNormalizer:
    return RuntimeUsageNormalizer(SESSION, provider=provider)


def test_an_in_process_response_is_a_delta_with_its_counts() -> None:
    fact = _normalizer().accept(_report(
        input=100, output=10, reasoning=4, cache={"read": 7, "write": 2}, total=123))
    assert fact.semantics is UsageSemantics.DELTA
    assert fact.counts == UsageCounts(100, 10, 4, 7, 2, 123)


@pytest.mark.parametrize("provider", ["some-other-runtime", "scripted", "opencode"])
def test_a_provider_with_no_contract_is_unknown_not_assumed(provider: str) -> None:
    assert _normalizer(provider).accept(_report()).semantics is UsageSemantics.UNKNOWN


@pytest.mark.parametrize("repeats", [2, 3])
def test_a_repeated_report_is_one_fact(repeats: int) -> None:
    normalizer = _normalizer()
    facts = [normalizer.accept(_report()) for _ in range(repeats)]
    assert [fact is not None for fact in facts] == [True] + [False] * (repeats - 1)


def test_two_responses_are_two_facts() -> None:
    normalizer = _normalizer()
    assert normalizer.accept(_report("gen-1")) and normalizer.accept(_report("gen-2"))


def test_zeroes_only_and_no_counts_are_not_measurements() -> None:
    assert _normalizer().accept(_report(input=0, output=0, cache={"read": 0})) is None
    assert _normalizer().accept({"source_event_type": "model.response"}) is None


def test_a_negative_or_boolean_count_is_not_a_count() -> None:
    fact = _normalizer().accept(_report(input=-1, output=True, total=5))
    assert fact.counts == UsageCounts(total_tokens=5)


def test_a_report_without_an_id_gets_a_stable_one() -> None:
    kwargs = dict(
        runtime_session_id=SESSION, source_event_type="model.response",
        provider_message_id=None, provider_step_id=None,
        counts=UsageCounts(input_tokens=10, output_tokens=1),
    )
    assert derive_source_event_id(**kwargs) == derive_source_event_id(**kwargs)
    other = {**kwargs, "counts": UsageCounts(input_tokens=11, output_tokens=1)}
    assert derive_source_event_id(**kwargs) != derive_source_event_id(**other)
