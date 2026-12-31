"""The agent loop against the library's own test models (ADR 0015).

No network and no key: ``FunctionModel`` plays the provider. These pin what the
gateway relies on -- the event sequence, one usage delta per model response,
tool calls going through the runner, and a typed failure instead of a raised
exception.
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone

import pytest
from pydantic import BaseModel
from pydantic_ai import exceptions
from pydantic_ai.messages import ModelResponse, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaThinkingPart, DeltaToolCall, FunctionModel
from toxagent.harness import model_access
from toxagent.harness.adapters.in_process import InProcessProvider
from toxagent.harness.provider import RuntimeEventType, RuntimeSessionSpec, RuntimeTurn
from toxagent.harness.usage_normalizer import RuntimeUsageNormalizer, UsageSemantics
from toxagent.platform.config import RuntimeSettings
from toxagent.tools import envelope
from toxagent.tools.registry import ToolDefinition

pytestmark = pytest.mark.anyio

SETTINGS = RuntimeSettings(
    kind="in_process", provider_id="openrouter", model_id="vendor/m", llm_api_key="sk-test-secret"
)


class _Echo(BaseModel):
    text: str


class _Registry:
    def visible_for(self, profile):
        return [ToolDefinition(
            name="echo", title="Echo", description="Repeats the text.", input_model=_Echo,
            handler=None, profiles=frozenset({profile}), soft_timeout_s=1, hard_timeout_s=1,
        )]


class _Runner:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    async def call(self, context, name, arguments):
        self.calls.append((name, dict(arguments)))
        return envelope.completed(
            call_id="call_1", tool_name=name, canonical={"secret": "server only"},
            model_view={"echoed": arguments.get("text")}, ui_view={},
        )


def _provider(stream_function, runner=None) -> InProcessProvider:
    return InProcessProvider(
        SETTINGS, _Registry(), runner or _Runner(),
        model_factory=lambda name: FunctionModel(stream_function=stream_function, model_name=name),
    )


def _spec(max_steps: int = 8) -> RuntimeSessionSpec:
    return RuntimeSessionSpec(
        session_id="ses_1", run_id="run_1", provider_id="openrouter", model_id="vendor/m",
        profile="decision_support", system_prompt="You are a test.", max_steps=max_steps,
        deadline_at=datetime.now(timezone.utc) + timedelta(seconds=60), tool_context=None,
    )


def _turn() -> RuntimeTurn:
    return RuntimeTurn(
        turn_id="turn_1", user_message="Say hello.",
        deadline_at=datetime.now(timezone.utc) + timedelta(seconds=60),
    )


async def _events(provider, spec=None):
    session = await provider.create_session(spec or _spec())
    await provider.send(session, _turn())
    events = [event async for event in provider.events(session, None)]
    await provider.close(session)
    return events


def _tool_returns(messages) -> list[ToolReturnPart]:
    return [
        part for message in messages if not isinstance(message, ModelResponse)
        for part in message.parts if isinstance(part, ToolReturnPart)
    ]


def _calls_tool_then_answers(name="echo", arguments='{"text": "hi"}'):
    async def stream(messages, info: AgentInfo):
        if len(messages) == 1:
            yield {0: DeltaThinkingPart(content="let me look")}
            yield {1: DeltaToolCall(name=name, json_args=arguments, tool_call_id="tc_1")}
        else:
            yield "done"

    return stream


async def test_a_tool_turn_reports_reasoning_tool_usage_and_idle():
    runner = _Runner()
    events = await _events(_provider(_calls_tool_then_answers(), runner))
    types = [event.type for event in events]

    assert types[0] is RuntimeEventType.TURN_STARTED
    assert types[-1] is RuntimeEventType.TURN_IDLE
    assert runner.calls == [("echo", {"text": "hi"})]
    assert types.index(RuntimeEventType.TOOL_REQUESTED) < types.index(RuntimeEventType.TOOL_COMPLETED)
    reasoning = [e.payload for e in events if e.type is RuntimeEventType.REASONING_DELTA]
    assert reasoning[-1]["text"] == "let me look" and reasoning[-1]["done"] is True
    text = "".join(e.payload["text"] for e in events if e.type is RuntimeEventType.MESSAGE_DELTA)
    assert text == "done"


async def test_the_model_sees_the_model_view_never_the_canonical_result():
    seen: list = []

    async def stream(messages, info):
        if len(messages) == 1:
            yield {0: DeltaToolCall(name="echo", json_args='{"text": "hi"}', tool_call_id="tc_1")}
        else:
            seen.extend(_tool_returns(messages))
            yield "done"

    await _events(_provider(stream))
    assert seen[0].content["result"] == {"echoed": "hi"}
    assert "server only" not in json.dumps(seen[0].content)


async def test_the_declared_schema_and_instructions_reach_the_model():
    captured: dict = {}

    async def stream(messages, info: AgentInfo):
        captured["tools"] = {t.name: t for t in info.function_tools}
        captured["instructions"] = messages[0].instructions
        yield "done"

    await _events(_provider(stream))
    tool = captured["tools"]["echo"]
    assert tool.parameters_json_schema["required"] == ["text"]
    assert tool.strict is False
    assert captured["instructions"] == "You are a test."


async def test_wrong_fields_are_the_runners_to_refuse():
    runner = _Runner()
    await _events(_provider(_calls_tool_then_answers(arguments='{"nope": 1}'), runner))
    assert runner.calls == [("echo", {"nope": 1})]


async def test_an_unknown_tool_never_reaches_the_runner_and_is_reported_rejected():
    runner = _Runner()
    events = await _events(_provider(_calls_tool_then_answers(name="delete_everything"), runner))
    assert runner.calls == []
    completed = [e.payload for e in events if e.type is RuntimeEventType.TOOL_COMPLETED]
    assert completed == [{"tool_name": "delete_everything", "status": "rejected"}]
    assert events[-1].type is RuntimeEventType.TURN_IDLE


async def test_each_response_is_one_usage_delta_counted_once():
    events = await _events(_provider(_calls_tool_then_answers()))
    reports = [e.payload for e in events if e.type is RuntimeEventType.USAGE_REPORTED]
    assert len(reports) == 2
    normalizer = RuntimeUsageNormalizer("rs_1", provider="in_process")
    facts = [normalizer.accept(report) for report in reports]
    assert all(fact.semantics is UsageSemantics.DELTA for fact in facts)
    assert len({fact.source_event_id for fact in facts}) == 2
    for report in reports:
        tokens = report["tokens"]
        assert tokens["total"] == (
            tokens["input"] + tokens["output"] + tokens["reasoning"]
            + tokens["cache"]["read"] + tokens["cache"]["write"]
        )


@pytest.mark.parametrize("name", [
    "submit_grounded_answer", "submit_answer_repair", "submit_claim_review",
    "submit_report_synthesis",
])
async def test_accepted_submission_stops_in_place_but_a_refusal_can_be_corrected(name):
    from dataclasses import replace

    class Registry(_Registry):
        def visible_for(self, profile):
            return [replace(super().visible_for(profile)[0], name=name)]

    class Runner(_Runner):
        async def call(self, context, tool, arguments):
            self.calls.append((tool, arguments))
            if len(self.calls) == 1:
                return envelope.failed(call_id="c1", tool_name=tool,
                                       code="answer_validation_failed", message="fix it")
            return envelope.completed(call_id="c2", tool_name=tool, canonical={},
                                      model_view={"accepted": True}, ui_view={})

    requested = []

    async def stream(messages, info):
        requested.append(len(messages))
        yield {0: DeltaToolCall(name=name, json_args='{"text":"draft"}',
                                tool_call_id=f"tc_{len(messages)}")}

    runner = Runner()
    provider = InProcessProvider(SETTINGS, Registry(), runner,
                                 model_factory=lambda _: FunctionModel(stream_function=stream))
    events = await _events(provider)
    assert len(requested) == 2
    assert [e.payload["status"] for e in events if e.type is RuntimeEventType.TOOL_COMPLETED] == [
        "error", "completed"]
    assert sum(e.type is RuntimeEventType.USAGE_REPORTED for e in events) == 2
    assert events[-1].type is RuntimeEventType.TURN_IDLE


async def test_the_step_cap_ends_the_turn_as_an_exhausted_budget():
    async def stream(messages, info):
        yield {0: DeltaToolCall(
            name="echo", json_args='{"text": "again"}', tool_call_id=f"tc_{len(messages)}")}

    events = await _events(_provider(stream), _spec(max_steps=2))
    assert events[-1].type is RuntimeEventType.TURN_FAILED
    assert events[-1].payload["error"]["kind"] == "budget_exhausted"


async def test_tools_queued_after_submission_in_the_same_response_have_no_side_effects():
    from dataclasses import replace

    class Registry(_Registry):
        def visible_for(self, profile):
            tool = super().visible_for(profile)[0]
            return [tool, replace(tool, name="submit_grounded_answer")]

    class Runner(_Runner):
        async def call(self, context, name, arguments):
            self.calls.append((name, arguments))
            return envelope.completed(call_id="c", tool_name=name, canonical={},
                                      model_view={"accepted": True}, ui_view={})

    async def stream(messages, info):
        for i, name in enumerate(("echo", "submit_grounded_answer", "echo")):
            yield {i: DeltaToolCall(name=name, json_args='{"text":"x"}', tool_call_id=f"tc_{i}")}

    runner = Runner()
    provider = InProcessProvider(SETTINGS, Registry(), runner,
                                 model_factory=lambda _: FunctionModel(stream_function=stream))
    events = await _events(provider)
    assert [name for name, _ in runner.calls] == ["echo", "submit_grounded_answer"]
    assert events[-1].type is RuntimeEventType.TURN_IDLE
    assert sum(e.type is RuntimeEventType.USAGE_REPORTED for e in events) == 1


async def test_a_provider_error_is_a_typed_failure_without_the_key():
    async def stream(messages, info):
        raise exceptions.ModelHTTPError(
            status_code=401, model_name="m",
            body={"error": {"message": "Incorrect API key provided: sk-test-secret"}},
        )
        yield  # pragma: no cover - makes this a generator

    events = await _events(_provider(stream))
    failure = events[-1].payload["error"]
    assert failure["kind"] == "credential_rejected" and failure["status_code"] == 401
    assert "sk-test-secret" not in json.dumps(events[-1].payload)


async def test_cancel_stops_a_turn_that_is_still_running():
    started = asyncio.Event()

    async def stream(messages, info):
        started.set()
        await asyncio.sleep(30)
        yield "too late"

    provider = _provider(stream)
    session = await provider.create_session(_spec())
    receipt = await provider.send(session, _turn())
    await asyncio.wait_for(started.wait(), 5)
    outcome = await provider.cancel(session, receipt)
    assert outcome.action == "cancelled"
    events = [event async for event in provider.events(session, None)]
    assert events[-1].payload["reason"] == "cancelled"
    assert (await provider.cancel(session, receipt)).action == "already_finished"
    await provider.close(session)


async def test_health_reads_configuration_and_spends_nothing():
    unconfigured = InProcessProvider(
        RuntimeSettings(kind="in_process", provider_id="openrouter", model_id="vendor/m"),
        _Registry(), _Runner(),
    )
    health = await unconfigured.health()
    assert health.healthy is False and "TOXAGENT_LLM_API_KEY" in health.detail
    assert (await InProcessProvider(SETTINGS, _Registry(), _Runner()).health()).healthy is True


@pytest.mark.parametrize("provider", model_access.PROVIDERS)
def test_every_provider_the_deployment_may_name_builds_a_model(provider):
    """A provider offered in the configuration and missing from the image would
    fail on the first user's turn."""
    settings = RuntimeSettings(
        kind="in_process", provider_id=provider, model_id="vendor/m", llm_api_key="k",
        llm_base_url="http://llm.invalid/v1" if provider == "openai_compatible" else "",
    )
    assert model_access.configuration_problem(settings) is None
    assert model_access.build_model(settings, "vendor/m").model_name == "vendor/m"


def test_an_openrouter_model_without_its_upstream_is_caught_before_a_turn():
    settings = RuntimeSettings(
        kind="in_process", provider_id="openrouter", model_id="m", llm_api_key="k")
    assert "openai/<model>" in model_access.configuration_problem(settings)


def test_a_provider_that_is_not_one_of_them_is_named_as_the_problem():
    settings = RuntimeSettings(
        kind="in_process", provider_id="other", model_id="m", llm_api_key="k")
    assert "TOXAGENT_PROVIDER_ID" in model_access.configuration_problem(settings)
