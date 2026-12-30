"""The agent loop, run inside the control plane (ADR 0015).

One turn is one Pydantic AI agent run on the workspace's model. The library owns
the loop and nothing else:

- Every tool call goes through ``ToolRunner``, which checks visibility, budget,
  duplicates, argument schema and deadline. Arguments are not validated here, so
  an invalid call is recorded and counted by the runner.
- The model sees ``envelope.model_payload`` of a result, never the raw envelope.
- Verification stays in the tool handlers and the gateway. The turn's final text
  is not product state.
"""
from __future__ import annotations

import asyncio
import logging
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

# First: model_access configures the library's environment before it loads.
from .. import model_access

from pydantic_ai import Agent, Tool, UsageLimits, __version__ as library_version
from pydantic_ai.messages import (
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    RetryPromptPart,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
)

from ...application.tool_profiles import FINISHING_TOOLS
from ...domain.runtime import RuntimeCapabilities
from ...platform.config import RuntimeSettings
from ...tools import envelope
from ...tools.registry import ToolContext, ToolDefinition, ToolRegistry
from ...tools.runner import ToolRunner
from ..model_errors import describe
from ..provider import (
    CancelOutcome,
    CloseOutcome,
    RuntimeEvent,
    RuntimeEventType,
    RuntimeHealth,
    RuntimeReceipt,
    RuntimeSession,
    RuntimeSessionSpec,
    RuntimeTurn,
)

log = logging.getLogger("toxagent.harness.in_process")

#: How often the model may be told that a call was unusable (an unknown tool
#: name, arguments that are not JSON) before the turn fails. Calls with a known
#: name and wrong fields do not count here: the runner answers those.
TOOL_RETRIES = 3

#: Reasoning is reported as cumulative text; this often while it streams.
REASONING_INTERVAL_S = 0.25

#: The usage report type ``usage_normalizer`` reads as a delta.
USAGE_EVENT_TYPE = "model.response"

_TERMINAL = frozenset({
    RuntimeEventType.TURN_IDLE, RuntimeEventType.TURN_FAILED, RuntimeEventType.SESSION_LOST,
})


def _now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class _Turn:
    model: Any
    system_prompt: str
    tools: list[Tool]
    request_limit: int
    deadline_at: datetime
    submitted: bool = False
    queue: "asyncio.Queue[RuntimeEvent]" = field(default_factory=asyncio.Queue)
    task: "asyncio.Task[None] | None" = None

    def emit(self, type_: RuntimeEventType, payload: dict[str, Any]) -> None:
        self.queue.put_nowait(RuntimeEvent(type_, _now(), payload))


class _EventStream:
    """The turn's events. Not an async generator on purpose: the gateway bounds
    each ``anext`` with the run deadline, and cancelling a generator's
    ``__anext__`` would finalize it, so the next read would report a stream that
    ended instead of a deadline that passed."""

    def __init__(self, queue: "asyncio.Queue[RuntimeEvent]") -> None:
        self._queue = queue
        self._done = False

    def __aiter__(self) -> "_EventStream":
        return self

    async def __anext__(self) -> RuntimeEvent:
        if self._done:
            raise StopAsyncIteration
        event = await self._queue.get()
        self._done = event.type in _TERMINAL
        return event


class _Reasoning:
    """Accumulates one response's thinking parts into throttled reports."""

    def __init__(self, turn: _Turn, response: int) -> None:
        self._turn = turn
        self._response = response
        self._text: dict[int, str] = {}
        self._reported_at: dict[int, float] = {}

    def add(self, index: int, text: str) -> None:
        self._text[index] = self._text.get(index, "") + text
        now = asyncio.get_running_loop().time()
        if now - self._reported_at.get(index, 0.0) >= REASONING_INTERVAL_S:
            self._reported_at[index] = now
            self._report(index, done=False)

    def finish(self, index: int) -> None:
        if self._text.get(index):
            self._report(index, done=True)

    def _report(self, index: int, *, done: bool) -> None:
        self._turn.emit(RuntimeEventType.REASONING_DELTA, {
            "part_id": f"thinking-{self._response}-{index}",
            "text": self._text[index],
            "done": done,
        })


class InProcessProvider:
    kind = "in_process"
    version = f"pydantic-ai-{library_version}"

    def __init__(
        self,
        settings: RuntimeSettings,
        registry: ToolRegistry,
        runner: ToolRunner,
        *,
        model_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self._settings = settings
        self._registry = registry
        self._runner = runner
        #: Tests pass a ``TestModel``/``FunctionModel`` factory; a deployment
        #: passes nothing and gets the configured provider.
        self._model_factory = model_factory
        self._models: dict[str, Any] = {}
        self._turns: dict[str, _Turn] = {}

    async def health(self) -> RuntimeHealth:
        # Configuration only: a probe must not spend inference. A rejected key
        # shows up on the first turn as a typed failure.
        if self._model_factory is None:
            problem = model_access.configuration_problem(self._settings)
            if problem:
                return RuntimeHealth(False, problem)
        return RuntimeHealth(True, f"in-process agent loop, {self.version}")

    async def capabilities(self) -> RuntimeCapabilities:
        return RuntimeCapabilities(
            streaming=True, resume=False, cancel_turn=True, close_session=True,
            native_structured_output=True,
            usage=("input", "output", "reasoning", "cache_read", "cache_write", "cost"),
        )

    async def create_session(self, spec: RuntimeSessionSpec) -> RuntimeSession:
        context = spec.tool_context
        session_id = f"inproc-{spec.run_id}-{len(self._turns)}-{id(spec):x}"
        state = _Turn(
            model=self._model(spec.model_id),
            system_prompt=spec.system_prompt,
            tools=[],
            request_limit=spec.max_steps,
            deadline_at=spec.deadline_at,
        )
        state.tools = [self._tool(definition, context, state)
                       for definition in self._registry.visible_for(spec.profile)]
        self._turns[session_id] = state
        return RuntimeSession(
            runtime_session_id=session_id, provider_id=spec.provider_id, model_id=spec.model_id,
        )

    def _model(self, model_id: str) -> Any:
        # One client per model for the life of the process; the allow-list
        # bounds how many there can be.
        if model_id not in self._models:
            factory = self._model_factory or (
                lambda name: model_access.build_model(self._settings, name)
            )
            self._models[model_id] = factory(model_id)
        return self._models[model_id]

    def _tool(self, definition: ToolDefinition, context: ToolContext, state: _Turn) -> Tool:
        async def call(**arguments: Any) -> dict[str, Any]:
            # Tools are sequential. Drain the SDK's batch but never perform a
            # write or a second search queued *after* the accepted submission.
            if state.submitted:
                return {"status": "error", "tool_name": definition.name,
                        "error": {"code": "tool_denied", "message": "Turn already submitted."}}
            result = await self._runner.call(context, definition.name, arguments)
            payload = envelope.model_payload(result)
            state.submitted = (
                definition.name in FINISHING_TOOLS and payload.get("status") == "completed"
                and payload.get("tool_name") == definition.name
                and isinstance(payload.get("result"), dict)
                and payload["result"].get("accepted") is True
            )
            return payload

        # Sequential: the runner's budget reservation is atomic, but the phase
        # label of a correction and the decision-state updates are ordered.
        tool = Tool.from_schema(
            call, definition.name, definition.description, definition.json_schema(),
            sequential=True,
        )
        # The schema is sent as declared. A provider's strict mode would rewrite
        # it (every field required), and the runner validates anyway.
        tool.strict = False
        return tool

    async def send(self, session: RuntimeSession, turn: RuntimeTurn) -> RuntimeReceipt:
        state = self._turns.get(session.runtime_session_id)
        if state is None:
            raise ValueError("unknown in-process runtime session")
        if state.task is not None:
            raise ValueError("an in-process runtime session takes one turn")
        state.task = asyncio.create_task(
            self._drive(state, turn), name=f"agent-turn-{turn.turn_id}"
        )
        return RuntimeReceipt(turn_id=turn.turn_id, accepted=True)

    def events(self, session: RuntimeSession, after: str | None) -> _EventStream:
        state = self._turns.get(session.runtime_session_id)
        if state is None:
            raise ValueError("unknown in-process runtime session")
        return _EventStream(state.queue)

    async def cancel(self, session: RuntimeSession, receipt: RuntimeReceipt) -> CancelOutcome:
        stopped = await self._stop(self._turns.get(session.runtime_session_id))
        return CancelOutcome(
            requested=True, runtime_cancel_supported=True,
            action="cancelled" if stopped else "already_finished",
        )

    async def close(self, session: RuntimeSession) -> CloseOutcome:
        # The gateway closes on every path, including a deadline, so this is
        # also what stops a loop nobody is waiting for any more.
        await self._stop(self._turns.pop(session.runtime_session_id, None))
        return CloseOutcome(closed=True)

    async def _stop(self, state: _Turn | None) -> bool:
        if state is None or state.task is None or state.task.done():
            return False
        state.task.cancel()
        with suppress(asyncio.CancelledError):
            await state.task
        return True

    async def aclose(self) -> None:
        for state in list(self._turns.values()):
            await self._stop(state)
        self._turns.clear()
        for model in self._models.values():
            close = getattr(getattr(model, "client", None), "close", None)
            if close is None:
                continue
            with suppress(Exception):
                outcome = close()
                if asyncio.iscoroutine(outcome):
                    await outcome
        self._models.clear()

    # -- the loop ----------------------------------------------------------

    async def _drive(self, state: _Turn, turn: RuntimeTurn) -> None:
        state.emit(RuntimeEventType.TURN_STARTED, {"turn_id": turn.turn_id})
        try:
            await self._run_agent(state, turn)
        except asyncio.CancelledError:
            state.emit(RuntimeEventType.TURN_FAILED,
                       {"turn_id": turn.turn_id, "reason": "cancelled"})
            raise
        except Exception as exc:  # noqa: BLE001 - reported as a typed failure
            failure = describe(exc, secret=self._settings.llm_api_key)
            log.warning("the model turn of run %s failed: %s (%s)",
                        turn.turn_id, failure.kind, type(exc).__name__,
                        exc_info=failure.kind == "internal")
            state.emit(RuntimeEventType.TURN_FAILED, {
                "turn_id": turn.turn_id, "reason": failure.message,
                "error": failure.to_payload(),
            })
        else:
            state.emit(RuntimeEventType.TURN_IDLE, {"turn_id": turn.turn_id})

    async def _run_agent(self, state: _Turn, turn: RuntimeTurn) -> None:
        agent = Agent(
            state.model,
            instructions=state.system_prompt,
            tools=state.tools,
            retries={"tools": TOOL_RETRIES},
        )

        def request_settings(_: Any) -> dict[str, Any]:
            remaining = (state.deadline_at - _now()).total_seconds()
            return {"timeout": max(1.0, remaining)}

        limits = UsageLimits(
            request_limit=state.request_limit,
            total_tokens_limit=self._settings.max_tokens_per_turn or None,
        )
        response = 0
        async with agent.iter(
            turn.user_message, usage_limits=limits, model_settings=request_settings,
        ) as run:
            async for node in run:
                if Agent.is_model_request_node(node):
                    async with node.stream(run.ctx) as stream:
                        await self._relay_response(state, stream, response)
                elif Agent.is_call_tools_node(node):
                    self._report_usage(state, node.model_response, turn.turn_id, response)
                    response += 1
                    async with node.stream(run.ctx) as stream:
                        async for event in stream:
                            self._relay_tool_event(state, event, turn.turn_id)
                    # Drain the current batch and close its stream normally. The next
                    # request would only narrate a submission the gateway already has.
                    # A validation error is NOT terminal: keep its correction turn.
                    if state.submitted:
                        return

    @staticmethod
    async def _relay_response(state: _Turn, stream: Any, response: int) -> None:
        reasoning = _Reasoning(state, response)
        async for event in stream:
            if isinstance(event, PartStartEvent):
                if isinstance(event.part, ThinkingPart) and event.part.content:
                    reasoning.add(event.index, event.part.content)
                elif isinstance(event.part, TextPart) and event.part.content:
                    state.emit(RuntimeEventType.MESSAGE_DELTA, {"text": event.part.content})
            elif isinstance(event, PartDeltaEvent):
                if isinstance(event.delta, ThinkingPartDelta) and event.delta.content_delta:
                    reasoning.add(event.index, event.delta.content_delta)
                elif isinstance(event.delta, TextPartDelta):
                    state.emit(RuntimeEventType.MESSAGE_DELTA,
                               {"text": event.delta.content_delta})
            elif isinstance(event, PartEndEvent) and isinstance(event.part, ThinkingPart):
                reasoning.finish(event.index)

    @staticmethod
    def _relay_tool_event(state: _Turn, event: Any, run_id: str) -> None:
        if isinstance(event, FunctionToolCallEvent):
            state.emit(RuntimeEventType.TOOL_REQUESTED, {"tool_name": event.part.tool_name})
        elif isinstance(event, FunctionToolResultEvent):
            part = event.part
            # The library answers these itself, as a retry prompt or as a return
            # whose outcome is not a success.
            refused = (isinstance(part, RetryPromptPart)
                       or getattr(part, "outcome", "success") != "success")
            if refused:
                # Never reached the runner: an unknown name or unreadable
                # arguments. This line is its only record.
                log.warning("run %s: the model's call to %r was refused before the tool plane",
                            run_id, part.tool_name)
            content = getattr(part, "content", None)
            status = (
                "rejected" if refused
                else content.get("status") if isinstance(content, dict) else "completed"
            )
            state.emit(RuntimeEventType.TOOL_COMPLETED,
                       {"tool_name": part.tool_name, "status": status})

    @staticmethod
    def _report_usage(state: _Turn, response: Any, run_id: str, index: int) -> None:
        """One delta per model response, in the product's token convention:
        ``input`` excludes cached tokens and ``output`` excludes reasoning."""
        usage = response.usage
        cache_read = usage.cache_read_tokens or 0
        cache_write = usage.cache_write_tokens or 0
        reasoning = usage.output_reasoning_tokens or 0
        total_input = usage.input_tokens or 0
        total_output = usage.output_tokens or 0
        payload: dict[str, Any] = {
            "source_event_type": USAGE_EVENT_TYPE,
            "source_event_id": response.provider_response_id or f"{run_id}:{index}",
            "provider_message_id": response.provider_response_id,
            "tokens": {
                "input": max(0, total_input - cache_read - cache_write),
                "output": max(0, total_output - reasoning),
                "reasoning": reasoning,
                "cache": {"read": cache_read, "write": cache_write},
                "total": total_input + total_output,
            },
        }
        if usage.cost is not None:
            payload["cost"] = {"amount": str(usage.cost), "currency": "USD"}
        state.emit(RuntimeEventType.USAGE_REPORTED, payload)
