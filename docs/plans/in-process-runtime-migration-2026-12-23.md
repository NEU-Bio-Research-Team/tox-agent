# Moving the agent loop in-process

**Status: complete, 2026-12-23; see [ADR 0015](../adr/0015-in-process-agent-runtime.md).**
The owner closed the plan at code and cleanup: phases 0, 1 and 4 were done in one change, so
there is no OpenCode adapter left to switch back to.

Dropped on purpose, not pending:

- **Phase 2, parity evaluation.** Not run, and it cannot be: the old runtime is gone. Results
  measured on OpenCode do not carry over.
- **Phase 3, the live switch.** Deploying and trying a turn on the site is the operator's own
  step, not part of this plan. There is no configuration rollback; reverting is reverting git.

Checked live on OpenRouter only: a question turn, a cancel, a report build and the spend
ledger. Claim review and the other providers were exercised by tests, not by a live model.

Where the tree went further than this plan: migration `0033` drops `model_connections`,
`capability_tokens`, both `ai_profile_id` columns and `runtime_bindings.connection_id`
(section 8 said to keep the last one), after the owner asked for everything off the single
path to go. Only `RuntimeKind.OPENCODE`/`DSH` and `AuthMode.CHATGPT_SUBSCRIPTION` remain, so
old runs still load (`tests/unit/test_old_runtime_bindings_still_load.py`).

Choices made on the open decisions: Pydantic AI; the provider is the operator's setting
(OpenRouter checked); caps default to 100 runs and 3M tokens per user per day, 1000 and 20M
for the workspace; the MCP server is removed; DSH scaffolding removed.
The text below is the proposal as written, and describes the tree before the change.

## Contents

1. [Summary](#1-summary)
2. [How a turn runs today](#2-how-a-turn-runs-today)
3. [Target design](#3-target-design)
4. [The adapter](#4-the-adapter)
5. [The three model roles](#5-the-three-model-roles)
6. [Model access with one workspace key](#6-model-access-with-one-workspace-key)
7. [Change inventory](#7-change-inventory)
8. [Data and history](#8-data-and-history)
9. [Deployment and operations](#9-deployment-and-operations)
10. [Phases and acceptance criteria](#10-phases-and-acceptance-criteria)
11. [Risks](#11-risks)
12. [Open decisions](#12-open-decisions)

## 1. Summary

The control plane stops driving an external OpenCode process and runs the model's tool loop
itself, using a library (proposed: Pydantic AI) behind the existing
`AgentRuntimeProvider` contract. One model key, set by the owner, serves every user.

What makes the product what it is stays where it is: admission, routing, goal contracts, the
scientific case, the tool plane, the hard validator, claim review, the release gate and the
report orchestrator. What leaves is the out-of-process runtime, the per-user credential
machinery, and the deployment scaffolding around both.

Already decided by the owner (2026-12-21): model access moves to the workspace.
Not yet decided: the framework, and the items in [section 12](#12-open-decisions).

## 2. How a turn runs today

```mermaid
sequenceDiagram
    participant G as Gateway (control plane)
    participant A as OpenCodeV1Provider
    participant O as OpenCode process
    participant M as /internal/mcp
    participant R as ToolRunner
    participant L as Model provider

    G->>A: create_session(spec)
    A->>O: POST /session
    G->>G: persist binding, issue capability token
    G->>A: send(turn)
    A->>O: POST /mcp (token in header), then prompt_async
    loop agent loop, owned by OpenCode
        O->>L: model request
        O->>M: tool call (bearer token)
        M->>R: call(ToolContext from token claims)
        R-->>O: model_payload(result)
    end
    O-->>A: SSE /global/event
    A-->>G: RuntimeEvent stream
    G->>G: validate, review, release, commit
```

The contract the gateway depends on is seven methods:
`health`, `capabilities`, `create_session`, `send`, `events`, `cancel`, `close`
([provider.py](../../backend/control/src/toxagent/harness/provider.py)). A second
implementation already exists in-process:
[scripted.py](../../backend/control/src/toxagent/harness/adapters/scripted.py) calls the same
`ToolRunner` with a Python function standing in for the model. The gateway already builds a
`ToolContext` for every turn and passes it as `spec.local_tool_context`
([runtime_gateway.py](../../backend/control/src/toxagent/harness/gateway/runtime_gateway.py)).

## 3. Target design

```
message
  |  admission, intent, subject, route, goal contract, case view      unchanged
  v
AgentRuntimeGateway: ToolContext + RuntimeSessionSpec                 small changes
  v
InProcessProvider                                                     new
  |   Agent(model = workspace key, limits = this turn's budget)
  |   each profile tool -> ToolRunner.call(ToolContext, name, args)   unchanged runner
  |   framework stream -> RuntimeEvent
  v
submit_grounded_answer -> hard validator -> reviewer -> release gate  unchanged
```

Principles that do not change:

- The model proposes; the server writes. Verification stays in the tool handlers and the
  gateway, not in framework output validators.
- Every tool call passes through `ToolRunner`, which checks visibility, budget, duplicates,
  argument schema and deadline in one place.
- No model calls another agent. The server sequences investigator, reviewer and synthesis.
- A capability the deployment does not have is reported as unavailable, never substituted.

## 4. The adapter

New file: `harness/adapters/in_process.py`, `kind = "in_process"`.

### 4.1 Lifecycle

| Method | Behaviour |
|---|---|
| `health` | Configuration is complete (provider, key, model). No inference is spent. A rejected key shows up on the first turn as a typed failure |
| `capabilities` | `streaming=True`, `resume=False`, `cancel_turn=True`, `close_session=True`, `mcp_streamable_http=False` |
| `create_session` | Require `local_tool_context`; build the model instance and the tool list for `spec.profile`; no network |
| `send` | Start the agent loop as an asyncio task and return the receipt at once |
| `events` | Yield from a queue the task fills; end on a terminal event |
| `cancel` | Cancel the task and await it |
| `close` | Make sure the task is finished; drop session state |

`send` must not run the loop inline as `scripted.py` does. The gateway enforces the run
deadline while consuming `events`, so an inline loop would run past it.

### 4.2 Tools

Build each tool with `Tool.from_schema(function, name, description, json_schema)` from
`registry.visible_for(profile)`.

- **Validation stays in `ToolRunner`.** `Tool.from_schema` passes arguments through without
  validating them. That is what is needed: an invalid call is then recorded and counted by
  the runner, as it is over MCP today.
- **Return `envelope.model_payload(result)`, never the raw envelope.** The raw result holds
  `canonical` and `ui_view`, which the model must not see
  ([envelope.py](../../backend/control/src/toxagent/tools/envelope.py)). `scripted.py`
  returns the raw envelope, so do not copy it here.
- **Run tools sequentially at first.** The library runs the calls of one response
  concurrently by default. The runner's budget reservation is atomic, but the
  hard-correction phase label and the decision-state updates are easier to trust in order.
- **`ToolRunner` remains the only budget authority.** The library's `tool_calls_limit`
  counts successful calls only, so it does not replace the run budget.
- **Calls the runner never sees.** An unknown tool name or unparseable arguments are
  handled by the library's own retry. Check in the spike what gets recorded and what ends
  the run.

### 4.3 Limits and step caps

| Today | In-process |
|---|---|
| `max_steps` is requested; OpenCode enforces the static `maxSteps` of its profile file (32 / 64) | `request_limit` set from the requested cap, so requested equals enforced |
| One tool call counts as one step | One limit unit is one model request, which may carry several tool calls. Keep the numbers, then re-check against traces |
| Tool budget in `ToolRunner` | Unchanged |
| Run deadline in the gateway | Unchanged; also pass the remaining time as the model request timeout |

`request_limit` defaults to 50, so the report cap of 64 has to be set explicitly.
`UsageLimits` applies per run only.

### 4.4 Events

| Library event | `RuntimeEventType` | Note |
|---|---|---|
| run starts | `TURN_STARTED` | |
| `FunctionToolCallEvent` | `TOOL_REQUESTED` | |
| `FunctionToolResultEvent` | `TOOL_COMPLETED` | |
| `TextPartDelta` | `MESSAGE_DELTA` | The gateway keeps only a diagnostic tail, as now |
| `ThinkingPartDelta` | `REASONING_DELTA` | The gateway expects cumulative text, `part_id` and `done`; the adapter accumulates |
| usage of each model response | `USAGE_REPORTED` | See 4.5 |
| run result | `TURN_IDLE` | |
| provider error or limit exceeded | `TURN_FAILED` | See 4.6 |

### 4.5 Usage accounting

[usage_normalizer.py](../../backend/control/src/toxagent/harness/usage_normalizer.py)
marks every report from a provider other than `opencode` as `UNKNOWN`, and `UNKNOWN` rows
are excluded from totals. Without a change, every in-process run would report no usable
token total. Report one **delta** per model response with a stable source id, and teach the
normalizer that the in-process source type is a delta.

### 4.6 Errors

`refusal.py` classifies the
OpenCode error object (`name`, `data.message`, `data.statusCode`), and the gateway turns it
into `ModelNotSupported` or `AiCredentialRejected`. The adapter must map the library's
`ModelHTTPError` and related exceptions into the same shape, or the classifier must be
rewritten with them. Copy only message and status; never headers or bodies. A rate limit
should stay retryable. `UsageLimitExceeded` must map to the existing budget-exhausted
outcome, not to a protocol error.

### 4.7 Ending a turn

Keep `submit_grounded_answer` as an ordinary function tool, not as a framework output type:
a refused draft must come back to the model with its violations so it can correct it.
Stopping the loop right after an accepted submission would save tokens but changes
behaviour; decide it after parity.

## 5. The three model roles

| Role | Today | Phase 1 | Later, optional |
|---|---|---|---|
| Investigator (`decision_support`, 23 tools in the manifest; `decision_support_read`, 13) | OpenCode session with a loop | Loop in the adapter | |
| Claim reviewer (`claim_review`, 1 tool) | Second dispatch through the gateway | Same adapter, one tool | Single structured-output call |
| Report synthesis (`report_synthesis`, 1 tool) | One dispatch from the orchestrator | Same adapter, one tool | Single structured-output call (`ReportSynthesisV3`) |

The repair turn is a second investigator dispatch and needs nothing special.

Reviewer and synthesis need no loop in principle. Keeping them on the same path at first is
recommended, because `_dispatch` is also what records the runtime binding, the usage and the
tool-call audit, and the reviewer's completion check reads what its tool wrote. Turning them
into direct calls means reproducing those records.

## 6. Model access with one workspace key

### 6.1 Configuration

Proposed variables. `TOXAGENT_PROVIDER_ID` and `TOXAGENT_MODEL_ID` exist today.

| Variable | Meaning |
|---|---|
| `TOXAGENT_RUNTIME_KIND=in_process` | New value |
| `TOXAGENT_PROVIDER_ID` | `openai`, `anthropic`, `google` or `openai_compatible` to start |
| `TOXAGENT_MODEL_ID` | Default model |
| `TOXAGENT_LLM_API_KEY` | New. Secret; add to log redaction |
| `TOXAGENT_LLM_BASE_URL` | New. For compatible endpoints |
| `TOXAGENT_LLM_ALLOWED_MODELS` | New. What the model picker may offer |

`providers.py` today also lists `openrouter`, `deepseek`, `xai`, `groq` and `mistral`.
Add them as they are tested.

### 6.2 What must change in code

- `_resolve_ai_profile`
  ([context.py](../../backend/control/src/toxagent/harness/gateway/context.py)) returns the
  workspace provider, model and key, and ignores any `ai_profile_id` on old sessions and
  stored run envelopes.
- The session model choice is tied to a connection today: `ai_model_id` is read only when
  `ai_profile_id` is set
  ([submit_message.py](../../backend/control/src/toxagent/application/conversation/submit_message.py),
  [sessions.py](../../backend/control/src/toxagent/application/conversation/sessions.py)).
  It has to stand alone and be checked against the allow-list.

### 6.3 Spend control

**This does not exist today and is needed before a shared key goes on a public stack.** The
session path caps concurrent runs per *session* (1), and the predictor routes cap in-flight
requests per principal. Nothing limits how many sessions or runs one user may use in a day.
If account sign-up is open, anyone who registers spends the owner's key.

Minimum: a per-user daily cap on agent runs and tokens, a workspace daily cap, both checked
at admission with a typed refusal, and a spending limit set at the provider as a backstop.

### 6.4 Privacy

Every user's structures and questions go to the owner's provider account, under that
account's retention terms. Say so in the product, especially for unpublished compounds.

## 7. Change inventory

### 7.1 Unchanged

`application/investigation` (including the release gate and the scientific case),
`application/report`, the `tools/` definitions, registry and runner, `validation/` and the
scheduler.

### 7.2 New

| Path | Content |
|---|---|
| `harness/adapters/in_process.py` | The adapter |
| `tests/contract/test_in_process_adapter.py` | Lifecycle, events, cancel, errors, using the library's `TestModel` / `FunctionModel` |
| `docs/adr/0015-in-process-agent-runtime.md` | Records the decision and supersedes the OpenCode parts of ADR 0004 |

### 7.3 Modified

| Path | Change |
|---|---|
| `domain/runtime.py` | Add `RuntimeKind.IN_PROCESS`; **keep** the old values |
| `api/app.py` | Construct the new provider; later remove host pool, reaper, ChatGPT wiring |
| `api/routes/liveness.py`, `api/effective_product.py`, `application/capabilities.py` | Branches that test for `"opencode"` |
| `harness/gateway/health.py` | `_runtime_version` for the new kind (library version) |
| `harness/gateway/context.py` | Section 6.2 |
| `harness/gateway/reports.py` | The prompt says "listed by the MCP server"; reword (changes the prompt hash) |
| `harness/runtime_profiles.py` | Stop reading the OpenCode profile file for step caps |
| `harness/usage_normalizer.py` | Section 4.5 |
| `connections/refusal.py` | Section 4.6 |
| `platform/config.py` | Add `LLM_*`; remove 8 `opencode_*`, 4 `owner_hosts*`, `chatgpt_oauth` and, if retired, 3 `dsh_*` settings |
| `backend/control/pyproject.toml`, `requirements.lock` | `pydantic-ai-slim[openai,anthropic,google]` pinned; `requires-python >= 3.11` |
| `.github/workflows/unified-ci.yml` | Take `control` out of the Python 3.10 matrix; replace OpenCode steps and the live matrix |
| `evals/runner.py` | `--runtime in_process` |

**Python version.** The library requires Python 3.11 or newer. The control image is already
3.12; the package declares 3.10 and CI tests it on 3.10. The predictor and OCR services are
separate and keep 3.10.

### 7.4 Removed (last phase only)

| Path | Lines |
|---|---|
| `harness/adapters/opencode_v1.py` | 816 |
| `connections/chatgpt.py` | 525 |
| `harness/owner_hosts.py` | 444 |
| `scripts/assert_opencode_surface.py`, `scripts/snapshot_opencode_contract.py` | 283 |
| `connections/runtime_install.py` | 135 |
| `devops/agent-runtime/` | 141 |

About 2,300 lines, not counting tests (about 1,000 in the four OpenCode and owner-host
contract files), the pinned `opencode_v1_contract.json`, `agent_profiles/opencode/`, the
overlays `user-ai.yaml`, `external-opencode.yaml` and `local-opencode-host.yaml`, and the
OpenCode commands in `bin/toxagent`.

Also affected: `connections/service.py` and `api/routes/connections.py` (per-user
connections and ChatGPT sign-in), `models.py`, `probe.py`, `network.py`, `secrets.py`
(keep only what the model list and the health check use).

### 7.5 Frontend

- Remove `AiConnectionsCard` and the ChatGPT sign-in flow from Settings.
- `ModelPicker` and `useSessionAiChoice` list the workspace's allowed models.
- Regenerate `openapi.json` and `openapi.d.ts`.
- Update the in-app docs `ai-connections.md` and `principles.md`.

### 7.6 MCP server and capability tokens

The model path no longer needs `/internal/mcp`. The gateway still issues a token per turn
and requires the token service. Keep both through phase 3. Afterwards, either remove them or
keep MCP as a surface for external clients; the tools are defined once in the registry
either way.

### 7.7 Documentation

`docs/agent-layer/` (README, architecture, running, ai-connections),
`docs/how-to/public-local-backend.md`, `docs/reference/configuration.md`,
`docs/reference/architecture-inventory.json` (generated), the root and control READMEs,
`.env.example`, `devops/handoff_allowlist.json`. Finish with `python devops/checks/check_docs.py`
and `graphify update .`.

## 8. Data and history

- **Do not remove enum values.** Stored bindings are read back with
  `RuntimeKind(row["runtime_kind"])` and `AuthMode(row["auth_mode"])`
  ([mapping.py](../../backend/control/src/toxagent/persistence/sql/mapping.py)). Removing
  `OPENCODE`, `DSH` or `CHATGPT_SUBSCRIPTION` breaks reading old runs. "Retiring" OpenCode
  means no adapter constructs it.
- `runtime_kind` is `String(16)` with no check constraint found, so `in_process` needs no
  migration.
- Keep `runtime_bindings.connection_id` as history.
- A later migration (0032 or after) may drop the model-connections table and the
  `ai_profile_id` columns, and the stored secrets can then be deleted. This is irreversible:
  take a backup, and run it only after the OpenCode path is gone and the owner approves.

## 9. Deployment and operations

| | Today | After |
|---|---|---|
| Processes | Postgres, predictor, OCR, control, frontend, plus an OpenCode host (shared, or one per connection at about 300 MB each) | Postgres, predictor, OCR, control, frontend |
| Secrets | Capability secret, encryption key, host auth store, users' stored keys | Capability secret, one model key |
| Pinned surface | OpenCode binary 1.17.11 and a captured wire contract | A library version in the lockfile and a contract test |
| Failure modes removed | | Host start-up, host pool limit, event stream loss, profile drift |
| New failure mode | | The model loop shares the control plane's process and event loop |

Tracing: the adapter sees every event, so OpenTelemetry can be attached there, or the events
can be exported from the gateway. Leave library instrumentation off until it is decided
where traces may go; run data includes chemical structures.

## 10. Phases and acceptance criteria

The OpenCode adapter stays selectable by `TOXAGENT_RUNTIME_KIND` until phase 4, so every
earlier phase is reverted by changing configuration.

**Phase 0 — Spike.** One adapter branch, one provider, one frozen case.
Pass when: the case produces an accepted answer through the real `ToolRunner`; a cancel
stops the task; the tools' JSON schemas (including `$defs`) are accepted by the provider;
the behaviour on an unknown tool name is known; the library installs against the locked
`pydantic` and `httpx`.

**Phase 1 — Adapter.** All of section 4, the workspace key, Python 3.11 floor.
Pass when: the new contract tests and the existing e2e suite pass; usage totals are
non-zero and marked complete; a bad key and an unsupported model give the same typed errors
as today; a claim review and a report build complete.

**Phase 2 — Parity evaluation.** Run the existing arms and case sets on both runtimes with
the same model and budgets.
Pass when: thresholds **agreed before the run** are met for released-answer rate, hard
validator rejections, review verdicts, tool calls per run, tokens per run and latency.
Behaviour is expected to differ; OpenCode's own prompting and loop shape it, and results
measured on OpenCode do not carry over to the new runtime.

**Phase 3 — Switch.** Spend caps in place, frontend updated, public stack on `in_process`.
Pass when: the live site serves a full turn and a report; caps refuse correctly; a rollback
by configuration has been tried once.

**Phase 4 — Removal.** Sections 7.4 to 7.7, then the data migration if approved.
Pass when: CI, docs checks and the generated inventory are clean, and old runs still open.

## 11. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| Model picks tools differently | Lower answer quality or more calls | Phase 2 with thresholds fixed in advance |
| Provider quirks (reasoning format, streaming errors, retries, schema subsets) | Failures OpenCode used to absorb | Start with one provider; add each with a live check |
| Shared key drained | Cost, service down for everyone | Section 6.3 before phase 3 |
| Library churn | Breaking upgrades | Exact pin; only the adapter imports it; contract test |
| Loop bug blocks the event loop | Affects all requests, not one runtime | Tools are already async with timeouts; no sync work in the adapter |
| Parallel tool calls enabled later | Races in phase labels and case writes | Keep sequential until tested |
| ChatGPT subscription path goes away | Users who relied on it use the workspace key | Follows from the shared-key decision; announce it |

## 12. Open decisions

1. **Framework.** Pydantic AI is proposed (MIT, 2.83.0 on 2026-12-19, per-run model, usage
   limits, typed event stream, test models). The OpenAI Agents SDK was the second choice in
   the 2026-12-21 comparison. Phase 0 settles it.
2. **First provider and default model.** Who pays, and under which data terms.
3. **Spend caps.** The numbers per user and per workspace.
4. **MCP server.** Keep for external clients, or remove.
5. **Old connection data.** Keep, or drop after phase 4.
6. **DSH scaffolding.** A test
   ([test_experimental_runtimes_stay_experimental.py](../../backend/control/tests/unit/test_experimental_runtimes_stay_experimental.py))
   guards it; removing the settings means changing that test and ADR 0007's status together.
7. **Parity thresholds** for phase 2.

## Sources

Pydantic AI documentation, read 2026-12-23:
[advanced tools](https://pydantic.dev/docs/ai/tools-toolsets/tools-advanced/),
[usage limits](https://pydantic.dev/docs/ai/api/pydantic-ai/usage/),
[agents and streaming](https://pydantic.dev/docs/ai/core-concepts/agent/),
[exceptions](https://pydantic.dev/docs/ai/api/pydantic-ai/exceptions/),
[testing](https://pydantic.dev/docs/ai/guides/testing/),
[package](https://pypi.org/project/pydantic-ai-slim/).
