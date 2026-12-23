# ADR 0015 — The control plane runs the agent loop

**Status:** accepted · **Date:** 2026-12-23 · **Supersedes:** the OpenCode parts of ADR 0004, ADR 0007 ·
**Plan:** `docs/plans/in-process-runtime-migration-2026-12-23.md`

## Context

The control plane drove an external OpenCode process over HTTP: a shared host, or
one host per user connection at about 300 MB each. The runtime reached the
product's tools back over MCP with a capability token per run. Model access was
each user's own key or ChatGPT sign-in. On 2026-12-21 the owner decided that model
access moves to the workspace.

## Decision

1. The control plane runs the model's tool loop itself, with
   `pydantic-ai-slim` 2.83.0 (exact pin), behind the unchanged
   `AgentRuntimeProvider` contract (`harness/adapters/in_process.py`). Only that
   module, `model_access.py` and `model_errors.py` import the library.
2. One provider, key and model, set by the operator. Sessions may pick another
   model from an operator-set list. No request names a provider, an endpoint or a
   key.
3. Agent runs are capped per user and for the workspace, per UTC day, counting
   runs and provider-reported tokens (`ai_usage_daily`).
4. Removed: the OpenCode adapter and its wire contract, per-connection hosts,
   user model connections and ChatGPT sign-in, the encrypted secret store, the
   MCP server, capability tokens, and the DSH scaffolding.

What makes the product what it is does not move: admission, routing, goal
contracts, the scientific case, the tool plane and its budgets, the hard
validator, claim review, the release gate and the report orchestrator.

## What this changes in ADR 0004

- **Adapters** that ship: `in_process` and `scripted`.
- **Tool authority.** There is no token and no network hop: the adapter calls
  `ToolRunner` with the run's `ToolContext`. Visibility, budget, duplicate and
  argument checks are the runner's, as before. The model has no other tool: no
  shell, filesystem or web access exists in the loop to deny.
- **Pinning** is a library version in the lock file and contract tests against the
  library's own test models, instead of a runtime binary and a captured surface.
- The rules that stay: capability is probed, one binding per run, bindings record
  runtime version, provider, model and the profile, tool-schema and prompt
  hashes; the runtime holds no product authority.

## Consequences

- One process fewer and no user credentials at rest. The model loop now shares
  the control plane's process and event loop; tools are async with timeouts and
  the adapter does no blocking work.
- Every user's structures and questions go to the operator's provider account,
  under that account's retention terms. The product has to say so.
- The operator pays for every run. The daily caps are the product's limit and a
  spending limit at the provider is the backstop.
- Python 3.11 is the control plane's floor. The 3.10 baseline lane is now the
  predictor's only.
- **No parity evaluation was run** (phase 2 of the plan, skipped on the owner's
  instruction). Results measured on OpenCode do not carry over to this runtime;
  treat the two as different systems in any comparison.
- There is no configuration switch back. Reverting is reverting the change.

## Data

Migration `0033_drop_legacy_runtime_storage` drops `model_connections`,
`capability_tokens`, `session_settings.ai_profile_id`,
`run_configuration_snapshots.ai_profile_id` and `runtime_bindings.connection_id`.
That destroys the stored references to users' credentials; take a database
backup before applying it. Its downgrade recreates them empty.

`RuntimeKind.OPENCODE`/`DSH` and `AuthMode.CHATGPT_SUBSCRIPTION` stay, and are the
only legacy vocabulary left: runs recorded under the old runtime still load, and
removing a value would make them unreadable. Credential files the previous
runtime encrypted remain in the state volume until the operator deletes them; no
code reads or writes them.

## Verification

`tests/contract/test_in_process_adapter.py` (lifecycle, tool calls, events,
usage, typed failures, cancel), `tests/unit/test_model_errors.py`,
`tests/integration/test_spend_caps.py`, and the end-to-end suite on the scripted
runtime. Live: OpenRouter only. The `openai`, `anthropic`, `google` and
`openai_compatible` providers build a model in tests and have not been called
against a real endpoint.
