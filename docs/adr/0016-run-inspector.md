# ADR 0016 — A read-only run inspector, not a workflow platform

**Status:** accepted · **Date:** 2026-12-23

## Context

The owner wanted to see and manage the agent's flow the way n8n or Dify shows a
workflow: nodes, what each one held, one run at a time. Changes to the flow are made in
code, so the view does not need to edit anything.

Platforms that draw the flow *as* the runtime (Dify, n8n, Langflow) would mean
rewriting the flow in their model, and the hard validator, the reviewer and the release
gate do not fit in one (ADR 0015 and the 2026-12-21 evaluation). Trace tools draw what
ran, but in their own terms (spans). Arize Phoenix in its open-source form has no graph
view; Langfuse has one in beta but needs a heavy stack or sends run data off the
machine, which for unpublished structures is a decision for the owner.

## Decision

`toxagent/inspector` draws one run from rows the product already keeps: the event log,
tool calls, answer drafts, releases, usage, the decision state. It is a separate process
on its own port, read-only by database setting, with a host check and no state.

It is not part of `up`, never part of `up --public`, and not importable by the control
plane (it sits above `api` in the layer order). A run it cannot draw because the product
never kept the data (the system prompt, tool results beyond the model's view) says so.

The page follows the usual layout of a workflow editor's run log (a log table, then Result,
Detail and Tracing per run, a node canvas with zoom controls and a minimap, and a node
panel with Input, Output and Metadata), as described in Dify's public documentation. No
code, icons or branding of any other product is used.

## Consequences

- No change to the runtime path; nothing can break a run by being watched.
- The picture is the product's own concepts (route, contract, turn, validator, reviewer,
  release), so it moves with the code that writes those rows.
- It shows real user text: loopback only, no sign-in, refused when `TOXAGENT_ENV` is
  production unless the operator says otherwise.
