# Inspect what an agent run did

Written for the operator, to see the flow of one run: which stages it went through, which
tools it called, what each held. Read-only; change the flow in code.

## What you see

The left column is the log of runs (status, time, run time, tokens, question), with a
search box and a status filter. Pick one; its header shows status, run time, tokens
(fresh input, output, cached), model and tool calls, errors and cost. Four tabs:

- **Flow**: one row of stages, left to right: the question, the route, the goal contract,
  admission, then each model turn (investigator, reviewer, repair) with the tool calls it
  made under it, the hard validator, the release gate, the answer and the result. A node
  shows its status, run time and tokens. Scroll to zoom, drag to pan; the minimap and the
  zoom menu are at the bottom (`Ctrl 1` fit, `Ctrl +`/`Ctrl -` zoom, `Shift 1` 100%,
  `Shift 5` 50%).
- **Result**: what the run answered, or the error it ended with; a banner says when the
  text is the server's deterministic fallback rather than the model's.
- **Detail**: the input, the output and the run's metadata (ids, route reasons, stop reason).
- **Tracing**: the same nodes as a list with a timeline bar, run time and tokens each.

Opening the page with no run selected opens the newest agent run. The address keeps the
run, the selected node and the tab (`#<run id>/<node id>?tab=tracing`), so a link
reproduces what you were looking at; `Copy link` in the run header copies it.

Keyboard: `←` / `→` step through the nodes in order, `Esc` closes the panel, `1`–`4`
switch tab, `/` searches the log, `Shortcuts` in the top bar lists the rest. Scrolling pans
the canvas and `Ctrl`+scroll zooms. `Hide tool calls` folds each turn to one node for a
bird's-eye view. `Auto-refresh` re-reads the log (and a run still in progress) every five
seconds. `JSON` opens the raw flow the page draws from.

Click a node anywhere for its panel (it floats over the canvas, which pans to keep the node
in view), split into **Input** (arguments, the prompt budget,
the subject and budget it was admitted under), **Output** (the result the model saw, the
draft and its violations, review verdicts, the reasoning as streamed) and **Metadata**
(status, timings, usage).

Not shown, because the product does not keep it: the system prompt (only its hash) and
tool results beyond what the model was given.

## Start it

Against a local SQLite file (the development database):

```bash
cd backend/control
python -m toxagent.inspector --database sqlite+aiosqlite:////absolute/path/toxagent.db
```

Against the Docker stack:

```bash
docker compose --project-directory . -f devops/compose/compose.yaml \
  -f devops/compose/agent.yaml -f devops/compose/inspector.yaml up -d toxagent-inspector
```

Then open <http://127.0.0.1:8099>. Select a run on the left, or link to one with
`#<run id>`.

## What keeps it private

It has no sign-in and shows every user's questions and answers, so:

- It listens on loopback, or in a container on a port published on `127.0.0.1` only. Any
  other host needs `TOXAGENT_INSPECTOR_ALLOW_REMOTE=1`.
- It refuses to start when `TOXAGENT_ENV=production` unless
  `TOXAGENT_INSPECTOR_ALLOW_PRODUCTION=1`.
- It answers only requests addressed to `localhost`, `127.0.0.1` or `[::1]`, so a web
  page elsewhere cannot reach it by pointing a name at your machine.
- The database connection is read-only (the database rejects a write).
- `./bin/toxagent up --public` never loads it. Do not expose it through the tunnel.

Decision: [ADR 0016](../adr/0016-run-inspector.md).
