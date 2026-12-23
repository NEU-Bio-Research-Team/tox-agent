# Inspect what an agent run did

Written for the operator, to see the flow of one run: which stages it went through, which
tools it called, what each held. Read-only; change the flow in code.

## What you see

One row of stages, left to right: the question, the route, the goal contract, admission,
then each model turn (investigator, reviewer, repair) with the tool calls it made under it,
the hard validator, the release gate, the answer and the result. Click a node for its
detail: arguments, the result the model saw, the draft and its violations, review
verdicts, tokens and cost per turn, the reasoning as streamed. The top bar summarises
the run. Scroll to zoom, drag to pan, `Fit` shows it all.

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
