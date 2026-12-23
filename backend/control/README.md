# toxagent-control

The ToxAgent control plane: an evidence-and-decision-support layer over the
ToxPred predictor. It keeps the predictor's quantitative truth intact, adds
sourced evidence, answers follow-up questions with grounding, and proposes the
next verification step — through an audit trail that can be reconstructed.

It is a **separate deployable** from the predictor. It talks to ToxPred over
`/v1` HTTP only, and it imports no model code. See
[`docs/adr/0001-three-boundary-topology.md`](../../docs/adr/0001-three-boundary-topology.md).
The same discipline extends to `../toxocr` (image -> SMILES structure
recognition) — see
[`docs/adr/0006-ocr-fourth-boundary.md`](../../docs/adr/0006-ocr-fourth-boundary.md).

## Layout

```
src/toxagent/
  api/            product HTTP API, SSE, error envelope; effective_product (what is assembled)
  harness/        AgentRuntimeGateway, the in-process agent loop, prompt context and budgets
  tools/          typed tool registry, runner, tool definitions
  application/    the workflows, grouped by feature:
    conversation/   sessions, messages, intent routing, grounded answers
    prediction/     analyses, quick predict, structure recognition
    explanation/    atom attributions and their readiness
    report/         the draft report path and the orchestrated build
    investigation/  scientific case, decision state, claim review, skills
    runs/           scheduling, state transitions, budgets, concurrency, queues
  report/         report compilers, fact bundle, figures, renderers, synthesis gates
  validation/     answer/ and report/ validators; prohibited claims, limitations
  persistence/    store interfaces and the SQLAlchemy implementation
  research/       evidence provider interfaces, normalisation, policy
  predictor/      pinned ToxPred client, OpenAPI snapshot, and the toxocr client
  streaming/      transactional outbox and SSE dispatch
  domain/         session, run, analysis, observation, evidence, answer, report
  platform/       settings, metrics, logging
  agent_profiles/ instructions, skills and tool profiles the running code reads
  worker.py       the queue worker entry point
evals/           task set, frozen fixtures, graders, manifests, runner
```

The order above is the dependency order: a package imports only packages
listed below it (`domain` and `platform` are the floor). It is enforced by
`LAYERS` in `tests/unit/test_boundaries.py`, which also fails when a new
package has not been placed.

`agent_profiles/` sits inside the package, not beside it, because the running
code reads it: shipping it as package data is what makes `pip install .`,
`pip install -e .` and the image resolve the same profile.

## What is enforced, not merely intended

- A number in an accepted answer equals the predictor field it cites, or the
  answer does not exist (`validation/answer/numeric.py`).
- hERG, Tox21 and ClinTox never substitute for one another, and there is no
  aggregate score in any schema (ADR 0002).
- A denied tool is invisible to the model *and* refused by the runner.
- Losing the runtime loses no product state; recovery opens a new run.
- Every JSON response matches the model its route declares
  (`api/responses.py`): the test suite validates each one it produces. The
  browser's API types are generated from those models (`make openapi`), and CI
  fails when either generated file is stale.

## Running the tests

```
pip install -e 'backend/control[dev]'
python -m pytest backend/control/tests -q
```

Suites marked `live_predictor`, `live_runtime` or `live_evidence` need a real
dependency.

## The agent runtime

The control plane runs the model's tool loop itself, on one operator-set key
([ADR 0015](../../docs/adr/0015-in-process-agent-runtime.md)):

```text
TOXAGENT_RUNTIME_KIND=in_process
TOXAGENT_PROVIDER_ID=openrouter
TOXAGENT_MODEL_ID=<model id>
TOXAGENT_LLM_API_KEY=<secret>
```

See [configuration](../../docs/reference/configuration.md#the-agent) for the
other settings and the daily caps.
