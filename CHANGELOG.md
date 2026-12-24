# Changelog

## Unreleased (since 1.0.0; `VERSION` is still 1.0.0)

Agent layer, 2026-09-24 to 2026-11-13

- Added the evidence-grounded agent layer: a typed tool registry, a runtime gateway, hard
  answer validation, claim review, a release gate, a persistent scientific case and an
  orchestrated report build.
- Added the investigation benchmark machinery (`evals/investigation`) and the predictor-error
  study cases.
- Replaced the frontend with one design system, a new workspace frame, in-app documentation and
  a plain-language workbench.
- Added the public stack as its own Compose project, with its own database backups.

Recovery and one path, 2026-12-20 to 2026-12-23

- Merged the recovery programme (#85 to #109): CI repaired, dependencies updated, the
  gateway-route and preflight checks added, Python 3.12 for the control image.
- Retired all 24 rollout flags and deleted the old paths (#110 to #117). There is one path
  everywhere; `TOXAGENT_FLAG_*` variables are read by nothing.
- Moved the agent loop into the control plane (ADR 0015, not yet on `main`). One model key set
  by the operator serves every user, with per-user and workspace daily caps. Removed OpenCode,
  per-user AI connections, ChatGPT sign-in, the MCP server and capability tokens. Migration
  `0033` drops the tables and columns they used: back the database up before applying it.
- Added a read-only run inspector (`python -m toxagent.inspector`, loopback port 8099, ADR 0016): the flow of one
  agent run as nodes, with the detail of each stage. Not part of `up`, never part of `up --public`.
- Added the three-valued deferral verdict and its scoring (`domain/deferral.py`,
  `evals/investigation/deferral_scoring.py`); no measurement has been taken yet.
- Added the evidence ladder (ADR 0017, `docs/agent-layer/evidence-standing.md`): the tool
  `assess_prediction_standing` asks ChEMBL and openFDA about the run's own molecule and
  returns a verdict that only a comparable measurement of that molecule can set, with every
  other kind of evidence reported as context or a proposal. On by default; reaches
  `www.ebi.ac.uk` and `api.fda.gov`; `TOXAGENT_INDEPENDENT_EVIDENCE=off` removes it. Not
  benchmarked at the time. The skill that teaches its use is a candidate under
  `evals/investigation/skill_candidates`, not shipped.
- Benchmarked the ladder (`evals/ladder`, protocol `docs/research/ladder-benchmark-protocol.md`,
  results `docs/results/ladder-benchmark-2026-12-24.md`). Fixed what it found: one failing ChEMBL call
  no longer hides the exact molecule, PubChem's "no match" row is unresolved, effective-product reports
  whether the ladder is on. SciFact harness: an OpenRouter judge, a claim-subset option and a
  question variant that asks for the stance as an evidence relation.

## 1.0.0 — 2026-09-07

- Established the supported Docker Compose CPU evaluation path and `bin/toxagent` operational facade.
- Added checksum-pinned OCR artifact provisioning, health checks, smoke, backup and restore commands.
- Replaced the predictor-only root onboarding and legacy environment template with product documentation.
- Moved optional Compose overlays and renamed the predictor artifact manifest for unambiguous ownership.
