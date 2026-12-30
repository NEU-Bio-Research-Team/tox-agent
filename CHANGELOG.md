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

Agent layer: claim-scoped repair and one-call reads, 2026-12-30

- The release gate's repair turn is now a patch. It runs under `decision_support_repair` and
  finishes with the new tool `submit_answer_repair`: edits to the refused claims by `local_ref`
  (`revise` or `remove`), which the server applies to the draft the model submitted
  (`application/investigation/claim_patch.py`). Only a refused claim, or one computed from it,
  may be edited; every refused claim must be addressed; a removed claim takes what was computed
  from it. Everything else is byte for byte what the model submitted, so a repair can no longer
  lose an `input_local_refs` link or reword the limitations (both seen in the audit run). The
  read routes, whose profile has no such tool, still hand back a whole answer.
- The second review is scoped to the same set: changed claims and what is computed from them go
  back to the reviewer, the others keep their earlier verdict (`carried_from` in the release's
  review record). A repair that only removes claims is released without a second reviewer turn.
- `get_analysis_slice` with `section="tox21"`, `task="all"` lists every assay's score and
  threshold decision in one call, each under its own field path. "Which Tox21 signals stand out"
  is routed to the read profile (`router._SCAN_PATTERNS`); it ran as a full investigation of 17
  to 23 tool calls and 13 to 15 reads before.
- The hard validator no longer refuses a number written as part of the title of a record the
  draft cites ("... KCHN2 3.1: Wildtype"). The same digits beside another word still have to
  come from a claim.
- The run inspector's reviewer node shows how many claims the second review judged again.

## 1.0.0 — 2026-09-07

- Established the supported Docker Compose CPU evaluation path and `bin/toxagent` operational facade.
- Added checksum-pinned OCR artifact provisioning, health checks, smoke, backup and restore commands.
- Replaced the predictor-only root onboarding and legacy environment template with product documentation.
- Moved optional Compose overlays and renamed the predictor artifact manifest for unambiguous ownership.
