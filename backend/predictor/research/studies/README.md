# Research studies

Offline research on the predictor and the explainer. Linted by nobody and shipped by nobody (`ruff.toml` excludes
`backend/predictor/research`); nothing in the served product imports it. Data, checkpoints and transcripts do **not**
live here: they live in the research store (`~/.local/share/tox-agent/`), indexed with SHA-256 in
`smilesgnn-handoff-2026-12-29/left_out_of_git.json`. A test fails if a data file or a file over 1 MB is added here.

| Directory | What | Read |
|---|---|---|
| `smilesgnn-2026-12-27/` | probes of the source paper's SMILESGNN: ClinTox string artefact, degenerate attention, dead parameters | [docs/research/smilesgnn-study-2026-12-27.md](../../../../docs/research/smilesgnn-study-2026-12-27.md) |
| `smilesgnn-v2-2026-12-27/` | the v2 harness (masked multi-task loss, staged screens) | [docs/research/smilesgnn-v2-experiments-2026-12-27.md](../../../../docs/research/smilesgnn-v2-experiments-2026-12-27.md) |
| `smilesgnn-v3-cases-2026-12-27/` | the v3 architecture cases, built to run on the owner's RTX 3090 | [docs/research/smilesgnn-v3-architecture-proposals-2026-12-27.md](../../../../docs/research/smilesgnn-v3-architecture-proposals-2026-12-27.md) |
| the v3 to v5 handoff of 2026-12-28 | the zip (126 MB) is in the research store | [docs/research/smilesgnn-v3-v5-handoff-synthesis-2026-12-28.md](../../../../docs/research/smilesgnn-v3-v5-handoff-synthesis-2026-12-28.md) |
| `smilesgnn-v6/`, `smilesgnn-v7/`, `master-discrimination-2026-12-29/`, `smilesgnn-handoff-2026-12-29/` | the 2026-12-29 handoff: v6, v7, its rescue on CV, the master ranking | [docs/results/smilesgnn-v7-rescue-and-master-ranking-2026-12-29.md](../../../../docs/results/smilesgnn-v7-rescue-and-master-ranking-2026-12-29.md) |

The explainer's token-faithfulness code and tests are in `backend/predictor/evals/xai/` and
`backend/predictor/tests/unit/test_xai_*.py`; its row-level results (21 MB) are in the research store, its summaries
in `backend/predictor/evals/xai/token-results/`.
