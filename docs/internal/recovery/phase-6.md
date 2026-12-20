# ToxAgent recovery, Phase 6: scientific status

Stacked on Phase 5 ([phase-5.md](phase-5.md), PR #90). Plan: [plan.md](plan.md).
Branch `recovery/phase-6`, 2026-12-17. Documentation only; the page is
[scientific-status.md](scientific-status.md).

## What it does

Separates the results and reports listed on the status page into three kinds:
reproduced today with a command and a runtime (section A), historical and not
re-runnable offline (B), and waiting on data or work that does not exist (C).
It is not an exhaustive claim-by-claim audit of the repository. The reproductions
are of commands the repository already documents; no new experiment was run.

## What was reproduced

* All ten hERG metrics and the Tox21 macro AUROC and PR-AUC of the committed benchmark
  report: **identical to four decimals** (the report was generated 2026-09-03).
* The 42-molecule golden parity: 7 of 7 at 1e-6 under three runtimes (Phase 0).
* The XAI benchmark: both stored 2026-09-09 summaries (hERG and Tox21 NR-AR) reproduce
  exactly, including the finding that the attribution is not measurably more faithful
  than deleting random atoms. The model card states that finding and it holds.
* The frozen split is the frozen split (Phase 0).

## What it found

1. `docs/reference/artifacts/herg-tox21-chemberta-v1.md` named directories that no
   longer exist (`benchmarks/results/`, `benchmarks/manifests/`). Fixed.
2. `docs/results/bm1-explainer-benchmark-analysis.md` is an analysis of a plan and has
   no measurements; its own table says the metrics script does not exist.
3. The 2026-11-07 pilot report is a local file, not in Git (Phase 2). Section B says so.
4. Of the work waiting on external data (section C), the hard dependency is one thing:
   SME-verified gold. #51, #52, #53 and #72 all wait on it.

## Limits

No second reader for this phase (Codex's quota was out, and the claims here are
mostly counts and re-run results, each checked by running it). The statements in B
about what historical records "can and cannot say" repeat their own disclaimers and
were not re-derived.
