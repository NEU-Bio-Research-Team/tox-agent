# Study 2, round 2: intervals that treat the case as the unit

Written for the project owner and their advisor. Item C6 of
`docs/plans/paper-readiness-2026-12-27.md`. It re-analyses recorded grades; no
model was called and no answer was regraded. The published report
(`docs/results/ladder-benchmark-2026-12-24.md`) is not edited: this note sits
beside it.

## Why

The report gives each arm's "reached the point" rate with a Wilson interval on 18
answers (six error cases, three trials each). Wilson treats the 18 as independent.
They are not: three trials of one case, on one backbone, tend to agree. Per case,
`D_on` reached the point 0, 3, 3, 1, 0, 0 times of 3 and `D_off` 0, 3, 1, 0, 0, 0.
Most of the answers sit in two cases.

## Method

`backend/control/evals/ladder/cluster_intervals.py` (tests:
`tests/unit/test_ladder_cluster_intervals.py`) reads `scorecard-v2.json` and
reports four intervals per arm, so the reader can see whether the choice matters:

* naive Wilson, as printed (checked against the report's own numbers);
* cluster bootstrap: resample the six cases with replacement, 20,000 resamples;
* t interval over the six per-case proportions (df = 5);
* Wilson on the effective sample size n / (1 + (m - 1) rho), rho the one-way
  ANOVA intraclass correlation, m = 3 trials.

The two control cases (succinic acid, fexofenadine) are excluded, as in the report.

## Result (rubric v2, error cases only)

| Arm | Reached | Per case (of 3) | Naive Wilson | Cluster bootstrap | t over cases | Design-effect Wilson | rho, effective n |
|---|---|---|---|---|---|---|---|
| `Q_bare` | 6/18 | 2, 2, 2, 0, 0, 0 | 0.16 to 0.56 | 0.11 to 0.56 | 0.00 to 0.72 | 0.13 to 0.62 | 0.32, 11.0 |
| `D_off` | 4/18 | 0, 3, 1, 0, 0, 0 | 0.09 to 0.45 | 0.00 to 0.56 | 0.00 to 0.65 | 0.06 to 0.58 | 0.72, 7.4 |
| `D_on` | 7/18 | 0, 3, 3, 1, 0, 0 | 0.20 to 0.61 | 0.06 to 0.72 | 0.00 to 0.90 | 0.13 to 0.72 | 0.80, 6.9 |

Paired, `D_on` minus `D_off`, by case:

| Quantity | Value |
|---|---|
| Mean difference in share reached | +0.167 (the report's +0.17) |
| Per-case differences | 0, 0, +0.67, +0.33, 0, 0 |
| Cluster bootstrap over cases | 0.00 to 0.39 (the report's interval, reproduced) |
| t interval over cases | -0.13 to 0.46 |
| Cases favouring `D_on` / `D_off` / tied | 2 / 0 / 4 |
| Exact sign test over cases, two-sided | p = 0.50 |

## What changes

* **The effective sample is about 7 answers per product arm, not 18.** The
  intraclass correlation of 0.72 to 0.80 in the two product arms means one case
  accounts for most of what three trials say. The `Q_bare` arm clusters less
  (rho 0.32): its six reached answers are spread two per case over three cases,
  not concentrated in two. This study did not look at why.
* **Per-arm intervals widen**, most visibly at the top: `D_on` is 0.20 to 0.61
  with Wilson and 0.06 to 0.72 with the cluster bootstrap. Every interval for
  every arm overlaps every other. The report already said the arms were not
  separated; the clustered intervals say it with fewer ways to read it as
  otherwise.
* **One number in the report was the optimistic one.** The report's "exact sign
  test p = 0.25" counts the 3 discordant (case, trial) pairs as independent
  observations. Counted by case, two cases favour `D_on` and none favours
  `D_off`, so p = 0.50. Neither is anywhere near a registered criterion, and the
  conclusion (R2.2 not shown) is unchanged; but p = 0.25 should not be quoted.
* The report's paired bootstrap interval was already clustered by case, and the
  re-computation reproduces it exactly (0.00 to 0.39).

## What this does not fix

Six cases are few for any of these intervals. The cluster bootstrap is a poor
interval at six clusters, and the intraclass correlation is itself estimated from
six numbers; read the four columns as a range, not as four estimates of one
quantity. Nothing here addresses the larger limits already in the report: one
backbone, one model as grader, and cases the repair was chosen on.

## Reproduce

```
cd backend/control
python -m evals.ladder.cluster_intervals \
  --scorecard ../../.data/benchmarks/ladder-2026-12-25-round2/study2/scorecard-v2.json \
  --out ../../.data/benchmarks/ladder-2026-12-25-round2/study2/cluster-intervals-v2.json
```
