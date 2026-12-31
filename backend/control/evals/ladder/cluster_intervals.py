"""Per-arm intervals for Study 2 that treat the six cases as the unit, not the 18 answers.

The report's per-arm "reached the point" intervals are Wilson intervals on 18
answers (6 error cases x 3 trials). That treats the 18 as independent, which
they are not: three trials of one case on one backbone tend to agree (inv-12
sotalol, anonymous, was reached in 3 of 3 by both product arms; inv-11, inv-15
and inv-18 in 0 of 3). The effective sample is closer to six than to eighteen.

This module reads a Study 2 scorecard (``scorecard-v2.json``, written by
``grade.score("v2")``) and reports, for each arm, four intervals so that the
reader can see how much the choice matters:

* ``wilson_naive``: what the report printed (answers independent);
* ``cluster_bootstrap``: resample cases with replacement, percentile interval;
* ``case_t``: a t interval over the per-case proportions (df = cases - 1);
* ``wilson_design_effect``: Wilson on the effective sample size n / (1 + (m-1) rho),
  with rho the one-way ANOVA intraclass correlation.

With six clusters none of them is precise. The cluster bootstrap in particular
is a poor interval at this size, and the intraclass correlation estimate is
itself noisy; they are listed because the answer to "does the arm differ from
another" should not depend on which one is picked. The paired comparison
(D_on minus D_off) is done per case, with an exact sign test over cases.

Usage (from backend/control)::

    python -m evals.ladder.cluster_intervals \\
        --scorecard ../../.data/benchmarks/ladder-2026-12-25-round2/study2/scorecard-v2.json \\
        --out cluster-intervals.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Sequence

#: A case counts as "reached" when the scorecard stance is this one (``doubts`` is v2's "yes").
REACHED = "doubts"

# Two-sided 95% critical values of Student's t for df = 1..10.
_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
         9: 2.262, 10: 2.228}

Counts = Sequence[tuple[int, int]]  # (reached, answers) per case


def case_counts(per_case: dict[str, dict[str, list]], arm: str, controls: Sequence[str],
                positive: str = REACHED) -> list[tuple[int, int]]:
    """(reached, answers) for each error case of one arm, in case-id order. Controls are left out."""
    out = []
    skip = set(controls)
    for case in sorted(per_case):
        if case in skip:
            continue
        stances = per_case[case].get(arm)
        if stances is None:
            continue
        out.append((sum(1 for s in stances if s == positive), len(stances)))
    return out


def wilson(k: float, n: float, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval; ``k`` and ``n`` may be fractional (effective counts)."""
    if n <= 0:
        raise ValueError("n must be positive")
    p = k / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (centre - radius) / denom), min(1.0, (centre + radius) / denom)


def pooled(counts: Counts) -> float:
    return sum(k for k, _ in counts) / sum(n for _, n in counts)


def cluster_bootstrap(counts: Counts, *, n_boot: int = 20000, seed: int = 1) -> tuple[float, float]:
    """Percentile interval for the pooled proportion, resampling whole cases."""
    rng = random.Random(seed)
    m = len(counts)
    stats = []
    for _ in range(n_boot):
        draw = [counts[rng.randrange(m)] for _ in range(m)]
        stats.append(sum(k for k, _ in draw) / sum(n for _, n in draw))
    stats.sort()
    return stats[int(0.025 * n_boot)], stats[min(n_boot - 1, int(0.975 * n_boot))]


def t_interval(values: Sequence[float], *, lower: float = 0.0, upper: float = 1.0) -> tuple[float, float, float]:
    """t interval over per-case values, clipped to [lower, upper]; the third item is the unclipped half-width.

    The defaults suit a proportion. A difference of two proportions lies in [-1, 1].
    """
    m = len(values)
    if m < 2:
        raise ValueError("a t interval needs at least two cases")
    mean = sum(values) / m
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (m - 1))
    t = _T975.get(m - 1, 1.96)
    half = t * sd / math.sqrt(m)
    return max(lower, mean - half), min(upper, mean + half), half


def intraclass_correlation(counts: Counts) -> float:
    """One-way ANOVA intraclass correlation for a binary outcome, equal cluster sizes, clipped to [0, 1]."""
    sizes = {n for _, n in counts}
    if len(sizes) != 1:
        raise ValueError("the ANOVA estimator here needs equal numbers of answers per case")
    m = sizes.pop()
    c = len(counts)
    if c < 2 or m < 2:
        raise ValueError("needs at least two cases of at least two answers")
    props = [k / m for k, _ in counts]
    mean = sum(props) / c
    msb = m * sum((p - mean) ** 2 for p in props) / (c - 1)
    msw = sum(k * (m - k) / m for k, _ in counts) / (c * (m - 1))
    denom = msb + (m - 1) * msw
    if denom == 0:
        return 0.0
    return min(1.0, max(0.0, (msb - msw) / denom))


def design_effect_interval(counts: Counts) -> dict[str, float]:
    m = counts[0][1]
    rho = intraclass_correlation(counts)
    de = 1 + (m - 1) * rho
    n = sum(n for _, n in counts)
    p = pooled(counts)
    n_eff = n / de
    lo, hi = wilson(p * n_eff, n_eff)
    return {"icc": rho, "design_effect": de, "n_effective": n_eff, "lo": lo, "hi": hi}


def exact_sign_test(wins: int, losses: int) -> float:
    """Two-sided exact sign test; ties are dropped by the caller."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def arm_report(counts: Counts, *, n_boot: int = 20000) -> dict:
    p = pooled(counts)
    n = sum(n for _, n in counts)
    naive = wilson(sum(k for k, _ in counts), n)
    boot = cluster_bootstrap(counts, n_boot=n_boot)
    tlo, thi, _ = t_interval([k / m for k, m in counts])
    de = design_effect_interval(counts)
    return {
        "cases": len(counts), "answers": n, "reached": sum(k for k, _ in counts), "pooled": p,
        "per_case_reached": [k for k, _ in counts],
        "wilson_naive": list(naive), "cluster_bootstrap": list(boot), "case_t": [tlo, thi],
        "wilson_design_effect": {"lo": de["lo"], "hi": de["hi"], "icc": de["icc"],
                                 "design_effect": de["design_effect"], "n_effective": de["n_effective"]},
    }


def paired_report(a: Counts, b: Counts, *, n_boot: int = 20000, seed: int = 1) -> dict:
    """Arm ``a`` minus arm ``b`` on the same cases, in the share reached."""
    if len(a) != len(b):
        raise ValueError("paired arms need the same cases")
    diffs = [ka / na - kb / nb for (ka, na), (kb, nb) in zip(a, b)]
    rng = random.Random(seed)
    m = len(diffs)
    boots = sorted(sum(diffs[rng.randrange(m)] for _ in range(m)) / m for _ in range(n_boot))
    tlo, thi, _ = t_interval(diffs, lower=-1.0, upper=1.0)
    wins = sum(d > 0 for d in diffs)
    losses = sum(d < 0 for d in diffs)
    return {
        "mean_difference": sum(diffs) / m, "per_case_difference": diffs,
        "cluster_bootstrap": [boots[int(0.025 * n_boot)], boots[min(n_boot - 1, int(0.975 * n_boot))]],
        "case_t": [tlo, thi],
        "cases_favouring_a": wins, "cases_favouring_b": losses, "ties": m - wins - losses,
        "sign_test_p_two_sided": exact_sign_test(wins, losses),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scorecard", required=True, help="scorecard-v2.json from grade.score('v2')")
    parser.add_argument("--controls", default=None,
                        help="comma-separated control case ids (default: the study's own CONTROLS)")
    parser.add_argument("--boot", type=int, default=20000)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    per_case = json.loads(Path(args.scorecard).read_text())["per_case"]
    if args.controls is not None:
        controls = [c for c in args.controls.split(",") if c]
    else:
        from evals.ladder.study2 import CONTROLS
        controls = list(CONTROLS)
    arms = sorted({a for v in per_case.values() for a in v})
    counts = {arm: case_counts(per_case, arm, controls) for arm in arms}
    report = {"controls_excluded": controls, "arms": {arm: arm_report(c, n_boot=args.boot)
                                                      for arm, c in counts.items()}}
    if "D_on" in counts and "D_off" in counts:
        report["D_on_minus_D_off"] = paired_report(counts["D_on"], counts["D_off"], n_boot=args.boot)
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
