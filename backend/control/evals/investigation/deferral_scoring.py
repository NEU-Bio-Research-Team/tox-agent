"""Score a deferral signal the way selective prediction does, never as one number.

A signal that flags everything catches every error and is worth nothing, so the
catch rate is only ever read beside the false-alarm rate it was bought with.
``score_flags`` reports both, with intervals; ``risk_coverage`` gives the whole
curve for a signal that ranks; ``catch_rate_at_false_alarm`` compares two
rankings at the same price; ``random_flagging_null`` is the floor any signal has
to clear. ``UNDETERMINED`` is counted as *not flagged* (the conservative read)
and its rate is reported on its own.

Inputs are plain records, one per prediction:
``{"id", "predictor_wrong": bool, "flag": "defer" | "corroborated" | "undetermined"
   | bool, "score": float | None, "domain_passed": bool | None}``.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

Record = dict[str, Any]


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """Wilson score interval. ``None`` when there is nothing to estimate from."""
    if n <= 0:
        return None
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def _flagged(record: Record) -> bool:
    flag = record["flag"]
    return flag == "defer" if isinstance(flag, str) else bool(flag)


def _rate(successes: int, n: int) -> dict[str, Any]:
    return {
        "k": successes, "n": n,
        "rate": successes / n if n else None,
        "wilson95": wilson(successes, n),
    }


def hypergeometric_tail(total: int, wrong: int, flagged: int, caught: int) -> float:
    """P(at least ``caught`` of the flagged are wrong) if flags were random."""
    if flagged == 0:
        return 1.0 if caught <= 0 else 0.0
    denominator = math.comb(total, flagged)
    return sum(
        math.comb(wrong, k) * math.comb(total - wrong, flagged - k)
        for k in range(caught, min(wrong, flagged) + 1)
    ) / denominator


def random_flagging_null(records: Sequence[Record]) -> dict[str, Any]:
    """What flagging at random, at this signal's own flag rate, would have caught."""
    total = len(records)
    wrong = sum(r["predictor_wrong"] for r in records)
    flagged = sum(_flagged(r) for r in records)
    caught = sum(r["predictor_wrong"] and _flagged(r) for r in records)
    return {
        "expected_caught": flagged * wrong / total if total else None,
        "caught": caught,
        "p_at_least_this_many": hypergeometric_tail(total, wrong, flagged, caught) if total else None,
    }


def score_flags(records: Sequence[Record]) -> dict[str, Any]:
    wrong = [r for r in records if r["predictor_wrong"]]
    right = [r for r in records if not r["predictor_wrong"]]
    return {
        "n": len(records),
        "catch_rate": _rate(sum(_flagged(r) for r in wrong), len(wrong)),
        "uncaught_error_rate": _rate(sum(not _flagged(r) for r in wrong), len(wrong)),
        "false_alarm_rate": _rate(sum(_flagged(r) for r in right), len(right)),
        "undetermined_rate": _rate(
            sum(r["flag"] == "undetermined" for r in records if isinstance(r["flag"], str)),
            len(records),
        ),
        "null": random_flagging_null(records),
    }


def caught_among_domain_passed(records: Sequence[Record]) -> dict[str, Any]:
    """Of the wrong predictions the applicability domain passed, how many were caught.

    The number no intrinsic method can produce. Records without a
    ``domain_passed`` value are left out, and ``n`` says how many were.
    """
    passed_wrong = [
        r for r in records if r["predictor_wrong"] and r.get("domain_passed") is True
    ]
    return _rate(sum(_flagged(r) for r in passed_wrong), len(passed_wrong))


def risk_coverage(records: Sequence[Record]) -> list[dict[str, float]]:
    """Defer the most suspect first; at each step, error rate among what is kept.

    Needs ``score`` on every record (higher = more suspect). Ties are broken
    pessimistically (the right prediction is deferred first) so a signal cannot
    look better than it is by the order of its ties.
    """
    ranked = sorted(records, key=lambda r: (-r["score"], r["predictor_wrong"]))
    total = len(ranked)
    errors = sum(r["predictor_wrong"] for r in ranked)
    curve = [{"coverage": 1.0, "risk": errors / total, "deferred": 0}] if total else []
    kept_errors = errors
    for deferred, record in enumerate(ranked, start=1):
        kept_errors -= bool(record["predictor_wrong"])
        kept = total - deferred
        if kept == 0:
            break
        # A tie group is one step: do not report a point inside a tie.
        if deferred < total and ranked[deferred]["score"] == record["score"]:
            continue
        curve.append({"coverage": kept / total, "risk": kept_errors / kept, "deferred": deferred})
    return curve


def coverage_at_target_risk(records: Sequence[Record], target_risk: float) -> float:
    """Largest coverage whose error rate is at or under ``target_risk``; 0 if none."""
    ok = [point["coverage"] for point in risk_coverage(records) if point["risk"] <= target_risk]
    return max(ok, default=0.0)


def catch_rate_at_false_alarm(records: Sequence[Record], false_alarm: float) -> dict[str, Any]:
    """Catch rate when the flag threshold is set so false alarms stay within budget.

    This is the comparison the planted-signal result requires: two signals are
    only comparable at the same false-alarm rate. Ties at the cut are all
    included or all excluded, never split.
    """
    right = [r for r in records if not r["predictor_wrong"]]
    wrong = [r for r in records if r["predictor_wrong"]]
    if not right or not wrong:
        return {"false_alarm_rate": None, "catch_rate": None, "threshold": None}
    allowed = math.floor(false_alarm * len(right))
    thresholds = sorted({r["score"] for r in records}, reverse=True)
    chosen = None
    for cut in thresholds:
        if sum(r["score"] >= cut for r in right) <= allowed:
            chosen = cut
        else:
            break
    if chosen is None:
        return {"false_alarm_rate": 0.0, "catch_rate": 0.0, "threshold": None}
    return {
        "threshold": chosen,
        "false_alarm_rate": sum(r["score"] >= chosen for r in right) / len(right),
        "catch_rate": sum(r["score"] >= chosen for r in wrong) / len(wrong),
    }
