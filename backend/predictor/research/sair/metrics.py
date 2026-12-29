"""Evaluation primitives for cross-target SAIR regression."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Sequence

import numpy as np
from scipy import stats


def select_at_budget(rows, scores: np.ndarray, fraction: float) -> np.ndarray:
    """Select a fixed fraction of rows, resolving ties by stable row ID."""
    if not 0 < fraction <= 1 or len(rows) != len(scores) or not np.isfinite(scores).all():
        raise ValueError("invalid scores or screening budget")
    order = np.lexsort((rows["activity_row_id"].to_numpy(), -scores))
    selected = np.zeros(len(rows), dtype=bool)
    selected[order[:int(len(rows) * fraction)]] = True
    return selected


def screening_at_budget(rows, scores: np.ndarray, fraction: float) -> dict:
    selected = select_at_budget(rows, scores, fraction)
    active = rows["pic50_median"].to_numpy() >= 7.0
    budget = int(selected.sum())
    true_positive = int(active[selected].sum())
    active_total = int(active.sum())
    return {
        "selected": budget,
        "true_positive": true_positive,
        "false_positive": budget - true_positive,
        "false_negative": active_total - true_positive,
        "recall": true_positive / active_total if active_total else None,
        "precision": true_positive / budget if budget else None,
    }


def paired_screening_recall(
    rows, candidate, reference, fraction: float, *, coverage: float = 0.95
) -> dict:
    """Estimate recall change on fixed selections with a paired cluster bootstrap."""
    active = rows["pic50_median"].to_numpy() >= 7.0
    if not active.any():
        raise ValueError("screening recall requires active rows")
    if not 0 < coverage < 1:
        raise ValueError("confidence coverage must be between 0 and 1")
    candidate_selected = select_at_budget(rows, candidate, fraction)
    reference_selected = select_at_budget(rows, reference, fraction)
    delta = candidate_selected.astype(int) - reference_selected.astype(int)
    _, groups = np.unique(rows["protein_split_group"], return_inverse=True)
    active_counts = np.bincount(groups, weights=active)
    changes = np.bincount(groups, weights=delta * active)
    samples = np.random.default_rng(17).integers(len(changes), size=(2000, len(changes)))
    denominators = active_counts[samples].sum(axis=1)
    valid = denominators > 0
    if not valid.any():
        raise ValueError("cluster bootstrap did not sample any active rows")
    estimates = changes[samples[valid]].sum(axis=1) / denominators[valid]
    alpha = (1 - coverage) / 2
    interval_key = f"ci{100 * coverage:g}".replace(".", "_")
    return {
        "delta": float(changes.sum() / active_counts.sum()),
        interval_key: np.quantile(estimates, [alpha, 1 - alpha]).tolist(),
        "n_groups": len(changes),
        "resamples": len(samples),
    }


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | None]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.shape != y_pred.shape or y_true.ndim != 1:
        raise ValueError("labels and predictions must be aligned 1D arrays")
    if not y_true.size:
        raise ValueError("cannot score an empty array")
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("labels and predictions must be finite")
    error = y_pred - y_true
    variance = float(np.var(y_true))
    prediction_variance = float(np.var(y_pred))
    return {
        "n": int(y_true.size),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "medae": float(np.median(np.abs(error))),
        "r2": (
            None
            if variance < 1e-12
            else float(1 - np.sum(error**2) / np.sum((y_true - y_true.mean()) ** 2))
        ),
        "pearson": (
            None
            if variance < 1e-12 or prediction_variance < 1e-12 or y_true.size < 3
            else float(stats.pearsonr(y_true, y_pred).statistic)
        ),
        "spearman": (
            None
            if variance < 1e-12 or prediction_variance < 1e-12 or y_true.size < 3
            else float(stats.spearmanr(y_true, y_pred).statistic)
        ),
    }


def activity_classification_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    threshold: float,
) -> dict[str, float | int | None]:
    """Evaluate a regression score as an activity-screening decision."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    truth = np.asarray(y_true, dtype=np.float64)
    score = np.asarray(y_score, dtype=np.float64)
    if truth.shape != score.shape or truth.ndim != 1 or not truth.size:
        raise ValueError("labels and scores must be aligned non-empty 1D arrays")
    if not np.isfinite(truth).all() or not np.isfinite(score).all():
        raise ValueError("labels and scores must be finite")
    active = truth >= threshold
    predicted = score >= threshold
    tp = int(np.sum(active & predicted))
    fp = int(np.sum(~active & predicted))
    tn = int(np.sum(~active & ~predicted))
    fn = int(np.sum(active & ~predicted))

    def ratio(numerator: float, denominator: float) -> float | None:
        return None if denominator == 0 else float(numerator / denominator)

    precision = ratio(tp, tp + fp)
    recall = ratio(tp, tp + fn)
    specificity = ratio(tn, tn + fp)
    return {
        "threshold": float(threshold),
        "n": int(len(truth)),
        "prevalence": float(np.mean(active)),
        "roc_auc": (None if np.unique(active).size < 2 else float(roc_auc_score(active, score))),
        "pr_auc": (
            None if np.unique(active).size < 2 else float(average_precision_score(active, score))
        ),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "balanced_accuracy": (
            None if recall is None or specificity is None else float((recall + specificity) / 2.0)
        ),
        "f1": (
            None
            if precision is None or recall is None or precision + recall == 0
            else float(2.0 * precision * recall / (precision + recall))
        ),
        "true_positive": tp,
        "false_positive": fp,
        "true_negative": tn,
        "false_negative": fn,
    }


def recall_calibrated_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    activity_threshold: float,
    target_recall: float,
) -> dict[str, float | int]:
    """Select the highest score threshold meeting recall on calibration data."""
    from sklearn.metrics import precision_recall_curve

    truth = np.asarray(y_true, dtype=np.float64)
    score = np.asarray(y_score, dtype=np.float64)
    if truth.shape != score.shape or truth.ndim != 1 or not truth.size:
        raise ValueError("labels and scores must be aligned non-empty 1D arrays")
    if not np.isfinite(truth).all() or not np.isfinite(score).all():
        raise ValueError("labels and scores must be finite")
    if not 0 < target_recall <= 1:
        raise ValueError("target_recall must lie in (0, 1]")
    active = truth >= activity_threshold
    if np.unique(active).size < 2:
        raise ValueError("calibration labels must contain active and inactive rows")
    precision, recall, thresholds = precision_recall_curve(active, score)
    feasible = np.flatnonzero(recall[:-1] >= target_recall)
    index = int(feasible[-1]) if feasible.size else 0
    return {
        "decision_threshold": float(thresholds[index]),
        "target_recall": float(target_recall),
        "calibration_recall": float(recall[index]),
        "calibration_precision": float(precision[index]),
        "calibration_rows": int(len(truth)),
    }


def activity_score_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    activity_threshold: float,
    decision_threshold: float,
) -> dict[str, float | int | None]:
    """Evaluate any screening score with separate label/decision thresholds."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    truth = np.asarray(y_true, dtype=np.float64)
    score = np.asarray(y_score, dtype=np.float64)
    if truth.shape != score.shape or truth.ndim != 1 or not truth.size:
        raise ValueError("labels and scores must be aligned non-empty 1D arrays")
    if not np.isfinite(truth).all() or not np.isfinite(score).all():
        raise ValueError("labels and scores must be finite")
    active = truth >= activity_threshold
    predicted = score >= decision_threshold
    tp = int(np.sum(active & predicted))
    fp = int(np.sum(~active & predicted))
    tn = int(np.sum(~active & ~predicted))
    fn = int(np.sum(active & ~predicted))

    def ratio(numerator: float, denominator: float) -> float | None:
        return None if denominator == 0 else float(numerator / denominator)

    precision = ratio(tp, tp + fp)
    recall = ratio(tp, tp + fn)
    specificity = ratio(tn, tn + fp)
    prevalence = float(np.mean(active))
    predicted_positive_rate = float(np.mean(predicted))
    return {
        "activity_threshold": float(activity_threshold),
        "decision_threshold": float(decision_threshold),
        "n": int(len(truth)),
        "prevalence": prevalence,
        "predicted_positive_rate": predicted_positive_rate,
        "roc_auc": None if np.unique(active).size < 2 else float(roc_auc_score(active, score)),
        "pr_auc": (
            None if np.unique(active).size < 2 else float(average_precision_score(active, score))
        ),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "balanced_accuracy": (
            None if recall is None or specificity is None else float((recall + specificity) / 2.0)
        ),
        "f1": (
            None
            if precision is None or recall is None or precision + recall == 0
            else float(2.0 * precision * recall / (precision + recall))
        ),
        "enrichment_over_prevalence": (
            None if prevalence == 0 or precision is None else float(precision / prevalence)
        ),
        "true_positive": tp,
        "false_positive": fp,
        "true_negative": tn,
        "false_negative": fn,
    }


def grouped_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: Sequence[str],
    *,
    min_rows: int = 20,
) -> dict[str, Any]:
    if len(groups) != len(y_true):
        raise ValueError("group count must match labels")
    by_group: dict[str, list[int]] = {}
    for index, group in enumerate(groups):
        by_group.setdefault(str(group), []).append(index)

    per_group: dict[str, dict[str, float | None]] = {}
    excluded: dict[str, str] = {}
    for group, indices in sorted(by_group.items()):
        if len(indices) < min_rows:
            excluded[group] = f"rows={len(indices)}<{min_rows}"
            continue
        selected = np.asarray(indices)
        per_group[group] = regression_metrics(y_true[selected], y_pred[selected])

    macro: dict[str, float | None] = {}
    for metric in ("mae", "rmse", "r2", "pearson", "spearman"):
        values = [row[metric] for row in per_group.values() if row[metric] is not None]
        macro[metric] = float(np.mean(values)) if values else None
    return {
        "macro": macro,
        "n_groups": len(per_group),
        "excluded_groups": excluded,
        "per_group": per_group,
    }


def target_centered_correlations(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: Sequence[str],
) -> dict[str, float | int | None]:
    """Correlations after removing each target's activity offset.

    Global correlation can look strong merely because targets have different
    mean activities. Centering both labels and predictions within target asks
    whether the model ranks compounds inside the targets it is scoring.
    """
    truth = np.asarray(y_true, dtype=np.float64)
    prediction = np.asarray(y_pred, dtype=np.float64)
    if truth.shape != prediction.shape or truth.ndim != 1 or len(groups) != len(truth):
        raise ValueError("labels, predictions and groups must be aligned")
    centered_truth = np.empty_like(truth)
    centered_prediction = np.empty_like(prediction)
    by_group: dict[str, list[int]] = defaultdict(list)
    for index, group in enumerate(groups):
        by_group[str(group)].append(index)
    for indices in by_group.values():
        selected = np.asarray(indices)
        centered_truth[selected] = truth[selected] - truth[selected].mean()
        centered_prediction[selected] = prediction[selected] - prediction[selected].mean()
    scored = regression_metrics(centered_truth, centered_prediction)
    return {
        "n": int(len(truth)),
        "n_groups": len(by_group),
        "pearson": scored["pearson"],
        "spearman": scored["spearman"],
    }


def grouped_ranking_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: Sequence[str],
    *,
    fraction: float = 0.1,
    min_rows: int = 10,
) -> dict[str, Any]:
    """Macro Recall@top-fraction and enrichment within target/context groups."""
    if not 0 < fraction < 1:
        raise ValueError("fraction must lie in (0, 1)")
    truth = np.asarray(y_true, dtype=np.float64)
    prediction = np.asarray(y_pred, dtype=np.float64)
    if truth.shape != prediction.shape or len(groups) != len(truth):
        raise ValueError("labels, predictions and groups must be aligned")
    by_group: dict[str, list[int]] = defaultdict(list)
    for index, group in enumerate(groups):
        by_group[str(group)].append(index)

    per_group: dict[str, dict[str, float | int]] = {}
    excluded: dict[str, str] = {}
    for group, indices in sorted(by_group.items()):
        n = len(indices)
        if n < min_rows:
            excluded[group] = f"rows={n}<{min_rows}"
            continue
        selected = np.asarray(indices)
        k = max(1, int(math.ceil(fraction * n)))
        true_top = set(selected[np.argsort(-truth[selected])[:k]].tolist())
        predicted_top = set(selected[np.argsort(-prediction[selected])[:k]].tolist())
        hits = len(true_top & predicted_top)
        recall = hits / k
        per_group[group] = {
            "n": n,
            "k": k,
            "recall_at_fraction": float(recall),
            "enrichment_factor": float(recall / (k / n)),
        }
    return {
        "fraction": fraction,
        "n_groups": len(per_group),
        "macro_recall_at_fraction": (
            float(np.mean([row["recall_at_fraction"] for row in per_group.values()]))
            if per_group
            else None
        ),
        "macro_enrichment_factor": (
            float(np.mean([row["enrichment_factor"] for row in per_group.values()]))
            if per_group
            else None
        ),
        "excluded_groups": excluded,
        "per_group": per_group,
    }


def activity_cliff_pairs(
    smiles: Sequence[str],
    activities: np.ndarray,
    task_groups: Sequence[str],
    *,
    similarity_threshold: float = 0.7,
    min_activity_delta: float = 1.0,
    max_compounds_per_task: int = 4000,
) -> tuple[list[tuple[int, int]], dict[str, Any]]:
    """Build held-out ECFP4 cliff pairs within the same assay task.

    Enumeration is capped per task and every truncation is reported. The most
    potent rows are retained under the cap, matching the existing ChEMBL
    benchmark policy.
    """
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    if len(smiles) != len(activities) or len(task_groups) != len(smiles):
        raise ValueError("smiles, activities and groups must be aligned")
    RDLogger.DisableLog("rdApp.*")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fingerprints = []
    for value in smiles:
        molecule = Chem.MolFromSmiles(str(value))
        fingerprints.append(None if molecule is None else generator.GetFingerprint(molecule))

    by_task: dict[str, list[int]] = defaultdict(list)
    for index, group in enumerate(task_groups):
        by_task[str(group)].append(index)
    pairs: list[tuple[int, int]] = []
    truncated: list[str] = []
    tasks_with_pairs = 0
    values = np.asarray(activities, dtype=np.float64)
    for task, raw_indices in sorted(by_task.items()):
        indices = raw_indices
        if len(indices) > max_compounds_per_task:
            indices = sorted(indices, key=lambda index: -values[index])[:max_compounds_per_task]
            truncated.append(task)
        before = len(pairs)
        for position, left in enumerate(indices):
            fingerprint = fingerprints[left]
            if fingerprint is None:
                continue
            right_indices = [
                index for index in indices[position + 1 :] if fingerprints[index] is not None
            ]
            similarities = DataStructs.BulkTanimotoSimilarity(
                fingerprint,
                [fingerprints[index] for index in right_indices],
            )
            for right, similarity in zip(right_indices, similarities):
                if (
                    similarity >= similarity_threshold
                    and abs(values[left] - values[right]) >= min_activity_delta
                ):
                    pairs.append((left, right))
        tasks_with_pairs += int(len(pairs) > before)
    return pairs, {
        "n_pairs": len(pairs),
        "n_tasks_examined": len(by_task),
        "n_tasks_with_pairs": tasks_with_pairs,
        "truncated_tasks": truncated,
        "definition": {
            "fingerprint": "ECFP4 radius=2 bits=2048",
            "similarity_threshold": similarity_threshold,
            "minimum_activity_delta": min_activity_delta,
            "pairs_within": "target_id|assay_context",
            "max_compounds_per_task": max_compounds_per_task,
        },
    }


def activity_cliff_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    pairs: Sequence[tuple[int, int]],
) -> dict[str, float | int | None]:
    if not pairs:
        return {"n_pairs": 0, "delta_mae": None, "direction_accuracy": None}
    truth = np.asarray(y_true, dtype=np.float64)
    prediction = np.asarray(y_pred, dtype=np.float64)
    true_delta = np.asarray([truth[left] - truth[right] for left, right in pairs])
    predicted_delta = np.asarray([prediction[left] - prediction[right] for left, right in pairs])
    return {
        "n_pairs": len(pairs),
        "delta_mae": float(np.mean(np.abs(predicted_delta - true_delta))),
        "direction_accuracy": float(np.mean(np.sign(predicted_delta) == np.sign(true_delta))),
    }


def conformal_half_width(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    coverage: float,
) -> float:
    if not 0 < coverage < 1:
        raise ValueError("coverage must lie in (0, 1)")
    residual = np.abs(np.asarray(y_true) - np.asarray(y_pred))
    if not residual.size:
        raise ValueError("calibration residuals are empty")
    # Split-conformal finite-sample quantile, capped at the largest residual.
    rank = min(int(np.ceil((residual.size + 1) * coverage)), residual.size)
    return float(np.partition(residual, rank - 1)[rank - 1])


def interval_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    half_width: float,
    nominal_coverage: float,
) -> dict[str, float]:
    residual = np.abs(np.asarray(y_true) - np.asarray(y_pred))
    return {
        "nominal_coverage": nominal_coverage,
        "coverage": float(np.mean(residual <= half_width)),
        "mean_width": float(2 * half_width),
        "half_width": float(half_width),
    }


def paired_group_bootstrap(
    y_true: np.ndarray,
    candidate: np.ndarray,
    reference: np.ndarray,
    groups: Sequence[str],
    *,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    if resamples <= 0:
        raise ValueError("resamples must be positive")
    by_group: dict[str, list[int]] = {}
    for index, group in enumerate(groups):
        by_group.setdefault(str(group), []).append(index)
    keys = sorted(by_group)
    if not keys:
        raise ValueError("bootstrap groups are empty")

    def mae(indices: np.ndarray, prediction: np.ndarray) -> float:
        return float(np.mean(np.abs(prediction[indices] - y_true[indices])))

    all_rows = np.arange(len(y_true))
    observed = mae(all_rows, candidate) - mae(all_rows, reference)
    rng = np.random.default_rng(seed)
    differences = np.empty(resamples, dtype=np.float64)
    for step in range(resamples):
        sampled = rng.choice(keys, size=len(keys), replace=True)
        rows = np.fromiter((index for key in sampled for index in by_group[str(key)]), dtype=int)
        differences[step] = mae(rows, candidate) - mae(rows, reference)
    low, high = np.percentile(differences, [2.5, 97.5])
    return {
        "metric": "mae",
        "candidate_minus_reference": observed,
        "ci95": [float(low), float(high)],
        "improvement_ci_excludes_zero": bool(high < 0),
        "resample_unit": "protein_split_group",
        "n_groups": len(keys),
        "n_resamples": resamples,
    }
