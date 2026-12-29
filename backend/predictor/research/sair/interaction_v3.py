"""Prepare, train and evaluate the SAIR PSICHIC experiment in separate stages."""

from __future__ import annotations

import argparse
import json
import math
import random
import resource
from pathlib import Path
from time import perf_counter

import numpy as np

from .benchmark import _candidate_gate
from .dataset_io import file_sha256
from .interaction_data import SPLITS, curate_assay_rows, freeze_rows, read_rows
from .metrics import (
    activity_cliff_metrics,
    activity_cliff_pairs,
    activity_score_metrics,
    conformal_half_width,
    grouped_metrics,
    grouped_ranking_metrics,
    interval_metrics,
    paired_group_bootstrap,
    recall_calibrated_threshold,
    regression_metrics,
    screening_at_budget,
    target_centered_correlations,
)


def save_report(out: Path, report: dict) -> None:
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def predict(model, loader, device: str) -> np.ndarray:
    import torch

    from .interaction_psichic import forward

    model.eval()
    with torch.inference_mode():
        scores = np.concatenate([forward(model, batch.to(device))[0].cpu() for batch in loader])
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite PSICHIC predictions")
    return scores


def save_predictions(out: Path, split: str, rows, scores: np.ndarray) -> None:
    rows.assign(y_pred=scores).to_parquet(out / f"predictions-{split}.parquet", index=False)


def fit_baseline(rows_root: Path, out: Path, seed: int, *, held_out: bool = False) -> dict:
    """Fit the existing LightGBM baseline on exactly the same frozen pilot rows."""
    import pandas as pd

    from .benchmark import MODEL_SPECS, build_feature_set, build_regressor

    splits = SPLITS if held_out else SPLITS[:2]
    rows = {split: read_rows(rows_root, split) for split in splits}
    train_n = len(rows["train"])
    indices = dict(
        zip(
            splits,
            np.split(
                np.arange(sum(map(len, rows.values()))),
                np.cumsum([len(rows[split]) for split in splits[:-1]]),
            ),
        )
    )
    frame = pd.concat(rows.values(), ignore_index=True)
    features = build_feature_set(
        frame,
        spec=MODEL_SPECS["lightgbm-morgan-aac"],
        train_indices=np.arange(train_n),
        esm_cache=None,
        esm_components=128,
    )
    model = build_regressor("lightgbm", seed=seed, ligand_dim=features.ligand_dim)
    labels = frame["pic50_median"].to_numpy()
    model.fit(
        features.matrix[indices["train"]],
        labels[indices["train"]],
        features.matrix[indices["validation"]],
        labels[indices["validation"]],
    )
    out.mkdir(parents=True, exist_ok=False)
    predictions = {}
    for split in splits[1:]:
        scores = model.predict(features.matrix[indices[split]])
        save_predictions(out, split, rows[split], scores)
        predictions[split] = (rows[split], scores)
    report = {
        "model_id": "lightgbm-morgan-aac",
        "stage": "held-out" if held_out else "train-validation",
        "admitted": False,
        "seed": seed,
        "train_rows": train_n,
        "rows_sha256": file_sha256(rows_root / "rows.json"),
        "validation": regression_metrics(
            labels[indices["validation"]], predictions["validation"][1]
        ),
    }
    if held_out:
        report.update(heldout_metrics(predictions["calibration"], predictions["test"]))
    save_report(out, report)
    return report


def train(args) -> dict:
    import torch

    from .interaction_psichic import Psichic, atomic_torch_save, forward, training_degrees

    if min(args.epochs, args.patience, args.batch_size) < 1:
        raise ValueError("epochs, patience and batch size must be positive")
    if args.device.startswith("cuda"):
        torch.cuda.init()
        torch.cuda.set_device(args.device)
        torch.cuda.reset_peak_memory_stats(args.device)
    args.out.mkdir(parents=True, exist_ok=False)
    bridge = Psichic(args.upstream, args.weights, args.cache, args.device)
    started = perf_counter()
    train_rows = read_rows(args.rows, "train")
    validation_rows = read_rows(args.rows, "validation")
    training = bridge.prepare(train_rows, args.out)
    validation = bridge.prepare(validation_rows, args.out)
    bridge.release_encoder()
    prepare_seconds = perf_counter() - started
    # ESM initialization can consume RNG on a cache miss.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    train_loader = bridge.loader(training, batch_size=args.batch_size, shuffle=True, seed=args.seed)
    validation_loader = bridge.loader(validation, batch_size=args.batch_size)
    truth = validation_rows["pic50_median"].to_numpy()
    degrees = training_degrees(training)
    model = bridge.new_model(degrees)
    options = bridge.config["optimizer"]
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=options["lrate"],
        weight_decay=options["weight_decay"],
        betas=tuple(options["betas"]),
        eps=options["eps"],
        amsgrad=options["amsgrad"],
    )
    history = []
    best_mae, best_epoch = math.inf, 0
    checkpoint = args.out / "best.pt"
    for epoch in range(1, args.epochs + 1):
        started = perf_counter()
        model.train()
        accumulated, squared_error, seen = 0.0, 0.0, 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            batch = batch.to(args.device)
            y_pred, auxiliary = forward(model, batch)
            mse = torch.nn.functional.mse_loss(y_pred, batch.reg_y.reshape(-1))
            loss = mse + auxiliary
            if not torch.isfinite(loss):
                raise ValueError("nonfinite PSICHIC training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), options["clip"], error_if_nonfinite=True
            )
            optimizer.step()
            model.temperature_clamp()
            seen += y_pred.numel()
            accumulated += loss.item() * y_pred.numel()
            squared_error += mse.detach() * y_pred.numel()
            if seen % 500 < y_pred.numel():
                print(f"epoch {epoch}: {seen}/{len(train_rows)} rows", flush=True)
        scores = predict(model, validation_loader, args.device)
        metrics = regression_metrics(truth, scores)
        record = {
            "epoch": epoch,
            "train_loss": accumulated / seen,
            "train_mse": float(squared_error / seen),
            "validation": metrics,
            "seconds": perf_counter() - started,
        }
        history.append(record)
        print(json.dumps(record), flush=True)
        if metrics["mae"] < best_mae:
            best_mae, best_epoch = metrics["mae"], epoch
            atomic_torch_save(
                {
                    "degrees": degrees,
                    "model": model.state_dict(),
                    "provenance": bridge.provenance,
                    "rows_sha256": file_sha256(args.rows / "rows.json"),
                    "admitted": False,
                },
                checkpoint,
            )
            best_scores = scores
        elif epoch - best_epoch >= args.patience:
            break
    restored = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(restored["model"])
    reloaded_scores = predict(model, validation_loader, args.device)
    np.testing.assert_allclose(reloaded_scores, best_scores, rtol=1e-5, atol=1e-5)
    save_predictions(args.out, "validation", validation_rows, reloaded_scores)
    report = {
        "stage": "train-validation",
        "admitted": False,
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "max_sequence_length": int(
            max(
                train_rows["protein_sequence"].str.len().max(),
                validation_rows["protein_sequence"].str.len().max(),
            )
        ),
        "seed": args.seed,
        "batch_size": args.batch_size,
        "requested_epochs": args.epochs,
        "patience": args.patience,
        "upstream_config": bridge.config,
        "best_epoch": best_epoch,
        "prepare_seconds": prepare_seconds,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(args.device)
        if args.device.startswith("cuda")
        else None,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "cache_bytes": sum(path.stat().st_size for path in bridge.cache.glob("*.pt")),
        "checkpoint_sha256": file_sha256(checkpoint),
        "provenance": bridge.provenance,
        "environment": bridge.environment(),
        "reload_max_abs_delta": float(np.abs(best_scores - reloaded_scores).max()),
        "validation_grouped": {
            column: grouped_metrics(truth, reloaded_scores, validation_rows[column].tolist())
            for column in ("target_id", "protein_family")
        },
        "history": history,
    }
    save_report(args.out, report)
    return report


def heldout_metrics(calibration, test) -> dict:
    cal_rows, cal_scores = calibration
    test_rows, test_scores = test
    cal_truth = cal_rows["pic50_median"].to_numpy()
    truth = test_rows["pic50_median"].to_numpy()
    target_groups = test_rows["target_id"].astype(str)
    task_groups = (target_groups + "|" + test_rows["assay_context"].astype(str)).tolist()
    cliff_pairs, cliff_definition = activity_cliff_pairs(
        test_rows["standardized_smiles"].tolist(), truth, task_groups
    )
    half_width = conformal_half_width(cal_truth, cal_scores, coverage=0.9)
    report = {
        "test": regression_metrics(truth, test_scores),
        "grouped_test": {
            label: grouped_metrics(truth, test_scores, test_rows[column].tolist())
            for label, column in (
                ("target", "target_id"),
                ("protein_family", "protein_family"),
                ("assay_context", "assay_context"),
            )
        },
        "interval": interval_metrics(
            truth, test_scores, half_width=half_width, nominal_coverage=0.9
        ),
        "ranking": grouped_ranking_metrics(truth, test_scores, task_groups),
        "target_centered": target_centered_correlations(truth, test_scores, target_groups.tolist()),
        "activity_cliff_definition": cliff_definition,
        "activity_cliffs": activity_cliff_metrics(truth, test_scores, cliff_pairs),
        "screening": {},
        "screening_at_budget": {
            str(fraction): screening_at_budget(test_rows, test_scores, fraction)
            for fraction in (0.30, 0.50)
        },
    }
    for recall in (0.70, 0.75, 0.80):
        threshold = recall_calibrated_threshold(
            cal_truth, cal_scores, activity_threshold=7.0, target_recall=recall
        )
        report["screening"][str(recall)] = {
            "calibration": threshold,
            "test": activity_score_metrics(
                truth,
                test_scores,
                activity_threshold=7.0,
                decision_threshold=threshold["decision_threshold"],
            ),
        }
    return report


def evaluate(args) -> dict:
    import torch

    from .interaction_psichic import Psichic

    if args.batch_size < 1:
        raise ValueError("batch size must be positive")
    args.out.mkdir(parents=True, exist_ok=False)
    bridge = Psichic(args.upstream, args.weights, args.cache, args.device)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if saved["provenance"] != bridge.provenance or saved["rows_sha256"] != file_sha256(
        args.rows / "rows.json"
    ):
        raise ValueError("checkpoint provenance or frozen row manifest mismatch")
    predictions = {}
    model = bridge.new_model(saved["degrees"])
    model.load_state_dict(saved["model"])
    for split in ("calibration", "test"):
        rows = read_rows(args.rows, split)
        dataset = bridge.prepare(rows, args.out)
        bridge.release_encoder()
        scores = predict(model, bridge.loader(dataset, batch_size=args.batch_size), args.device)
        save_predictions(args.out, split, rows, scores)
        predictions[split] = (rows, scores)
    report = {
        "stage": "held-out",
        "admitted": False,
        "model_id": "psichic-regression",
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "rows_sha256": saved["rows_sha256"],
        "provenance": bridge.provenance,
        "environment": bridge.environment(),
        "evaluation_limit": json.loads((args.rows / "rows.json").read_text())["evaluation_limit"],
        **heldout_metrics(predictions["calibration"], predictions["test"]),
    }
    if args.baseline_predictions:
        test_rows, test_scores = predictions["test"]
        truth = test_rows["pic50_median"].to_numpy()
        with np.load(args.baseline_predictions, allow_pickle=False) as baseline:
            if not np.array_equal(
                test_rows["activity_row_id"].to_numpy(), baseline["activity_row_id"]
            ):
                raise ValueError("baseline prediction IDs do not match frozen test order")
            if not np.array_equal(truth, baseline["y_true"]):
                raise ValueError("baseline labels do not match frozen test labels")
            comparison = paired_group_bootstrap(
                truth,
                test_scores,
                baseline["y_pred"],
                test_rows["protein_split_group"].tolist(),
                resamples=1000,
                seed=17,
            )
        baseline_report = json.loads(args.baseline_report.read_text())
        rows_manifest = json.loads((args.rows / "rows.json").read_text())
        if baseline_report["phase1_sha256"] != rows_manifest["phase1_sha256"] or (
            baseline_report["seed"] != rows_manifest["sample_seed"]
            or baseline_report["evaluation_limit"] != rows_manifest["evaluation_limit"]
        ):
            raise ValueError("baseline run does not match the frozen sampling protocol")
        matches = [
            run
            for run in baseline_report["runs"].values()
            if run["model_id"] == "lightgbm-morgan-aac"
            and run["train_rows"] == len(read_rows(args.rows, "train"))
        ]
        if len(matches) != 1:
            raise ValueError("expected one matching LightGBM baseline run")
        report["paired_comparison"] = comparison
        report["scientific_gate"] = _candidate_gate(report, matches[0], comparison)
    save_report(args.out, report)
    return report


def compare_evaluations(candidate: Path, reference: Path) -> dict:
    """Compare two reports on identical held-out rows, even across train policies."""
    import pandas as pd

    candidate_report = json.loads((candidate / "report.json").read_text())
    reference_report = json.loads((reference / "report.json").read_text())
    rows = {}
    for split in SPLITS[2:]:
        left = pd.read_parquet(candidate / f"predictions-{split}.parquet")
        right = pd.read_parquet(reference / f"predictions-{split}.parquet")
        if not left.drop(columns="y_pred").equals(right.drop(columns="y_pred")):
            raise ValueError(f"{split} inputs do not match")
        rows[split] = left, right
    left, right = rows["test"]
    result = paired_group_bootstrap(
        left["pic50_median"].to_numpy(),
        left["y_pred"].to_numpy(),
        right["y_pred"].to_numpy(),
        left["protein_split_group"].tolist(),
        resamples=1000,
        seed=17,
    )
    return {
        "paired_mae": result,
        "recall_at_budget_delta": {
            f: candidate_report["screening_at_budget"][f]["recall"]
            - reference_report["screening_at_budget"][f]["recall"]
            for f in ("0.3", "0.5")
        },
        "scientific_gate": _candidate_gate(candidate_report, reference_report, result),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze")
    freeze.add_argument("--phase1", type=Path, required=True)
    freeze.add_argument("--manifest", type=Path, required=True)
    freeze.add_argument("--out", type=Path, required=True)
    freeze.add_argument("--train-rows", type=int, default=5000)
    freeze.add_argument("--evaluation-rows", type=int, default=500)
    curate = commands.add_parser("curate-assay")
    curate.add_argument("--phase1", type=Path, required=True)
    curate.add_argument("--rows", type=Path, required=True)
    curate.add_argument("--out", type=Path, required=True)
    curate.add_argument("--max-span", type=float, default=0.5)
    for name in ("baseline-validation", "baseline-evaluate"):
        baseline = commands.add_parser(name)
        baseline.add_argument("--rows", type=Path, required=True)
        baseline.add_argument("--out", type=Path, required=True)
        baseline.add_argument("--seed", type=int, default=17)
    fit = commands.add_parser("train")
    heldout = commands.add_parser("evaluate")
    for stage in (fit, heldout):
        for field in ("rows", "upstream", "weights", "cache", "out"):
            stage.add_argument(f"--{field}", type=Path, required=True)
        stage.add_argument("--device", default="cuda:0")
        stage.add_argument("--batch-size", type=int, default=4)
    fit.add_argument("--epochs", type=int, default=1)
    fit.add_argument("--patience", type=int, default=3)
    fit.add_argument("--seed", type=int, default=17)
    heldout.add_argument("--checkpoint", type=Path, required=True)
    heldout.add_argument("--baseline-predictions", type=Path)
    heldout.add_argument("--baseline-report", type=Path)
    comparison = commands.add_parser("compare")
    comparison.add_argument("--candidate", type=Path, required=True)
    comparison.add_argument("--reference", type=Path, required=True)
    comparison.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        result = freeze_rows(
            args.phase1,
            args.manifest,
            args.out,
            train_rows=args.train_rows,
            evaluation_rows=args.evaluation_rows,
        )
    elif args.command == "curate-assay":
        result = curate_assay_rows(args.phase1, args.rows, args.out, max_span=args.max_span)
    elif args.command in ("baseline-validation", "baseline-evaluate"):
        result = fit_baseline(
            args.rows, args.out, args.seed, held_out=args.command == "baseline-evaluate"
        )
    elif args.command == "train":
        result = train(args)
    elif args.command == "compare":
        result = compare_evaluations(args.candidate, args.reference)
        args.out.mkdir(parents=True, exist_ok=False)
        save_report(args.out, result)
    else:
        if bool(args.baseline_predictions) != bool(args.baseline_report):
            parser.error("baseline predictions and report must be provided together")
        result = evaluate(args)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
