"""Compare basic MLPs with LightGBM on the same frozen SAIR rows."""

import argparse
import copy
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from sair.benchmark import MODEL_SPECS, build_feature_set
from sair.dataset_io import file_sha256, stable_sample
from sair.interaction_data import read_rows
from sair.metrics import paired_screening_recall, regression_metrics, screening_at_budget
from sair.models import LightGbmRegressor, PairMlpRegressor


def metrics(rows, scores):
    truth = rows["pic50_median"].to_numpy()
    return {
        **regression_metrics(truth, scores),
        "pr_auc": float(average_precision_score(truth >= 7, scores)),
        "top50": screening_at_budget(rows, scores, 0.50),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    train = stable_sample(
        read_rows(args.rows, "train"), limit=25_000, salt="sair-basic-dl-25k-v1:17"
    )
    datasets = {
        "train": train,
        "validation": read_rows(args.rows, "validation"),
        "test": read_rows(args.rows, "test"),
    }
    train[["activity_row_id"]].to_parquet(args.out / "train-ids.parquet", index=False)
    print("Build shared Morgan + RDKit + AAC features", flush=True)
    features = build_feature_set(
        pd.concat(datasets.values(), ignore_index=True),
        spec=MODEL_SPECS["lightgbm-morgan-aac"],
        train_indices=np.arange(len(train)),
        esm_cache=None,
        esm_components=128,
    )
    blocks = {}
    start = 0
    for split, rows in datasets.items():
        blocks[split] = features.matrix[start : start + len(rows)]
        start += len(rows)
    baseline = LightGbmRegressor(seed=17)
    baseline.model.set_params(n_jobs=6)
    settings = {"seed": 17, "hidden_dim": 256, "epochs": 30, "batch_size": 1024, "patience": 5}
    models = {
        "lightgbm": baseline,
        "mlp": PairMlpRegressor(**settings),
        "two-tower-concat": PairMlpRegressor(
            **settings, ligand_dim=features.ligand_dim, interaction="concat"
        ),
        "two-tower-gated": PairMlpRegressor(
            **settings, ligand_dim=features.ligand_dim, interaction="gated"
        ),
    }
    report = {
        "admitted": False,
        "rows_sha256": file_sha256(args.rows / "rows.json"),
        "train_ids_sha256": file_sha256(args.out / "train-ids.parquet"),
        "seed": 17,
        "train_rows": len(train),
        "feature_count": len(features.names),
        "runs": {},
    }
    results = {}
    for name, model in models.items():
        print(f"Fit {name}", flush=True)
        started = perf_counter()
        model.fit(
            blocks["train"],
            train["pic50_median"].to_numpy(),
            blocks["validation"],
            datasets["validation"]["pic50_median"].to_numpy(),
        )
        fit_seconds = perf_counter() - started
        results[name] = {split: model.predict(blocks[split]) for split in ("validation", "test")}
        record = {"model": model.describe(), "fit_seconds": fit_seconds}
        for split, scores in results[name].items():
            rows = datasets[split]
            record[split] = metrics(rows, scores)
            if name != "lightgbm":
                record[split]["vs_lightgbm_recall"] = paired_screening_recall(
                    rows, scores, results["lightgbm"][split], 0.50
                )
        report["runs"][name] = record
        artifact = copy.copy(model)
        if isinstance(artifact, PairMlpRegressor):
            artifact.model = artifact.model.cpu()
            artifact.device = "cpu"
        joblib.dump(
            {
                "admitted": False,
                "regressor": artifact,
                "feature_names": features.names,
                "rows_sha256": report["rows_sha256"],
                "train_ids_sha256": report["train_ids_sha256"],
            },
            args.out / f"{name}.joblib",
            compress=3,
        )
        print(
            f"{name}: validation recall {record['validation']['top50']['recall']:.4f}, fit {fit_seconds:.1f}s",
            flush=True,
        )
    for split in ("validation", "test"):
        rows = datasets[split][["activity_row_id", "protein_split_group", "pic50_median"]]
        rows.assign(
            **{name: predictions[split] for name, predictions in results.items()}
        ).to_parquet(args.out / f"predictions-{split}.parquet", index=False)
    report["best_dl_by_validation_recall"] = max(
        (name for name in models if name != "lightgbm"),
        key=lambda name: report["runs"][name]["validation"]["top50"]["recall"],
    )
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
