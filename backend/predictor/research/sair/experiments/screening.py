"""Evaluate frozen 100k activity screening on A0 and a matching classifier."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from sair.benchmark import MODEL_SPECS, build_feature_set
from sair.dataset_io import file_sha256
from sair.interaction_data import read_rows
from sair.metrics import (
    activity_score_metrics,
    paired_screening_recall,
    recall_calibrated_threshold,
    screening_at_budget,
)
from sair.models import LightGbmActivityClassifier


TARGETS = (0.70, 0.75, 0.80)
BUDGETS = (0.30, 0.50)


def summarize(calibration, test, calibration_scores, test_scores):
    y_cal = calibration["pic50_median"].to_numpy()
    y_test = test["pic50_median"].to_numpy()
    results = {}
    for target in TARGETS:
        threshold = recall_calibrated_threshold(
            y_cal, calibration_scores, activity_threshold=7.0, target_recall=target
        )
        score_cutoff = threshold["decision_threshold"]
        results[str(target)] = {
            "threshold": threshold,
            "calibration": activity_score_metrics(
                y_cal, calibration_scores, activity_threshold=7.0, decision_threshold=score_cutoff
            ),
            "test": activity_score_metrics(
                y_test, test_scores, activity_threshold=7.0, decision_threshold=score_cutoff
            ),
        }
    return {
        "operating_points": results,
        "at_budget": {
            str(budget): screening_at_budget(test, test_scores, budget) for budget in BUDGETS
        },
        "test_pr_auc": results["0.75"]["test"]["pr_auc"],
    }


def dump(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def matrix(rows):
    return build_feature_set(
        rows,
        spec=MODEL_SPECS["lightgbm-morgan-aac"],
        train_indices=np.empty(0, dtype=int),
        esm_cache=None,
        esm_components=128,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True, help="Frozen A1 row directory")
    parser.add_argument(
        "--baseline", type=Path, required=True, help="A0 benchmark output directory"
    )
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    source, baseline, out = args.rows, args.baseline, args.out
    model_id = "lightgbm-morgan-aac-n100000"
    artifact = joblib.load(baseline / f"artifact-{model_id}.joblib")
    manifest = json.loads((source / "rows.json").read_text())
    if artifact["admitted"] is not False or artifact["phase1_sha256"] != manifest["phase1_sha256"]:
        raise ValueError("A0 research artifact does not match the frozen dataset")
    out.mkdir(parents=True, exist_ok=False)
    report = {"rows_sha256": file_sha256(source / "rows.json"), "seed": 17, "admitted": False}
    calibration, test = (read_rows(source, part) for part in ("calibration", "test"))
    for split, rows in (("calibration", calibration), ("test", test)):
        print(f"Build {split} features for {len(rows):,} rows", flush=True)
        features = matrix(rows)
        if tuple(artifact["feature_names"]) != features.names:
            raise ValueError("A0 artifact feature schema does not match the benchmark")
        scores = artifact["regressor"].predict(features.matrix)
        if split == "calibration":
            cal_features, cal_scores = features.matrix, scores
        else:
            test_features, test_scores = features.matrix, scores
    with np.load(baseline / f"predictions-{model_id}.npz", allow_pickle=False) as prior:
        np.testing.assert_array_equal(test["activity_row_id"], prior["activity_row_id"])
        np.testing.assert_array_equal(test["pic50_median"], prior["y_true"])
        np.testing.assert_allclose(test_scores, prior["y_pred"], rtol=1e-9, atol=1e-9)
    report["a0"] = summarize(calibration, test, cal_scores, test_scores)
    dump(out / "report.json", report)
    print("A0 calibrated; held-out predictions match original artifact", flush=True)
    if report["a0"]["at_budget"]["0.5"]["recall"] >= 0.70:
        return
    train, validation = (read_rows(source, part) for part in ("train", "validation"))
    print(
        f"Fit binary LightGBM on {len(train):,} rows with the same features and labels at pIC50 >= 7",
        flush=True,
    )
    classifier = LightGbmActivityClassifier(seed=17)
    classifier.model.set_params(n_jobs=6)
    classifier.fit(
        matrix(train).matrix,
        train["pic50_median"].to_numpy() >= 7.0,
        matrix(validation).matrix,
        validation["pic50_median"].to_numpy() >= 7.0,
    )
    cal_probability = classifier.predict_score(cal_features)
    test_probability = classifier.predict_score(test_features)
    report["classifier"] = summarize(calibration, test, cal_probability, test_probability)
    report["classifier"]["model"] = classifier.describe()
    report["classifier_vs_a0_recall"] = {}
    for budget in BUDGETS:
        paired = paired_screening_recall(
            test, test_probability, test_scores, budget, coverage=0.975
        )
        report["classifier_vs_a0_recall"][str(budget)] = {
            "delta": paired["delta"],
            "ci97_5": paired["ci97_5"],
        }
    for split, rows, reg, probability in (
        ("calibration", calibration, cal_scores, cal_probability),
        ("test", test, test_scores, test_probability),
    ):
        rows[["activity_row_id", "pic50_median", "protein_split_group"]].assign(
            regression_score=reg, activity_probability=probability
        ).to_parquet(out / f"predictions-{split}.parquet", index=False)
    joblib.dump(
        {
            "classifier": classifier,
            "admitted": False,
            "rows_sha256": report["rows_sha256"],
            "feature_names": features.names,
            "feature_metadata": features.metadata,
        },
        out / "classifier.joblib",
        compress=3,
    )
    dump(out / "report.json", report)
    print("Frozen screening comparisons complete", flush=True)


if __name__ == "__main__":
    main()
