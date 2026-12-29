"""Diagnose A0 misses and run a validation-only target–assay ranker pilot."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from sklearn.metrics import average_precision_score

from sair.benchmark import MODEL_SPECS, build_feature_set
from sair.dataset_io import file_sha256
from sair.features import _morgan_generator
from sair.interaction_data import read_rows
from sair.metrics import paired_screening_recall, screening_at_budget, select_at_budget


TARGET = 0.70
BUDGET = 0.50
AUDIT_DIMENSIONS = ("protein_family", "assay_context", "ligand_similarity", "measured_activity")


def save_report(out, report):
    path = out / "report.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def features(rows):
    return build_feature_set(
        rows,
        spec=MODEL_SPECS["lightgbm-morgan-aac"],
        train_indices=np.empty(0, dtype=int),
        esm_cache=None,
        esm_components=128,
    )


def fingerprints(smiles):
    generator = _morgan_generator()
    values = []
    with rdBase.BlockLogs():
        for value in smiles:
            mol = Chem.MolFromSmiles(value)
            if mol is None:
                raise ValueError(f"invalid frozen ligand: {value}")
            values.append(generator.GetFingerprint(mol))
    return values


def similarity(train, validation, tanimoto):
    train_smiles = train["standardized_smiles"].unique()
    valid_smiles = validation["standardized_smiles"].unique()
    train_fp, valid_fp = fingerprints(train_smiles), fingerprints(valid_smiles)
    print(
        f"Exact ECFP4 similarity: {len(valid_fp):,} validation ligands vs {len(train_fp):,} train ligands",
        flush=True,
    )
    with TemporaryDirectory(prefix="sair-tanimoto-") as scratch:
        train_fp_path = Path(scratch) / "train.bin"
        validation_fp_path = Path(scratch) / "validation.bin"
        raw = Path(scratch) / "similarity.bin"
        for path, values in ((train_fp_path, train_fp), (validation_fp_path, valid_fp)):
            with path.open("wb") as file:
                for value in values:
                    file.write(DataStructs.BitVectToBinaryText(value))
        subprocess.run([tanimoto, train_fp_path, validation_fp_path, raw], check=True)
        scores = np.fromfile(raw, dtype=np.float32)
    if len(scores) != len(valid_fp) or not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError("Invalid exact Tanimoto scores")
    indexes = np.random.default_rng(17).choice(len(valid_fp), min(20, len(valid_fp)), replace=False)
    reference = [
        max(DataStructs.BulkTanimotoSimilarity(valid_fp[index], train_fp)) for index in indexes
    ]
    np.testing.assert_allclose(scores[indexes], reference, rtol=1e-7, atol=1e-7)
    return validation["standardized_smiles"].map(dict(zip(valid_smiles, scores)))


def strata(rows, dimension):
    table = (
        rows.groupby(dimension, observed=True, dropna=False)
        .agg(active=("active", "sum"), missed=("missed", "sum"), n=("active", "size"))
        .reset_index(names="group")
    )
    table["recall"] = 1 - table["missed"] / table["active"].replace(0, np.nan)
    table["missed_share"] = table["missed"] / rows["missed"].sum()
    table["recall_drag_vs_70pp"] = (
        100 * (table["missed"] - (1 - TARGET) * table["active"]) / rows["active"].sum()
    )
    table["group"] = table["group"].astype(str)
    return json.loads(table.sort_values("missed", ascending=False).to_json(orient="records"))


def pilot(train, validation, val_matrix, baseline, rows_sha256, out):
    active = validation["pic50_median"].to_numpy() >= 7.0
    group_fields = ["target_id", "assay_context"]
    ordered = train.sort_values(group_fields, kind="stable").reset_index(drop=True)
    ordered["active"] = ordered["pic50_median"].ge(7.0)
    groups = ordered.groupby(group_fields, sort=False, observed=True)["active"].agg(["min", "max"])
    informative = groups.loc[groups["min"].ne(groups["max"])].index
    ordered = ordered.loc[pd.MultiIndex.from_frame(ordered[group_fields]).isin(informative)]
    counts = ordered.groupby(group_fields, observed=True, sort=False).size().to_numpy()
    np.testing.assert_array_equal(
        np.repeat(np.arange(len(counts)), counts),
        ordered.groupby(group_fields, sort=False, observed=True).ngroup(),
    )
    print(
        f"Fit LightGBM Ranker: {len(ordered):,} train rows in {len(counts):,} informative groups",
        flush=True,
    )
    ranker = lgb.LGBMRanker(
        objective="lambdarank",
        n_estimators=300,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_lambda=1.0,
        random_state=17,
        n_jobs=6,
        verbosity=-1,
    )
    fit_features = features(ordered)
    ranker.fit(fit_features.matrix, ordered["active"].astype(int), group=counts)
    scores = np.asarray(ranker.booster_.predict(val_matrix), dtype=np.float64)
    paired_recall = paired_screening_recall(validation, scores, baseline, BUDGET)
    paired_recall["clusters"] = paired_recall.pop("n_groups")
    result = {
        "train_rows": len(ordered),
        "train_groups": len(counts),
        "model": ranker.get_params(),
        "baseline": {
            "budget": screening_at_budget(validation, baseline, BUDGET),
            "pr_auc": float(average_precision_score(active, baseline)),
        },
        "ranker": {
            "budget": screening_at_budget(validation, scores, BUDGET),
            "pr_auc": float(average_precision_score(active, scores)),
        },
        "paired_recall": paired_recall,
    }
    result["decision"] = (
        "needs_new_holdout" if result["paired_recall"]["ci95"][0] > 0 else "keep_a0"
    )
    keep = [
        "activity_row_id",
        "protein_split_group",
        "pic50_median",
        "protein_family",
        "assay_context",
        "target_id",
    ]
    validation[keep].assign(a0_score=baseline, ranker_score=scores).to_parquet(
        out / "predictions-validation.parquet", index=False
    )
    joblib.dump(
        {
            "admitted": False,
            "model": ranker,
            "rows_sha256": rows_sha256,
            "feature_names": fit_features.names,
            "feature_metadata": fit_features.metadata,
        },
        out / "ranker.joblib",
        compress=3,
    )
    return result, scores


def subgroup_recall(audit, scores):
    rows = audit.assign(
        a0_hit=audit["active"] & audit["selected"],
        ranker_hit=audit["active"] & select_at_budget(audit, scores, BUDGET),
    )
    result = {}
    for dimension in AUDIT_DIMENSIONS:
        table = rows.groupby(dimension, observed=True)[["active", "a0_hit", "ranker_hit"]].sum()
        table = table.loc[table["active"] > 0].copy()
        table["delta_active"] = table["ranker_hit"] - table["a0_hit"]
        table["a0_recall"] = table["a0_hit"] / table["active"]
        table["ranker_recall"] = table["ranker_hit"] / table["active"]
        result[dimension] = json.loads(table.reset_index().to_json(orient="records"))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True, help="Frozen A1 row directory")
    parser.add_argument(
        "--baseline", type=Path, required=True, help="A0 benchmark output directory"
    )
    parser.add_argument(
        "--tanimoto", type=Path, required=True, help="Compiled exact Tanimoto executable"
    )
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    train, validation = (read_rows(args.rows, split) for split in ("train", "validation"))
    run_id = "lightgbm-morgan-aac-n100000"
    artifact = joblib.load(args.baseline / f"artifact-{run_id}.joblib")
    manifest = json.loads((args.rows / "rows.json").read_text())
    if artifact["admitted"] is not False or artifact["phase1_sha256"] != manifest["phase1_sha256"]:
        raise ValueError("A0 research artifact does not match the frozen dataset")
    args.out.mkdir(parents=True, exist_ok=False)
    print("Build frozen validation features and score with A0", flush=True)
    val_features = features(validation)
    if tuple(artifact["feature_names"]) != val_features.names:
        raise ValueError("A0 artifact feature schema does not match the benchmark")
    baseline = artifact["regressor"].predict(val_features.matrix)
    observed_mae = float(np.abs(baseline - validation["pic50_median"].to_numpy()).mean())
    baseline_report = json.loads((args.baseline / "benchmark_report.json").read_text())
    run = baseline_report["runs"][run_id]
    np.testing.assert_allclose(observed_mae, run["validation"]["mae"], rtol=1e-8)
    audit = validation[
        [
            "activity_row_id",
            "protein_split_group",
            "protein_family",
            "assay_context",
            "target_id",
            "pic50_median",
        ]
    ].copy()
    audit["a0_score"] = baseline
    audit["active"] = audit["pic50_median"] >= 7.0
    audit["selected"] = select_at_budget(validation, baseline, BUDGET)
    audit["missed"] = audit["active"] & ~audit["selected"]
    audit["similarity"] = similarity(train, validation, args.tanimoto.resolve(strict=True))
    audit["ligand_similarity"] = pd.cut(
        audit["similarity"],
        [-np.inf, 0.4, 0.7, np.inf],
        right=False,
        labels=["<0.4", "[0.4,0.7)", ">=0.7"],
    )
    audit["measured_activity"] = pd.cut(
        audit["pic50_median"],
        [-np.inf, 7, 7.5, 8, 9, np.inf],
        right=False,
        labels=["<7", "[7,7.5)", "[7.5,8)", "[8,9)", ">=9"],
    )
    group_flag = (
        audit.groupby(["target_id", "assay_context"], observed=True)["active"]
        .transform("nunique")
        .eq(2)
    )
    report = {
        "admitted": False,
        "rows_sha256": file_sha256(args.rows / "rows.json"),
        "train_rows": len(train),
        "validation_rows": len(validation),
        "validation_mae_parity": observed_mae,
        "budget": BUDGET,
        "target_recall": TARGET,
        "a0": screening_at_budget(validation, baseline, BUDGET),
        "mixed_group_rows": int(group_flag.sum()),
        "mixed_group_missed_actives": int((group_flag & audit["missed"]).sum()),
        "strata": {name: strata(audit, name) for name in AUDIT_DIMENSIONS},
    }
    audit.to_parquet(args.out / "a0-validation-audit.parquet", index=False)
    save_report(args.out, report)
    print("A0 error audit saved", flush=True)
    report["ranking_pilot"], ranker_scores = pilot(
        train, validation, val_features.matrix, baseline, report["rows_sha256"], args.out
    )
    report["ranker_subgroup_test_on_validation"] = subgroup_recall(audit, ranker_scores)
    save_report(args.out, report)
    print("Ranking pilot complete", flush=True)


if __name__ == "__main__":
    main()
