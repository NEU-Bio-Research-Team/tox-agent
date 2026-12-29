from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


PREDICTOR = Path(__file__).resolve().parents[2]
if str(PREDICTOR / "research") not in sys.path:
    sys.path.insert(0, str(PREDICTOR / "research"))

from sair.benchmark import run_benchmark, training_weights  # noqa: E402
from sair.applicability import (  # noqa: E402
    LigandTanimotoDomain,
    ProteinEmbeddingDomain,
    joint_status,
)
from sair.embeddings import chunk_sequence  # noqa: E402
from sair.features import (  # noqa: E402
    MORGAN_BITS,
    PROTEIN_SEQUENCE_NAMES,
    ProteinEmbeddingCache,
    ligand_feature_matrix,
    protein_composition,
    protein_kmer_hash,
    protein_sequence_features_many,
    sequence_sha256,
)
from sair.metrics import (  # noqa: E402
    activity_classification_metrics,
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
    target_centered_correlations,
)
from sair.models import (  # noqa: E402
    CatBoostSequenceRegressor,
    LinearSvrRegressor,
    PairMlpRegressor,
    RbfSvrRegressor,
    SgdSequenceRegressor,
    XgboostRegressor,
)
from sair.prepare_phase1 import aggregate_pairs  # noqa: E402
from sair.protein_clusters import export_fasta, freeze_cluster_map  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_sparse_ligand_features_and_protein_composition_are_stable():
    features = ligand_feature_matrix(
        ["CCO", "CCO", "not-smiles"],
        include_morgan=True,
        include_descriptors=True,
    )
    assert features.matrix.shape == (3, MORGAN_BITS + 11)
    assert features.valid.tolist() == [True, True, False]
    assert np.array_equal(features.matrix[0].toarray(), features.matrix[1].toarray())
    counts = ligand_feature_matrix(
        ["CCCCCCCC", "CCCCCCCC"],
        include_morgan=True,
        include_descriptors=False,
        morgan_representation="count",
    )
    assert counts.matrix.shape == (2, MORGAN_BITS)
    assert counts.matrix.max() > 1
    assert counts.names[0] == "morgan_count_0"
    assert np.array_equal(counts.matrix[0].toarray(), counts.matrix[1].toarray())
    composition = protein_composition("ACDEFGHIKLMNPQRSTVWY")
    assert composition.shape == (21,)
    assert composition[1:].sum() == pytest.approx(1.0)


def test_protein_kmer_features_are_deterministic_and_cached():
    first = protein_kmer_hash("ACDEFGHIK")
    second = protein_kmer_hash("ACDEFGHIK")
    assert np.array_equal(first, second)
    assert np.linalg.norm(first) == pytest.approx(1.0)
    matrix = protein_sequence_features_many(["ACDEFGHIK", "ACDEFGHIK"])
    assert matrix.shape == (2, len(PROTEIN_SEQUENCE_NAMES))
    assert np.array_equal(matrix[0], matrix[1])


def test_embedding_cache_round_trip_and_long_sequence_chunking(tmp_path):
    sequences = ["ACDEFG", "MPEPTIDE"]
    cache = ProteinEmbeddingCache(
        sequence_hashes=np.asarray([sequence_sha256(value) for value in sequences]),
        embeddings=np.arange(12, dtype=np.float32).reshape(2, 6),
        metadata={"model_id": "fixture", "revision": "fixture"},
    )
    path = tmp_path / "esm.npz"
    cache.save(path)
    loaded = ProteinEmbeddingCache.load(path)
    assert loaded.lookup([sequences[1]]).shape == (1, 6)
    assert chunk_sequence("A" * 25, chunk_size=10, overlap=2) == [
        "A" * 10,
        "A" * 10,
        "A" * 10,
    ]


def test_protein_cluster_map_is_frozen_only_with_complete_coverage(tmp_path):
    frame = pd.DataFrame({"protein_sequence": ["ACDEFG", "MPEPTIDE"]})
    phase1 = tmp_path / "phase1.parquet"
    frame.to_parquet(phase1, index=False)
    fasta = tmp_path / "proteins.fasta"
    mapping = export_fasta(phase1, fasta)
    cluster_tsv = tmp_path / "clusters.tsv"
    cluster_tsv.write_text(
        "\n".join(f"cluster-{index}\t{digest}" for index, digest in enumerate(mapping)) + "\n"
    )
    out = tmp_path / "clusters.json"
    manifest = freeze_cluster_map(
        phase1=phase1,
        cluster_tsv=cluster_tsv,
        out=out,
        identity_threshold=0.3,
        tool="fixture",
        tool_version="1",
    )
    assert manifest["sequence_count"] == 2
    assert json.loads(out.read_text()).keys() == mapping.keys()


def test_assay_contexts_are_not_collapsed_and_cluster_groups_do_not_cross():
    base = {
        "entry_id": 1,
        "protein": "P1",
        "sequence": "ACDEFGHIK",
        "SMILES": "CCO",
        "description": "fixture",
        "potency": 7.0,
        "pIC50": 7.0,
        "family": "enzyme",
    }
    frame = pd.DataFrame(
        [
            {**base, "source": "ChEMBL", "assay": "biochemical"},
            {**base, "source": "BindingDB", "assay": "cell"},
        ]
    )
    digest = sequence_sha256(base["sequence"])
    pairs, _ = aggregate_pairs(
        frame,
        max_label_span=1.0,
        split_salt="fixture",
        train_fraction=0.5,
        validation_fraction=0.2,
        calibration_fraction=0.1,
        protein_cluster_map={digest: "cluster-a"},
    )
    assert len(pairs) == 2
    assert pairs["assay_context"].nunique() == 2
    assert pairs["protein_split_group"].tolist() == ["cluster-a", "cluster-a"]
    assert pairs["split"].nunique() == 1
    assert pairs["standardized_smiles"].tolist() == ["CCO", "CCO"]


def test_metrics_report_macro_intervals_and_group_bootstrap():
    truth = np.asarray([1.0, 2.0, 3.0, 4.0])
    candidate = np.asarray([1.1, 2.1, 3.1, 4.1])
    reference = np.asarray([1.5, 2.5, 3.5, 4.5])
    assert regression_metrics(truth, candidate)["mae"] == pytest.approx(0.1)
    grouped = grouped_metrics(truth, candidate, ["a", "a", "b", "b"], min_rows=2)
    assert grouped["n_groups"] == 2
    width = conformal_half_width(truth, reference, coverage=0.75)
    assert (
        interval_metrics(truth, candidate, half_width=width, nominal_coverage=0.75)["coverage"]
        == 1.0
    )
    comparison = paired_group_bootstrap(
        truth,
        candidate,
        reference,
        ["a", "a", "b", "b"],
        resamples=20,
        seed=7,
    )
    assert comparison["candidate_minus_reference"] < 0


def test_activity_classification_and_training_weights_are_auditable():
    scored = activity_classification_metrics(
        np.asarray([8.0, 7.2, 6.5, 5.0]),
        np.asarray([7.8, 6.8, 6.9, 5.2]),
        threshold=7.0,
    )
    assert scored["true_positive"] == 1
    assert scored["false_negative"] == 1
    frame = pd.DataFrame(
        {
            "protein_family": ["large", "large", "large", "small"],
            "measurement_count": [1, 1, 2, 1],
            "pic50_std": [0.0, 0.0, 0.1, 0.0],
        }
    )
    family = training_weights(frame, "family")
    combined = training_weights(frame, "quality-family")
    assert family is not None and family[-1] > family[0]
    assert combined is not None and combined.mean() == pytest.approx(1.0)


def test_activity_probability_threshold_is_calibrated_for_recall():
    truth = np.asarray([8.0, 7.5, 7.2, 6.8, 6.0, 5.0])
    score = np.asarray([0.9, 0.7, 0.4, 0.6, 0.3, 0.1])
    selected = recall_calibrated_threshold(
        truth,
        score,
        activity_threshold=7.0,
        target_recall=2 / 3,
    )
    metrics = activity_score_metrics(
        truth,
        score,
        activity_threshold=7.0,
        decision_threshold=float(selected["decision_threshold"]),
    )
    assert metrics["recall"] >= 2 / 3
    assert metrics["roc_auc"] is not None
    assert metrics["pr_auc"] is not None


def test_centered_ranking_and_activity_cliff_metrics():
    truth = np.asarray([8.0, 6.0, 7.0, 5.0, 9.0, 4.0])
    prediction = np.asarray([7.5, 6.1, 6.8, 5.2, 8.7, 4.2])
    groups = ["a", "a", "a", "b", "b", "b"]
    centered = target_centered_correlations(truth, prediction, groups)
    assert centered["n_groups"] == 2
    assert centered["pearson"] > 0.9
    ranking = grouped_ranking_metrics(
        truth,
        prediction,
        groups,
        fraction=1 / 3,
        min_rows=3,
    )
    assert ranking["macro_recall_at_fraction"] == 1.0

    pairs, definition = activity_cliff_pairs(
        ["CCO", "CCO", "CCN", "CCN"],
        np.asarray([8.0, 6.0, 7.0, 5.0]),
        ["task-a", "task-a", "task-b", "task-b"],
    )
    assert definition["n_pairs"] == 2
    cliffs = activity_cliff_metrics(
        np.asarray([8.0, 6.0, 7.0, 5.0]),
        np.asarray([7.5, 6.5, 6.8, 5.2]),
        pairs,
    )
    assert cliffs["direction_accuracy"] == 1.0


def test_joint_applicability_uses_ligand_and_protein_neighbours():
    ligand_domain = LigandTanimotoDomain(["CCO", "c1ccccc1"])
    ligand = ligand_domain.evaluate("CCO")
    protein_domain = ProteinEmbeddingDomain(np.eye(3, dtype=np.float32))
    protein = protein_domain.evaluate(np.asarray([1.0, 0.0, 0.0]))
    assert ligand.status == "in_domain"
    assert protein.status == "in_domain"
    assert joint_status(ligand, protein) == "in_domain"


def test_pair_mlp_trains_on_sparse_frozen_features():
    from scipy import sparse

    rng = np.random.default_rng(9)
    features = sparse.csr_matrix(rng.normal(size=(32, 12)).astype(np.float32))
    labels = np.asarray(features[:, :2].sum(axis=1)).ravel()
    model = PairMlpRegressor(
        seed=4,
        hidden_dim=16,
        epochs=2,
        batch_size=8,
        patience=2,
        device="cpu",
    )
    model.fit(features[:24], labels[:24], features[24:], labels[24:])
    prediction = model.predict(features[24:])
    assert prediction.shape == (8,)
    assert np.isfinite(prediction).all()


def test_gated_two_tower_mlp_trains_with_explicit_feature_boundary():
    from scipy import sparse

    rng = np.random.default_rng(12)
    features = sparse.csr_matrix(rng.normal(size=(24, 10)).astype(np.float32))
    labels = np.asarray(features[:, 0].toarray()).ravel()
    model = PairMlpRegressor(
        seed=2,
        hidden_dim=16,
        epochs=2,
        batch_size=8,
        patience=2,
        device="cpu",
        ligand_dim=6,
        interaction="gated",
    )
    model.fit(features[:18], labels[:18], features[18:], labels[18:])
    assert model.describe()["architecture"] == "frozen-two-tower-gated"
    assert np.isfinite(model.predict(features[18:])).all()


@pytest.mark.parametrize(
    "model",
    [
        XgboostRegressor(n_estimators=20, early_stopping_rounds=5, max_depth=2),
        CatBoostSequenceRegressor(iterations=20, early_stopping_rounds=5, depth=2),
        LinearSvrRegressor(max_iter=500),
        SgdSequenceRegressor(max_iter=500),
        RbfSvrRegressor(cache_size_mb=64, max_iter=500),
    ],
)
def test_classical_ml_regressors_train_on_sparse_features(model):
    from scipy import sparse

    rng = np.random.default_rng(31)
    features = sparse.csr_matrix(rng.normal(size=(48, 16)).astype(np.float32))
    labels = np.asarray(features[:, :3].sum(axis=1)).ravel()
    model.fit(features[:36], labels[:36], features[36:], labels[36:])
    prediction = model.predict(features[36:])
    assert prediction.shape == (12,)
    assert np.isfinite(prediction).all()
    assert model.describe()["regressor"]


def _synthetic_phase1() -> pd.DataFrame:
    rows = []
    split_sizes = {"train": 48, "validation": 16, "calibration": 16, "test": 20}
    cursor = 0
    for split, size in split_sizes.items():
        for local in range(size):
            sequence = ("ACDEFGHIKLMNPQRSTVWY" * 2)[local % 10 : local % 10 + 24]
            smiles = "C" * (1 + local % 6) + ("O" if local % 2 else "N")
            label = 5.0 + 0.45 * (local % 6) + 0.08 * (local % 10)
            row_id = f"row-{cursor}"
            rows.append(
                {
                    "entry_id": cursor,
                    "activity_row_id": row_id,
                    "source_smiles": smiles,
                    "standardized_smiles": smiles,
                    "connectivity_key": row_id,
                    "protein_sequence": sequence,
                    "protein_sequence_sha256": sequence_sha256(sequence),
                    "protein_split_group": f"{split}-protein-{local % 4}",
                    "target_id": f"{split}-target-{local % 4}",
                    "protein_family": "enzyme" if local % 2 else "receptor",
                    "assay_context": "ChEMBL|biochemical",
                    "pic50_median": label,
                    "pic50_std": 0.1,
                    "measurement_count": 2,
                    "training_eligible": True,
                    "split": split,
                }
            )
            cursor += 1
    return pd.DataFrame(rows)


def test_sequence_benchmark_runs_hgb_lightgbm_and_esm_ablation(tmp_path):
    frame = _synthetic_phase1()
    phase1 = tmp_path / "phase1.parquet"
    frame.to_parquet(phase1, index=False)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "output": {"sha256": _sha256(phase1)},
                "split_policy": {"strategy": "synthetic-cluster-split"},
            }
        )
    )
    unique_sequences = frame["protein_sequence"].drop_duplicates().tolist()
    rng = np.random.default_rng(3)
    cache = ProteinEmbeddingCache(
        sequence_hashes=np.asarray([sequence_sha256(value) for value in unique_sequences]),
        embeddings=rng.normal(size=(len(unique_sequences), 8)).astype(np.float32),
        metadata={"model_id": "fixture-esm", "revision": "fixture"},
    )
    cache_path = tmp_path / "esm.npz"
    cache.save(cache_path)

    report = run_benchmark(
        phase1_path=phase1,
        manifest_path=manifest,
        out_dir=tmp_path / "results",
        model_ids=[
            "hgb-descriptor-aac",
            "lightgbm-descriptor-aac",
            "lightgbm-morgan-only-aac",
            "lightgbm-morgan-aac",
            "lightgbm-count-morgan-aac",
            "lightgbm-count-morgan-aac-assay",
            "lightgbm-count-morgan-aac-dual",
            "xgboost-morgan-aac-l1",
            "xgboost-morgan-aac-pseudohuber",
            "linear-svr-morgan-aac",
            "catboost-morgan-aac-mae",
            "catboost-morgan-aac-huber",
            "sgd-huber-morgan-aac",
            "sgd-epsilon-morgan-aac",
            "rbf-svr-morgan-aac",
            "lightgbm-morgan-aac-quality",
            "lightgbm-morgan-aac-family",
            "lightgbm-morgan-aac-quality-family",
            "lightgbm-morgan-aac-regularized",
            "lightgbm-morgan-kmer",
            "lightgbm-morgan-kmer-family",
            "lightgbm-descriptor-esm",
            "lightgbm-morgan-esm",
            "mlp-morgan-esm",
            "gated-mlp-morgan-esm",
        ],
        train_limits=[32],
        esm_cache_path=cache_path,
        esm_components=4,
        quality_weighted=False,
        seed=5,
        bootstrap_resamples=20,
        interval_coverage=0.9,
        evaluation_limit=8,
    )
    assert len(report["runs"]) == 25
    assert report["paired_comparisons"]["32"]["comparisons"]
    assert (tmp_path / "results" / "benchmark_report.json").is_file()
    assert all(result["test"]["mae"] >= 0 for result in report["runs"].values())
    assert all("activity_classification" in result for result in report["runs"].values())
    assert all(result["partition_rows"]["test"] == 8 for result in report["runs"].values())
    dual = report["runs"]["lightgbm-count-morgan-aac-dual-n32"]
    assert dual["screening_classifier"]["test"]["recall"] is not None
