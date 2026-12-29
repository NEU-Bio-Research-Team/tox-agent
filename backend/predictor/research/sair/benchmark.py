"""Run the frozen, sequence-only SAIR model tournament.

The runner never creates a split.  It consumes the split column produced by
``prepare_phase1`` and requires a distinct calibration partition for conformal
intervals.  All feature/model comparisons therefore see identical rows.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np

from .dataset_io import file_sha256, stable_sample
from .features import (
    FEATURE_SCHEMA_VERSION,
    MORGAN_BITS,
    MORGAN_RADIUS,
    PROTEIN_COMPOSITION_NAMES,
    PROTEIN_SEQUENCE_NAMES,
    ProteinEmbeddingCache,
    combine_feature_blocks,
    ligand_feature_matrix,
    protein_composition_many,
    protein_sequence_features_many,
    sequence_sha256,
)
from .metrics import (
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
from .models import (
    CatBoostSequenceRegressor,
    HgbRegressor,
    LightGbmActivityClassifier,
    LightGbmRegressor,
    LinearSvrRegressor,
    PairMlpRegressor,
    RbfSvrRegressor,
    SgdSequenceRegressor,
    XgboostRegressor,
)


MODEL_SPECS = {
    "hgb-descriptor-aac": {
        "regressor": "hgb",
        "morgan": False,
        "descriptors": True,
        "protein": "aac",
    },
    "lightgbm-descriptor-aac": {
        "regressor": "lightgbm",
        "morgan": False,
        "descriptors": True,
        "protein": "aac",
    },
    "lightgbm-morgan-only-aac": {
        "regressor": "lightgbm",
        "morgan": True,
        "descriptors": False,
        "protein": "aac",
    },
    "lightgbm-morgan-aac": {
        "regressor": "lightgbm",
        "morgan": True,
        "descriptors": True,
        "protein": "aac",
    },
    "lightgbm-count-morgan-aac": {
        "regressor": "lightgbm",
        "morgan": True,
        "morgan_representation": "count",
        "descriptors": True,
        "protein": "aac",
    },
    "lightgbm-count-morgan-aac-assay": {
        "regressor": "lightgbm",
        "morgan": True,
        "morgan_representation": "count",
        "descriptors": True,
        "protein": "aac",
        "assay_context": True,
    },
    "lightgbm-count-morgan-aac-dual": {
        "regressor": "lightgbm",
        "classifier": "lightgbm",
        "morgan": True,
        "morgan_representation": "count",
        "descriptors": True,
        "protein": "aac",
    },
    "xgboost-morgan-aac-l1": {
        "regressor": "xgboost-l1",
        "morgan": True,
        "descriptors": True,
        "protein": "aac",
    },
    "xgboost-morgan-aac-pseudohuber": {
        "regressor": "xgboost-pseudohuber",
        "morgan": True,
        "descriptors": True,
        "protein": "aac",
    },
    "linear-svr-morgan-aac": {
        "regressor": "linear-svr",
        "morgan": True,
        "descriptors": True,
        "protein": "aac",
    },
    "catboost-morgan-aac-mae": {
        "regressor": "catboost-mae",
        "morgan": True,
        "descriptors": True,
        "protein": "aac",
    },
    "catboost-morgan-aac-huber": {
        "regressor": "catboost-huber",
        "morgan": True,
        "descriptors": True,
        "protein": "aac",
    },
    "sgd-huber-morgan-aac": {
        "regressor": "sgd-huber",
        "morgan": True,
        "descriptors": True,
        "protein": "aac",
    },
    "sgd-epsilon-morgan-aac": {
        "regressor": "sgd-epsilon",
        "morgan": True,
        "descriptors": True,
        "protein": "aac",
    },
    "rbf-svr-morgan-aac": {
        "regressor": "rbf-svr",
        "morgan": True,
        "descriptors": True,
        "protein": "aac",
    },
    "lightgbm-morgan-aac-quality": {
        "regressor": "lightgbm",
        "morgan": True,
        "descriptors": True,
        "protein": "aac",
        "weighting": "quality",
    },
    "lightgbm-morgan-aac-family": {
        "regressor": "lightgbm",
        "morgan": True,
        "descriptors": True,
        "protein": "aac",
        "weighting": "family",
    },
    "lightgbm-morgan-aac-quality-family": {
        "regressor": "lightgbm",
        "morgan": True,
        "descriptors": True,
        "protein": "aac",
        "weighting": "quality-family",
    },
    "lightgbm-morgan-aac-regularized": {
        "regressor": "lightgbm-regularized",
        "morgan": True,
        "descriptors": True,
        "protein": "aac",
    },
    "lightgbm-morgan-kmer": {
        "regressor": "lightgbm",
        "morgan": True,
        "descriptors": True,
        "protein": "aac-kmer",
    },
    "lightgbm-morgan-kmer-family": {
        "regressor": "lightgbm",
        "morgan": True,
        "descriptors": True,
        "protein": "aac-kmer",
        "weighting": "family",
    },
    "lightgbm-descriptor-esm": {
        "regressor": "lightgbm",
        "morgan": False,
        "descriptors": True,
        "protein": "esm",
    },
    "lightgbm-morgan-esm": {
        "regressor": "lightgbm",
        "morgan": True,
        "descriptors": True,
        "protein": "esm",
    },
    "mlp-morgan-esm": {
        "regressor": "mlp-concat",
        "morgan": True,
        "descriptors": True,
        "protein": "esm",
    },
    "gated-mlp-morgan-esm": {
        "regressor": "mlp-gated",
        "morgan": True,
        "descriptors": True,
        "protein": "esm",
    },
}

MODEL_PREDECESSOR = {
    "lightgbm-descriptor-aac": "hgb-descriptor-aac",
    "lightgbm-morgan-only-aac": "lightgbm-descriptor-aac",
    "lightgbm-morgan-aac": "lightgbm-morgan-only-aac",
    "lightgbm-count-morgan-aac": "lightgbm-morgan-aac",
    "lightgbm-count-morgan-aac-assay": "lightgbm-count-morgan-aac",
    "lightgbm-count-morgan-aac-dual": "lightgbm-count-morgan-aac",
    "xgboost-morgan-aac-l1": "lightgbm-morgan-aac",
    "xgboost-morgan-aac-pseudohuber": "lightgbm-morgan-aac",
    "linear-svr-morgan-aac": "lightgbm-morgan-aac",
    "catboost-morgan-aac-mae": "lightgbm-morgan-aac",
    "catboost-morgan-aac-huber": "lightgbm-morgan-aac",
    "sgd-huber-morgan-aac": "lightgbm-morgan-aac",
    "sgd-epsilon-morgan-aac": "lightgbm-morgan-aac",
    "rbf-svr-morgan-aac": "lightgbm-morgan-aac",
    "lightgbm-morgan-aac-quality": "lightgbm-morgan-aac",
    "lightgbm-morgan-aac-family": "lightgbm-morgan-aac",
    "lightgbm-morgan-aac-quality-family": "lightgbm-morgan-aac-family",
    "lightgbm-morgan-aac-regularized": "lightgbm-morgan-aac",
    "lightgbm-morgan-kmer": "lightgbm-morgan-aac",
    "lightgbm-morgan-kmer-family": "lightgbm-morgan-kmer",
    "lightgbm-descriptor-esm": "lightgbm-descriptor-aac",
    "lightgbm-morgan-esm": "lightgbm-morgan-aac",
    "mlp-morgan-esm": "lightgbm-morgan-esm",
    "gated-mlp-morgan-esm": "mlp-morgan-esm",
}


class BenchmarkInputError(ValueError):
    pass


def quality_weights(frame) -> np.ndarray:
    """Capped replicate-quality weights; never used unless explicitly enabled."""
    count = frame["measurement_count"].to_numpy(dtype=np.float64)
    spread = frame["pic50_std"].to_numpy(dtype=np.float64)
    weight = np.sqrt(np.maximum(count, 1.0)) / (1.0 + spread**2)
    weight = np.clip(weight, 0.25, 4.0)
    return (weight / np.mean(weight)).astype(np.float32)


def family_balanced_weights(frame) -> np.ndarray:
    family = frame["protein_family"].fillna("unknown").astype(str)
    counts = family.value_counts()
    target_count = len(frame) / max(len(counts), 1)
    weight = family.map(lambda value: np.sqrt(target_count / counts[value])).to_numpy(float)
    weight = np.clip(weight, 0.5, 3.0)
    return (weight / np.mean(weight)).astype(np.float32)


def training_weights(frame, mode: str) -> np.ndarray | None:
    if mode == "none":
        return None
    if mode == "quality":
        return quality_weights(frame)
    if mode == "family":
        return family_balanced_weights(frame)
    if mode == "quality-family":
        combined = quality_weights(frame) * family_balanced_weights(frame)
        combined = np.clip(combined, 0.25, 4.0)
        return (combined / np.mean(combined)).astype(np.float32)
    raise BenchmarkInputError(f"unknown training weighting mode {mode!r}")


@dataclass
class FeatureSet:
    matrix: object
    names: tuple[str, ...]
    metadata: dict[str, Any]
    ligand_dim: int
    protein_similarity: np.ndarray | None = None


def _esm_block(frame, train_indices: np.ndarray, cache: ProteinEmbeddingCache, components: int):
    from sklearn.decomposition import PCA

    unique_sequences = frame["protein_sequence"].drop_duplicates().tolist()
    unique_vectors = cache.lookup(unique_sequences)
    vector_by_hash = {
        sequence_sha256(sequence): vector
        for sequence, vector in zip(unique_sequences, unique_vectors)
    }
    train_sequences = frame.iloc[train_indices]["protein_sequence"].drop_duplicates().tolist()
    train_vectors = np.vstack(
        [vector_by_hash[sequence_sha256(sequence)] for sequence in train_sequences]
    )
    n_components = min(components, train_vectors.shape[0], train_vectors.shape[1])
    if n_components < 2:
        raise BenchmarkInputError("too few train proteins for ESM PCA")
    pca = PCA(n_components=n_components, random_state=17)
    pca.fit(train_vectors)
    projected = {
        digest: value
        for digest, value in zip(
            vector_by_hash,
            pca.transform(np.vstack(list(vector_by_hash.values()))).astype(np.float32),
        )
    }
    matrix = np.vstack(
        [projected[sequence_sha256(sequence)] for sequence in frame["protein_sequence"]]
    )
    train_norm = train_vectors / np.maximum(
        np.linalg.norm(train_vectors, axis=1, keepdims=True), 1e-12
    )
    similarity_by_hash: dict[str, float] = {}
    for digest, vector in vector_by_hash.items():
        normalized = vector / max(float(np.linalg.norm(vector)), 1e-12)
        similarity_by_hash[digest] = float(np.max(train_norm @ normalized))
    row_similarity = np.asarray(
        [similarity_by_hash[sequence_sha256(value)] for value in frame["protein_sequence"]],
        dtype=np.float32,
    )
    return (
        matrix,
        {
            "source": "esm-cache",
            "cache_metadata": cache.metadata,
            "raw_dimension": cache.dimension,
            "pca_components": n_components,
            "pca_explained_variance": float(pca.explained_variance_ratio_.sum()),
            "pca_fit_scope": "unique training proteins only",
            "pca": pca,
        },
        row_similarity,
    )


def build_feature_set(
    frame,
    *,
    spec: dict[str, Any],
    train_indices: np.ndarray,
    esm_cache: ProteinEmbeddingCache | None,
    esm_components: int,
) -> FeatureSet:
    import rdkit

    smiles_column = "standardized_smiles" if "standardized_smiles" in frame else "source_smiles"
    morgan_representation = str(spec.get("morgan_representation", "bit"))
    ligand = ligand_feature_matrix(
        frame[smiles_column].astype(str).tolist(),
        include_morgan=bool(spec["morgan"]),
        include_descriptors=bool(spec["descriptors"]),
        morgan_representation=morgan_representation,
    )
    if not ligand.valid.all():
        raise BenchmarkInputError(
            f"{int((~ligand.valid).sum())} training-eligible rows have invalid ligand SMILES"
        )

    metadata: dict[str, Any] = {
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "ligand_features": list(ligand.names),
        "ligand_fingerprint": {
            "type": (f"Morgan/ECFP4-{morgan_representation}" if spec["morgan"] else None),
            "radius": MORGAN_RADIUS if spec["morgan"] else None,
            "bits": MORGAN_BITS if spec["morgan"] else None,
            "rdkit_version": rdkit.__version__,
        },
        "protein_representation": spec["protein"],
    }
    protein_similarity = None
    if spec["protein"] == "aac":
        protein = protein_composition_many(frame["protein_sequence"])
        protein_names = PROTEIN_COMPOSITION_NAMES
    elif spec["protein"] == "aac-kmer":
        protein = protein_sequence_features_many(frame["protein_sequence"])
        protein_names = PROTEIN_SEQUENCE_NAMES
    elif spec["protein"] == "esm":
        if esm_cache is None:
            raise BenchmarkInputError("ESM model requires --esm-cache")
        protein, esm_metadata, protein_similarity = _esm_block(
            frame, train_indices, esm_cache, esm_components
        )
        protein_names = tuple(f"esm_pca_{index}" for index in range(protein.shape[1]))
        # The PCA object belongs in the artifact, not in the JSON report.
        metadata["esm"] = {key: value for key, value in esm_metadata.items() if key != "pca"}
        metadata["esm_pca"] = esm_metadata["pca"]
    else:  # pragma: no cover - protected by the registry
        raise KeyError(spec["protein"])
    blocks: list[object] = [ligand.matrix, protein]
    names = tuple(ligand.names) + tuple(protein_names)
    if bool(spec.get("assay_context", False)):
        from sklearn.preprocessing import OneHotEncoder

        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=True,
            dtype=np.float32,
        )
        contexts = frame["assay_context"].fillna("unknown").astype(str).to_numpy().reshape(-1, 1)
        encoder.fit(contexts[train_indices])
        assay = encoder.transform(contexts)
        assay_names = tuple(f"assay_context={value}" for value in encoder.categories_[0])
        blocks.append(assay)
        names += assay_names
        metadata["assay_context"] = {
            "encoding": "train-fitted-one-hot",
            "categories": list(map(str, encoder.categories_[0])),
            "unknown_policy": "all-zero",
            "serving_warning": "requires assay context and is research-only",
        }
        metadata["assay_encoder"] = encoder
    matrix = combine_feature_blocks(*blocks)
    return FeatureSet(
        matrix=matrix,
        names=names,
        metadata=metadata,
        ligand_dim=len(ligand.names),
        protein_similarity=protein_similarity,
    )


def build_regressor(name: str, *, seed: int, ligand_dim: int):
    if name == "hgb":
        return HgbRegressor(seed=seed)
    if name == "lightgbm":
        return LightGbmRegressor(seed=seed)
    if name == "lightgbm-regularized":
        return LightGbmRegressor(
            seed=seed,
            n_estimators=2500,
            learning_rate=0.025,
            num_leaves=31,
            min_child_samples=200,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.5,
            reg_lambda=5.0,
        )
    if name == "xgboost-l1":
        return XgboostRegressor(seed=seed, objective="reg:absoluteerror", max_depth=6)
    if name == "xgboost-pseudohuber":
        return XgboostRegressor(seed=seed, objective="reg:pseudohubererror", max_depth=8)
    if name == "linear-svr":
        return LinearSvrRegressor(seed=seed)
    if name == "catboost-mae":
        return CatBoostSequenceRegressor(seed=seed, loss_function="MAE")
    if name == "catboost-huber":
        return CatBoostSequenceRegressor(seed=seed, loss_function="Huber:delta=1.0")
    if name == "sgd-huber":
        return SgdSequenceRegressor(seed=seed, loss="huber")
    if name == "sgd-epsilon":
        return SgdSequenceRegressor(seed=seed, loss="epsilon_insensitive")
    if name == "rbf-svr":
        return RbfSvrRegressor()
    if name == "mlp-concat":
        return PairMlpRegressor(seed=seed, ligand_dim=ligand_dim, interaction="concat")
    if name == "mlp-gated":
        return PairMlpRegressor(seed=seed, ligand_dim=ligand_dim, interaction="gated")
    raise KeyError(name)


def _partition_indices(frame) -> dict[str, np.ndarray]:
    required = {"train", "validation", "calibration", "test"}
    present = set(frame["split"].astype(str))
    missing = sorted(required - present)
    if missing:
        raise BenchmarkInputError(
            f"benchmark requires distinct train/validation/calibration/test; missing {missing}"
        )
    return {
        name: np.flatnonzero(frame["split"].astype(str).to_numpy() == name)
        for name in sorted(required)
    }


def _limit_evaluation_partitions(
    frame,
    partitions: dict[str, np.ndarray],
    *,
    limit: int,
    seed: int,
) -> dict[str, np.ndarray]:
    if limit <= 0:
        return partitions
    limited = {"train": partitions["train"]}
    for name in ("validation", "calibration", "test"):
        sampled = stable_sample(
            frame.iloc[partitions[name]],
            limit=limit,
            salt=f"sair-sequence-evaluation-v1:{seed}:{name}:{limit}",
        )
        limited[name] = sampled.index.to_numpy()
    return limited


def _json_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    artifact_only = {"esm_pca", "assay_encoder"}
    return {key: value for key, value in metadata.items() if key not in artifact_only}


def _candidate_gate(
    candidate: dict[str, Any],
    predecessor: dict[str, Any],
    comparison: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate the scientific promotion gate; never admits an artifact."""
    candidate_macro = candidate["grouped_test"]["target"]["macro"]["mae"]
    predecessor_macro = predecessor["grouped_test"]["target"]["macro"]["mae"]
    candidate_family_mae = [
        row["mae"] for row in candidate["grouped_test"]["protein_family"]["per_group"].values()
    ]
    predecessor_family_mae = [
        row["mae"] for row in predecessor["grouped_test"]["protein_family"]["per_group"].values()
    ]
    worst_family_check = (
        None
        if not candidate_family_mae or not predecessor_family_mae
        else max(candidate_family_mae) <= 1.1 * max(predecessor_family_mae)
    )
    checks: dict[str, bool | None] = {
        "macro_mae_improves_by_at_least_5pct": (
            None
            if candidate_macro is None or predecessor_macro is None
            else candidate_macro <= 0.95 * predecessor_macro
        ),
        "paired_mae_ci_excludes_zero": comparison["improvement_ci_excludes_zero"],
        "global_r2_not_lower": (
            candidate["test"]["r2"] is not None
            and predecessor["test"]["r2"] is not None
            and candidate["test"]["r2"] >= predecessor["test"]["r2"]
        ),
        "global_spearman_not_lower": (
            candidate["test"]["spearman"] is not None
            and predecessor["test"]["spearman"] is not None
            and candidate["test"]["spearman"] >= predecessor["test"]["spearman"]
        ),
        "worst_family_mae_not_worse_by_more_than_10pct": worst_family_check,
    }
    evaluable = all(value is not None for value in checks.values())
    return {
        "predecessor": predecessor["model_id"],
        "checks": checks,
        "evaluable": evaluable,
        "passed": bool(evaluable and all(checks.values())),
        "note": "A pass is a research gate only; admitted remains false pending external review.",
    }


def run_benchmark(
    *,
    phase1_path: Path,
    manifest_path: Path,
    out_dir: Path,
    model_ids: Sequence[str],
    train_limits: Sequence[int],
    esm_cache_path: Path | None,
    esm_components: int,
    quality_weighted: bool,
    seed: int,
    bootstrap_resamples: int,
    interval_coverage: float,
    activity_threshold: float = 7.0,
    screening_target_recall: float = 0.75,
    evaluation_limit: int = 0,
) -> dict[str, Any]:
    import pandas as pd

    manifest = json.loads(manifest_path.read_text())
    expected_sha = manifest["output"]["sha256"]
    observed_sha = file_sha256(phase1_path)
    if observed_sha != expected_sha:
        raise BenchmarkInputError(
            f"phase1 checksum mismatch: expected {expected_sha}, got {observed_sha}"
        )

    frame = pd.read_parquet(phase1_path)
    frame = frame[frame["training_eligible"]].reset_index(drop=True)
    if frame.empty:
        raise BenchmarkInputError("no training-eligible rows")
    partitions = _limit_evaluation_partitions(
        frame,
        _partition_indices(frame),
        limit=evaluation_limit,
        seed=seed,
    )
    esm_cache = ProteinEmbeddingCache.load(esm_cache_path) if esm_cache_path else None
    out_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "report_version": "toxagent-sair-sequence-benchmark-v2",
        "phase1_sha256": observed_sha,
        "split_policy": manifest["split_policy"],
        "interval_coverage": interval_coverage,
        "quality_weighted": quality_weighted,
        "activity_threshold": activity_threshold,
        "screening_target_recall": screening_target_recall,
        "evaluation_limit": evaluation_limit,
        "seed": seed,
        "runs": {},
    }
    predictions_by_limit: dict[int, dict[str, np.ndarray]] = {}
    test_labels = frame.iloc[partitions["test"]]["pic50_median"].to_numpy(float)
    test_groups = frame.iloc[partitions["test"]]["protein_split_group"].astype(str).tolist()
    test_frame = frame.iloc[partitions["test"]]
    smiles_column = "standardized_smiles" if "standardized_smiles" in frame else "source_smiles"
    cliff_task = (
        test_frame["target_id"].astype(str) + "|" + test_frame["assay_context"].astype(str)
    ).tolist()
    cliff_pairs, cliff_definition = activity_cliff_pairs(
        test_frame[smiles_column].astype(str).tolist(),
        test_labels,
        cliff_task,
    )
    report["activity_cliff_set"] = cliff_definition
    feature_cache: dict[tuple[bool, bool, str, str, bool], FeatureSet] = {}

    for model_id in model_ids:
        if model_id not in MODEL_SPECS:
            raise BenchmarkInputError(
                f"unknown model {model_id!r}; available: {sorted(MODEL_SPECS)}"
            )
        spec = MODEL_SPECS[model_id]
        feature_key = (
            bool(spec["morgan"]),
            bool(spec["descriptors"]),
            str(spec["protein"]),
            str(spec.get("morgan_representation", "bit")),
            bool(spec.get("assay_context", False)),
        )
        if feature_key not in feature_cache:
            feature_cache[feature_key] = build_feature_set(
                frame,
                spec=spec,
                train_indices=partitions["train"],
                esm_cache=esm_cache,
                esm_components=esm_components,
            )
        feature_set = feature_cache[feature_key]

        for requested_limit in train_limits:
            train_frame = frame.iloc[partitions["train"]]
            sampled = stable_sample(
                train_frame,
                limit=requested_limit,
                salt=f"sair-sequence-benchmark-v1:{seed}:{requested_limit}",
            )
            train_index = sampled.index.to_numpy()
            validation_index = partitions["validation"]
            calibration_index = partitions["calibration"]
            test_index = partitions["test"]
            train_labels = frame.iloc[train_index]["pic50_median"].to_numpy(float)
            validation_labels = frame.iloc[validation_index]["pic50_median"].to_numpy(float)
            weighting = str(spec.get("weighting", "quality" if quality_weighted else "none"))
            weights = training_weights(frame.iloc[train_index], weighting)

            regressor = build_regressor(
                str(spec["regressor"]),
                seed=seed,
                ligand_dim=feature_set.ligand_dim,
            )
            started = time.perf_counter()
            regressor.fit(
                feature_set.matrix[train_index],
                train_labels,
                feature_set.matrix[validation_index],
                validation_labels,
                sample_weight=weights,
            )
            fit_seconds = time.perf_counter() - started
            validation_prediction = regressor.predict(feature_set.matrix[validation_index])
            calibration_prediction = regressor.predict(feature_set.matrix[calibration_index])
            prediction_started = time.perf_counter()
            test_prediction = regressor.predict(feature_set.matrix[test_index])
            predict_seconds = time.perf_counter() - prediction_started
            calibration_labels = frame.iloc[calibration_index]["pic50_median"].to_numpy(float)
            half_width = conformal_half_width(
                calibration_labels,
                calibration_prediction,
                coverage=interval_coverage,
            )
            regression_threshold_selection = recall_calibrated_threshold(
                calibration_labels,
                calibration_prediction,
                activity_threshold=activity_threshold,
                target_recall=screening_target_recall,
            )
            regression_decision_threshold = float(
                regression_threshold_selection["decision_threshold"]
            )
            calibrated_regression_screening = {
                "threshold_selection": regression_threshold_selection,
                "calibration": activity_score_metrics(
                    calibration_labels,
                    calibration_prediction,
                    activity_threshold=activity_threshold,
                    decision_threshold=regression_decision_threshold,
                ),
                "validation": activity_score_metrics(
                    validation_labels,
                    validation_prediction,
                    activity_threshold=activity_threshold,
                    decision_threshold=regression_decision_threshold,
                ),
                "test": activity_score_metrics(
                    test_labels,
                    test_prediction,
                    activity_threshold=activity_threshold,
                    decision_threshold=regression_decision_threshold,
                ),
            }
            classifier = None
            classifier_fit_seconds = None
            screening_classifier = None
            classifier_test_score = None
            if spec.get("classifier") == "lightgbm":
                classifier = LightGbmActivityClassifier(seed=seed)
                classifier_started = time.perf_counter()
                classifier.fit(
                    feature_set.matrix[train_index],
                    (train_labels >= activity_threshold).astype(np.int8),
                    feature_set.matrix[validation_index],
                    (validation_labels >= activity_threshold).astype(np.int8),
                    sample_weight=weights,
                )
                classifier_fit_seconds = time.perf_counter() - classifier_started
                calibration_score = classifier.predict_score(feature_set.matrix[calibration_index])
                validation_score = classifier.predict_score(feature_set.matrix[validation_index])
                classifier_test_score = classifier.predict_score(feature_set.matrix[test_index])
                threshold_selection = recall_calibrated_threshold(
                    calibration_labels,
                    calibration_score,
                    activity_threshold=activity_threshold,
                    target_recall=screening_target_recall,
                )
                decision_threshold = float(threshold_selection["decision_threshold"])
                screening_classifier = {
                    "classifier": classifier.describe(),
                    "fit_seconds": classifier_fit_seconds,
                    "threshold_selection": threshold_selection,
                    "calibration": activity_score_metrics(
                        calibration_labels,
                        calibration_score,
                        activity_threshold=activity_threshold,
                        decision_threshold=decision_threshold,
                    ),
                    "validation": activity_score_metrics(
                        validation_labels,
                        validation_score,
                        activity_threshold=activity_threshold,
                        decision_threshold=decision_threshold,
                    ),
                    "test": activity_score_metrics(
                        test_labels,
                        classifier_test_score,
                        activity_threshold=activity_threshold,
                        decision_threshold=decision_threshold,
                    ),
                }

            limit_key = len(train_index)
            run_id = f"{model_id}-n{limit_key}"
            metrics = regression_metrics(test_labels, test_prediction)
            grouped = {
                "target": grouped_metrics(
                    test_labels,
                    test_prediction,
                    frame.iloc[test_index]["target_id"].astype(str).tolist(),
                ),
                "protein_family": grouped_metrics(
                    test_labels,
                    test_prediction,
                    frame.iloc[test_index]["protein_family"].astype(str).tolist(),
                ),
                "assay_context": grouped_metrics(
                    test_labels,
                    test_prediction,
                    frame.iloc[test_index]["assay_context"].astype(str).tolist(),
                ),
            }
            target_groups = frame.iloc[test_index]["target_id"].astype(str).tolist()
            assay_groups = cliff_task
            ranking = grouped_ranking_metrics(
                test_labels,
                test_prediction,
                assay_groups,
            )
            centered = target_centered_correlations(
                test_labels,
                test_prediction,
                target_groups,
            )
            cliffs = activity_cliff_metrics(test_labels, test_prediction, cliff_pairs)
            if "ligand_max_train_tanimoto" in frame:
                ligand_similarity = frame.iloc[test_index]["ligand_max_train_tanimoto"].to_numpy(
                    float
                )
                ligand_bins = np.where(
                    ligand_similarity >= 0.7,
                    "in_domain_ge_0.7",
                    np.where(
                        ligand_similarity >= 0.4,
                        "limited_0.4_0.7",
                        "ood_lt_0.4",
                    ),
                )
                grouped["ligand_applicability"] = grouped_metrics(
                    test_labels,
                    test_prediction,
                    ligand_bins.tolist(),
                )
            if feature_set.protein_similarity is not None:
                similarity = feature_set.protein_similarity[test_index]
                similarity_bins = np.where(
                    similarity >= 0.8,
                    "in_domain_ge_0.8",
                    np.where(similarity >= 0.6, "limited_0.6_0.8", "ood_lt_0.6"),
                )
                grouped["protein_applicability"] = grouped_metrics(
                    test_labels,
                    test_prediction,
                    similarity_bins.tolist(),
                )
            run_report = {
                "run_id": run_id,
                "model_id": model_id,
                "training_weighting": weighting,
                "sample_weight_range": (
                    None if weights is None else [float(np.min(weights)), float(np.max(weights))]
                ),
                "train_rows": len(train_index),
                "partition_rows": {name: int(len(index)) for name, index in partitions.items()},
                "features": _json_metadata(feature_set.metadata),
                "n_features": int(feature_set.matrix.shape[1]),
                "regressor": regressor.describe(),
                "fit_seconds": fit_seconds,
                "predict_seconds": predict_seconds,
                "predict_rows_per_second": (
                    float(len(test_index) / predict_seconds) if predict_seconds > 0 else None
                ),
                "test": metrics,
                "validation": regression_metrics(validation_labels, validation_prediction),
                "activity_classification": activity_classification_metrics(
                    test_labels,
                    test_prediction,
                    threshold=activity_threshold,
                ),
                "validation_activity_classification": activity_classification_metrics(
                    validation_labels,
                    validation_prediction,
                    threshold=activity_threshold,
                ),
                "calibrated_regression_screening": calibrated_regression_screening,
                "screening_classifier": screening_classifier,
                "grouped_test": grouped,
                "target_centered": centered,
                "ranking": ranking,
                "activity_cliffs": cliffs,
                "interval": interval_metrics(
                    test_labels,
                    test_prediction,
                    half_width=half_width,
                    nominal_coverage=interval_coverage,
                ),
            }
            report["runs"][run_id] = run_report
            predictions_by_limit.setdefault(limit_key, {})[model_id] = test_prediction
            prediction_payload = {
                "activity_row_id": frame.iloc[test_index]["activity_row_id"]
                .astype(str)
                .to_numpy(dtype="U64"),
                "y_true": test_labels,
                "y_pred": test_prediction,
                "protein_split_group": np.asarray(test_groups, dtype="U128"),
            }
            if classifier_test_score is not None:
                prediction_payload["activity_probability"] = classifier_test_score
            np.savez_compressed(
                out_dir / f"predictions-{run_id}.npz",
                **prediction_payload,
            )
            artifact_path = out_dir / f"artifact-{run_id}.joblib"
            joblib.dump(
                {
                    "artifact_version": "toxagent-sair-research-model-v1",
                    "admitted": False,
                    "model_id": model_id,
                    "training_weighting": weighting,
                    "activity_threshold": activity_threshold,
                    "regressor": regressor,
                    "classifier": classifier,
                    "screening_classifier": screening_classifier,
                    "feature_names": feature_set.names,
                    "feature_metadata": feature_set.metadata,
                    "interval_half_width": half_width,
                    "phase1_sha256": observed_sha,
                    "split_policy": manifest["split_policy"],
                },
                artifact_path,
                compress=3,
            )
            run_report["artifact_bytes"] = artifact_path.stat().st_size

    for limit, predictions in predictions_by_limit.items():
        if len(predictions) < 2:
            continue
        comparisons = {}
        gates = {}
        for candidate, values in predictions.items():
            predecessor = MODEL_PREDECESSOR.get(candidate)
            if predecessor not in predictions or bootstrap_resamples <= 0:
                continue
            comparison = paired_group_bootstrap(
                test_labels,
                values,
                predictions[predecessor],
                test_groups,
                resamples=bootstrap_resamples,
                seed=seed,
            )
            comparisons[candidate] = {"predecessor": predecessor, **comparison}
            candidate_run = report["runs"][f"{candidate}-n{limit}"]
            predecessor_run = report["runs"][f"{predecessor}-n{limit}"]
            gates[candidate] = _candidate_gate(
                candidate_run,
                predecessor_run,
                comparison,
            )
        report.setdefault("paired_comparisons", {})[str(limit)] = {
            "comparisons": comparisons,
            "scientific_candidate_gates": gates,
        }

    report_path = out_dir / "benchmark_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def _parse_limits(value: str) -> list[int]:
    limits = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not limits or any(limit < 0 for limit in limits):
        raise argparse.ArgumentTypeError("train limits must be non-negative integers")
    return limits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1", type=Path, required=True)
    parser.add_argument("--phase1-manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--models",
        default=(
            "hgb-descriptor-aac,lightgbm-descriptor-aac,"
            "lightgbm-morgan-only-aac,lightgbm-morgan-aac"
        ),
    )
    parser.add_argument(
        "--train-limits",
        type=_parse_limits,
        default=[25_000, 100_000, 250_000, 0],
    )
    parser.add_argument("--esm-cache", type=Path, default=None)
    parser.add_argument("--esm-components", type=int, default=128)
    parser.add_argument("--quality-weighted", action="store_true")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--interval-coverage", type=float, default=0.9)
    parser.add_argument("--activity-threshold", type=float, default=7.0)
    parser.add_argument("--screening-target-recall", type=float, default=0.75)
    parser.add_argument(
        "--evaluation-limit",
        type=int,
        default=0,
        help="Deterministically limit each non-training partition; smoke tests only.",
    )
    args = parser.parse_args(argv)

    report = run_benchmark(
        phase1_path=args.phase1,
        manifest_path=args.phase1_manifest,
        out_dir=args.out,
        model_ids=[value.strip() for value in args.models.split(",") if value.strip()],
        train_limits=args.train_limits,
        esm_cache_path=args.esm_cache,
        esm_components=args.esm_components,
        quality_weighted=args.quality_weighted,
        seed=args.seed,
        bootstrap_resamples=args.bootstrap,
        interval_coverage=args.interval_coverage,
        activity_threshold=args.activity_threshold,
        screening_target_recall=args.screening_target_recall,
        evaluation_limit=args.evaluation_limit,
    )
    for run_id, result in report["runs"].items():
        print(
            f"{run_id}: MAE={result['test']['mae']:.4f} "
            f"R2={result['test']['r2']} Pearson={result['test']['pearson']}"
        )
    print(args.out / "benchmark_report.json")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
