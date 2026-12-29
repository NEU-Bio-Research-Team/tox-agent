"""Build a pair-level SAIR Phase-1 table without using the 3D archives.

The source parquet repeats activity measurements across generated structures.
This ETL removes exact measurement duplicates, then aggregates pIC50 within
each entry, source and assay. It records label disagreement and marks rows with
high disagreement or invalid ligands as ineligible. Splits use exact sequences
or a supplied protein cluster map.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from bioactivity.ingest.standardize import STANDARDIZER_VERSION, standardize_many

from .dataset_io import file_sha256
from .features import sequence_sha256


PHASE1_COLUMNS = (
    "entry_id",
    "protein",
    "sequence",
    "SMILES",
    "source",
    "description",
    "potency",
    "assay",
    "pIC50",
    "family",
)

IDENTITY_COLUMNS = ("protein", "sequence", "SMILES", "family")
MEASUREMENT_COLUMNS = (
    "entry_id",
    "source",
    "description",
    "potency",
    "assay",
    "pIC50",
)

REQUIRED_NON_NULL_COLUMNS = tuple(name for name in PHASE1_COLUMNS if name != "description")


class Phase1DataError(ValueError):
    pass


def _require_dependencies():
    try:
        import pandas as pd
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - environment-specific
        raise RuntimeError(
            "SAIR Phase-1 ETL requires the predictor 'sair' optional dependencies"
        ) from exc
    return pd, pq


def cold_target_partition(
    sequence: str,
    *,
    salt: str,
    train_fraction: float = 0.8,
    validation_fraction: float = 0.1,
    calibration_fraction: float = 0.0,
) -> str:
    if not sequence:
        raise Phase1DataError("protein sequence is required for cold-target splitting")
    if not salt.strip():
        raise ValueError("split salt is required")
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must lie in (0, 1)")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must lie in (0, 1)")
    if not 0 <= calibration_fraction < 1:
        raise ValueError("calibration_fraction must lie in [0, 1)")
    if train_fraction + validation_fraction + calibration_fraction >= 1:
        raise ValueError("train, validation and calibration fractions must leave a test partition")
    digest = hashlib.sha256(f"{salt}\0{sequence}".encode("utf-8")).digest()
    unit = int.from_bytes(digest[:8], "big") / 2**64
    if unit < train_fraction:
        return "train"
    if unit < train_fraction + validation_fraction:
        return "validation"
    if unit < train_fraction + validation_fraction + calibration_fraction:
        return "calibration"
    return "test"


def aggregate_pairs(
    frame,
    *,
    max_label_span: float,
    split_salt: str,
    train_fraction: float = 0.8,
    validation_fraction: float = 0.1,
    calibration_fraction: float = 0.0,
    protein_cluster_map: dict[str, str] | None = None,
):
    """Collapse pose duplicates without collapsing assay/source contexts."""
    pd, _ = _require_dependencies()
    if not math.isfinite(max_label_span) or max_label_span < 0:
        raise ValueError("max_label_span must be a finite non-negative number")
    missing = sorted(set(PHASE1_COLUMNS) - set(frame.columns))
    if missing:
        raise Phase1DataError(f"SAIR input is missing Phase-1 columns: {missing}")
    if frame.empty:
        raise Phase1DataError("SAIR input contains no rows")

    required = frame[list(PHASE1_COLUMNS)]
    nulls = {name: int(required[name].isna().sum()) for name in REQUIRED_NON_NULL_COLUMNS}
    nonzero_nulls = {name: count for name, count in nulls.items() if count}
    if nonzero_nulls:
        raise Phase1DataError(f"SAIR Phase-1 columns contain nulls: {nonzero_nulls}")
    if not required["pIC50"].map(math.isfinite).all():
        raise Phase1DataError("SAIR pIC50 contains non-finite values")

    identities = required[["entry_id", *IDENTITY_COLUMNS]].drop_duplicates()
    conflicting_ids = identities.loc[
        identities["entry_id"].duplicated(keep=False), "entry_id"
    ].unique()
    if len(conflicting_ids):
        preview = sorted(map(str, conflicting_ids[:10]))
        raise Phase1DataError(f"entry_id maps to conflicting protein/ligand identity: {preview}")

    measurements = required[list(MEASUREMENT_COLUMNS)].drop_duplicates()
    context_keys = ["entry_id", "source", "assay"]
    grouped = measurements.groupby(context_keys, sort=False, observed=True)
    labels = grouped["pIC50"].agg(
        measurement_count="count",
        pic50_median="median",
        pic50_mean="mean",
        pic50_std="std",
        pic50_min="min",
        pic50_max="max",
    )
    context = grouped.agg(description_count=("description", "nunique"))
    labels["pic50_std"] = labels["pic50_std"].fillna(0.0)
    labels["pic50_span"] = labels["pic50_max"] - labels["pic50_min"]

    pairs = (
        labels.join(context)
        .reset_index()
        .merge(
            identities,
            on="entry_id",
            how="left",
            validate="many_to_one",
        )
    )
    pairs = pairs.rename(
        columns={
            "protein": "target_id",
            "sequence": "protein_sequence",
            "SMILES": "source_smiles",
            "family": "protein_family",
            "source": "source_primary",
            "assay": "assay_primary",
        }
    )
    pairs["assay_context"] = (
        pairs["source_primary"].astype(str) + "|" + pairs["assay_primary"].astype(str)
    )

    cache, _ = standardize_many(list(pairs["source_smiles"]))
    standardized = [cache[str(value).strip()] for value in pairs["source_smiles"]]
    pairs["standardized_smiles"] = [value.standardized_smiles for value in standardized]
    pairs["connectivity_key"] = [value.connectivity_key for value in standardized]
    pairs["murcko_scaffold"] = [value.murcko_scaffold for value in standardized]
    pairs["ligand_status"] = [value.status for value in standardized]
    pairs["ligand_status_reason"] = [value.reason for value in standardized]

    pairs["protein_sequence_sha256"] = pairs["protein_sequence"].map(sequence_sha256)
    if protein_cluster_map is None:
        pairs["protein_split_group"] = pairs["protein_sequence_sha256"]
        split_strategy = "exact_sequence_cold_target_hash_v2"
    else:
        missing = sorted(set(pairs["protein_sequence_sha256"]) - set(protein_cluster_map))
        if missing:
            raise Phase1DataError(
                f"protein cluster map misses {len(missing)} sequence hashes: {missing[:3]}"
            )
        pairs["protein_split_group"] = pairs["protein_sequence_sha256"].map(protein_cluster_map)
        split_strategy = "protein_cluster_cold_target_hash_v1"

    pairs["activity_row_id"] = pairs.apply(
        lambda row: hashlib.sha256(
            f"{row['entry_id']}\0{row['assay_context']}".encode("utf-8")
        ).hexdigest(),
        axis=1,
    )
    pairs["label_quality"] = pd.Series(["accepted"] * len(pairs), index=pairs.index, dtype="string")
    high_conflict = pairs["pic50_span"] > max_label_span
    pairs.loc[high_conflict, "label_quality"] = "high_measurement_disagreement"
    pairs["training_eligible"] = high_conflict.eq(False) & pairs["ligand_status"].eq("ok")

    group_to_split = {
        group: cold_target_partition(
            group,
            salt=split_salt,
            train_fraction=train_fraction,
            validation_fraction=validation_fraction,
            calibration_fraction=calibration_fraction,
        )
        for group in pairs["protein_split_group"].unique()
    }
    pairs["split"] = pairs["protein_split_group"].map(group_to_split)
    pairs.attrs["split_strategy"] = split_strategy
    return pairs.sort_values("activity_row_id").reset_index(drop=True), measurements


def validate_cold_target_split(pairs) -> dict[str, Any]:
    group_splits = pairs.groupby("protein_split_group", observed=True)["split"].nunique()
    crossing = group_splits[group_splits > 1]
    if len(crossing):
        raise Phase1DataError(
            f"cold-target leakage: {len(crossing)} protein groups cross partitions"
        )
    eligible = pairs[pairs["training_eligible"]]
    return {
        "rows": int(len(pairs)),
        "training_eligible_rows": int(len(eligible)),
        "excluded_rows": int(len(pairs) - len(eligible)),
        "unique_targets": int(pairs["target_id"].nunique()),
        "unique_sequences": int(pairs["protein_sequence"].nunique()),
        "unique_ligands": int(pairs["connectivity_key"].nunique()),
        "unique_assay_contexts": int(pairs["assay_context"].nunique()),
        "unique_protein_groups": int(pairs["protein_split_group"].nunique()),
        "split_rows": {
            str(name): int(count)
            for name, count in eligible["split"].value_counts().sort_index().items()
        },
        "split_sequences": {
            str(name): int(count)
            for name, count in (
                eligible[["protein_sequence", "split"]]
                .drop_duplicates()["split"]
                .value_counts()
                .sort_index()
                .items()
            )
        },
        "protein_group_crossings": 0,
        "sequence_crossings": 0,
    }


def prepare_phase1(
    *,
    source: Path,
    output: Path,
    manifest_path: Path,
    dataset_revision: str,
    dataset_sha256: str,
    max_label_span: float,
    split_salt: str,
    train_fraction: float,
    validation_fraction: float,
    calibration_fraction: float,
    protein_cluster_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    _, pq = _require_dependencies()
    observed_sha256 = file_sha256(source)
    if observed_sha256 != dataset_sha256.lower():
        raise Phase1DataError(
            f"dataset checksum mismatch: expected {dataset_sha256}, got {observed_sha256}"
        )

    frame = pq.read_table(source, columns=list(PHASE1_COLUMNS)).to_pandas()
    description_nulls = int(frame["description"].isna().sum())
    pairs, measurements = aggregate_pairs(
        frame,
        max_label_span=max_label_span,
        split_salt=split_salt,
        train_fraction=train_fraction,
        validation_fraction=validation_fraction,
        calibration_fraction=calibration_fraction,
        protein_cluster_map=protein_cluster_map,
    )
    audit = validate_cold_target_split(pairs)

    output.parent.mkdir(parents=True, exist_ok=True)
    pairs.to_parquet(output, index=False, compression="zstd")
    output_sha256 = file_sha256(output)
    manifest = {
        "manifest_version": "toxagent-sair-phase1-v2",
        "source": {
            "path": str(source),
            "revision": dataset_revision,
            "sha256": observed_sha256,
            "rows": int(len(frame)),
            "unique_measurements": int(len(measurements)),
            "optional_description_null_rows": description_nulls,
        },
        "output": {
            "path": str(output),
            "sha256": output_sha256,
            "bytes": output.stat().st_size,
        },
        "label_policy": {
            "value": "median_pic50_within_entry_source_assay_after_exact_deduplication",
            "max_label_span": max_label_span,
            "excluded_status": "high_measurement_disagreement",
            "assay_context": "source|assay; contexts are never collapsed",
        },
        "chemistry": {
            "standardizer_version": STANDARDIZER_VERSION,
            "identity": "stereo-preserving parent SMILES; connectivity key for grouping",
        },
        "split_policy": {
            "strategy": pairs.attrs.get("split_strategy", "exact_sequence_cold_target_hash_v2"),
            "salt": split_salt,
            "train_fraction": train_fraction,
            "validation_fraction": validation_fraction,
            "calibration_fraction": calibration_fraction,
            "test_fraction": round(
                1 - train_fraction - validation_fraction - calibration_fraction, 12
            ),
            "limitation": (
                None
                if protein_cluster_map is not None
                else "exact-sequence groups only; provide --protein-clusters for homology control"
            ),
        },
        "audit": audit,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset-revision", required=True)
    parser.add_argument("--dataset-sha256", required=True)
    parser.add_argument("--max-label-span", type=float, required=True)
    parser.add_argument("--split-salt", required=True)
    parser.add_argument("--train-fraction", type=float, default=0.7)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--calibration-fraction", type=float, default=0.1)
    parser.add_argument(
        "--protein-clusters",
        type=Path,
        default=None,
        help="optional JSON mapping sequence SHA-256 to a frozen protein cluster ID",
    )
    args = parser.parse_args(argv)
    cluster_map = json.loads(args.protein_clusters.read_text()) if args.protein_clusters else None
    manifest = prepare_phase1(
        source=args.source,
        output=args.output,
        manifest_path=args.manifest,
        dataset_revision=args.dataset_revision,
        dataset_sha256=args.dataset_sha256,
        max_label_span=args.max_label_span,
        split_salt=args.split_salt,
        train_fraction=args.train_fraction,
        validation_fraction=args.validation_fraction,
        calibration_fraction=args.calibration_fraction,
        protein_cluster_map=cluster_map,
    )
    print(args.output)
    print(args.manifest)
    print(json.dumps(manifest["audit"], sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
