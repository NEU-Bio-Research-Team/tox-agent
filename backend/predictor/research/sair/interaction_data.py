"""Freeze row membership for activity-only interaction experiments."""

from __future__ import annotations

import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd

from .dataset_io import file_sha256, stable_sample
from .features import normalize_sequence


SPLITS = ("train", "validation", "calibration", "test")
ROW_COLUMNS = (
    "activity_row_id",
    "split",
    "standardized_smiles",
    "protein_sequence",
    "protein_split_group",
    "target_id",
    "protein_family",
    "assay_context",
    "pic50_median",
)
STANDARD_RESIDUES = frozenset("ACDEFGHIKLMNPQRSTVWY")


def protein_input(sequence: str) -> str:
    """Preserve residue indices when replacing nonstandard residues."""
    return "".join(
        residue if residue in STANDARD_RESIDUES else "X" for residue in normalize_sequence(sequence)
    )


def freeze_rows(
    phase1: Path,
    manifest: Path,
    out: Path,
    *,
    train_rows: int,
    evaluation_rows: int,
    sample_seed: int = 17,
) -> dict:
    """Write selected rows without changing the frozen cluster assignment."""
    if train_rows < 0 or evaluation_rows < 0:
        raise ValueError("row limits must be nonnegative; zero means all")
    source = json.loads(manifest.read_text())
    digest = file_sha256(phase1)
    if digest != source["output"]["sha256"]:
        raise ValueError("Phase-1 checksum mismatch")
    if source["split_policy"]["strategy"] != "protein_cluster_cold_target_hash_v1":
        raise ValueError("interaction experiments require a frozen protein cluster split")
    frame = pd.read_parquet(phase1, columns=[*ROW_COLUMNS, "training_eligible"])
    frame = frame.loc[frame["training_eligible"], list(ROW_COLUMNS)]
    if frame.isna().any().any() or not np.isfinite(frame["pic50_median"]).all():
        raise ValueError("eligible rows must have complete finite inputs")
    if frame["activity_row_id"].duplicated().any() or set(frame["split"]) != set(SPLITS):
        raise ValueError("invalid activity row ID or split membership")
    for column in ("protein_split_group", "protein_sequence"):
        if frame.groupby(column, observed=True)["split"].nunique().gt(1).any():
            raise ValueError(f"{column} crosses partitions")
    sequences = frame[["protein_sequence", "split"]].drop_duplicates()
    model_sequence = sequences["protein_sequence"].map(protein_input)
    if sequences.groupby(model_sequence)["split"].nunique().gt(1).any():
        raise ValueError("normalized PSICHIC protein sequence crosses partitions")

    out.mkdir(parents=True, exist_ok=False)
    result = {
        "schema": "sair-interaction-v3-rows-v1",
        "phase1_sha256": digest,
        "sample_seed": sample_seed,
        "train_limit": train_rows,
        "evaluation_limit": evaluation_rows,
        "splits": {},
    }
    for split in SPLITS:
        part = frame.loc[frame["split"].eq(split)]
        if split == "train":
            salt = f"sair-sequence-benchmark-v1:{sample_seed}:{train_rows}"
            limit = train_rows
        else:
            salt = f"sair-sequence-evaluation-v1:{sample_seed}:{split}:{evaluation_rows}"
            limit = evaluation_rows
        selected = stable_sample(part, limit=limit, salt=salt)
        path = out / f"{split}.parquet"
        selected.to_parquet(path, index=False)
        result["splits"][split] = {
            "rows": len(selected),
            "source_rows": len(part),
            "sha256": file_sha256(path),
        }
    (out / "rows.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def read_rows(root: Path, split: str) -> pd.DataFrame:
    manifest = json.loads((root / "rows.json").read_text())
    path = root / f"{split}.parquet"
    item = manifest["splits"][split]
    if file_sha256(path) != item["sha256"]:
        raise ValueError(f"{split} row manifest checksum mismatch")
    rows = pd.read_parquet(path)
    if (
        len(rows) != item["rows"]
        or not rows["split"].eq(split).all()
        or rows["activity_row_id"].duplicated().any()
    ):
        raise ValueError(f"invalid frozen rows for {split}")
    return rows


def curate_assay_rows(phase1: Path, source_rows: Path, out: Path, *, max_span: float) -> dict:
    """Refill a fixed-size train sample after stricter within-assay label QC."""
    if not np.isfinite(max_span) or max_span < 0:
        raise ValueError("maximum span must be finite and nonnegative")
    manifest = json.loads((source_rows / "rows.json").read_text())
    if file_sha256(phase1) != manifest["phase1_sha256"]:
        raise ValueError("Phase-1 checksum mismatch")
    original = read_rows(source_rows, "train")
    if "curation" in manifest:
        raise ValueError("curation requires the original frozen rows")
    eligible = pd.read_parquet(
        phase1,
        columns=[*ROW_COLUMNS, "pic50_span"],
        filters=[("training_eligible", "=", True), ("split", "=", "train")],
    )
    span = eligible.pop("pic50_span")
    if not np.isfinite(span).all() or span.lt(0).any():
        raise ValueError("eligible training rows must have finite nonnegative assay spans")
    strict = eligible.loc[span.le(max_span)]
    n, seed, limit = len(original), manifest["sample_seed"], manifest["train_limit"]
    if len(strict) < n:
        raise ValueError("curated pool is too small for a matched-size comparison")
    salt = f"sair-sequence-benchmark-v1:{seed}:{limit}"
    selected = stable_sample(strict, limit=n, salt=salt)
    for split in SPLITS[1:]:
        read_rows(source_rows, split)
    out.mkdir(parents=True, exist_ok=False)
    selected.to_parquet(out / "train.parquet", index=False)
    for split in SPLITS[1:]:
        copyfile(source_rows / f"{split}.parquet", out / f"{split}.parquet")
    manifest["splits"]["train"] = {
        "rows": n,
        "source_rows": len(strict),
        "sha256": file_sha256(out / "train.parquet"),
    }
    rejected = eligible.loc[span.gt(max_span)]
    manifest["curation"] = {
        "policy": "within_entry_source_assay_pic50_span",
        "max_pic50_span": max_span,
        "parent_rows_sha256": file_sha256(source_rows / "rows.json"),
        "eligible_before": len(eligible),
        "excluded_from_pool": len(rejected),
        "train_rows_replaced": n
        - int(selected["activity_row_id"].isin(original["activity_row_id"]).sum()),
        "excluded_by_assay": rejected["assay_context"].value_counts().to_dict(),
        "train_before_by_assay": original["assay_context"].value_counts().to_dict(),
        "train_after_by_assay": selected["assay_context"].value_counts().to_dict(),
        "excluded_by_family": rejected["protein_family"].value_counts().to_dict(),
        "excluded_by_target": rejected["target_id"].value_counts().to_dict(),
        "train_before_by_family": original["protein_family"].value_counts().to_dict(),
        "train_after_by_family": selected["protein_family"].value_counts().to_dict(),
    }
    (out / "rows.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
