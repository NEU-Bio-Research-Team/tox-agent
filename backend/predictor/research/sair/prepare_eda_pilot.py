"""Build a memory-safe, non-promotional SAIR pilot from the raw parquet."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .dataset_io import file_sha256
from .prepare_phase1 import (
    PHASE1_COLUMNS,
    aggregate_pairs,
    validate_cold_target_split,
)


def balanced_row_group_sample(
    path: Path,
    *,
    rows: int,
    seed: int,
) -> pd.DataFrame:
    """Scan every row group while retaining only a bounded deterministic sample."""
    if rows <= 0:
        raise ValueError("rows must be positive")
    parquet = pq.ParquetFile(path)
    per_group = max(1, math.ceil(rows / parquet.metadata.num_row_groups))
    chunks: list[pd.DataFrame] = []
    for row_group in range(parquet.metadata.num_row_groups):
        rng = np.random.default_rng(seed + row_group)
        group_rows = parquet.metadata.row_group(row_group).num_rows
        sampled_batches: list[pd.DataFrame] = []
        for batch in parquet.iter_batches(
            row_groups=[row_group],
            columns=list(PHASE1_COLUMNS),
            batch_size=65_536,
        ):
            quota = min(len(batch), max(1, round(per_group * len(batch) / group_rows)))
            indices = np.sort(rng.choice(len(batch), size=quota, replace=False))
            sampled_batches.append(batch.take(indices).to_pandas())
        if sampled_batches:
            sampled = pd.concat(sampled_batches, ignore_index=True)
            chunks.append(
                sampled.sample(
                    min(per_group, len(sampled)),
                    random_state=seed + row_group,
                )
            )
    return (
        pd.concat(chunks, ignore_index=True)
        .sample(frac=1, random_state=seed)
        .head(rows)
        .reset_index(drop=True)
    )


def prepare_eda_pilot(
    *,
    source: Path,
    output: Path,
    manifest_path: Path,
    sample_rows: int = 90_000,
    seed: int = 17,
    max_label_span: float = 2.0,
) -> dict[str, object]:
    raw_sample = balanced_row_group_sample(source, rows=sample_rows, seed=seed)
    pairs, measurements = aggregate_pairs(
        raw_sample,
        max_label_span=max_label_span,
        split_salt="toxagent-sair-eda-pilot-v1",
        train_fraction=0.7,
        validation_fraction=0.1,
        calibration_fraction=0.1,
    )
    audit = validate_cold_target_split(pairs)
    output.parent.mkdir(parents=True, exist_ok=True)
    pairs.to_parquet(output, index=False, compression="zstd")
    manifest: dict[str, object] = {
        "manifest_version": "toxagent-sair-eda-pilot-v1",
        "non_promotional": True,
        "source": {
            "path": str(source),
            "sha256": file_sha256(source),
            "raw_rows": int(pq.ParquetFile(source).metadata.num_rows),
        },
        "sample_policy": {
            "strategy": "balanced_row_group_batch_sample",
            "requested_rows": sample_rows,
            "observed_rows": len(raw_sample),
            "seed": seed,
        },
        "aggregation": {
            "unit": "entry_id+source+assay",
            "label": "pic50_median",
            "max_label_span": max_label_span,
            "deduplicated_measurements": int(len(measurements)),
        },
        "split_policy": {
            "strategy": "eda_sample_exact_sequence_cold_target_v1",
            "salt": "toxagent-sair-eda-pilot-v1",
            "train_fraction": 0.7,
            "validation_fraction": 0.1,
            "calibration_fraction": 0.1,
            "test_fraction": 0.1,
            "protein_group_crossings": 0,
            "note": "Non-promotional pilot; not the frozen MMseqs cluster-v2 split.",
        },
        "audit": audit,
        "output": {
            "path": str(output),
            "rows": int(len(pairs)),
            "sha256": file_sha256(output),
        },
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--sample-rows", type=int, default=90_000)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-label-span", type=float, default=2.0)
    args = parser.parse_args(argv)
    manifest = prepare_eda_pilot(
        source=args.source,
        output=args.output,
        manifest_path=args.manifest,
        sample_rows=args.sample_rows,
        seed=args.seed,
        max_label_span=args.max_label_span,
    )
    print(json.dumps(manifest["audit"], indent=2, sort_keys=True))
    print(args.manifest)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
