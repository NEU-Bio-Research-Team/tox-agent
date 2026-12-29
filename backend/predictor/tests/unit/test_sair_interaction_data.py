"""Compatibility checks for freezing interaction benchmark rows."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PREDICTOR = Path(__file__).resolve().parents[2]
if str(PREDICTOR / "research") not in sys.path:
    sys.path.insert(0, str(PREDICTOR / "research"))

from sair.benchmark import file_sha256, stable_sample  # noqa: E402
from sair.interaction_data import SPLITS, curate_assay_rows, freeze_rows, read_rows  # noqa: E402
from sair.interaction_v3 import screening_at_budget  # noqa: E402


def test_frozen_rows_match_baseline_and_reject_mutation(tmp_path):
    rows = pd.DataFrame(
        {
            "activity_row_id": [f"{split}-{i}" for split in SPLITS for i in range(4)],
            "split": np.repeat(SPLITS, 4),
            "standardized_smiles": "CCO",
            "protein_sequence": np.repeat(["AC", "CD", "DE", "EF"], 4),
            "protein_split_group": np.repeat(["a", "b", "c", "d"], 4),
            "target_id": "target",
            "protein_family": "family",
            "assay_context": "source|assay",
            "pic50_median": 6.0,
            "training_eligible": True,
        }
    )
    source = tmp_path / "input.parquet"
    manifest = tmp_path / "manifest.json"
    out = tmp_path / "out"

    def write_source():
        rows.to_parquet(source, index=False)
        manifest.write_text(
            json.dumps(
                {
                    "output": {"sha256": file_sha256(source)},
                    "split_policy": {"strategy": "protein_cluster_cold_target_hash_v1"},
                }
            )
        )

    write_source()
    freeze_rows(source, manifest, out, train_rows=2, evaluation_rows=2)
    for split in SPLITS:
        salt = (
            "sair-sequence-benchmark-v1:17:2"
            if split == "train"
            else f"sair-sequence-evaluation-v1:17:{split}:2"
        )
        expected = stable_sample(rows.loc[rows["split"].eq(split)], limit=2, salt=salt)
        assert (
            read_rows(out, split)["activity_row_id"].tolist()
            == expected["activity_row_id"].tolist()
        )
    (out / "test.parquet").write_bytes(b"modified")
    with pytest.raises(ValueError, match="checksum"):
        read_rows(out, "test")
    rows.loc[rows["split"].eq("test"), "protein_split_group"] = "a"
    write_source()
    with pytest.raises(ValueError, match="crosses partitions"):
        freeze_rows(source, manifest, tmp_path / "bad", train_rows=2, evaluation_rows=2)
    rows.loc[rows["split"].eq("test"), "protein_split_group"] = "d"
    rows.loc[rows["split"].eq("train"), "protein_sequence"] = "AB"
    rows.loc[rows["split"].eq("test"), "protein_sequence"] = "AZ"
    write_source()
    with pytest.raises(ValueError, match="normalized PSICHIC protein sequence"):
        freeze_rows(source, manifest, tmp_path / "normalized", train_rows=2, evaluation_rows=2)


def test_assay_curation_refills_train_and_preserves_every_heldout_file(tmp_path):
    rows = pd.DataFrame(
        {
            "activity_row_id": [f"{split}-{i}" for split in SPLITS for i in range(4)],
            "split": np.repeat(SPLITS, 4),
            "standardized_smiles": "CCO",
            "protein_sequence": np.repeat(["AC", "CD", "DE", "EF"], 4),
            "protein_split_group": np.repeat(["a", "b", "c", "d"], 4),
            "target_id": "target",
            "protein_family": "family",
            "assay_context": "source|assay",
            "pic50_median": 6.0,
            "pic50_span": 0.0,
            "training_eligible": True,
        }
    )
    sample = stable_sample(
        rows.loc[rows["split"].eq("train")], limit=2, salt="sair-sequence-benchmark-v1:17:2"
    )
    rows.loc[sample.index[0], "pic50_span"] = 0.9
    rows.loc[rows["split"].eq("test"), "pic50_span"] = 0.9
    phase1, manifest = tmp_path / "source.parquet", tmp_path / "manifest.json"
    rows.to_parquet(phase1, index=False)
    manifest.write_text(
        json.dumps(
            {
                "output": {"sha256": file_sha256(phase1)},
                "split_policy": {"strategy": "protein_cluster_cold_target_hash_v1"},
            }
        )
    )
    original, curated = tmp_path / "original", tmp_path / "curated"
    frozen = freeze_rows(phase1, manifest, original, train_rows=2, evaluation_rows=0)
    result = curate_assay_rows(phase1, original, curated, max_span=0.5)
    assert result["curation"]["train_rows_replaced"] == 1
    assert result["curation"]["excluded_by_assay"] == {"source|assay": 1}
    assert len(read_rows(curated, "train")) == 2
    assert sample.iloc[0]["activity_row_id"] not in set(read_rows(curated, "train").activity_row_id)
    for split in SPLITS[1:]:
        assert result["splits"][split] == frozen["splits"][split]
        assert read_rows(original, split).equals(read_rows(curated, split))


def test_screening_budget_uses_stable_id_ties():
    rows = pd.DataFrame({"activity_row_id": ["b", "a", "c"], "pic50_median": [5, 8, 7]})
    result = screening_at_budget(rows, np.array([2.0, 2.0, 1.0]), 0.5)
    assert result["selected"] == 1
    assert result["recall"] == 0.5
    assert result["precision"] == 1.0
