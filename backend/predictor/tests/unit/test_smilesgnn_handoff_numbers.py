"""The 2026-12-29 SMILESGNN handoff: the report's figures are the committed tables' figures.

`docs/results/smilesgnn-v7-rescue-and-master-ranking-2026-12-29.md` quotes numbers it did not compute.
A table edited later, or a number mistyped in the report, would put two answers into the repository;
this fails when they differ at four decimals. It also keeps the studies directory to what Git is for:
code, documents and small tables, with the data indexed (size, SHA-256, store path) rather than stored.
"""
from __future__ import annotations

import csv
import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
STUDIES = ROOT / "backend/predictor/research/studies"
REPORT = ROOT / "docs/results/smilesgnn-v7-rescue-and-master-ranking-2026-12-29.md"
RESCUE = STUDIES / "smilesgnn-v7/runs/rescue_cv_2026-12-29"
MASTER = STUDIES / "master-discrimination-2026-12-29"
INDEX = STUDIES / "smilesgnn-handoff-2026-12-29/left_out_of_git.json"


def table(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


@pytest.fixture(scope="module")
def report() -> str:
    return REPORT.read_text()


def quoted(report: str, value: float, signed: bool = False) -> None:
    text = f"{value:+.4f}" if signed else f"{value:.4f}"
    assert text in report, f"the report no longer quotes {text}"


def cv(dataset: str, model: str) -> float:
    rows = [r for r in table(RESCUE / "cv_mean.csv") if (r["dataset"], r["model"]) == (dataset, model)]
    assert len(rows) == 1, (dataset, model)
    return float(rows[0]["auroc"])


@pytest.mark.parametrize("dataset, model, expected", [
    ("herg", "RF", 0.8395), ("herg", "P1d", 0.8296), ("herg", "P1b", 0.8338),
    ("herg", "P1b-16epochs", 0.8396), ("herg", "RF+P1b-16epochs", 0.8531),
    ("tox21", "RF", 0.7821), ("tox21", "P1d", 0.7611), ("tox21", "P1b", 0.7767),
    ("tox21", "P1b-balanced", 0.7865), ("tox21", "RF+P1b-balanced", 0.8057),
])
def test_the_cv_means_are_the_tables(report, dataset, model, expected):
    assert round(cv(dataset, model), 4) == expected
    quoted(report, expected)


@pytest.mark.parametrize("dataset, a, b, delta, lo, hi, wins, folds", [
    ("herg", "P1b-16epochs", "RF", 0.0001, -0.0092, 0.0103, 3, 5),
    ("herg", "RF+P1b-16epochs", "RF", 0.0136, 0.0076, 0.0202, 5, 5),
    ("herg", "P1d", "RF", -0.0100, -0.0202, 0.0005, 1, 5),
    ("tox21", "P1b-balanced", "RF", 0.0044, -0.0176, 0.0378, 1, 3),
    ("tox21", "RF+P1b-balanced", "RF", 0.0236, 0.0055, 0.0473, 3, 3),
])
def test_the_paired_differences_are_the_tables(report, dataset, a, b, delta, lo, hi, wins, folds):
    rows = [r for r in table(RESCUE / "paired_scaffold.csv") if (r["dataset"], r["a"], r["b"]) == (dataset, a, b)]
    assert len(rows) == 1
    row = rows[0]
    assert (round(float(row["delta"]), 4), round(float(row["lo"]), 4), round(float(row["hi"]), 4)) == (delta, lo, hi)
    assert (int(row["wins"]), int(row["folds"])) == (wins, folds)
    assert f"{delta:+.4f}" in report and f"{lo:+.4f} to {hi:+.4f}" in report


def test_p1d_tuned_is_the_plus_0_0024_the_readme_quotes(report):
    """The README's example "P1d versus RF on hERG, +0.0024" is the tuned variant, not the grid's P1d."""
    rows = [r for r in table(RESCUE / "context_cv/paired_scaffold.csv")
            if (r["dataset"], r["a"], r["b"]) == ("herg", "P1d tuned", "RF")]
    assert round(float(rows[0]["delta"]), 4) == 0.0024
    assert round(float(rows[0]["lo"]), 4) < 0 < round(float(rows[0]["hi"]), 4)
    assert "+0.0024" in report and "P1d tuned vs RF" in report


@pytest.mark.parametrize("partition, dataset, model, expected", [
    ("alternate", "herg", "RF", 0.8375), ("alternate", "herg", "P1b", 0.8370), ("alternate", "herg", "P1d", 0.8382),
    ("alternate", "herg", "P1b + P1d", 0.8437), ("alternate", "tox21", "RF", 0.7455),
    ("alternate", "tox21", "P1b", 0.7658), ("alternate", "tox21", "Shared pooling query", 0.7691),
    ("alternate", "tox21", "Task readout atoms", 0.7707),
    ("alternate", "tox21", "Task readout CNN", 0.7688),
    ("original", "herg", "P1d", 0.8419), ("original", "herg", "P1b", 0.8396),
])
def test_the_second_partition_scores_are_the_tables(report, partition, dataset, model, expected):
    path = RESCUE / "context_cv/followup/repartition_cv/comparison_across_partitions.csv"
    rows = [r for r in table(path) if (r["partition"], r["dataset"], r["model"]) == (partition, dataset, model)]
    assert round(float(rows[0]["auroc"]), 4) == expected
    quoted(report, expected)


@pytest.mark.parametrize("cohort_prefix, split, leader, expected, ranked", [
    ("herg_frozen_test", "test", "v5_herg / S_b1", 0.8951, "139"),
    ("herg_frozen_validation", "validation", "v6 Aug", 0.8690, "128"),
    ("herg_external_chembl37", "external", "v4f_herg / S_bn1", 0.6996, "44"),
    ("tox21_frozen_test", "test", "v5 improved base + level 2", 0.7954, "139"),
    ("tox21_frozen_validation", "validation", "v5_tox21 / S_b1", 0.8280, "126"),
    ("clintox_cts5_pooled_test", "test", "v5 CTS5 / RF MACCS", 0.8070, "112"),
    ("herg_train_scaffold_cv_original", "CV holdout", "v7 RF+P1b-16epochs", 0.8531, "38"),
    ("tox21_train_scaffold_cv_original", "CV holdout", "v7 RF+P1b-balanced", 0.8057, "44"),
    ("herg_train_scaffold_cv_repartition", "CV holdout", "v7 P1b + P1d (tuned, 6 models)", 0.8437, "4"),
    ("tox21_train_scaffold_cv_repartition", "CV holdout", "v7 Task readout atoms", 0.7707, "5"),
])
def test_the_cohort_leaders_are_the_leaderboard(report, cohort_prefix, split, leader, expected, ranked):
    rows = [r for r in table(MASTER / "leaderboard.csv")
            if r["cohort"].startswith(cohort_prefix) and r["metric"] == "AUROC"]
    assert len(rows) == 1, cohort_prefix
    row = rows[0]
    assert (row["split"], row["model"], row["n_models_ranked"]) == (split, leader, ranked)
    assert round(float(row["score"]), 4) == expected
    quoted(report, expected)


def test_the_served_models_rows_are_the_master_table(report):
    rows = {(r["cohort"], r["model"]): r for r in table(MASTER / "master_discrimination.csv")}
    herg, tox21 = rows[("herg_frozen_test", "ChemBERTa-v1")], rows[("tox21_frozen_test", "ChemBERTa-v1")]
    assert (round(float(herg["auroc"]), 4), herg["auroc_rank"], herg["auroc_ranked_n"]) == (0.8372, "114", "139")
    assert (round(float(tox21["auroc"]), 4), tox21["auroc_rank"], tox21["auroc_ranked_n"]) == (0.7594, "40", "139")
    for needle in ("0.8372", "0.7594", "114 of 139", "40 of 139"):
        assert needle in report


def test_the_master_build_summary_is_what_the_report_says(report):
    summary = json.loads((MASTER / "build_summary.json").read_text())
    assert (summary["master"], summary["cohorts"], summary["runs"], summary["checks"]) == (779, 10, 3879, 0)
    assert (summary["checkpoints_local"], summary["checkpoints_registry_only"]) == (235, 27)
    for needle in ("779 master rows", "3,879 runs", "235 local checkpoints", "27 recorded only in the registry"):
        assert needle in report


def test_the_report_names_its_package_by_hash(report):
    assert re.search(r"SHA-256 `[0-9a-f]{64}`", report)


def test_the_studies_directory_holds_no_data():
    """Data and checkpoints stay in the research store; Git has code, documents and small tables."""
    # What Git holds, not what happens to sit in a checkout: the working tree of the local main also keeps the
    # study data beside the code (gitignored or untracked), which is the point of keeping it there.
    heavy = {".npz", ".npy", ".pt", ".pth", ".zip", ".xlsx", ".smi", ".jsonl", ".pkl"}
    listed = subprocess.run(["git", "ls-files", "-z", "--", str(STUDIES)], cwd=ROOT, capture_output=True,
                            check=True).stdout.decode().split("\0")
    held = [ROOT / name for name in listed if name]
    assert held, "git ls-files found nothing under the studies directory"
    offenders = [str(p.relative_to(ROOT)) for p in held
                 if p.is_file() and (p.suffix in heavy or p.stat().st_size > 1_000_000)]
    assert offenders == []


def test_everything_kept_out_of_git_is_indexed_with_a_hash_and_a_place():
    entries = json.loads(INDEX.read_text())
    assert len(entries) > 200
    for entry in entries:
        assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]), entry["path"]
        assert entry["store_path"].startswith("~/.local/share/tox-agent/"), entry["path"]
        assert entry["why_not_in_git"] and entry["bytes"] >= 0
