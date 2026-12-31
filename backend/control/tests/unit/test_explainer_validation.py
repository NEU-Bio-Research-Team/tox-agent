"""The explainer statement matches the benchmark it claims to copy (RETHINK §2, §4.3)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from toxagent.domain import explainer_validation as ev

REPO_ROOT = Path(__file__).resolve().parents[4]


@pytest.mark.parametrize("item", ev.MEASUREMENTS, ids=lambda item: item.source.rsplit("/", 1)[-1])
def test_each_measurement_is_the_result_file_it_names(item):
    summary = json.loads((REPO_ROOT / item.source).read_text())["summary"]
    assert (summary["model_id"], summary["endpoint"], summary["task"]) == (
        item.model_id, item.endpoint, item.task
    )
    assert summary["molecules_attempted"] == item.molecules_attempted
    assert summary["determinism_checked"] == item.determinism_checked
    assert len(summary["determinism_failures"]) == item.determinism_failures
    assert summary["spelling_checked"] == item.spelling_checked
    assert len(summary["spelling_failures"]) == item.spelling_failures
    assert summary["faithfulness_checked"] == item.faithfulness_checked
    assert summary["faithfulness_wins"] == item.faithfulness_wins
    assert summary["median_top_k_delta"] == item.median_top_k_delta
    assert summary["median_random_delta"] == item.median_random_delta


def test_every_result_file_on_disk_is_represented():
    results = sorted((REPO_ROOT / "backend/predictor/evals/xai/results").glob("*.json"))
    assert {f"backend/predictor/evals/xai/results/{p.name}" for p in results} == {
        item.source for item in ev.MEASUREMENTS
    }


def test_the_measured_targets_are_not_better_than_the_random_control():
    for item in ev.MEASUREMENTS:
        assert item.faithfulness == ev.Faithfulness.NOT_BETTER_THAN_RANDOM


@pytest.mark.parametrize(
    "method", ["grad_x_input_v2", "grad_x_input_v2+token_structure_align_v2", None],
)
def test_the_served_method_resolves_whichever_alignment_projected_it(method):
    view = ev.model_view("herg-tox21-chemberta-v1", "herg", None, method)
    assert view["faithfulness_vs_random_control"] == ev.Faithfulness.NOT_BETTER_THAN_RANDOM
    assert view["determinism"] == "passed"


@pytest.mark.parametrize(
    "target",
    [
        ("herg-tox21-chemberta-v1", "tox21", "SR-p53", "grad_x_input_v2"),
        ("herg-tox21-chemberta-v1", "herg", None, "some_future_method_v1"),
        ("some-other-model", "herg", None, "grad_x_input_v2"),
        ("some-other-model", "herg", None, "integrated_gradients_v1"),
        (None, None, None, None),
    ],
)
def test_an_unmeasured_target_says_so_rather_than_borrowing_a_measurement(target):
    view = ev.model_view(*target)
    assert view["faithfulness_vs_random_control"] == ev.Faithfulness.NOT_MEASURED
    assert "never as mechanism" in view["reading"]


def test_the_model_view_carries_no_count_a_model_could_not_cite():
    for item in ev.MEASUREMENTS:
        view = ev.model_view(item.model_id, item.endpoint, item.task, item.method)
        assert "counts" not in view
        text = json.dumps({k: v for k, v in view.items() if k != "measured_on"})
        assert not re.search(r"\d", text.replace(ev.SCHEMA_VERSION, "")), text


def test_the_ui_view_adds_the_counts_and_the_source():
    view = ev.ui_view("herg-tox21-chemberta-v1", "herg", None, "grad_x_input_v2")
    assert view["counts"]["faithfulness_wins"] == "15/34"
    assert view["source"].endswith("herg-20260909.json")


# --- Integrated Gradients, the default since 2026-12-31 ------------------------------------

STUDY = REPO_ROOT / "docs/research/explainer-token-faithfulness-2026-12-27.md"
IG = "integrated_gradients_v1"
CHEMBERTA = "herg-tox21-chemberta-v1"


def test_the_study_covers_herg_and_every_tox21_assay():
    from toxagent.predictor.contract import TOX21_TASKS

    covered = {(i.endpoint, i.task) for i in ev.TOKEN_AGREEMENTS}
    assert covered == {("herg", None), *(("tox21", task) for task in TOX21_TASKS)}


@pytest.mark.parametrize("item", ev.TOKEN_AGREEMENTS, ids=lambda i: f"{i.endpoint}-{i.task}")
def test_each_token_record_is_the_row_of_the_study_it_cites(item):
    text = (REPO_ROOT / item.source).read_text()
    interval = f"{item.difference:+.3f}"
    interval_ci = f"({item.low:+.3f} to {item.high:+.3f})"
    if item.endpoint == "herg":
        row = next(line for line in text.splitlines() if line.startswith("| hERG | 1000 |"))
        assert f"| {item.molecules} | {item.spearman_previous:+.2f} | {item.spearman_default:+.2f} |" in row
        assert interval in row and interval_ci in row
    else:
        row = next(line for line in text.splitlines()
                   if line.startswith(f"| {item.task} | {item.spearman_previous:+.2f} | {item.spearman_default:+.2f} |"))
        assert f"{interval} {interval_ci}" in row
        assert item.molecules == 499


def test_the_paired_difference_is_the_gap_the_two_spearmans_leave_and_stays_above_zero():
    for item in ev.TOKEN_AGREEMENTS:
        assert item.low > 0, "the study's rule: the lower bound of every task is above zero"
        assert item.low <= item.difference <= item.high
        assert item.difference == pytest.approx(item.spearman_default - item.spearman_previous, abs=0.012)


@pytest.mark.parametrize("method", [IG, IG + "+token_structure_align_v2"])
def test_the_default_method_resolves_to_the_token_study_whichever_alignment_projected_it(method):
    view = ev.model_view(CHEMBERTA, "tox21", "SR-p53", method)
    assert view["agreement_with_token_masking"] == ev.AGREEMENT_BETTER_THAN_PREVIOUS
    # the deletion benchmark was never run on it: that is "not measured", not "failed"
    assert view["faithfulness_vs_random_control"] == ev.Faithfulness.NOT_MEASURED
    assert view["determinism"] == "not_measured"
    assert "never as mechanism" in view["reading"]
    assert "does not show the highlights match chemistry" in view["reading"]


def test_the_default_methods_statement_carries_no_number_a_model_could_not_cite():
    for item in ev.TOKEN_AGREEMENTS:
        view = ev.model_view(item.model_id, item.endpoint, item.task, item.method)
        text = json.dumps({k: v for k, v in view.items() if k != "measured_on"})
        assert not re.search(r"\d", text.replace(ev.SCHEMA_VERSION, "")), text


def test_the_ui_view_of_the_default_method_carries_the_comparison_and_names_the_study():
    view = ev.ui_view(CHEMBERTA, "herg", None, IG)
    assert view["counts"]["paired_difference"] == pytest.approx(0.280)
    assert view["counts"]["spearman_integrated_gradients"] == pytest.approx(0.46)
    assert view["source"] == "docs/research/explainer-token-faithfulness-2026-12-27.md"


def test_the_previous_method_keeps_its_own_statement_when_it_is_asked_for_by_name():
    view = ev.model_view(CHEMBERTA, "herg", None, "grad_x_input_v2")
    assert view["faithfulness_vs_random_control"] == ev.Faithfulness.NOT_BETTER_THAN_RANDOM
    assert "agreement_with_token_masking" not in view


def test_the_served_method_is_the_one_the_predictor_names_by_default():
    assert ev.SERVED_METHOD == IG
    assert ev.DELETION_BENCHMARK_METHOD == "grad_x_input_v2"
