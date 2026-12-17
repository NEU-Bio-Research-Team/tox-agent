"""`--require-reproduction` must fail for every way the check can fail to hold.

The reproduction check recomputes the metrics the artifact reported at training
time. It was skipped silently for three months (see test_run_benchmark_root.py)
and, once running, still only printed PASS or FAIL: the process returned 0
either way, so a CI step could not tell. These pin the reasons it must now fail.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import pytest

BENCHMARK = Path(__file__).resolve().parents[2] / "evals" / "benchmark" / "run_benchmark.py"


def _load():
    spec = importlib.util.spec_from_file_location("run_benchmark_gate_under_test", BENCHMARK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _check(metric: str, within: bool = True) -> dict:
    return {"metric": metric, "recorded": 0.8, "recomputed": 0.8, "abs_delta": 0.0,
            "within_tolerance": within}


def _reproduction(*checks: dict, reference: dict | None = ...) -> dict:
    """A reproduction record; the reference file verified clean unless said otherwise."""
    ok = {"sha256": "a" * 64, "pinned_sha256": "a" * 64, "problems": []}
    return {"source": "x", "tolerance": 5e-3, "passed": None, "checks": list(checks),
            **({"reference": ok} if reference is ... else
               {} if reference is None else {"reference": reference})}


def test_a_check_that_did_not_run_does_not_hold():
    failures = _load().reproduction_failures(None)
    assert len(failures) == 1 and "did not run" in failures[0]


def test_every_required_metric_matching_holds():
    module = _load()
    complete = _reproduction(*(_check(m) for m in module.REQUIRED_REPRODUCTION_METRICS))
    assert module.reproduction_failures(complete) == []


def test_comparing_fewer_metrics_than_required_does_not_hold():
    """An endpoint that is not served, or a key absent from the reference file,
    shrinks the comparison. A smaller check that passes is not a pass."""
    module = _load()
    shrunk = _reproduction(_check("herg.auc_roc"), _check("herg.pr_auc"))
    (failure,) = module.reproduction_failures(shrunk)
    assert failure == "not compared: tox21.macro_auc_roc"


def test_a_macro_over_fewer_assays_does_not_hold_even_inside_the_tolerance():
    """Dropping one of twelve assays moved the macro AUROC by 0.0007, far inside
    the 0.005 tolerance. The measurement was not the same one."""
    module = _load()
    reproduction = _reproduction(*(_check(m) for m in module.REQUIRED_REPRODUCTION_METRICS))
    reproduction["tox21_tasks"] = {"scored": 11, "expected": 12}
    (failure,) = module.reproduction_failures(reproduction)
    assert failure == "tox21 scored 11 of 12 assays"


def test_a_metric_outside_tolerance_does_not_hold():
    module = _load()
    drifted = _reproduction(
        _check("herg.auc_roc"), _check("herg.pr_auc", within=False), _check("tox21.macro_auc_roc"),
    )
    (failure,) = module.reproduction_failures(drifted)
    assert "herg.pr_auc" in failure and "tolerance" in failure


def test_an_empty_comparison_does_not_hold():
    """`passed` is None when nothing was compared; that must not read as success."""
    module = _load()
    (failure,) = module.reproduction_failures(_reproduction())
    assert failure.startswith("not compared:") and "herg.auc_roc" in failure


# --- the reference metrics file is pinned and verified (H2) -----------------------------

MANIFESTS = BENCHMARK.parent / "manifests"
GOOD = {"test": {"herg": {"auc_roc": 0.84, "pr_auc": 0.82}, "tox21": {"macro_auc_roc": 0.76}}}


def _reference(tmp_path, content=None, *, pin_over=None, write=True):
    """A reference file and a pin for it; returns (inspect_reference's answer, path)."""
    raw = json.dumps(GOOD if content is None else content).encode() \
        if not isinstance(content, bytes) else content
    path = tmp_path / "metrics.json"
    if write:
        path.write_bytes(raw)
    pin = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw),
           "required_numbers": ["test.herg.auc_roc", "test.herg.pr_auc",
                                "test.tox21.macro_auc_roc"], **(pin_over or {})}
    pin_path = tmp_path / "pin.json"
    pin_path.write_text(json.dumps(pin))
    return _load().inspect_reference(path, pin_path)


def test_a_reference_that_matches_its_pin_is_used(tmp_path):
    answer = _reference(tmp_path)
    assert answer["problems"] == [] and answer["recorded"] == GOOD["test"]


def test_a_reference_that_is_not_the_pinned_bytes_is_refused_and_its_numbers_unused(tmp_path):
    answer = _reference(tmp_path, pin_over={"sha256": "0" * 64})
    assert any("is not the pinned" in p for p in answer["problems"])
    assert answer["recorded"] is None  # a file that does not match its pin cannot pass a check


def test_a_reference_of_the_wrong_size_is_refused(tmp_path):
    answer = _reference(tmp_path, pin_over={"bytes": 1})
    assert any("not the pinned 1" in p for p in answer["problems"])


def test_a_missing_reference_is_a_problem_not_an_exception(tmp_path):
    answer = _reference(tmp_path, write=False)
    assert any("cannot read" in p for p in answer["problems"]) and answer["recorded"] is None


def test_a_reference_that_is_not_json_is_refused(tmp_path):
    answer = _reference(tmp_path, b"{not json")
    assert "not valid JSON" in answer["problems"] and answer["recorded"] is None


@pytest.mark.parametrize("content", [
    {"test": {"herg": {"auc_roc": 0.84}, "tox21": {"macro_auc_roc": 0.76}}},
    {"test": {"herg": {"auc_roc": "0.84", "pr_auc": 0.8}, "tox21": {"macro_auc_roc": 0.76}}},
    {"test": {"herg": {"auc_roc": True, "pr_auc": 0.8}, "tox21": {"macro_auc_roc": 0.76}}},
    {"test": {}},
    [],
])
def test_a_reference_missing_a_required_number_is_refused(tmp_path, content):
    answer = _reference(tmp_path, content)
    assert any(p.startswith("no number at") for p in answer["problems"]), answer
    assert answer["recorded"] is None


@pytest.mark.parametrize("pin", [
    None, "not json", "{}", '{"sha256": "xyz", "required_numbers": []}',
    # a size that is not a number must be a named problem, not an exception
    '{"sha256": "' + "a" * 64 + '", "required_numbers": [], "bytes": "abc"}',
])
def test_a_missing_or_malformed_pin_fails_closed(tmp_path, pin):
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(GOOD))
    pin_path = tmp_path / "pin.json"
    if pin is not None:
        pin_path.write_text(pin)
    answer = _load().inspect_reference(path, pin_path)
    assert answer["problems"] and "pin" in answer["problems"][0] and answer["recorded"] is None


def test_a_required_reproduction_that_never_checked_its_reference_does_not_hold():
    module = _load()
    unchecked = _reproduction(*(_check(m) for m in module.REQUIRED_REPRODUCTION_METRICS),
                              reference=None)
    (failure,) = module.reproduction_failures(unchecked)
    assert "was not checked against its pinned digest" in failure


def test_a_reference_problem_fails_a_required_reproduction_even_when_every_number_matches():
    module = _load()
    reference = {"sha256": "b" * 64, "pinned_sha256": "a" * 64,
                 "problems": ["sha256 bbbbbbbbbbbb... is not the pinned aaaaaaaaaaaa..."]}
    corrupt = _reproduction(*(_check(m) for m in module.REQUIRED_REPRODUCTION_METRICS),
                            reference=reference)
    (failure,) = module.reproduction_failures(corrupt)
    assert failure.startswith("reference metrics: sha256 ")


def test_the_committed_pin_is_well_formed_and_agrees_with_the_baseline_manifest():
    """Offline, so CI can run it: the pin and the baseline captured with the model cannot drift."""
    pin = json.loads((MANIFESTS / "reference-metrics-v1.json").read_text())
    assert len(pin["sha256"]) == 64 and int(pin["sha256"], 16) >= 0 and pin["bytes"] > 0
    baseline = json.loads((MANIFESTS / "baseline-e6882b2.json").read_text())
    recorded = baseline["artifacts"]["herg-tox21-chemberta"]["files"][
        "pretrained_2head_herg_tox21_metrics.json"]
    assert (pin["sha256"], pin["bytes"]) == (recorded["sha256"], recorded["bytes"])
    assert pin["path"].endswith("pretrained_2head_herg_tox21_metrics.json")


def test_the_real_file_where_it_exists_matches_the_committed_pin():
    """Where the artifact is present (a developer machine, the scientific job), the actual
    file is the pinned one. Where it is not, the scientific job fails elsewhere, loudly."""
    root = Path(os.environ["MODELS_ROOT"]) if os.environ.get("MODELS_ROOT") \
        else BENCHMARK.parents[4] / ".data" / "models"
    pin = json.loads((MANIFESTS / "reference-metrics-v1.json").read_text())
    path = root / pin["path"]
    if not path.exists():
        pytest.skip(f"artifact not present at {root}; the scientific job provisions it")
    assert _load().inspect_reference(path)["problems"] == []
