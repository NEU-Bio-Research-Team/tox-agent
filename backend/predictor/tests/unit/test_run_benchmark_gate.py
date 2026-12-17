"""`--require-reproduction` must fail for every way the check can fail to hold.

The reproduction check recomputes the metrics the artifact reported at training
time. It was skipped silently for three months (see test_run_benchmark_root.py)
and, once running, still only printed PASS or FAIL: the process returned 0
either way, so a CI step could not tell. These pin the reasons it must now fail.
"""
import importlib.util
from pathlib import Path

BENCHMARK = Path(__file__).resolve().parents[2] / "evals" / "benchmark" / "run_benchmark.py"


def _load():
    spec = importlib.util.spec_from_file_location("run_benchmark_gate_under_test", BENCHMARK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _check(metric: str, within: bool = True) -> dict:
    return {"metric": metric, "recorded": 0.8, "recomputed": 0.8, "abs_delta": 0.0,
            "within_tolerance": within}


def _reproduction(*checks: dict) -> dict:
    return {"source": "x", "tolerance": 5e-3, "passed": None, "checks": list(checks)}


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
