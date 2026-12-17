"""run_benchmark.py finds the repository by counting directories up from itself.

When the script moved from benchmarks/ to backend/predictor/evals/benchmark/
(ce49f5d) the count stayed one too high. Everything built on ROOT then pointed
at nothing, and the reproduction check against the metrics recorded in the
artifact was skipped without a message: `if recorded_path.exists()` was simply
false. This pins the one fact all of it rests on.
"""
import importlib.util
from pathlib import Path

BENCHMARK = Path(__file__).resolve().parents[2] / "evals" / "benchmark" / "run_benchmark.py"


def _load():
    spec = importlib.util.spec_from_file_location("run_benchmark_under_test", BENCHMARK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_root_is_the_repository_root():
    root = _load().ROOT
    assert (root / "backend" / "predictor" / "evals" / "benchmark" / "run_benchmark.py").is_file(), (
        f"ROOT={root} is not the repository root; every path derived from it "
        "(the artifact's recorded metrics included) would silently not exist"
    )
