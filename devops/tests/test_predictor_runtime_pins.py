"""The predictor's torch version is declared three times; they must agree.

`backend/predictor/pyproject.toml` declares it, `deploy/Dockerfile` installs
it, and `research/constraints/py310.txt` is what the scientific-regression job
installs under. When d8622b3 moved the first two to 2.6.0 and left the third at
2.11.0, pip could not resolve the install, and the weekly golden-parity job
failed before running a single test. That went unseen for weeks because nothing
tied the three together, and a job that cannot install verifies nothing.

This reads the three and compares them. It does not say which version is right:
that is a question about the model artifacts, answered by running the golden
suite under the candidate (see the header of py310.txt).
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PREDICTOR = ROOT / "backend" / "predictor"
PYPROJECT = PREDICTOR / "pyproject.toml"
DOCKERFILE = PREDICTOR / "deploy" / "Dockerfile"
CONSTRAINTS = PREDICTOR / "research" / "constraints" / "py310.txt"


def _one(pattern: str, path: Path) -> str:
    found = re.findall(pattern, path.read_text(encoding="utf-8"), re.MULTILINE)
    assert len(found) == 1, f"expected exactly one torch pin in {path.relative_to(ROOT)}, found {found}"
    return found[0]


def test_the_three_torch_declarations_agree():
    declared = _one(r'^\s*"torch==([0-9][^"+\s]*)"', PYPROJECT)
    served = _one(r"\btorch==([0-9][^+\s$]*)\+\$\{TORCH_VARIANT\}", DOCKERFILE)
    regression = _one(r"^torch==([0-9][^\s#]*)\s*$", CONSTRAINTS)

    assert declared == served == regression, (
        f"torch differs: pyproject {declared}, Dockerfile {served}, "
        f"scientific-regression constraints {regression}. pip cannot satisfy two pins, "
        "and a golden-parity run under a version that is not the served one "
        "certifies something that does not ship."
    )


# --- RDKit (H10) ------------------------------------------------------------------------
#
# The frozen split is identified by molecules, and canonical SMILES can differ between RDKit
# releases (two Tox21 molecules did under 2026.9.2). The decision is one RDKit for the split,
# the scientific CI job and the served image, so the four places that name it must agree.

LOCK = PREDICTOR / "requirements.lock"
BASELINE = PREDICTOR / "evals" / "benchmark" / "manifests" / "unified-baseline-v1.json"


def _canonical(version: str) -> str:
    from packaging.version import Version

    return str(Version(version))  # RDKit prints 2025.09.6; PyPI and pip say 2025.9.6


def test_the_four_rdkit_declarations_agree():
    import json

    declared = _one(r'^\s*"rdkit==([0-9][^"\s]*)"', PYPROJECT)
    locked = _one(r"^rdkit==([0-9][^\s]*)\s*$", LOCK)
    regression = _one(r"^rdkit==([0-9][^\s#]*)\s*$", CONSTRAINTS)
    baseline = json.loads(BASELINE.read_text())["scientific_runtime"]["rdkit"]

    seen = {"pyproject": declared, "requirements.lock (the image)": locked,
            "scientific-regression constraints": regression,
            "golden baseline runtime": baseline}
    assert len({_canonical(v) for v in seen.values()}) == 1, (
        f"RDKit differs: {seen}. The split, the scientific CI job and the served image must "
        "use one RDKit, or canonical SMILES (and so the molecules a metric is computed over) "
        "can differ between what is measured and what is served."
    )
