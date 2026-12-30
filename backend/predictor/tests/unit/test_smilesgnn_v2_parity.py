"""The SMILESGNN v2 models answer what the delivery says they answer.

``tests/fixtures/smilesgnn_v2_golden.json`` is the delivery's own ``serve/golden.json``: for each
endpoint and model, the score, the Platt probability and the label of twelve fixed molecules,
written by the service the delivery was validated with. These tests run the same molecules through
the provider in this repository (the arithmetic is re-implemented here so that only the parts a model
needs are loaded) and through the whole predictor, and require the same probabilities (to 2e-3, the
delivery's own tolerance) and the same labels.

They need the weights and torch_geometric, scikit-learn, scipy and joblib; where those are absent
they are skipped, named, as the other artifact tests are.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
pytest.importorskip("sklearn")
pytest.importorskip("joblib")
pytest.importorskip("scipy")
pytest.importorskip("pandas")

from toxpred.domain.endpoints import TOX21_TASKS  # noqa: E402
from toxpred.scientific.artifacts import load_manifest  # noqa: E402
from toxpred.scientific.bootstrap import DEFAULT_MANIFEST  # noqa: E402
from toxpred.scientific.providers.smilesgnn_hybrid import VARIANTS, factory  # noqa: E402

from ..conftest import MODELS_ROOT  # noqa: E402

pytestmark = [
    pytest.mark.needs_artifacts,
    pytest.mark.skipif(
        not (MODELS_ROOT / "smilesgnn_v2").is_dir(), reason=f"no smilesgnn_v2 artifacts under {MODELS_ROOT}"),
]

GOLDEN = json.loads((Path(__file__).resolve().parents[1] / "fixtures" / "smilesgnn_v2_golden.json").read_text())
#: The twelve molecules of the delivery's ``serve/selftest.py``; the last is not a SMILES.
SMILES = ['CCO', 'c1ccccc1O', 'CC(=O)Oc1ccccc1C(=O)O', 'CN1CCC[C@H]1c1cccnc1', 'CC(C)Cc1ccc(cc1)C(C)C(=O)O',
          'CN(C)CCCN1c2ccccc2CCc2ccccc21', 'O=C(O)c1ccccc1O', 'CC(=O)Nc1ccc(O)cc1',
          'Clc1ccc(cc1)C(c1ccc(Cl)cc1)C(Cl)(Cl)Cl', 'CC(=O)Oc1ccccc1C(=O)O.[Na+]', 'C1CCCCC1N', 'not a smiles']
VALID = [i for i, s in enumerate(SMILES) if s != "not a smiles"]


@pytest.fixture(scope="module")
def specs():
    os.environ.setdefault("MODELS_ROOT", str(MODELS_ROOT))
    return load_manifest(DEFAULT_MANIFEST, MODELS_ROOT)


def _golden_for(model_id):
    variant = VARIANTS[model_id]
    return GOLDEN[f"{variant.endpoint}|{variant.name}"]


@pytest.mark.parametrize("model_id", sorted(VARIANTS))
def test_every_served_variant_reproduces_the_deliverys_golden_file(model_id, specs):
    spec = specs[model_id]
    spec.verify()
    provider = factory(spec)
    provider.load()
    variant = VARIANTS[model_id]
    rows = provider.predict([SMILES[i] for i in VALID])
    golden = _golden_for(model_id)
    for row, index in zip(rows, VALID):
        expected = golden[index]
        if variant.endpoint == "tox21":
            assert row.model_id == model_id
            thresholds = provider.artifact_tox21_thresholds
            for task in TOX21_TASKS:
                want = expected[task]
                got = row.tox21_probability_activity[task]
                assert got == pytest.approx(want["probability"], abs=2e-3), (SMILES[index], task)
                assert int(got >= thresholds[task]) == want["label"], (SMILES[index], task)
        else:
            got = (row.herg_probability_blocker if variant.endpoint == "herg"
                   else row.clintox_probability_toxicity)
            assert got == pytest.approx(expected["probability"], abs=2e-3), SMILES[index]
            threshold = (provider.artifact_herg_threshold if variant.endpoint == "herg"
                         else spec.declared_thresholds["clintox"])
            assert int(got >= threshold) == expected["label"], SMILES[index]


def test_a_clintox_input_is_standardised_by_the_provider_not_the_caller(specs):
    """The same molecule written two ways must score the same: raw strings are meaningless to these models."""
    spec = specs["smilesgnn-v2-clintox-p1d-comp-aug"]
    provider = factory(spec)
    provider.load()
    plain, salt = provider.predict(["CC(=O)Oc1ccccc1C(=O)O", "CC(=O)Oc1ccccc1C(=O)O.[Na+]"])
    assert plain.clintox_probability_toxicity == pytest.approx(salt.clintox_probability_toxicity, abs=1e-9)
