"""The SMILESGNN v2 models, in the registry the service starts with.

The ChemBERTa release stays the answer to a request that names no model for hERG and Tox21: every
stored analysis and every benchmark to date was made by it, and its token-level explainer is the only
one the product has. ClinTox had no served model (the v1 checkpoint is blocked on a tokenizer nobody
can identify), so the delivery's best ClinTox network is its default. Everything else is a model a
request can name.
"""
from __future__ import annotations

import os

import pytest

pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
pytest.importorskip("sklearn")
pytest.importorskip("joblib")
pytest.importorskip("scipy")
pytest.importorskip("pandas")

from toxpred.application.predictor import ToxicityPredictor  # noqa: E402
from toxpred.domain.endpoints import TOX21_TASKS  # noqa: E402
from toxpred.scientific.bootstrap import build_registry  # noqa: E402
from toxpred.scientific.providers.smilesgnn_hybrid import VARIANTS  # noqa: E402

from ..conftest import MODELS_ROOT  # noqa: E402

pytestmark = [
    pytest.mark.needs_artifacts,
    pytest.mark.skipif(
        not (MODELS_ROOT / "smilesgnn_v2").is_dir(), reason=f"no smilesgnn_v2 artifacts under {MODELS_ROOT}"),
]

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"


@pytest.fixture(scope="module")
def registry():
    os.environ["MODELS_ROOT"] = str(MODELS_ROOT)
    return build_registry(eager_load=True)


@pytest.fixture(scope="module")
def predictor(registry):
    return ToxicityPredictor(registry)


def test_all_ten_variants_are_registered_and_none_is_reported_unavailable(registry):
    assert set(VARIANTS) <= set(registry.describe_capabilities().get("herg", [])
                                + registry.describe_capabilities().get("tox21", [])
                                + registry.describe_capabilities().get("clintox", []))
    unavailable = {m: v for m, v in registry.unavailable().items() if m.startswith("smilesgnn-v2-")}
    assert unavailable == {}


def test_hergs_and_tox21s_default_is_still_the_chemberta_release(registry):
    assert registry.resolve(capability="herg").model_id == "herg-tox21-chemberta-v1"
    assert registry.resolve(capability="tox21").model_id == "herg-tox21-chemberta-v1"


def test_clintox_is_served_for_the_first_time_by_the_augmented_network(registry, predictor):
    assert registry.resolve(capability="clintox").model_id == "smilesgnn-v2-clintox-p1d-comp-aug"
    result = predictor.predict(ASPIRIN, ["clintox"])
    assert result.clintox.model_id == "smilesgnn-v2-clintox-p1d-comp-aug"
    assert 0.0 <= result.clintox.probability_clinical_toxicity <= 1.0
    assert result.clintox.threshold.value == pytest.approx(0.03)


def test_a_request_can_name_a_smilesgnn_model_for_one_endpoint_and_chemberta_for_the_other(predictor):
    result = predictor.predict(
        ASPIRIN, ["herg", "tox21"],
        model_selection={"herg": "smilesgnn-v2-herg-c8-gp2"})
    assert result.herg.model_id == "smilesgnn-v2-herg-c8-gp2"
    assert result.tox21.model_id == "herg-tox21-chemberta-v1"
    # each endpoint is judged by its own model's operating point
    herg_threshold = result.herg.threshold.value
    chemberta = predictor.predict(ASPIRIN, ["herg"]).herg.threshold.value
    assert herg_threshold != pytest.approx(chemberta)


def test_every_tox21_assay_of_a_smilesgnn_model_has_its_own_threshold(predictor):
    result = predictor.predict(
        ASPIRIN, ["tox21"], model_selection={"tox21": "smilesgnn-v2-tox21-rf-trcnn"})
    assert [a.task for a in result.tox21.assays] == list(TOX21_TASKS)
    assert len({a.threshold.value for a in result.tox21.assays}) > 1
    assert all(0.0 <= a.probability_activity <= 1.0 for a in result.tox21.assays)


def test_a_batch_keeps_its_order_and_reports_a_bad_molecule_in_place(predictor):
    results, errors = predictor.predict_batch(
        ["CCO", "not a smiles", ASPIRIN], ["herg"], model_selection={"herg": "smilesgnn-v2-herg-rf-c8"})
    assert [r.input_smiles for r in results] == ["CCO", ASPIRIN]
    assert [e.index for e in errors] == [1]


def test_a_smilesgnn_model_does_not_pretend_to_explain_itself(registry):
    from toxpred.application.attribution import AttributionService
    from toxpred.scientific.artifacts import ArtifactError, AttributionNotSupported

    assert not issubclass(AttributionNotSupported, ArtifactError)
    with pytest.raises(AttributionNotSupported, match="does not implement attribution"):
        AttributionService(registry).attribute(
            ASPIRIN, "herg", model_id="smilesgnn-v2-herg-c8-gp2")
