"""A model may serve one endpoint, and each endpoint's operating point is its own model's.

The dual-head ChemBERTa models answer hERG and Tox21 together, so the predictor took both
operating points from whichever of the two providers it found first. A model that serves
one endpoint (the SMILESGNN releases do) makes that wrong: a Tox21 answer from one model
must not be labelled with the hERG-model's idea of a Tox21 threshold, and the other way
round. Each endpoint's threshold is the threshold of the model that answered it.
"""
from __future__ import annotations

import pytest

from toxpred.application.predictor import ToxicityPredictor
from toxpred.domain.endpoints import TOX21_TASKS, Endpoint
from toxpred.scientific.artifacts import ArtifactError
from toxpred.scientific.providers.contracts import (
    ClinToxRawOutput,
    HergRawOutput,
    HergTox21RawOutput,
    Tox21RawOutput,
    TokenizationProvenance,
)

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"


class _Spec:
    def __init__(self, model_id, default_for=(), declared=None):
        self.model_id = model_id
        self.default_for = frozenset(default_for)
        self.declared_thresholds = declared or {}
        self.files = ()
        self.feature_schema_version = "test"
        self.base_model = {}


class _Provider:
    def __init__(self, model_id, capabilities, rows, *, herg=None, tox21=None):
        self.model_id = model_id
        self.capabilities = frozenset(capabilities)
        self._rows = rows
        if herg is not None:
            self.artifact_herg_threshold = herg
        if tox21 is not None:
            self.artifact_tox21_thresholds = tox21

    def predict(self, smiles):
        return [self._rows(s) for s in smiles]


class _Registry:
    """The part of ModelRegistry that ToxicityPredictor reads."""

    def __init__(self, *providers, defaults):
        self._providers = {p.model_id: p for p in providers}
        self._defaults = defaults

    def describe_capabilities(self):
        out: dict[str, list[str]] = {}
        for p in self._providers.values():
            for c in p.capabilities:
                out.setdefault(c, []).append(p.model_id)
        return out

    def resolve(self, *, capability, model_id=None):
        if model_id is None:
            model_id = self._defaults[capability]
        provider = self._providers[model_id]
        if capability not in provider.capabilities:
            raise ArtifactError(f"incompatible_model: {model_id} {capability}")
        return provider

    def for_capability(self, capability):
        return self.resolve(capability=capability)

    def spec(self, model_id):
        return _Spec(model_id, declared={"clintox": 0.07} if "clintox" in model_id else None)


def _dual(model_id, herg_t, tox_t):
    return _Provider(
        model_id, {"herg", "tox21"},
        lambda s: HergTox21RawOutput(
            model_id, 0.6, {t: 0.2 for t in TOX21_TASKS}, TokenizationProvenance(5, 5, 128, False)),
        herg=herg_t, tox21={t: tox_t for t in TOX21_TASKS},
    )


def _herg_only(model_id, threshold):
    return _Provider(model_id, {"herg"}, lambda s: HergRawOutput(model_id, 0.6), herg=threshold)


def _tox21_only(model_id, threshold):
    return _Provider(
        model_id, {"tox21"},
        lambda s: Tox21RawOutput(model_id, {t: 0.2 for t in TOX21_TASKS}),
        tox21={t: threshold for t in TOX21_TASKS},
    )


def _clintox(model_id):
    return _Provider(model_id, {"clintox"}, lambda s: ClinToxRawOutput(model_id, 0.1))


def test_a_mixed_selection_labels_each_endpoint_with_its_own_models_threshold():
    registry = _Registry(
        _dual("chemberta", herg_t=0.40, tox_t=0.30), _herg_only("herg-net", 0.55),
        _tox21_only("tox-net", 0.12), defaults={"herg": "chemberta", "tox21": "chemberta"},
    )
    result = ToxicityPredictor(registry).predict(
        ASPIRIN, ["herg", "tox21"], model_selection={"herg": "herg-net", "tox21": "tox-net"})
    assert result.herg.model_id == "herg-net" and result.herg.threshold.value == 0.55
    assert result.tox21.model_id == "tox-net"
    assert {a.threshold.value for a in result.tox21.assays} == {0.12}


def test_the_other_endpoint_keeps_the_models_it_was_given():
    registry = _Registry(
        _dual("chemberta", herg_t=0.40, tox_t=0.30), _herg_only("herg-net", 0.55),
        defaults={"herg": "chemberta", "tox21": "chemberta"},
    )
    result = ToxicityPredictor(registry).predict(
        ASPIRIN, ["herg", "tox21"], model_selection={"herg": "herg-net"})
    assert result.herg.threshold.value == 0.55
    assert {a.threshold.value for a in result.tox21.assays} == {0.30}


def test_a_dual_head_model_still_answers_both_endpoints_with_one_call():
    calls = []
    provider = _dual("chemberta", herg_t=0.40, tox_t=0.30)
    original = provider.predict
    provider.predict = lambda s: (calls.append(len(s)), original(s))[1]
    result = ToxicityPredictor(
        _Registry(provider, defaults={"herg": "chemberta", "tox21": "chemberta"})
    ).predict(ASPIRIN, ["herg", "tox21"])
    assert calls == [1]
    assert result.herg.threshold.value == 0.40


def test_an_endpoint_nobody_asked_for_does_not_need_its_own_model_to_be_loaded():
    """Asking for hERG alone must not fail because the Tox21 default is a different release."""
    registry = _Registry(
        _herg_only("herg-net", 0.55), _dual("chemberta", herg_t=0.40, tox_t=0.30),
        defaults={"herg": "herg-net", "tox21": "chemberta"},
    )
    result = ToxicityPredictor(registry).predict(ASPIRIN, ["herg"])
    assert result.herg.threshold.value == 0.55
    assert result.tox21 is None


def test_clintox_alone_is_still_answered_with_the_declared_threshold():
    registry = _Registry(
        _clintox("clintox-net"), _dual("chemberta", herg_t=0.40, tox_t=0.30),
        defaults={"herg": "chemberta", "tox21": "chemberta", "clintox": "clintox-net"},
    )
    result = ToxicityPredictor(registry).predict(ASPIRIN, ["clintox"])
    assert result.clintox.model_id == "clintox-net" and result.clintox.threshold.value == 0.07


def test_a_provider_that_returns_the_wrong_row_type_is_refused():
    registry = _Registry(
        _Provider("bad", {"herg"}, lambda s: ClinToxRawOutput("bad", 0.1), herg=0.5),
        _tox21_only("tox-net", 0.2),
        defaults={"herg": "bad", "tox21": "tox-net"},
    )
    with pytest.raises(ArtifactError, match="wrong typed output"):
        ToxicityPredictor(registry).predict(ASPIRIN, ["herg"])


def test_an_endpoint_with_no_model_at_all_is_a_refusal_not_a_guess():
    registry = _Registry(_herg_only("herg-net", 0.55), defaults={"herg": "herg-net"})
    registry.for_capability = lambda capability: (_ for _ in ()).throw(ArtifactError("none"))
    with pytest.raises(ArtifactError, match="has none available"):
        ToxicityPredictor(registry).predict(ASPIRIN, ["herg"])


def test_the_new_rows_validate_like_the_old_one():
    with pytest.raises(ArtifactError):
        HergRawOutput("m", 1.2)
    with pytest.raises(ArtifactError):
        Tox21RawOutput("m", {"NR-AR": 0.5})
    with pytest.raises(ArtifactError):
        Tox21RawOutput("m", {**{t: 0.5 for t in TOX21_TASKS}, "SR-p53": float("nan")})
    assert HergRawOutput("m", 0.3)["herg_probability_blocker"] == 0.3
    assert Endpoint.HERG.value == "herg"
