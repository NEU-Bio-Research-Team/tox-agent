"""Does an explanation belong to the prediction it sits beside? (M0, U07 / U08 / U11)"""
from __future__ import annotations

import pytest

from toxagent.domain.explanation_binding import BindingStatus, assess_binding

ANALYSIS = "ana_1"
SMILES = "CC(=O)Oc1ccccc1C(=O)O"
HASHES = ("herg-v1:weights_sha256=aaa", "herg-v1:tokenizer_sha256=bbb", "other-v1:weights_sha256=zzz")


def payload(**over):
    return {"status": "completed", "canonical_smiles": SMILES, "endpoint": "herg", "task": None,
            "atom_order_version": "rdkit-output-order-v1",
            "atoms": [{"atom_index": 0, "importance": 0.5}, {"atom_index": 1, "importance": 0.3}],
            **over}


def provenance(**over):
    return {"analysis_id": ANALYSIS, "model_id": "herg-v1",
            "target": {"endpoint": "herg", "task": None},
            "artifact_hashes": list(HASHES), **over}


def check(pl=None, pv=None, **kw):
    args = dict(analysis_id=ANALYSIS, canonical_smiles=SMILES, endpoint="herg", task=None,
                prediction_model_id="herg-v1", prediction_artifact_hashes=HASHES)
    args.update(kw)
    return assess_binding(explanation_payload=pl if pl is not None else payload(),
                          explanation_provenance=pv if pv is not None else provenance(), **args)


def test_an_explanation_of_the_same_molecule_model_and_target_is_bound():
    binding = check()
    assert binding.status is BindingStatus.BOUND
    assert binding.matches_prediction and binding.can_paint_on_structure
    assert binding.unchecked == ()


def test_a_map_computed_for_another_molecule_is_a_mismatch_not_a_predictor_error():
    binding = check(pl=payload(canonical_smiles="CCO"))
    assert binding.status is BindingStatus.WRONG_SUBJECT
    assert not binding.matches_prediction
    assert "predictor" not in " ".join(binding.reasons).lower()


@pytest.mark.parametrize("provenance_over, status", [
    ({"analysis_id": "ana_other"}, BindingStatus.WRONG_ANALYSIS),
    ({"target": {"endpoint": "tox21", "task": "NR-AR"}}, BindingStatus.WRONG_TARGET),
    ({"model_id": "herg-v2"}, BindingStatus.WRONG_MODEL),
    ({"artifact_hashes": ["herg-v1:weights_sha256=CHANGED", "herg-v1:tokenizer_sha256=bbb"]},
     BindingStatus.WRONG_WEIGHTS),
])
def test_each_way_a_map_can_belong_to_another_result_is_named(provenance_over, status):
    assert check(pv=provenance(**provenance_over)).status is status


def test_the_same_model_name_on_other_weights_is_not_the_same_explanation():
    # K06: a retrain replaces the weights behind a name that does not move.
    binding = check(pv=provenance(artifact_hashes=["herg-v1:weights_sha256=CHANGED"]))
    assert binding.status is BindingStatus.WRONG_WEIGHTS


def test_another_models_hashes_do_not_matter():
    other_changed = provenance(artifact_hashes=[HASHES[0], HASHES[1], "other-v1:weights_sha256=NEW"])
    assert check(pv=other_changed).status is BindingStatus.BOUND


def test_a_tox21_task_must_match_too():
    binding = check(endpoint="tox21", task="NR-AR",
                    pl=payload(endpoint="tox21", task="SR-MMP"),
                    pv=provenance(target={"endpoint": "tox21", "task": "SR-MMP"}))
    assert binding.status is BindingStatus.WRONG_TARGET


def test_atoms_without_a_known_order_can_be_read_but_not_painted():
    binding = check(pl=payload(atom_order_version=None))
    assert binding.status is BindingStatus.ATOM_MAP_UNVERIFIED
    assert binding.matches_prediction and not binding.can_paint_on_structure


def test_repeated_atom_indices_are_not_a_map():
    bad = payload(atoms=[{"atom_index": 0}, {"atom_index": 0}])
    assert check(pl=bad).status is BindingStatus.ATOM_MAP_UNVERIFIED


def test_a_failed_explainer_is_not_available_and_not_a_mismatch():
    binding = check(pl=payload(status="failed"))
    assert binding.status is BindingStatus.NOT_AVAILABLE and not binding.matches_prediction


def test_a_row_that_does_not_say_what_it_checked_is_reported_unchecked_not_passed():
    old = assess_binding(
        analysis_id=ANALYSIS, canonical_smiles=SMILES, endpoint="herg", task=None,
        prediction_model_id="herg-v1", prediction_artifact_hashes=None,
        explanation_payload={"status": "completed", "atom_order_version": "v1",
                             "atoms": [{"atom_index": 0}]},
        explanation_provenance={})
    assert old.status is BindingStatus.BOUND
    assert set(old.unchecked) == {"subject", "target", "model"}
