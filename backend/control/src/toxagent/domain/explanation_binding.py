"""Does this explanation belong to this prediction? (M0, U07 / U08 / U11)

A map of highlighted atoms is only about the result it sits beside if it was
computed for the same molecule, by the same model, on the same weights, for the
same endpoint and task, and its atom indices are the ones the structure
drawing uses. A map that fails any of these is not "a weaker explanation": it
is another result, and showing it beside this prediction is how a reader asks
"why does this look like the previous molecule's?" (U11).

The check is a pure function over what was stored. It never repairs a mismatch
and never calls a mismatch a predictor error: the explanation does not match,
and that is all it can say.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any


class BindingStatus(str, Enum):
    #: Every check that could run passed.
    BOUND = "bound"
    #: Passed, but the atom indices could not be tied to the drawing's order:
    #: fit to read as a list of tokens, not to paint on a structure.
    ATOM_MAP_UNVERIFIED = "atom_map_unverified"
    #: It names another analysis than the one it is shown for.
    WRONG_ANALYSIS = "wrong_analysis"
    #: It was computed for another molecule.
    WRONG_SUBJECT = "wrong_subject"
    #: It explains another endpoint or another Tox21 task.
    WRONG_TARGET = "wrong_target"
    #: It was computed by another model than the one that predicted.
    WRONG_MODEL = "wrong_model"
    #: Same model name, different weights or tokenizer: a retrain behind a name.
    WRONG_WEIGHTS = "wrong_weights"
    #: The explainer ran and failed, or produced nothing to show.
    NOT_AVAILABLE = "not_available"


#: The statuses under which the explanation must not be shown beside the result.
MISMATCHES = frozenset({
    BindingStatus.WRONG_ANALYSIS, BindingStatus.WRONG_SUBJECT, BindingStatus.WRONG_TARGET,
    BindingStatus.WRONG_MODEL, BindingStatus.WRONG_WEIGHTS,
})


@dataclass(frozen=True, slots=True)
class ExplanationBinding:
    status: BindingStatus
    #: What was found, in the server's words.
    reasons: tuple[str, ...] = ()
    #: Checks that could not run because the stored explanation does not record
    #: the fact (an old row): reported, never counted as a pass.
    unchecked: tuple[str, ...] = ()

    @property
    def matches_prediction(self) -> bool:
        return self.status not in MISMATCHES and self.status is not BindingStatus.NOT_AVAILABLE

    @property
    def can_paint_on_structure(self) -> bool:
        return self.status is BindingStatus.BOUND

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "matches_prediction": self.matches_prediction,
            "can_paint_on_structure": self.can_paint_on_structure,
            "reasons": list(self.reasons),
            "unchecked": list(self.unchecked),
        }


def _fingerprint(artifact_hashes: Sequence[str] | None, model_id: str | None) -> tuple[str, ...]:
    if not model_id:
        return ()
    prefix = f"{model_id}:"
    return tuple(sorted(h for h in artifact_hashes or () if str(h).startswith(prefix)))


def _atoms_are_a_clean_range(atoms: Any) -> bool:
    if not isinstance(atoms, list) or not atoms:
        return False
    indices = [a.get("atom_index") for a in atoms if isinstance(a, Mapping)]
    return (len(indices) == len(atoms)
            and all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in indices)
            and len(set(indices)) == len(indices))


def assess_binding(
    *,
    analysis_id: str,
    canonical_smiles: str | None,
    endpoint: str,
    task: str | None,
    prediction_model_id: str | None,
    prediction_artifact_hashes: Sequence[str] | None,
    explanation_payload: Mapping[str, Any],
    explanation_provenance: Mapping[str, Any],
) -> ExplanationBinding:
    """The binding of one stored explanation to one analysis's prediction."""
    payload, provenance = explanation_payload or {}, explanation_provenance or {}
    reasons: list[str] = []
    unchecked: list[str] = []

    if payload.get("status") == "failed":
        return ExplanationBinding(BindingStatus.NOT_AVAILABLE, ("the explainer failed to run",))

    stored_analysis = provenance.get("analysis_id")
    if stored_analysis is not None and stored_analysis != analysis_id:
        return ExplanationBinding(
            BindingStatus.WRONG_ANALYSIS,
            (f"it was computed for analysis {stored_analysis}, not {analysis_id}",))

    stored_smiles = payload.get("canonical_smiles")
    if stored_smiles is None or canonical_smiles is None:
        unchecked.append("subject")
    elif stored_smiles != canonical_smiles:
        return ExplanationBinding(
            BindingStatus.WRONG_SUBJECT,
            ("it was computed for a different molecule than this analysis's",))

    target = provenance.get("target") or {}
    stored_endpoint = target.get("endpoint") or payload.get("endpoint")
    stored_task = target.get("task") if "task" in target else payload.get("task")
    if stored_endpoint is None:
        unchecked.append("target")
    elif stored_endpoint != endpoint or (task or None) != (stored_task or None):
        return ExplanationBinding(
            BindingStatus.WRONG_TARGET,
            (f"it explains {stored_endpoint}{f' {stored_task}' if stored_task else ''}, "
             f"not {endpoint}{f' {task}' if task else ''}",))

    explained_by = provenance.get("model_id") or (payload.get("metadata") or {}).get("model_id")
    if not explained_by or not prediction_model_id:
        unchecked.append("model")
    elif explained_by != prediction_model_id:
        return ExplanationBinding(
            BindingStatus.WRONG_MODEL,
            (f"it was computed by {explained_by}; the prediction came from {prediction_model_id}",))
    else:
        theirs = _fingerprint(provenance.get("artifact_hashes"), explained_by)
        ours = _fingerprint(prediction_artifact_hashes, prediction_model_id)
        if theirs and ours and theirs != ours:
            return ExplanationBinding(
                BindingStatus.WRONG_WEIGHTS,
                ("the model's weights or tokenizer differ from the ones that made the "
                 "prediction",))
        if not theirs or not ours:
            unchecked.append("weights")

    atom_version = payload.get("atom_order_version") or provenance.get("atom_order_version")
    if payload.get("atoms"):
        if not atom_version or not _atoms_are_a_clean_range(payload["atoms"]):
            reasons.append("the atom indices are not tied to the drawing's atom order")
            return ExplanationBinding(BindingStatus.ATOM_MAP_UNVERIFIED, tuple(reasons),
                                      tuple(unchecked))
    else:
        reasons.append("the explanation lists no atoms to paint")
        return ExplanationBinding(BindingStatus.ATOM_MAP_UNVERIFIED, tuple(reasons),
                                  tuple(unchecked))
    return ExplanationBinding(BindingStatus.BOUND, (), tuple(unchecked))
