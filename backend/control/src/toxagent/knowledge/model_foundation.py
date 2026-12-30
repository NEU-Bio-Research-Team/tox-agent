"""K0: what the running deployment's models and explainers are, and have been validated on.

Unlike the other packs this one is not a file. It is computed from what is
actually served -- the predictor's catalogue -- and from the explainer's
recorded measurements (``domain/explainer_validation``), so it cannot drift from
the deployment and it cannot describe a model that is not there. Every served
combination of model, endpoint and Tox21 assay has a passage: a measured one
says what was measured, and an unmeasured one says "not evaluated" instead of
being left out, because silence about a combination reads as "fine".

The caller passes the catalogue and the list of Tox21 tasks in (this package
sits beside ``predictor`` and may not import it).
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import date

from ..domain import explainer_validation as xv
from .model import (
    Approval,
    ClaimType,
    Pack,
    PackManifest,
    Passage,
    PassageKind,
    RightState,
    Rights,
    Source,
)

PACK_ID = "K0"
_OWN = Rights(read=RightState.ALLOWED, store_copy=RightState.ALLOWED, quote=RightState.ALLOWED,
              show_figure=RightState.ALLOWED, reexport=RightState.ALLOWED,
              license="the deployment's own records")
_ALLOWED = (ClaimType.DESCRIBE_METHOD, ClaimType.STATE_MODEL_SCOPE, ClaimType.DEFINE_TERM)


def _target(endpoint: str, task: str | None) -> str:
    return f"{endpoint} {task}" if task else endpoint


def _explainer_sentence(model_id: str, endpoint: str, task: str | None) -> tuple[str, str]:
    item = xv.lookup(model_id, endpoint, task, None)
    if item is None:
        return ("not_evaluated",
                f"The explainer has not been evaluated for {_target(endpoint, task)} on {model_id}: "
                "no faithfulness, determinism or spelling-invariance measurement exists for this "
                "combination. Its highlights are an unvalidated model-attribution signal.")
    counts = item.counts()
    return (item.faithfulness,
            f"The explainer ({item.method}) was measured for {_target(endpoint, task)} on {model_id} "
            f"on {item.measured_on}: determinism {counts['determinism']}, spelling invariance "
            f"{counts['spelling_invariance']}, highlighted atoms beat a random-atom control on "
            f"{counts['faithfulness_wins']} molecules. "
            + xv.model_view(model_id, endpoint, task, item.method)["reading"])


def build(catalogue: Sequence[Mapping[str, object]], tox21_tasks: Sequence[str] = (),
          *, today: str | None = None) -> Pack:
    """The model-foundation pack for this catalogue."""
    today = today or date.today().isoformat()
    sources: list[Source] = []
    passages: list[Passage] = []
    for entry in catalogue:
        model_id = str(entry.get("model_id") or "")
        if not model_id:
            continue
        ref = f"model-foundation:{model_id}"
        sources.append(Source(source_ref=ref, title=f"Served model {model_id}", kind="documentation",
                              rights=_OWN, retrieved_on=today, origin="computed"))
        loaded = bool(entry.get("loaded"))
        blocked = entry.get("blocked_reason")
        capabilities = [str(c) for c in entry.get("capabilities") or ()]
        status = ("loaded and served" if loaded else
                  f"in the catalogue but not served ({blocked or 'not loaded'})")
        passages.append(Passage(
            passage_id=f"K0:{model_id}:catalogue", source_ref=ref, locator="catalogue",
            text=f"Model {model_id}: {status}. Endpoints it is built for: "
                 f"{', '.join(capabilities) or 'none declared'}.",
            kind=PassageKind.MODEL_DOCUMENTATION, topics=("model", "catalogue", *capabilities),
            allowed_claims=_ALLOWED,
            scope_note="What this deployment serves. A model that is not loaded produces no prediction; "
                       "nothing else is substituted for it."))
        if not loaded:
            continue
        targets: list[tuple[str, str | None]] = []
        for capability in capabilities:
            if capability == "tox21":
                targets += [("tox21", task) for task in tox21_tasks]
            else:
                targets.append((capability, None))
        for endpoint, task in targets:
            if entry.get("supports_attribution") is False:
                state, sentence = ("no_explainer",
                                   f"{model_id} has no explainer for {_target(endpoint, task)}: it does "
                                   "not produce per-token attributions, so there are no highlights to "
                                   "read for its predictions. An explanation of the same molecule "
                                   "would be of a different model.")
            else:
                state, sentence = _explainer_sentence(model_id, endpoint, task)
            passages.append(Passage(
                passage_id=f"K0:{model_id}:{endpoint}{':' + task if task else ''}:explainer",
                source_ref=ref, locator=f"explainer:{_target(endpoint, task)}", text=sentence,
                kind=PassageKind.MODEL_DOCUMENTATION,
                topics=("explainer", "validation", state, endpoint, *((task,) if task else ())),
                allowed_claims=_ALLOWED,
                scope_note="The explainer's own validation for this model and target; says nothing "
                           "about a mechanism or about any compound."))
    digest = hashlib.sha256(json.dumps([[p.passage_id, p.text] for p in passages],
                                       sort_keys=True).encode()).hexdigest()
    manifest = PackManifest(
        pack_id=PACK_ID, version=f"computed-{digest[:12]}", title="Served models and explainers",
        owner="ML/XAI", description="Computed from the running deployment's catalogue and the "
        "explainer's recorded measurements.",
        approval=Approval("approved", "derived from reviewed code (domain/explainer_validation.py)", today),
        content_sha256=digest, created_on=today, origin="computed",
        notes="Rebuilt whenever the model, threshold, explainer or benchmark changes.")
    return Pack(manifest, tuple(sources), tuple(passages))
