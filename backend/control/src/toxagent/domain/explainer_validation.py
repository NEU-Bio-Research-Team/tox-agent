"""What the served explainer has been measured to do, stated with every attribution.

An attribution heatmap reads as an explanation whether or not it is one. Two
measurements are recorded here, of two methods, by two different instruments:

* the predictor's deletion benchmark (``backend/predictor/evals/xai``, 2026-09-09)
  measured gradient times input on a 42-molecule golden panel: deterministic,
  invariant to how a SMILES is spelled, and on the two measured targets **not**
  measurably more faithful than deleting arbitrary atoms;
* the token-level study (``docs/research/explainer-token-faithfulness-2026-12-27.md``)
  compared that method with Integrated Gradients on 1,000 hERG and 499 Tox21
  molecules per assay: how well each ranks the input tokens by what masking the
  token does to the model's output.

Integrated Gradients has been the default since 2026-12-31 on the strength of the
second. It has **not** been run through the first, so its answer to "better than a
random control" stays ``not_measured``; what is recorded for it is that it tracks
token masking far better than the method it replaced. The RETHINK review (§2, §4.3)
requires the agent to publish the reliability of each explanation layer rather
than leave a reader to infer it from a picture.

This module is that statement, as data. It is copied from the predictor's
result files rather than read from them at run time because the control plane
talks to the predictor only over ``/v1`` (ADR 0001);
``tests/unit/test_explainer_validation.py`` fails when the copy and the result
files disagree, so a new benchmark run is a reviewed change here.

The model view is qualitative on purpose. The counts are in the UI view and the
docs; a number in a model view that is not in any observation's canonical
payload is a number the model cannot cite, and the answer validator rejects
unclaimed numbers in prose.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

SCHEMA_VERSION = "explainer-validation-v1"

#: The predictor's default attribution since 2026-12-31, whose metadata names it
#: ``integrated_gradients_v1`` (``/v1/attributions``) or
#: ``integrated_gradients_v1+token_structure_align_v2`` (``/v1/explanations``).
SERVED_METHOD = "integrated_gradients_v1"
#: The method the deletion benchmark measured, the default until then, still available
#: by name (``grad_x_input_v2``, and ``...+token_structure_align_v2``).
DELETION_BENCHMARK_METHOD = "grad_x_input_v2"


class Faithfulness:
    #: Top-k deletion moved the score more than a random-atom control, on most molecules.
    BETTER_THAN_RANDOM = "better_than_random_control"
    #: It did not: the highlight is not shown to be more faithful than chance.
    NOT_BETTER_THAN_RANDOM = "not_better_than_random_control"
    NOT_MEASURED = "not_measured"


@dataclass(frozen=True, slots=True)
class ExplainerMeasurement:
    model_id: str
    endpoint: str
    task: str | None
    method: str
    measured_on: str
    source: str
    molecules_attempted: int
    determinism_checked: int
    determinism_failures: int
    spelling_checked: int
    spelling_failures: int
    faithfulness_checked: int
    faithfulness_wins: int
    median_top_k_delta: float
    median_random_delta: float

    @property
    def faithfulness(self) -> str:
        if self.faithfulness_checked == 0:
            return Faithfulness.NOT_MEASURED
        # A majority of wins *and* a larger median effect. Either alone is what
        # a coin flip or one outlier produces on a panel this small.
        if (
            self.faithfulness_wins * 2 > self.faithfulness_checked
            and self.median_top_k_delta > self.median_random_delta
        ):
            return Faithfulness.BETTER_THAN_RANDOM
        return Faithfulness.NOT_BETTER_THAN_RANDOM

    def counts(self) -> dict[str, Any]:
        return {
            "molecules_attempted": self.molecules_attempted,
            "determinism": f"{self.determinism_checked - self.determinism_failures}/"
                           f"{self.determinism_checked}",
            "spelling_invariance": f"{self.spelling_checked - self.spelling_failures}/"
                                   f"{self.spelling_checked}",
            "faithfulness_wins": f"{self.faithfulness_wins}/{self.faithfulness_checked}",
            "median_delta_top_k": round(self.median_top_k_delta, 4),
            "median_delta_random": round(self.median_random_delta, 4),
        }


@dataclass(frozen=True, slots=True)
class TokenAgreement:
    """One target of the token-level study: Integrated Gradients against gradient times input.

    Spearman correlation, within each molecule and averaged over molecules, between an
    attribution and the drop in the model's output when that token is masked. The paired
    difference resamples molecules jointly; ``low``/``high`` are its 95% interval.
    """

    model_id: str
    endpoint: str
    task: str | None
    method: str
    measured_on: str
    source: str
    molecules: int
    spearman_default: float
    spearman_previous: float
    difference: float
    low: float
    high: float

    def counts(self) -> dict[str, Any]:
        return {
            "molecules": self.molecules,
            "spearman_integrated_gradients": self.spearman_default,
            "spearman_grad_x_input": self.spearman_previous,
            "paired_difference": self.difference,
            "paired_difference_95ci": [self.low, self.high],
        }


_TOKEN_STUDY = "docs/research/explainer-token-faithfulness-2026-12-27.md"


def _token(endpoint: str, task: str | None, molecules: int, previous: float, default: float,
           difference: float, low: float, high: float, measured_on: str) -> TokenAgreement:
    return TokenAgreement(
        model_id="herg-tox21-chemberta-v1", endpoint=endpoint, task=task, method=SERVED_METHOD,
        measured_on=measured_on, source=_TOKEN_STUDY, molecules=molecules,
        spearman_default=default, spearman_previous=previous,
        difference=difference, low=low, high=high,
    )


#: Copied from the tables of the study (4.1 for hERG, 4.7 for the twelve Tox21 assays); the
#: test holds each to the row it names. The Tox21 rows were measured on the same 499 molecules.
TOKEN_AGREEMENTS: tuple[TokenAgreement, ...] = (
    _token("herg", None, 1000, +0.18, +0.46, +0.280, +0.269, +0.292, "2026-12-27"),
    _token("tox21", "NR-AR", 499, +0.18, +0.33, +0.148, +0.125, +0.171, "2026-12-27"),
    _token("tox21", "NR-AR-LBD", 499, +0.15, +0.34, +0.188, +0.166, +0.209, "2026-12-28"),
    _token("tox21", "NR-AhR", 499, +0.15, +0.28, +0.121, +0.097, +0.145, "2026-12-27"),
    _token("tox21", "NR-Aromatase", 499, +0.17, +0.30, +0.137, +0.109, +0.163, "2026-12-28"),
    _token("tox21", "NR-ER", 499, +0.17, +0.32, +0.157, +0.132, +0.180, "2026-12-28"),
    _token("tox21", "NR-ER-LBD", 499, +0.17, +0.30, +0.132, +0.107, +0.157, "2026-12-28"),
    _token("tox21", "NR-PPAR-gamma", 499, +0.14, +0.29, +0.150, +0.124, +0.175, "2026-12-28"),
    _token("tox21", "SR-ARE", 499, +0.19, +0.30, +0.114, +0.091, +0.136, "2026-12-28"),
    _token("tox21", "SR-ATAD5", 499, +0.15, +0.32, +0.161, +0.139, +0.183, "2026-12-28"),
    _token("tox21", "SR-HSE", 499, +0.17, +0.31, +0.140, +0.117, +0.162, "2026-12-28"),
    _token("tox21", "SR-MMP", 499, +0.17, +0.38, +0.206, +0.183, +0.228, "2026-12-27"),
    _token("tox21", "SR-p53", 499, +0.16, +0.36, +0.203, +0.179, +0.225, "2026-12-28"),
)

#: Agreement of the default method's token ranking with token masking, against the method it
#: replaced. Measured on one model only; no statement about any other.
AGREEMENT_BETTER_THAN_PREVIOUS = "better_than_previous_default"

#: Copied from backend/predictor/evals/xai/results/*.json (2026-09-09).
MEASUREMENTS: tuple[ExplainerMeasurement, ...] = (
    ExplainerMeasurement(
        model_id="herg-tox21-chemberta-v1", endpoint="herg", task=None,
        method=DELETION_BENCHMARK_METHOD, measured_on="2026-09-09",
        source="backend/predictor/evals/xai/results/herg-20260909.json",
        molecules_attempted=42, determinism_checked=42, determinism_failures=0,
        spelling_checked=40, spelling_failures=0,
        faithfulness_checked=34, faithfulness_wins=15,
        median_top_k_delta=0.03396926634013653, median_random_delta=0.02937954105436802,
    ),
    ExplainerMeasurement(
        model_id="herg-tox21-chemberta-v1", endpoint="tox21", task="NR-AR",
        method=DELETION_BENCHMARK_METHOD, measured_on="2026-09-09",
        source="backend/predictor/evals/xai/results/tox21-NR-AR-20260909.json",
        molecules_attempted=42, determinism_checked=42, determinism_failures=0,
        spelling_checked=40, spelling_failures=0,
        faithfulness_checked=35, faithfulness_wins=14,
        median_top_k_delta=0.03827609121799469, median_random_delta=0.044924989342689514,
    ),
)

_READING = {
    Faithfulness.BETTER_THAN_RANDOM: (
        "On the measured panel the highlighted atoms moved this score more than random atoms "
        "did. That makes them a model-attribution signal worth reading, still never a "
        "mechanism or independent evidence."
    ),
    Faithfulness.NOT_BETTER_THAN_RANDOM: (
        "On the measured panel the highlighted atoms did not move this score more than "
        "deleting random atoms. Present highlights only as what the model's gradient points "
        "at, say that their faithfulness is not established, and never as mechanism or as "
        "evidence for or against a hazard."
    ),
    Faithfulness.NOT_MEASURED: (
        "No faithfulness measurement exists for this target. Treat highlights as an "
        "unvalidated model-attribution signal, never as mechanism or evidence."
    ),
}


def _base_method(method: str | None) -> str | None:
    # The predictor reports "grad_x_input+<alignment>"; the measurement is of
    # the attribution method, whichever alignment projected it onto atoms.
    return method.split("+", 1)[0] if method else None


_TOKEN_READING = (
    "Integrated Gradients is the default method. Against the gradient-times-input method it "
    "replaced, its ranking of the input tokens tracked what removing each token does to this "
    "model's output clearly better, and removing its top-ranked tokens moved the score more than "
    "removing random ones. That is moderate agreement, measured by token masking on this one "
    "model; it does not show the highlights match chemistry. Present them as what this model's "
    "output is sensitive to, never as mechanism or as evidence for or against a hazard."
)


def lookup_token_agreement(model_id: str | None, endpoint: str | None, task: str | None,
                           method: str | None) -> TokenAgreement | None:
    """The token-level record for this target, only for the method it measured."""
    if _base_method(method) != SERVED_METHOD:
        return None
    for item in TOKEN_AGREEMENTS:
        if item.model_id == model_id and item.endpoint == endpoint and item.task == task:
            return item
    return None


def lookup(model_id: str | None, endpoint: str | None, task: str | None,
           method: str | None) -> ExplainerMeasurement | None:
    base = _base_method(method)
    for item in MEASUREMENTS:
        if (item.model_id == model_id and item.endpoint == endpoint and item.task == task
                and (base is None or item.method == base)):
            return item
    return None


def model_view(model_id: str | None, endpoint: str | None, task: str | None,
               method: str | None) -> dict[str, Any]:
    """The qualitative statement a model sees beside an attribution."""
    agreement = lookup_token_agreement(model_id, endpoint, task, method)
    if agreement is not None:
        return {
            "schema_version": SCHEMA_VERSION,
            "measured_on": agreement.measured_on,
            # The deletion benchmark was never run on this method; saying so is not saying it failed.
            "determinism": "not_measured",
            "spelling_invariance": "not_measured",
            "faithfulness_vs_random_control": Faithfulness.NOT_MEASURED,
            "agreement_with_token_masking": AGREEMENT_BETTER_THAN_PREVIOUS,
            "reading": _TOKEN_READING,
        }
    item = lookup(model_id, endpoint, task, method)
    if item is None:
        return {
            "schema_version": SCHEMA_VERSION,
            "faithfulness_vs_random_control": Faithfulness.NOT_MEASURED,
            "determinism": "not_measured",
            "spelling_invariance": "not_measured",
            "reading": _READING[Faithfulness.NOT_MEASURED],
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "measured_on": item.measured_on,
        "determinism": "passed" if item.determinism_failures == 0 else "failed",
        "spelling_invariance": "passed" if item.spelling_failures == 0 else "failed",
        "faithfulness_vs_random_control": item.faithfulness,
        "reading": _READING[item.faithfulness],
    }


def for_observation(observation: Any, *, ui: bool = False) -> dict[str, Any]:
    """The statement for the method behind one attribution observation.

    Reads the model id and method from the projection first and the
    provenance second, the same order every tool view uses, so the value a
    claim resolves to is the value the model was shown.
    """
    projection = observation.model_projection
    method = projection.get("method") or observation.provenance.get("method")
    model_id = projection.get("model_id") or observation.provenance.get("model_id")
    return (ui_view if ui else model_view)(
        model_id, projection.get("endpoint"), projection.get("task"), method,
    )


def ui_view(model_id: str | None, endpoint: str | None, task: str | None,
            method: str | None) -> dict[str, Any]:
    """The model view plus the counts and the result file, for a human reader."""
    view = model_view(model_id, endpoint, task, method)
    agreement = lookup_token_agreement(model_id, endpoint, task, method)
    if agreement is not None:
        return {**view, "counts": agreement.counts(), "source": agreement.source}
    item = lookup(model_id, endpoint, task, method)
    if item is not None:
        view = {**view, "counts": item.counts(), "source": item.source}
    return view


def matrix() -> list[Mapping[str, Any]]:
    """Every measurement, for the capability matrix."""
    return [
        {
            "model_id": item.model_id, "endpoint": item.endpoint, "task": item.task,
            "method": item.method, "measured_on": item.measured_on, "source": item.source,
            "agreement_with_token_masking": AGREEMENT_BETTER_THAN_PREVIOUS, **item.counts(),
        }
        for item in TOKEN_AGREEMENTS
    ] + [
        {
            "model_id": item.model_id, "endpoint": item.endpoint, "task": item.task,
            "method": item.method, "measured_on": item.measured_on, "source": item.source,
            "faithfulness_vs_random_control": item.faithfulness, **item.counts(),
        }
        for item in MEASUREMENTS
    ]
