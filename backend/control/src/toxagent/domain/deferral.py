"""Evidence-based deferral: what independent evidence says about one prediction.

The predictor gives a number. This module answers a narrower question than
"is the model reliable here" (applicability domain, conformal prediction, and
ensemble spread all answer that, and all are statements about the model): does
what is already measured about *this compound* contradict *this prediction*?

The answer is three-valued, and the third value is not a polite zero:

* ``DEFER``        the evidence determinately sits on the other side of the
                   decision threshold from the prediction.
* ``CORROBORATED`` the evidence determinately sits on the same side.
* ``UNDETERMINED`` the evidence does not settle which side. ``< 30 µM`` against
                   a "blocker below 10 µM" rule is this, not a weak yes.

Nothing here calls a model or a network. The agent's job is to find and read the
evidence; turning that evidence into a verdict is a rule, so that the verdict
can be tested, audited, and compared with the applicability domain on the same
predictions. See docs/research/evidence-based-deferral.md.
"""
from __future__ import annotations

from enum import Enum

from .measurement_value import NumericConstraint, Verdict


class Deferral(str, Enum):
    DEFER = "defer"
    CORROBORATED = "corroborated"
    UNDETERMINED = "undetermined"


def evidence_verdict(
    *,
    predicted_active: bool,
    evidence: NumericConstraint,
    active_below: str | int | float,
    unit: str,
) -> Deferral:
    """Compare one prediction with one measured value.

    ``active_below`` is the potency cut-off that defines "active" for the
    endpoint (for hERG, an IC50 below it is a blocker), stated in ``unit``. The
    caller owns that cut-off: it is a property of the assay and the decision,
    not of this module.
    """
    is_active = evidence.permits_threshold(active_below, unit, direction="below")
    if is_active is Verdict.UNDETERMINED:
        return Deferral.UNDETERMINED
    evidence_says_active = is_active is Verdict.YES
    return Deferral.CORROBORATED if evidence_says_active == predicted_active else Deferral.DEFER
