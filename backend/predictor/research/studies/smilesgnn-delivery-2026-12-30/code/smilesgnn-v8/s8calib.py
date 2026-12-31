"""Probability calibration helpers. Everything here is fitted on out-of-fold predictions only."""
import numpy as np
from sklearn.linear_model import LogisticRegression

EPS = 1e-4


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def undo_pos_weight(p, weight):
    """Invert the odds shift that BCE with pos_weight=w puts on the output.

    With pos_weight w the optimum is odds_z = w * odds_p, so p = q / (q + w * (1 - q)).
    """
    p = np.asarray(p, dtype=float)
    return p / (p + np.asarray(weight, dtype=float) * (1 - p))


class Platt:
    """One logistic map per task, fitted on observed labels only."""

    def __init__(self, oof, y):
        self.maps = []
        for p, label in zip(np.atleast_2d(oof.T), np.atleast_2d(y.T)):
            keep = np.isfinite(label)
            model = LogisticRegression(C=100.0, max_iter=500)
            model.fit(logit(p[keep])[:, None], label[keep].astype(int))
            self.maps.append(model)

    def __call__(self, p):
        cols = [m.predict_proba(logit(col)[:, None])[:, 1] for m, col in zip(self.maps, np.atleast_2d(p.T))]
        return np.column_stack(cols)


def crossfit(oof, y, inner, folds):
    """Calibrate each inner fold with a map fitted on the other inner folds only.

    A row's own label therefore never enters the map that produces its soft target. A second-order path remains,
    as in any cross-fitted stacking: the teacher that produced another row's out-of-fold value was trained on this row.
    """
    out = np.empty(oof.shape, dtype=float)
    for k in range(folds):
        keep = inner != k
        out[~keep] = Platt(oof[keep], y[keep])(oof[~keep])
    return out
