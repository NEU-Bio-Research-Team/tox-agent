"""The explanation palette is measured against colour-vision deficiency, not assumed.

The frontend plan (docs/plans/frontend-design-unification-2026-11-13.md, section 3.3) kept
``#D73027 / #1A9850 / #BDBDBD`` "but check it for colour-vision deficiency". This is the
check: Vienot, Brettel and Mollon (1999) simulation matrices on linear RGB, colour
difference as CIE76 delta-E in Lab (D65). Two things came out of it. The pair stays well
apart for red-green and blue-yellow deficiency. And lightness alone separates them hardly
at all (L* about 48 against 55), so the claim once written beside the constants, that they
stay distinguishable in greyscale, was wrong: the +/- notes and the legend carry that.
"""
from __future__ import annotations

import math

import pytest

from toxpred.application.depiction import (
    ANNOTATED_PER_DIRECTION,
    NEGATIVE_COLOR,
    NEUTRAL_COLOR,
    POSITIVE_COLOR,
)

#: Simulation matrices on linear RGB (Vienot et al. 1999).
SIMULATIONS = {
    "protanopia": ((0.56667, 0.43333, 0.0), (0.55833, 0.44167, 0.0), (0.0, 0.24167, 0.75833)),
    "deuteranopia": ((0.625, 0.375, 0.0), (0.7, 0.3, 0.0), (0.0, 0.3, 0.7)),
    "tritanopia": ((0.95, 0.05, 0.0), (0.0, 0.43333, 0.56667), (0.0, 0.475, 0.525)),
}


def _linear(channel: int) -> float:
    c = channel / 255
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _rgb(hex_color: str) -> tuple[float, float, float]:
    value = hex_color.lstrip("#")
    return tuple(_linear(int(value[i:i + 2], 16)) for i in (0, 2, 4))  # type: ignore[return-value]


def _simulate(color, matrix):
    return tuple(max(0.0, min(1.0, sum(matrix[i][j] * color[j] for j in range(3)))) for i in range(3))


def _lab(color):
    r, g, b = color
    x = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883

    def f(t):
        return t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116

    fx, fy, fz = f(x), f(y), f(z)
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def _delta_e(a, b) -> float:
    return math.dist(_lab(a), _lab(b))


@pytest.mark.parametrize("deficiency", sorted(SIMULATIONS))
def test_the_two_directions_stay_apart_under_simulated_colour_vision_deficiency(deficiency):
    matrix = SIMULATIONS[deficiency]
    positive, negative = (_simulate(_rgb(c), matrix) for c in (POSITIVE_COLOR, NEGATIVE_COLOR))
    assert _delta_e(positive, negative) >= 60, deficiency


@pytest.mark.parametrize("deficiency", sorted(SIMULATIONS))
def test_each_direction_stays_apart_from_the_neutral(deficiency):
    matrix = SIMULATIONS[deficiency]
    neutral = _simulate(_rgb(NEUTRAL_COLOR), matrix)
    for color in (POSITIVE_COLOR, NEGATIVE_COLOR):
        assert _delta_e(_simulate(_rgb(color), matrix), neutral) >= 25, (deficiency, color)


def test_lightness_does_not_carry_the_direction_so_the_notes_must():
    """Said plainly so nobody removes the notes believing the colours suffice."""
    lightness = {c: _lab(_rgb(c))[0] for c in (POSITIVE_COLOR, NEGATIVE_COLOR)}
    assert abs(lightness[POSITIVE_COLOR] - lightness[NEGATIVE_COLOR]) < 15
    assert ANNOTATED_PER_DIRECTION >= 1
