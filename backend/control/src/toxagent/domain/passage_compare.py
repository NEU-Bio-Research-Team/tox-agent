"""Two passages of one paper, side by side, and what differs in their numbers (M3, U23).

"The table says 45 but the summary says 4.5. Why?" The first thing worth knowing is
mechanical: which numbers does each passage state, with which unit, and are two
numbers the same value written differently (45 uM and 45000 nM) or different values?
This answers that and nothing more. It never decides which passage is right, never
picks the one that suits, and does not explain the gap: it puts both texts next to
each other and marks what is only in one.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Final

from .measurement_value import concentration_factors

_FACTORS: Final = concentration_factors()
_MICRO: Final = {"uM": "µM", "µM": "µM", "μM": "µM", "ug/mL": "µg/mL", "µg/mL": "µg/mL", "μg/mL": "µg/mL"}
#: "Table 2", "Figure 3A": a label, not a quantity.
_LABEL = re.compile(r"\b(?:Tables?|Figures?|Figs?\.?|Supplementary|Sections?|Eq\.?|Equation)\s*S?\d+[A-Za-z]?", re.IGNORECASE)
_NUMBER = re.compile(
    r"(?<![\w.])(?P<value>[<>≤≥~]?\s?\d+(?:[.,]\d+)?(?:[eE][+-]?\d+)?)"
    r"(?:\s?(?P<unit>nM|[µμu]M|mM|pM|M|%|-fold|fold|mg/kg|mg/L|[µμu]g/mL)(?![\w/]))?")


@dataclass(frozen=True, slots=True)
class Quantity:
    text: str
    value: Decimal
    unit: str | None
    #: The value in nM when the unit is a molar one; ``None`` otherwise.
    nano_molar: Decimal | None
    relation: str

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "value": str(self.value), "unit": self.unit,
                "nano_molar": str(self.nano_molar) if self.nano_molar is not None else None,
                "relation": self.relation}


def _unit(raw: str | None) -> str | None:
    return _MICRO.get(raw, raw) if raw else None


def numbers_in(text: str) -> list[Quantity]:
    found: list[Quantity] = []
    for match in _NUMBER.finditer(_LABEL.sub(" ", text or "")):
        raw = match.group("value").strip()
        relation = raw[0] if raw[0] in "<>≤≥~" else "="
        digits = raw.lstrip("<>≤≥~ ").replace(",", ".")
        try:
            value = Decimal(digits)
        except InvalidOperation:
            continue
        unit = _unit(match.group("unit"))
        if unit is None and value == value.to_integral() and 1900 <= value <= 2100:
            continue   # a year, not a quantity
        factor = _FACTORS.get(unit or "")
        found.append(Quantity(match.group(0).strip(), value, unit,
                              value * factor if factor is not None else None, relation))
    return found


def _key(q: Quantity) -> tuple[str, str]:
    return (str(q.nano_molar.normalize()), "nM") if q.nano_molar is not None else (
        str(q.value.normalize()), q.unit or "")


def compare(a: str, b: str) -> dict[str, Any]:
    """What each passage states, and how the two relate, in numbers only."""
    qa, qb = numbers_in(a), numbers_in(b)
    keys_a, keys_b = {_key(q) for q in qa}, {_key(q) for q in qb}
    only_a = [q for q in qa if _key(q) not in keys_b]
    only_b = [q for q in qb if _key(q) not in keys_a]
    same_value_written_differently = [
        {"a": x.to_dict(), "b": y.to_dict()} for x in qa for y in qb
        if x.nano_molar is not None and y.nano_molar is not None
        and x.nano_molar == y.nano_molar and (x.unit, x.value) != (y.unit, y.value)]
    return {
        "a": [q.to_dict() for q in qa], "b": [q.to_dict() for q in qb],
        "only_in_a": [q.to_dict() for q in only_a], "only_in_b": [q.to_dict() for q in only_b],
        "same_value_written_differently": same_value_written_differently,
        "agree": bool(qa) and bool(qb) and not only_a and not only_b,
    }
