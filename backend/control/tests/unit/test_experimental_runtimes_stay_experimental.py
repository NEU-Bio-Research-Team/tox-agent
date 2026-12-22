"""Codex is a spike, and the code has to keep saying so (K09).

ADR 0004 once asserted an adapter that did not exist; the other side of that
table was enum and config scaffolding nothing implemented. ADR 0008 records
Codex as a spike with no adapter, and ADR 0015 removed the runtimes the control
plane used to drive over HTTP.

An ADR is prose, and prose does not notice when an adapter appears beside it
and starts taking runs. So a new adapter has to be a change this test fails on,
forcing the ADR and the evidence to move together.
"""
from __future__ import annotations

from pathlib import Path

ADAPTERS = Path(__import__("toxagent").__file__).resolve().parent / "harness" / "adapters"
ADR_DIR = Path(__file__).resolve().parents[4] / "docs" / "adr"

#: One adapter ships, and the scripted one is the test double.
IMPLEMENTED = {"in_process", "scripted"}


def adapter_modules() -> set[str]:
    return {p.stem for p in ADAPTERS.glob("*.py") if not p.stem.startswith("_")}


def test_the_only_adapters_that_ship_are_the_two_that_are_supported():
    """A new adapter file is a promotion, whatever the ADR still says."""
    assert adapter_modules() == IMPLEMENTED, (
        "an adapter appeared or disappeared; if this is a promotion, the ADR, "
        "the conformance evidence and this list move together"
    )


def test_codex_has_an_adr_that_still_calls_it_a_spike():
    adr = ADR_DIR / "0008-codex-runtime-spike.md"
    status = next(
        line for line in adr.read_text().splitlines() if line.startswith("**Status:**")
    )
    assert "experimental" in status or "spike" in status
