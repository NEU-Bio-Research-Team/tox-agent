"""Which rollout flags are past their removal date, and what each profile defaults to.

Read-only, and it exits 0 whatever it finds: it reports, it does not gate (a bad
`--today` is an argument error, exit 2). `tests/unit/test_rollout_flags.py` checks
that no flag is *scheduled* to live more than 90 days; no test or gate reads the
calendar (only the effective-product endpoint reports `expired`), so a flag can pass
its `remove_by` and every build stays green. This is how to see that without reading
`flags.py`. It imports the control package, so it needs it importable, for example
after `pip install -e backend/control`.

    python backend/control/scripts/flag_report.py
    python backend/control/scripts/flag_report.py --today 2026-12-23

The three profiles disagree on purpose (flags.py: off, user-ai.yaml: on,
benchmark.yaml: off); a flag an overlay does not list shows `-`.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Iterable, Mapping
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OVERLAYS = {
    "user-ai": REPO / "devops" / "compose" / "user-ai.yaml",
    "benchmark": REPO / "devops" / "compose" / "benchmark.yaml",
}
_DEFAULT = re.compile(r"TOXAGENT_FLAG_([A-Z0-9_]+):\s*\$\{TOXAGENT_FLAG_[A-Z0-9_]+:-([01])\}")


def overlay_defaults(text: str) -> dict[str, bool]:
    """Flag defaults a compose overlay declares as `${TOXAGENT_FLAG_X:-1}`."""
    return {name.lower(): value == "1" for name, value in _DEFAULT.findall(text)}


def rows(flags: Iterable, today: date, overlays: Mapping[str, Mapping[str, bool]]) -> list[dict]:
    out = []
    for flag in flags:
        out.append({
            "name": flag.name,
            "code": flag.default,
            "overlays": {label: defaults.get(flag.name) for label, defaults in overlays.items()},
            "remove_by": flag.remove_by,
            "days_left": (flag.remove_by - today).days,
            "removal_condition": flag.removal_condition,
        })
    return sorted(out, key=lambda row: (row["days_left"], row["name"]))


def _cell(value: bool | None) -> str:
    return "-" if value is None else ("on" if value else "off")


def render(report: list[dict], today: date, window_days: int = 14) -> str:
    overdue = [r for r in report if r["days_left"] < 0]
    soon = [r for r in report if 0 <= r["days_left"] <= window_days]
    labels = list(report[0]["overlays"]) if report else []
    lines = [
        f"{len(report)} flags on {today}: {len(overdue)} past remove_by, "
        f"{len(soon)} due within {window_days} days",
        "",
        f"{'flag':28} {'remove_by':10} {'days':>5}  {'code':4} "
        + " ".join(f"{label:9}" for label in labels),
    ]
    for r in report:
        lines.append(
            f"{r['name']:28} {r['remove_by']!s:10} {r['days_left']:>5}  {_cell(r['code']):4} "
            + " ".join(f"{_cell(r['overlays'][label]):9}" for label in labels)
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--today", type=date.fromisoformat, default=date.today())
    args = parser.parse_args(argv)
    from toxagent.platform.flags import FLAGS

    overlays = {
        label: overlay_defaults(path.read_text(encoding="utf-8")) if path.is_file() else {}
        for label, path in OVERLAYS.items()
    }
    print(render(rows(FLAGS, args.today, overlays), args.today))
    return 0


if __name__ == "__main__":
    sys.exit(main())
