"""Which rollout flags are past their removal date, and what each profile defaults to.

Read-only. Without `--check` it exits 0 whatever it finds: it reports (a bad `--today`
is an argument error, exit 2). `tests/unit/test_rollout_flags.py` checks that no flag is
*scheduled* to live more than 90 days; that does not read the calendar, so a flag could
pass its `remove_by` and every build stayed green. `--check` is the calendar-aware gate
(H6): it exits 1 if a flag is past its `remove_by` with no valid, unexpired exception
in `toxagent.platform.flag_exceptions`, or if an exception has expired or is not well
formed, and warns about flags due within 14 days that have none. The `flag-lifecycle` CI
job runs it on every event, the weekly schedule included. It imports the control
package, so it needs it importable, for example after `pip install -e backend/control`.

    python backend/control/scripts/flag_report.py
    python backend/control/scripts/flag_report.py --today 2026-12-23
    python backend/control/scripts/flag_report.py --check [--now 2026-12-24T00:00:00+00:00]

The three profiles disagree on purpose (flags.py: off, user-ai.yaml: on,
benchmark.yaml: off); a flag an overlay does not list shows `-`.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Iterable, Mapping
from datetime import date, datetime, timezone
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


def check(now: datetime) -> int:
    """The calendar-aware gate: print what breaks the lifecycle rule at ``now``; 1 if anything."""
    from toxagent.platform import flag_exceptions

    problems = flag_exceptions.violations(now)
    warnings = flag_exceptions.due_soon(now)
    for text in problems:
        print(f"::error title=flag lifecycle::{text}")
    for text in warnings:
        print(f"::warning title=flag lifecycle::{text}")
    stamp = now.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    if problems:
        print(f"{len(problems)} flag lifecycle violation(s) at {stamp}; "
              f"{len(warnings)} flag(s) due soon without an exception")
        return 1
    print(f"flag lifecycle OK at {stamp}; {len(warnings)} flag(s) due soon without an exception")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--today", type=date.fromisoformat, default=date.today())
    parser.add_argument("--check", action="store_true",
                        help="exit 1 on an overdue flag with no valid exception, or an expired one")
    parser.add_argument("--now", type=datetime.fromisoformat, default=None,
                        help="the instant --check reads, ISO 8601 (default: now; no timezone = UTC)")
    args = parser.parse_args(argv)
    if args.check:
        now = args.now or datetime.now(timezone.utc)
        return check(now if now.tzinfo is not None else now.replace(tzinfo=timezone.utc))
    from toxagent.platform.flags import FLAGS

    overlays = {
        label: overlay_defaults(path.read_text(encoding="utf-8")) if path.is_file() else {}
        for label, path in OVERLAYS.items()
    }
    print(render(rows(FLAGS, args.today, overlays), args.today))
    return 0


if __name__ == "__main__":
    sys.exit(main())
