"""The flag report says what the lifecycle test cannot: which flags are overdue today.

test_rollout_flags.py bounds how long a flag may be *scheduled* to live. It does
not look at the calendar, so twelve flags sat past `remove_by` with every build
green. The report is read-only and exits 0 on purpose; these pin what it reports.
"""
from datetime import date

from toxagent.platform.flags import FLAGS, RolloutFlag

import flag_report  # backend/control/scripts, on the test path


def _flag(name: str, remove_by: date, default: bool = False) -> RolloutFlag:
    return RolloutFlag(
        name=name, env_var="TOXAGENT_FLAG_" + name.upper(), description="d", owner="o",
        added_on=date(2026, 9, 1), remove_by=remove_by,
        removal_condition="when it is done", default=default,
    )


def test_a_flag_past_remove_by_has_negative_days_and_sorts_first():
    report = flag_report.rows(
        [_flag("later", date(2027, 1, 1)), _flag("overdue", date(2026, 12, 12))],
        date(2026, 12, 17), {},
    )
    assert [r["name"] for r in report] == ["overdue", "later"]
    assert report[0]["days_left"] == -5


def test_the_summary_counts_overdue_and_due_soon():
    report = flag_report.rows(
        [_flag("a", date(2026, 12, 12)), _flag("b", date(2026, 12, 23)), _flag("c", date(2027, 3, 1))],
        date(2026, 12, 17), {},
    )
    first = flag_report.render(report, date(2026, 12, 17)).splitlines()[0]
    assert "1 past remove_by" in first and "1 due within 14 days" in first


def test_overlay_defaults_are_read_as_the_compose_files_declare_them():
    text = (
        "      TOXAGENT_FLAG_ANSWER_DRAFT_V2: ${TOXAGENT_FLAG_ANSWER_DRAFT_V2:-1}\n"
        "      TOXAGENT_FLAG_ROUTER_V2: ${TOXAGENT_FLAG_ROUTER_V2:-0}\n"
        "      TOXAGENT_RUN_DEADLINE_S: ${TOXAGENT_RUN_DEADLINE_S:-}\n"
    )
    assert flag_report.overlay_defaults(text) == {"answer_draft_v2": True, "router_v2": False}


def test_a_flag_an_overlay_does_not_list_shows_as_absent():
    report = flag_report.rows([_flag("x", date(2027, 1, 1))], date(2026, 12, 17), {"user-ai": {}})
    assert report[0]["overlays"] == {"user-ai": None}
    assert " -" in flag_report.render(report, date(2026, 12, 17)).splitlines()[-1]


def test_it_reports_and_never_fails_the_build(capsys):
    assert flag_report.main(["--today", "2030-01-01"]) == 0  # every flag is overdue by then
    out = capsys.readouterr().out
    assert f"{len(FLAGS)} flags on 2030-01-01: {len(FLAGS)} past remove_by" in out
