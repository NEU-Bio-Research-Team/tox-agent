"""A rollout flag past its removal date needs a recorded, unexpired exception (H6).

`test_rollout_flags.py` checks that no flag is *scheduled* to live more than 90 days.
Nothing read the calendar, so twelve flags were past `remove_by` on 2026-12-17 with every
build green. These pin the calendar-aware rule: an overdue flag without a valid exception
is a violation, an expired or malformed exception is a violation, and the registry as
committed covers exactly the flags the decision names, until exactly the instant it names.
"""
from __future__ import annotations

import importlib.util
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest
from toxagent.platform import flag_exceptions as fx
from toxagent.platform.flags import FLAGS, MAX_FLAG_LIFETIME_DAYS, RolloutFlag

UTC = timezone.utc
TODAY = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)


def _flag(name="f", remove_by=date(2026, 12, 1)) -> RolloutFlag:
    return RolloutFlag(name=name, env_var=f"TOXAGENT_FLAG_{name.upper()}", description="d",
                       owner="team", added_on=date(2026, 9, 13), remove_by=remove_by,
                       removal_condition="c")


def _exc(flag="f", **over) -> fx.FlagException:
    base = dict(flag=flag, maintainer="someone", reason="because", removal_condition="when",
                granted_on=date(2026, 12, 17), review_by=date(2026, 12, 28),
                expires_at=datetime(2026, 12, 31, 23, 59, tzinfo=UTC), decision="a decision")
    return fx.FlagException(**{**base, **over})


def test_every_rollout_flag_has_been_retired_so_the_committed_registry_is_empty():
    """The single-path reset (decisions.md, "One path"): no flag, so no exception, and the
    gate has nothing to say on any date. A new flag brings its own exception when it is
    overdue; the checks below run the rule on synthetic flags."""
    assert FLAGS == () and fx.EXCEPTIONS == ()
    for day in (date(2026, 12, 21), date(2027, 1, 20), date(2030, 1, 1)):
        assert fx.violations(datetime(day.year, day.month, day.day, 12, tzinfo=UTC)) == []
        assert fx.due_soon(datetime(day.year, day.month, day.day, 12, tzinfo=UTC)) == []


def test_a_flag_on_its_remove_by_day_is_not_overdue_and_the_day_after_is():
    flag = _flag(remove_by=date(2026, 12, 20))
    assert fx.violations(TODAY, [flag], []) == []
    assert len(fx.violations(TODAY + timedelta(days=1), [flag], [])) == 1


def test_an_overdue_flag_with_no_exception_is_a_violation_and_names_what_ends_it():
    (message,) = fx.violations(TODAY, [_flag()], [])
    assert message.startswith("f: past its remove_by 2026-12-01 and has no exception")
    assert "removal condition: c" in message


def test_a_valid_unexpired_exception_covers_an_overdue_flag():
    assert fx.violations(TODAY, [_flag()], [_exc()]) == []


def test_an_expired_exception_is_a_violation_even_when_the_flag_is_not_overdue():
    future_flag = _flag(remove_by=date(2027, 6, 1))
    late = datetime(2027, 1, 2, tzinfo=UTC)
    assert any("exception expired" in v for v in fx.violations(late, [future_flag], [_exc()]))


@pytest.mark.parametrize("field, value, reason", [
    ("maintainer", "", "maintainer is not filled in"),
    ("maintainer", "TBD", "maintainer is not filled in"),
    ("maintainer", " unassigned ", "maintainer is not filled in"),
    ("reason", "", "reason is not filled in"),
    ("removal_condition", "n/a", "removal_condition is not filled in"),
    ("decision", "", "decision is not filled in"),
    ("review_by", date(2026, 12, 31), "is not before it expires"),
    ("review_by", date(2026, 12, 1), "is before it was granted"),
    ("expires_at", datetime(2027, 3, 1, tzinfo=UTC), "a longer exception is a new decision"),
])
def test_a_malformed_exception_is_a_violation_and_does_not_cover_the_flag(field, value, reason):
    found = fx.violations(TODAY, [_flag()], [_exc(**{field: value})])
    assert any(reason in v for v in found), found
    assert any("past its remove_by" in v and "no valid, unexpired exception" in v for v in found)


def test_an_exception_without_a_timezone_is_refused_not_guessed():
    found = fx.violations(TODAY, [_flag()], [_exc(expires_at=datetime(2026, 12, 31, 23, 59))])
    assert any("no timezone" in v for v in found)


def test_an_exception_for_a_flag_that_does_not_exist_is_a_violation():
    found = fx.violations(TODAY, [_flag()], [_exc(), _exc(flag="gone")])
    assert any("unknown flag 'gone'" in v for v in found)


def test_two_exceptions_for_one_flag_are_a_violation():
    found = fx.violations(TODAY, [_flag()], [_exc(), _exc()])
    assert any("2 exceptions" in v for v in found)


def test_the_ninety_day_rule_is_untouched_by_exceptions():
    """An exception does not move `remove_by`: the schedule cap still holds for every flag."""
    for flag in FLAGS:
        assert (flag.remove_by - flag.added_on).days <= MAX_FLAG_LIFETIME_DAYS, flag.name


def test_a_naive_clock_is_read_as_utc():
    assert fx.violations(datetime(2026, 12, 17, 12, 0), [_flag()], [_exc()]) == []


def _report():
    path = Path(__file__).resolve().parents[2] / "scripts" / "flag_report.py"
    spec = importlib.util.spec_from_file_location("flag_report_for_check", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_the_check_command_exits_1_on_a_violation_and_0_otherwise(capsys, monkeypatch):
    report = _report()
    assert report.main(["--check", "--now", "2026-12-24T00:00:00"]) == 0  # naive = UTC
    assert "flag lifecycle OK" in capsys.readouterr().out
    overdue = fx.FlagException(
        flag="x", maintainer="m", reason="r", removal_condition="c",
        granted_on=date(2026, 12, 1), review_by=date(2026, 12, 5),
        expires_at=datetime(2026, 12, 10, tzinfo=UTC), decision="d")
    monkeypatch.setattr(fx, "EXCEPTIONS", (overdue,))
    assert report.main(["--check", "--now", "2027-01-21T00:00:00+00:00"]) == 1
    out = capsys.readouterr().out
    # An exception for a flag that no longer exists, and an expired one.
    assert out.count("::error") == 2 and "2 flag lifecycle violation(s)" in out


def test_the_report_without_check_still_exits_0_whatever_it_finds(capsys):
    assert _report().main(["--today", "2027-02-01"]) == 0


def test_an_exception_dated_in_the_future_covers_nothing_yet():
    future = _exc(granted_on=date(2026, 12, 22), review_by=date(2026, 12, 28))
    found = fx.violations(TODAY, [_flag()], [future])
    assert any("dated 2026-12-22, after today" in v for v in found)
    assert any("past its remove_by" in v for v in found)  # and the flag is still uncovered
    assert fx.violations(datetime(2026, 12, 22, 0, 1, tzinfo=UTC), [_flag()], [future]) == []
