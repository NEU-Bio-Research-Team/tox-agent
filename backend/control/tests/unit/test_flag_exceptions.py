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
RENEWED = datetime(2026, 12, 21, 12, 0, tzinfo=UTC)  # the day the eighteen were renewed
RENEWED_EXPIRY = datetime(2027, 1, 20, 23, 59, tzinfo=UTC)  # 30 days from the 2026-12-21 grant
#: The twelve flags past their remove_by on 2026-12-17, as decisions.md H6 lists them.
DECIDED = {
    "evidence_pipeline_v2", "router_v2", "answer_draft_v2", "report_orchestrator_v2",
    "decision_state_plan_tool", "investigator_contract_v1", "scientific_procedures_v1",
    "decision_loop_v1", "trust_envelope_v1", "runtime_profile_selector_v2",
    "normalized_usage_v2", "external_worker_mode",
}
DUE_1223 = {"claim_reviewer_v1", "scientific_case_v1", "scientific_primitives_v1",
            "scientific_skills_v1", "skill_drafts_v1", "subjectless_research_v1"}
#: Not overdue yet, so no exception: they need a decision at the 2027-01-13 review.
DUE_0118 = {"evidence_full_text_v1", "activity_replay_v1", "release_gate_v1", "typed_stop_v1",
            "subject_binding_v1", "fixed_workflow_v1"}


def _flag(name="f", remove_by=date(2026, 12, 1)) -> RolloutFlag:
    return RolloutFlag(name=name, env_var=f"TOXAGENT_FLAG_{name.upper()}", description="d",
                       owner="team", added_on=date(2026, 9, 13), remove_by=remove_by,
                       removal_condition="c")


def _exc(flag="f", **over) -> fx.FlagException:
    base = dict(flag=flag, maintainer="someone", reason="because", removal_condition="when",
                granted_on=date(2026, 12, 17), review_by=date(2026, 12, 28),
                expires_at=datetime(2026, 12, 31, 23, 59, tzinfo=UTC), decision="a decision")
    return fx.FlagException(**{**base, **over})


def test_the_committed_registry_covers_exactly_the_eighteen_decided_flags():
    assert {e.flag for e in fx.EXCEPTIONS} == DECIDED | DUE_1223
    assert len(fx.EXCEPTIONS) == len(DECIDED) + len(DUE_1223)
    assert {f.name for f in FLAGS if f.remove_by < RENEWED.date()} == DECIDED
    assert {f.name for f in FLAGS if f.remove_by == date(2026, 12, 23)} == DUE_1223
    assert {f.name for f in FLAGS if f.remove_by == date(2027, 1, 18)} == DUE_0118


def test_every_committed_exception_is_well_formed_and_ends_at_the_decided_instant():
    for item in fx.EXCEPTIONS:
        assert fx.exception_problems(item) == [], item.flag
        assert item.expires_at == RENEWED_EXPIRY
        assert item.granted_on == date(2026, 12, 21) and item.review_by == date(2027, 1, 13)
        assert item.review_by < item.expires_at.date()
        assert item.maintainer == "MinhQuangQu" and "decisions.md" in item.decision


def test_once_all_eighteen_are_decided_nothing_needs_attention():
    assert fx.violations(RENEWED) == []
    assert fx.due_soon(RENEWED) == []


def test_the_six_flags_due_on_the_23rd_stay_covered_the_day_after():
    assert fx.violations(datetime(2026, 12, 24, 0, 0, tzinfo=UTC)) == []


def test_every_exception_expires_at_the_decided_minute_and_the_gate_goes_red():
    just_before = fx.violations(datetime(2027, 1, 20, 23, 58, tzinfo=UTC))
    assert {v.split(":")[0] for v in just_before} <= DUE_0118  # the eighteen are still covered
    at = fx.violations(datetime(2027, 1, 20, 23, 59, tzinfo=UTC))
    assert {v.split(":")[0] for v in at if "exception expired" in v} == DECIDED | DUE_1223
    # The six due on 2027-01-18 are overdue by then too, and no exception covers them.
    assert {v.split(":")[0] for v in at if "past its remove_by" in v} == (
        DECIDED | DUE_1223 | DUE_0118)


def test_the_six_flags_due_on_2027_01_18_are_warned_ahead_and_go_red_the_day_after():
    """They are not covered by the renewal: the 2027-01-13 review has to decide them."""
    assert {w.split(":")[0] for w in fx.due_soon(datetime(2027, 1, 4, tzinfo=UTC))} == DUE_0118
    assert fx.violations(datetime(2027, 1, 18, 23, 59, tzinfo=UTC)) == []
    red = fx.violations(datetime(2027, 1, 19, 0, 0, tzinfo=UTC))
    assert {v.split(":")[0] for v in red} == DUE_0118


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


def test_the_check_command_exits_1_on_a_violation_and_0_otherwise(capsys):
    report = _report()
    assert report.main(["--check", "--now", "2026-12-24T00:00:00"]) == 0  # naive = UTC
    assert "flag lifecycle OK" in capsys.readouterr().out
    assert report.main(["--check", "--now", "2027-01-21T00:00:00+00:00"]) == 1
    out = capsys.readouterr().out
    # Eighteen exceptions expired, the eighteen flags they covered are overdue, and so are
    # the six that fell due on 2027-01-18 and were never covered.
    assert out.count("::error") == 42 and "42 flag lifecycle violation(s)" in out


def test_the_report_without_check_still_exits_0_whatever_it_finds(capsys):
    assert _report().main(["--today", "2027-02-01"]) == 0


def test_an_exception_dated_in_the_future_covers_nothing_yet():
    future = _exc(granted_on=date(2026, 12, 22), review_by=date(2026, 12, 28))
    found = fx.violations(TODAY, [_flag()], [future])
    assert any("dated 2026-12-22, after today" in v for v in found)
    assert any("past its remove_by" in v for v in found)  # and the flag is still uncovered
    assert fx.violations(datetime(2026, 12, 22, 0, 1, tzinfo=UTC), [_flag()], [future]) == []
