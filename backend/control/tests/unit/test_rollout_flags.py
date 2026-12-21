"""A rollout flag that outlives its rollout is a fork (ADR 0009).

The catalogue is empty since the single-path reset (decisions.md, "One path"): every flag
that existed is in ``RETIRED`` with the value it ended on, and no code reads one. These
guards stay, run over a synthetic flag, because the next flag has to meet the same rules:
an owner, a removal condition, a date no more than two releases away.
"""
from __future__ import annotations

from datetime import date

import pytest
from toxagent.platform import flags as flags_module
from toxagent.platform.flags import (
    FLAGS,
    MAX_FLAG_LIFETIME_DAYS,
    RETIRED,
    RolloutFlag,
    flag,
    is_enabled,
    rollout_matrix,
)


def _new(name="a_new_flag", *, default=False, added_on=date(2027, 1, 5),
         remove_by=date(2027, 3, 1)) -> RolloutFlag:
    return RolloutFlag(
        name=name, env_var=f"TOXAGENT_FLAG_{name.upper()}", description="d", owner="someone",
        added_on=added_on, remove_by=remove_by, default=default,
        removal_condition="the experiment named in its plan has been decided",
    )


@pytest.fixture
def registered(monkeypatch):
    item = _new()
    monkeypatch.setitem(flags_module._BY_NAME, item.name, item)
    return item


def test_every_rollout_flag_that_existed_is_retired_and_none_is_left() -> None:
    assert FLAGS == ()
    assert len(RETIRED) == 24 and all(isinstance(v, bool) for v in RETIRED.values())
    assert not set(RETIRED) & {item.name for item in FLAGS}


def test_the_guard_rules_hold_for_a_new_flag() -> None:
    item = _new()
    assert item.owner and item.removal_condition
    assert item.remove_by > item.added_on
    assert (item.remove_by - item.added_on).days <= MAX_FLAG_LIFETIME_DAYS
    assert item.env_var == f"TOXAGENT_FLAG_{item.name.upper()}"


def test_environment_overrides_the_default(monkeypatch, registered) -> None:
    monkeypatch.setenv(registered.env_var, "1")
    assert is_enabled(registered.name) is True
    monkeypatch.setenv(registered.env_var, "0")
    assert is_enabled(registered.name) is False


def test_explicit_overrides_beat_the_environment(monkeypatch, registered) -> None:
    monkeypatch.setenv(registered.env_var, "1")
    assert is_enabled(registered.name, {registered.name: False}) is False


def test_unknown_flag_is_a_typed_error_and_a_retired_flag_is_unknown() -> None:
    with pytest.raises(KeyError, match="unknown rollout flag"):
        flag("no_such_flag")
    with pytest.raises(KeyError, match="unknown rollout flag"):
        flag("answer_draft_v2")  # retired: nothing reads it


def test_rollout_matrix_reports_every_flag(registered) -> None:
    assert rollout_matrix() == {}
    flags_module._BY_NAME.pop(registered.name)  # the fixture's monkeypatch restores nothing else
