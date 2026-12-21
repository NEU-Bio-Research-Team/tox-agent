"""Rollout flags, with an owner and an expiry date each.

A flag here is a *rollout* control: it selects between an old code path and a
new one while a change is being canaried, and it is deleted once the new path
is the only path. It is never a product setting, never a permission, and never
a way to keep two behaviours alive indefinitely — that is how compatibility
becomes the architecture (ADR 0009).

Two rules are enforced by ``tests/unit/test_rollout_flags.py`` rather than by
convention:

* every flag declares an ``owner`` and a ``remove_by`` date;
* ``remove_by`` is at most ``MAX_FLAG_LIFETIME_DAYS`` past ``added_on``, which
  is the two-release window the remediation plan allows.

A third reads the calendar: a flag past its ``remove_by`` is allowed only under a
recorded, unexpired exception (``flag_exceptions.py``), checked by the
``flag-lifecycle`` CI job on every event, the weekly schedule included.

The default *value* of a flag is the safe one — the behaviour that shipped
before the flag existed — so a deployment that sets nothing keeps running what
it ran yesterday.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from typing import Mapping

from .config import _bool  # single reader of the environment (platform/config.py's rule)

#: Two releases at the project's cadence. Longer than this and the flag is not
#: a rollout control, it is a fork.
MAX_FLAG_LIFETIME_DAYS = 90


@dataclass(frozen=True, slots=True)
class RolloutFlag:
    name: str
    env_var: str
    #: What turning it *on* does. Written for whoever reads it in an incident.
    description: str
    owner: str
    added_on: date
    remove_by: date
    default: bool = False
    #: What has to be true before the flag and the old path can be deleted.
    removal_condition: str = ""

    def enabled(self, overrides: Mapping[str, bool] | None = None) -> bool:
        if overrides is not None and self.name in overrides:
            return bool(overrides[self.name])
        return _bool(self.env_var, self.default)


def _flag(
    name: str,
    description: str,
    *,
    owner: str,
    removal_condition: str,
    default: bool = False,
    added_on: date = date(2026, 9, 13),
    remove_by: date = date(2026, 12, 12),
) -> RolloutFlag:
    return RolloutFlag(
        name=name,
        env_var=f"TOXAGENT_FLAG_{name.upper()}",
        description=description,
        owner=owner,
        added_on=added_on,
        remove_by=remove_by,
        default=default,
        removal_condition=removal_condition,
    )


#: The catalogue. Section numbers refer to the 2026-09-13 remediation plan.
FLAGS: tuple[RolloutFlag, ...] = (
    _flag(
        "external_worker_mode",
        "The API only enqueues run jobs; separate worker processes claim "
        "them. Off, the API process schedules runs in-process.",
        owner="platform",
        removal_condition="WS08 multi-replica drills pass and worker deployment is the default topology",
    ),
    _flag(
        "fixed_workflow_v1",
        "Issue #50 arm B: decision_support runs as a fixed workflow. The server "
        "reads the subject's artifacts, decides by rule whether to search, "
        "searches by fixed templates, reads the top records and their tables, "
        "notes what only the researcher can supply, and hands the material to "
        "one synthesis turn whose only tool is submit_grounded_answer -- the "
        "same tools, validator and gates as the agent. A study arm, never a "
        "product setting.",
        owner="backend-scientific",
        added_on=date(2026, 10, 21),
        remove_by=date(2027, 1, 18),
        removal_condition="the locked D-versus-B comparison has run on test",
    ),
)

#: Flags that have left the catalogue, with the value every deployment has now (2026-12-21,
#: the single-path reset). A study manifest or eval record from before it names them, so the
#: effective-product document still reports them (``retired: true``) and an old record can be
#: read against today's product. Nothing reads a retired flag; new code must not.
RETIRED: Mapping[str, bool] = {
    "answer_draft_v2": True,
    "claim_reviewer_v1": True,
    "release_gate_v1": True,
    "typed_stop_v1": True,
    "evidence_full_text_v1": True,
    "scientific_case_v1": True,
    "scientific_skills_v1": True,
    "subject_binding_v1": True,
    "subjectless_research_v1": True,
    "activity_replay_v1": True,
    "runtime_profile_selector_v2": True,
    "normalized_usage_v2": True,
    "evidence_pipeline_v2": True,
    "router_v2": True,
    "report_orchestrator_v2": True,
    "trust_envelope_v1": True,
    "decision_state_plan_tool": True,
    "decision_loop_v1": True,
    "skill_drafts_v1": True,
    "scientific_primitives_v1": True,
    "scientific_procedures_v1": True,
    "investigator_contract_v1": True,
}

_BY_NAME: dict[str, RolloutFlag] = {flag.name: flag for flag in FLAGS}


def flag(name: str) -> RolloutFlag:
    try:
        return _BY_NAME[name]
    except KeyError:
        raise KeyError(
            f"unknown rollout flag {name!r}; declare it in toxagent.platform.flags.FLAGS "
            "with an owner and a removal date"
        ) from None


def is_enabled(name: str, overrides: Mapping[str, bool] | None = None) -> bool:
    return flag(name).enabled(overrides)


def rollout_matrix() -> dict[str, dict[str, object]]:
    """The audit view: what each flag defaults to and when it must be gone."""
    return {
        item.name: {
            "env_var": item.env_var,
            "default": item.default,
            "owner": item.owner,
            "added_on": item.added_on.isoformat(),
            "remove_by": item.remove_by.isoformat(),
            "removal_condition": item.removal_condition,
        }
        for item in FLAGS
    }


def with_default(name: str, default: bool) -> RolloutFlag:
    """A copy of a flag with a different default — for tests and for a staged
    rollout where staging leads production."""
    return replace(flag(name), default=default)
