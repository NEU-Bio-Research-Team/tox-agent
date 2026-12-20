"""Time-limited exceptions to a rollout flag's removal date, and the check that reads the calendar.

``flags.py`` caps a flag's *scheduled* life at 90 days, and a unit test checks the
schedule. Nothing used to read the calendar, so a flag could pass its ``remove_by`` and
every build stayed green (twelve had, by 2026-12-17). H6 of the recovery decisions
keeps the 90-day rule and adds this: a flag past its ``remove_by`` is allowed only
under a **recorded, time-limited exception** with a named maintainer, a reason, the
condition that ends it and a review date; an exception that has expired, or one that
is not well formed, is a violation like the overdue flag itself.

An exception is not approval to turn a flag on or to change a study arm. It says why a
flag has not been removed yet and who answers for that until a date. Renewal is a new
decision, written here with a new ``decision`` reference, not an edit that moves the
date: ``MAX_EXCEPTION_DAYS`` stops a record from granting itself years.

``violations`` is pure (the caller supplies the clock) and is run by
``scripts/flag_report.py --check``, which the ``flag-lifecycle`` CI job runs on every
event, the weekly schedule included.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Iterable, Sequence

from .flags import FLAGS, RolloutFlag

UTC = timezone.utc  # `datetime.UTC` is 3.11+; this package supports 3.10

#: No exception outlives this many days from the day it was granted. Longer is a
#: different decision, made in the open, not a longer date on the same record.
MAX_EXCEPTION_DAYS = 30

#: Values that look like a name and are not one.
_PLACEHOLDERS = frozenset({"", "tbd", "todo", "n/a", "na", "none", "unassigned", "unknown", "?"})

#: A flag due within this many days is reported as a warning before it is a violation.
WARN_WITHIN_DAYS = 14


@dataclass(frozen=True, slots=True)
class FlagException:
    flag: str
    #: The person who answers for the flag until ``expires_at`` (a name or account, not a team).
    maintainer: str
    #: Why the flag has not been removed or promoted.
    reason: str
    #: What has to be true to end the exception: remove the flag, or promote it.
    removal_condition: str
    granted_on: date
    #: The date by which the exception must have been reviewed. Before ``expires_at``.
    review_by: date
    expires_at: datetime
    #: Where the exception was authorised (a decision record), so a renewal is visible.
    decision: str


def _utc(moment: datetime) -> datetime:
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


def exception_problems(item: FlagException) -> list[str]:
    """Why a record is not a valid exception, whatever the clock says."""
    problems: list[str] = []
    for label, value in (("maintainer", item.maintainer), ("reason", item.reason),
                         ("removal_condition", item.removal_condition),
                         ("decision", item.decision)):
        if value.strip().lower() in _PLACEHOLDERS:
            problems.append(f"{label} is not filled in")
    if item.expires_at.tzinfo is None:
        problems.append("expires_at has no timezone (it is a UTC instant)")
        return problems
    expires = item.expires_at.astimezone(UTC)
    if expires.date() > item.granted_on + timedelta(days=MAX_EXCEPTION_DAYS):
        problems.append(
            f"expires {expires.date()}, more than {MAX_EXCEPTION_DAYS} days after it was "
            f"granted on {item.granted_on}: a longer exception is a new decision"
        )
    if item.review_by >= expires.date():
        problems.append(f"review_by {item.review_by} is not before it expires ({expires:%Y-%m-%d})")
    if item.review_by < item.granted_on:
        problems.append(f"review_by {item.review_by} is before it was granted")
    return problems


def violations(
    now: datetime,
    flags: Iterable[RolloutFlag] | None = None,
    exceptions: Sequence[FlagException] | None = None,
) -> list[str]:
    """Every way the flag catalogue and the exception registry break the lifecycle rule at ``now``.

    Empty means nothing needs attention. ``now`` must be a UTC instant (a naive value
    is read as UTC)."""
    now = _utc(now).astimezone(UTC)
    flags = tuple(FLAGS if flags is None else flags)
    exceptions = tuple(EXCEPTIONS if exceptions is None else exceptions)
    known = {flag.name for flag in flags}
    by_flag: dict[str, list[FlagException]] = {}
    for item in exceptions:
        by_flag.setdefault(item.flag, []).append(item)

    out: list[str] = []
    for name, records in sorted(by_flag.items()):
        if name not in known:
            out.append(f"exception for unknown flag {name!r}: remove the record")
        if len(records) > 1:
            out.append(f"{name}: {len(records)} exceptions; there is one, and a renewal replaces it")
    today = now.date()
    for item in exceptions:
        for problem in exception_problems(item):
            out.append(f"{item.flag}: exception is not valid: {problem}")
        if item.granted_on > today:
            out.append(f"{item.flag}: exception is dated {item.granted_on}, after today "
                       f"({today}); it covers nothing until then")
        if item.expires_at.tzinfo is not None and _utc(item.expires_at) <= now:
            out.append(
                f"{item.flag}: exception expired {item.expires_at.astimezone(UTC):%Y-%m-%d %H:%M} UTC; "
                "remove or promote the flag, or record a new decision"
            )
    for flag in flags:
        if flag.remove_by >= today:
            continue
        records = by_flag.get(flag.name, [])
        live = [r for r in records
                if r.expires_at.tzinfo is not None and _utc(r.expires_at) > now
                and r.granted_on <= today and not exception_problems(r)]
        if not live:
            covered = "has no valid, unexpired exception" if records else "has no exception"
            out.append(
                f"{flag.name}: past its remove_by {flag.remove_by} and {covered} "
                f"(owner {flag.owner}; removal condition: {flag.removal_condition})"
            )
    return out


def due_soon(now: datetime, flags: Iterable[RolloutFlag] | None = None,
             window_days: int = WARN_WITHIN_DAYS) -> list[str]:
    """Flags that reach ``remove_by`` within ``window_days`` with no exception: a warning
    ahead of the violation, so a disposition is made while there is still time."""
    today = _utc(now).astimezone(UTC).date()
    excepted = {item.flag for item in EXCEPTIONS}
    return [
        f"{flag.name}: remove_by {flag.remove_by} is in {(flag.remove_by - today).days} day(s) "
        "and it has no exception"
        for flag in (FLAGS if flags is None else flags)
        if 0 <= (flag.remove_by - today).days <= window_days and flag.name not in excepted
    ]


_DECISION = "docs/internal/recovery/decisions.md, H6 (2026-12-17)"
_GRANTED = date(2026, 12, 17)
_REVIEW_BY = date(2026, 12, 28)
_EXPIRES = datetime(2026, 12, 31, 23, 59, tzinfo=UTC)
_MAINTAINER = "MinhQuangQu"
_DECISION_SIX = "docs/internal/recovery/decisions.md, the six flags due 2026-12-23 (2026-12-20)"
_GRANTED_SIX = date(2026, 12, 20)


def _exception(flag: str, reason: str, removal_condition: str, *,
               granted_on: date = _GRANTED, decision: str = _DECISION) -> FlagException:
    return FlagException(
        flag=flag, maintainer=_MAINTAINER, reason=reason, removal_condition=removal_condition,
        granted_on=granted_on, review_by=_REVIEW_BY, expires_at=_EXPIRES, decision=decision,
    )


def _exception_six(flag: str, reason: str, removal_condition: str) -> FlagException:
    return _exception(flag, reason, removal_condition,
                      granted_on=_GRANTED_SIX, decision=_DECISION_SIX)


#: The temporary exceptions H6 authorises for the twelve flags past their ``remove_by`` on
#: 2026-12-17, and those decided on 2026-12-20 for the six due on 2026-12-23. All end at the
#: same instant, so they are one review. They are for the flags as they are and their existing
#: removal conditions; they are not approval to turn a flag on or to change a study arm.
EXCEPTIONS: tuple[FlagException, ...] = (
    _exception(
        "evidence_pipeline_v2",
        "Gates no behaviour since it was declared, but feeds the effective-product hash and "
        "the study manifests; removing it unmigrated would change both.",
        "A compatible migration preserves effective-product hashes and historical study "
        "resumption; then prepare removal.",
    ),
    _exception(
        "router_v2",
        "Gates no behaviour since it was declared, but feeds the effective-product hash and "
        "the study manifests; removing it unmigrated would change both.",
        "A compatible migration preserves effective-product hashes and historical study "
        "resumption; then prepare removal.",
    ),
    _exception(
        "answer_draft_v2",
        "A comparison arm of the study protocol.",
        "The stated evidence and a compatible arm migration exist.",
    ),
    _exception(
        "report_orchestrator_v2",
        "A comparison arm of the study protocol.",
        "The stated evidence and a compatible arm migration exist.",
    ),
    _exception(
        "decision_state_plan_tool",
        "A comparison arm of the study protocol.",
        "The stated evidence and a compatible arm migration exist.",
    ),
    _exception(
        "investigator_contract_v1",
        "A comparison arm of the study protocol.",
        "The stated evidence and a compatible arm migration exist.",
    ),
    _exception(
        "scientific_procedures_v1",
        "A comparison arm of the study protocol.",
        "The stated evidence and a compatible arm migration exist.",
    ),
    _exception(
        "decision_loop_v1",
        "A comparison arm of the study protocol.",
        "The stated evidence and a compatible arm migration exist.",
    ),
    _exception(
        "trust_envelope_v1",
        "A security control, kept in the rollout catalogue and not reclassified as an "
        "experiment arm.",
        "The stated security evaluation is obtained; then promote or remove.",
    ),
    _exception(
        "runtime_profile_selector_v2",
        "Deployment condition not yet verified; the missing-environment and OFF paths are "
        "not covered by tests.",
        "Deployment is verified and the missing-environment and OFF paths are covered; then "
        "promote or remove.",
    ),
    _exception(
        "normalized_usage_v2",
        "Dashboard condition not yet verified; the missing-environment and OFF paths are not "
        "covered by tests.",
        "The dashboard condition is verified and the missing-environment and OFF paths are "
        "covered; then promote or remove.",
    ),
    _exception(
        "external_worker_mode",
        "Kept off. Its checked-in overlay has never loaded, so it cannot be promoted as it is.",
        "That topology is brought back into scope and its overlay is repaired and tested; "
        "until then it stays off.",
    ),
    _exception_six(
        "claim_reviewer_v1",
        "Its removal condition needs the lab's unsupported-claim grades, which do not exist. "
        "The public stack sets it on (H4), which is not a promotion.",
        "The reviewer's not_supported verdicts are compared with the lab's grades, without a "
        "rise in deadline failures; then promote or remove.",
    ),
    _exception_six(
        "scientific_case_v1",
        "The paired comparison study graded by the lab has not been run.",
        "The lab-graded paired study shows no rise in unsupported claims or false reassurance "
        "and TAB-Suite core has no critical pass-to-fail; then promote or remove.",
    ),
    _exception_six(
        "subjectless_research_v1",
        "The paired run on literature-only questions has not been made.",
        "That run shows no rise in uncited or off-topic claims against the clarification "
        "baseline; then promote or remove.",
    ),
    _exception_six(
        "scientific_primitives_v1",
        "The cases that need an exposure margin or measured potency have not been evaluated.",
        "On those cases answers cite the computed or looked-up value with no rise in "
        "unsupported claims; then promote or remove.",
    ),
    _exception_six(
        "scientific_skills_v1",
        "The per-skill paired ablation (no skill, static, dynamic) has not been run.",
        "The ablation shows gain on each skill's positive cases with no rise in unsupported "
        "claims, false reassurance or false triggers; then promote or remove.",
    ),
    _exception_six(
        "skill_drafts_v1",
        "No reviewer has promoted a draft and the model-proposed drafts have not been judged.",
        "A reviewer has promoted a draft through the flow and the reviewed drafts are judged "
        "useful; then promote or remove.",
    ),
)
