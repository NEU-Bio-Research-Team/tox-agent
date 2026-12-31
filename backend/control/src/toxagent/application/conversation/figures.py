"""Adding and taking away a figure beside an answer (M3).

One place, used by the HTTP route and by the conversation ("bỏ phần chất gần
giống", "đổi sang dạng bảng"), so what a reader may ask for does not depend on
how they asked. A figure is a spec (``domain/figure_spec``); a request is
checked against what the answer actually rests on before a row is written, and
nothing is ever edited: a changed figure is a new row that supersedes the old.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

from ...domain import figure_spec as fs
from ...domain.answer import GroundedAnswer
from ...domain.errors import InvalidRequest, NotFound
from ...domain.ids import ANSWER_FIGURE, new_id
from ...domain.observation import ObservationKind
from ...knowledge import Pack
from ...report.answer_visuals import standing_observation


async def add_figure(
    uow, *, session_id: str, answer: GroundedAnswer, kind: str, spec: Mapping[str, Any],
    created_by: str, now: datetime, packs: Sequence[Pack] = (),
    replace_figure_id: str | None = None,
) -> dict[str, Any]:
    """Record one figure for ``answer``, or return the identical one already shown."""
    if kind not in fs.CREATABLE:
        raise InvalidRequest(f"a figure of kind {kind!r} cannot be asked for; the kinds are "
                             f"{', '.join(fs.CREATABLE)}")
    try:
        clean = fs.validate(kind, dict(spec))
    except fs.InvalidFigureSpec as exc:
        raise InvalidRequest(str(exc)) from None

    cited = {}
    for observation_id in sorted(answer.cited_observation_ids):
        found = await uow.observations.get(observation_id, session_id=session_id)
        if found is not None:
            cited[found.id] = found
    run_observations = list(await uow.observations.list_for_run(answer.run_id))
    check = standing_observation(run_observations, answer.cited_observation_ids)

    if kind == fs.KIND_SCORE_BAR:
        predictions = [o for o in cited.values() if o.kind is ObservationKind.PREDICTION]
        wanted = clean.get("observation_id")
        match = next((o for o in predictions if (not wanted or o.id == wanted)
                      and clean["endpoint"] in ((o.canonical_payload or {}).get("predictions") or {})),
                     None)
        if match is None:
            raise InvalidRequest("this answer does not cite a stored prediction that holds "
                                 f"{clean['endpoint']}; a figure draws only what its answer rests on")
        clean["observation_id"] = match.id
    elif kind == fs.KIND_EVIDENCE_TABLE:
        if check is None:
            raise InvalidRequest("this answer has no independent-evidence check to list the sources of")
        clean["observation_id"] = check.id
    elif kind == fs.KIND_SOURCE_FIGURE:
        if not any(a.asset_ref == clean["asset_ref"] for pack in packs for a in pack.assets):
            raise NotFound("no such figure in the knowledge packs", asset_ref=clean["asset_ref"])
    elif kind == fs.KIND_HIDE and check is None:
        raise InvalidRequest("there is no independent-evidence figure on this answer to hide")

    existing = list(await uow.answer_figures.list_for_answer(answer.id))
    for row in existing:
        if row["kind"] == kind and row["spec"] == clean:
            return {"figure_id": row["id"], "kind": kind, "revision": row["revision"], "created": False}
    revision, supersedes = 1, None
    if replace_figure_id:
        old = await uow.answer_figures.get(replace_figure_id, answer_id=answer.id)
        if old is None or old["status"] != "active":
            raise NotFound("no such active figure on this answer", figure_id=replace_figure_id)
        await uow.answer_figures.set_status(replace_figure_id, "superseded")
        revision, supersedes = int(old["revision"]) + 1, replace_figure_id
    figure_id = new_id(ANSWER_FIGURE)
    await uow.answer_figures.add(
        figure_id=figure_id, session_id=session_id, answer_id=answer.id, kind=kind, spec=clean,
        created_by=created_by, now=now, revision=revision, supersedes_id=supersedes)
    return {"figure_id": figure_id, "kind": kind, "revision": revision, "created": True}


async def remove_figure(uow, *, answer_id: str, figure_id: str) -> None:
    row = await uow.answer_figures.get(figure_id, answer_id=answer_id)
    if row is None or row["status"] != "active":
        raise NotFound("no such active figure on this answer", figure_id=figure_id)
    await uow.answer_figures.set_status(figure_id, "removed")
