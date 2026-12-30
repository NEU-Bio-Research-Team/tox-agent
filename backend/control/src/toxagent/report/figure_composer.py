"""Turn an answer's figure specs into figures, and refuse what the answer does not rest on.

A figure is drawn only from an observation the answer *cites*. A spec that
names another observation (or one of another session) is not drawn and says why,
so a figure cannot show a number the answer does not stand behind, and asking
for "the score bar" cannot be used to reach into a different compound's result.
"""
from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..domain import figure_spec as fs
from ..domain.observation import Observation, ObservationKind
from ..knowledge import Pack, decide_display
from ..knowledge.packs import PACKAGED_DIR
from .answer_visuals import STANDING_SCHEMA, AnswerVisual
from .evidence_table import render_evidence_table
from .score_visuals import render_score_bar

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ComposedFigure:
    figure_id: str
    revision: int
    created_by: str
    visual: AnswerVisual | None
    #: Why nothing was drawn, in the server's words, when ``visual`` is ``None``.
    reason: str | None = None


def _source_figure(spec: Mapping[str, Any], packs: Sequence[Pack]) -> tuple[AnswerVisual | None, str | None]:
    """A figure of a source, as the rights allow: the file if the product holds it and may
    show it, otherwise the caption, the licence and a link. Never a redrawn imitation."""
    import hashlib

    for pack in packs:
        for asset in pack.assets:
            if asset.asset_ref != spec["asset_ref"]:
                continue
            source = pack.source(asset.source_ref)
            decision = decide_display(asset, source, file_root=PACKAGED_DIR / pack.manifest.pack_id)
            data = {
                "type": "source_figure", "asset_ref": asset.asset_ref, "label": asset.label,
                "source": {"title": source.title if source else "", "doi": source.doi if source else None,
                           "pmid": source.pmid if source else None},
                "pack": {"pack_id": pack.manifest.pack_id, "approved": pack.manifest.approval.approved},
                "display": decision.to_dict(),
                "file_url": f"/v1/knowledge/assets/{asset.asset_ref}/file" if decision.mode.value == "embed" else None,
            }
            digest = hashlib.sha256(repr(sorted(data.items(), key=str)).encode()).hexdigest()
            caption = asset.caption if asset.rights.quote.value in ("allowed", "non_commercial") else ""
            return AnswerVisual(
                visual_id=f"vis_{digest[:16]}", kind=fs.KIND_SOURCE_FIGURE,
                title=f"{asset.label} - {source.title if source else asset.source_ref}", caption=caption,
                alt_text=f"{asset.label} of {source.title if source else asset.source_ref}. "
                         f"{caption}".strip(), svg="", observation_id="", content_sha256=digest,
                media_type="application/json", data=data), None
    return None, "no such figure in the knowledge packs"


def compose_spec_figures(
    figures: Sequence[Mapping[str, Any]],
    cited: Mapping[str, Observation],
    language: str = "en",
    *,
    packs: Sequence[Pack] = (),
    standing: Observation | None = None,
) -> list[ComposedFigure]:
    """One composed figure per active spec, in the order they were made.

    ``cited`` maps observation id to the observation, for exactly the ids the
    answer's claims cite.
    """
    composed: list[ComposedFigure] = []
    for row in figures:
        figure_id, kind = str(row["id"]), str(row["kind"])
        spec = row.get("spec") or {}
        revision, created_by = int(row.get("revision") or 1), str(row.get("created_by") or "server")
        visual: AnswerVisual | None = None
        reason: str | None = None
        try:
            if kind == fs.KIND_SCORE_BAR:
                wanted = spec.get("observation_id")
                pool = [cited[wanted]] if wanted in cited else (
                    [] if wanted else [o for o in cited.values() if o.kind is ObservationKind.PREDICTION])
                if not pool:
                    reason = "the answer does not cite a prediction to draw this from"
                for observation in pool:
                    visual = render_score_bar(observation, spec["endpoint"], spec.get("task"), language)
                    if visual is not None:
                        break
                if visual is None and reason is None:
                    reason = "the stored prediction has no score and threshold for this endpoint"
            elif kind == fs.KIND_EVIDENCE_TABLE:
                check = standing
                if check is None or check.schema_version != STANDING_SCHEMA \
                        or (spec.get("observation_id") and spec["observation_id"] != check.id):
                    reason = "the answer has no independent-evidence check to tabulate"
                else:
                    visual = render_evidence_table(check.canonical_payload, check.id, language)
                    reason = None if visual is not None else "the check holds no source to list"
            elif kind == fs.KIND_SOURCE_FIGURE:
                visual, reason = _source_figure(spec, packs)
            elif kind == fs.KIND_HIDE:
                continue  # a request not to show something; applied by the caller, drawn by no one
            else:
                reason = f"a {kind} figure is drawn by its own composer"
        except Exception:  # noqa: BLE001 - a figure is an addition to the answer
            log.exception("could not draw figure %s (%s)", figure_id, kind)
            reason = "the figure could not be drawn"
        composed.append(ComposedFigure(figure_id, revision, created_by, visual, reason))
    return composed
