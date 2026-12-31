"""The reviewed knowledge packs: what is held, and the original of a figure (M2/M3).

Read-only. The packs are files shipped with the product; what a reader gets here
is what a pack says about itself -- its version and approval, a source's rights
and, for a figure, the decision on how it may be shown. A figure's bytes leave
the server only when that decision is ``embed``; otherwise the reader gets the
caption, the licence and a link to the original.
"""
from __future__ import annotations

from fastapi import Depends, Query, Request
from fastapi.responses import FileResponse

from ...application.policy import Actor
from ...domain.errors import NotFound
from ...knowledge import Pack, asset_file, decide_display
from ...knowledge.packs import PACKAGED_DIR
from ..responses import KnowledgeAssetList, KnowledgePackList
from ._common import _services, actor, router


async def _packs(request: Request) -> tuple[Pack, ...]:
    return await _services(request).knowledge.all_packs()


def _asset_view(pack: Pack, asset, purpose: str) -> dict:
    source = pack.source(asset.source_ref)
    decision = decide_display(asset, source, file_root=PACKAGED_DIR / pack.manifest.pack_id,
                              purpose=purpose)
    return {
        "asset_ref": asset.asset_ref, "kind": asset.kind, "label": asset.label,
        "caption": asset.caption if asset.rights.quote.value in ("allowed", "non_commercial")
        else "", "panel": asset.panel,
        "source": {"source_ref": asset.source_ref, "title": source.title if source else "",
                   "doi": source.doi if source else None, "pmid": source.pmid if source else None,
                   "url": source.url if source else ""},
        "pack": {"pack_id": pack.manifest.pack_id, "version": pack.manifest.version,
                 "approved": pack.manifest.approval.approved,
                 "origin": pack.manifest.origin},
        "rights": asset.rights.to_dict(), "display": decision.to_dict(),
    }


@router.get("/knowledge/packs", responses={200: {"model": KnowledgePackList}})
async def list_knowledge_packs(request: Request, principal: Actor = Depends(actor)):
    """Which packs this deployment retrieves from, and what each is."""
    return {"packs": [{
        **{k: v for k, v in pack.manifest.to_dict().items() if k != "notes"},
        "notes": pack.manifest.notes, "sources": len(pack.sources),
        "passages": len(pack.passages), "assets": len(pack.assets),
    } for pack in await _packs(request)]}


@router.get("/knowledge/assets", responses={200: {"model": KnowledgeAssetList}})
async def list_knowledge_assets(
    request: Request,
    source_ref: str | None = Query(None, max_length=120),
    doi: str | None = Query(None, max_length=120),
    pmid: str | None = Query(None, max_length=20),
    label: str | None = Query(None, max_length=80),
    purpose: str = Query("project_view", pattern="^(project_view|export)$"),
    principal: Actor = Depends(actor),
):
    """The figures and tables the packs hold for a source, each with how it may
    be shown. A figure is found by its source and its own label ("Figure 2"),
    never by what it looks like."""
    found = []
    for pack in await _packs(request):
        for asset in pack.assets:
            source = pack.source(asset.source_ref)
            if source_ref and asset.source_ref != source_ref:
                continue
            if doi and (source is None or (source.doi or "").lower() != doi.lower()):
                continue
            if pmid and (source is None or source.pmid != pmid):
                continue
            if label and asset.label.casefold() != label.casefold():
                continue
            found.append(_asset_view(pack, asset, purpose))
    return {"assets": found}


@router.get("/knowledge/assets/{asset_ref:path}/file")
async def get_knowledge_asset_file(request: Request, asset_ref: str,
                                   principal: Actor = Depends(actor)):
    """The figure's own bytes -- only for an asset the rights allow the product
    to show. Anything else is 404, the same as an asset that does not exist."""
    for pack in await _packs(request):
        for asset in pack.assets:
            if asset.asset_ref != asset_ref:
                continue
            root = PACKAGED_DIR / pack.manifest.pack_id
            decision = decide_display(asset, pack.source(asset.source_ref), file_root=root)
            held = asset_file(asset, root)
            if decision.mode.value == "embed" and held is not None:
                return FileResponse(held, media_type="image/png" if held.suffix == ".png"
                                    else "application/octet-stream")
    raise NotFound("no such figure", asset_ref=asset_ref)
