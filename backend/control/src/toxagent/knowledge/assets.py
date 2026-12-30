"""May this figure be shown, and how?  (M3)

A figure is shown only as far as its rights go, per action: reading a paper,
keeping its figure and showing it again are different permissions. The decision
is a pure function of the asset's recorded rights and of what the product
actually holds, so a refusal can be tested and an embed cannot happen by
accident:

``embed``
    The rights allow showing it, and the product holds the file. The only mode
    in which pixels leave the server.
``link_only``
    Anything else with a page to open: the caption (where quoting is allowed),
    the licence and a link to the original. Never a redrawn imitation.
``unavailable``
    No file and no page.

The *purpose* matters: a figure that may be shown inside the project may not be
re-exported (a PDF, a meeting page, another project), and the export asks for
``purpose='export'``.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from .model import Asset, RightState, Source

EMBED_STATES = frozenset({RightState.ALLOWED, RightState.NON_COMMERCIAL})
EXPORT_STATES = frozenset({RightState.ALLOWED})


class Display(str, Enum):
    EMBED = "embed"
    LINK_ONLY = "link_only"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True)
class AssetDecision:
    mode: Display
    reason: str
    #: What a reader is told about where it comes from and under what terms.
    attribution: str
    url: str = ""

    def to_dict(self) -> dict[str, str]:
        return {"mode": self.mode.value, "reason": self.reason, "attribution": self.attribution,
                "url": self.url}


def asset_file(asset: Asset, file_root: Path | None) -> Path | None:
    """The file the pack holds for ``asset``, or ``None``.

    The manifest names the file, so the name is not trusted: it must be a relative path whose
    real location (symlinks followed) is inside ``file_root`` and which is a regular file.
    Anything else -- ``../x``, an absolute path, a link out of the pack -- is "no file", so a
    mistaken or hostile manifest cannot make the server hand out another file.
    """
    if not asset.file or file_root is None:
        return None
    named = Path(asset.file)
    if named.is_absolute() or ".." in named.parts:
        return None
    try:
        root = file_root.resolve(strict=True)
        found = (file_root / named).resolve(strict=True)
        found.relative_to(root)
    except (OSError, ValueError):
        return None
    return found if found.is_file() else None


def decide_display(asset: Asset, source: Source | None, *, file_root: Path | None = None,
                   purpose: str = "project_view") -> AssetDecision:
    """How ``asset`` may be shown for ``purpose`` (``project_view`` or ``export``)."""
    holder = source.title if source is not None else asset.source_ref
    attribution = f"{holder} - {asset.rights.license}" if asset.rights.license else holder
    has_file = asset_file(asset, file_root) is not None
    show = asset.rights.show_figure
    if show not in EMBED_STATES:
        reason = {RightState.DENIED: "the terms deny showing this figure",
                  RightState.LINK_ONLY: "only a link and a short quotation are allowed",
                  RightState.UNCHECKED: "the rights for this figure were never checked"}.get(
            show, "the rights do not allow showing this figure")
    elif purpose == "export" and asset.rights.reexport not in EXPORT_STATES:
        reason = ("it may be shown inside the project but not re-exported"
                  if asset.rights.reexport in (RightState.DENIED, RightState.NON_COMMERCIAL)
                  else "re-use outside the project was never checked for this figure")
    elif not has_file:
        reason = "the rights allow it, but the product holds no copy; open the original"
    else:
        return AssetDecision(Display.EMBED, "allowed", attribution, asset.url)
    if asset.url:
        return AssetDecision(Display.LINK_ONLY, reason, attribution, asset.url)
    return AssetDecision(Display.UNAVAILABLE, reason, attribution, "")
