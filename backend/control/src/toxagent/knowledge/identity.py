"""What a stored knowledge unit is called (PR B of the K1-K5 plan).

A paper is a *work*; the abstract, a figure caption and one measured pair of it are *units*, and
a claim cites a unit. The session's evidence record is the receipt for one unit, so it needs a
name no other unit of the same paper shares. The paper's own identifiers (DOI, PMID) name the
work, which is why they cannot be the record's key: K2's abstract and K4's caption of PMID
26811972 would be one record, and reading it back would return whichever was stored first.

``unit_digest`` is that name. It covers everything that makes the unit what it is -- the pack and
its version, the passage's id, source, position and text -- so a unit whose text changes in a new
pack version is a new record, and the same unit asked for twice is the same one.

The digest becomes two strings that must agree:

* the **dedupe key** ``kp2:<digest>`` -- the session holds at most one record per unit;
* the **locator** ``kp:v1:<digest>`` -- what a claim cites and ``read_evidence_text`` returns.
  It is 38 characters, inside the 80 the evidence tables hold and the answer wire accepts,
  whatever the pack's own position string is. That position (``abstract``, ``figure:f2``,
  a K5 page path) stays on the stored passage as its ``section``, for a person to read.
"""
from __future__ import annotations

import hashlib
import json

from ..domain.evidence import UNIT_KEY_PREFIX
from .model import Passage, Source

LOCATOR_PREFIX = "kp:v1:"
#: The shape of a unit locator, for the answer wire. 32 hex digits are 128 bits: collisions
#: between the few thousand units a deployment serves are not a concern.
LOCATOR_PATTERN = r"kp:v1:[0-9a-f]{32}"
DIGEST_CHARS = 32


def unit_digest(pack_id: str, pack_version: str, passage: Passage, *, approved: bool = False) -> str:
    """``approved`` is part of what the unit *is* to a session: a record that was registered while its pack
    was a preview must not keep saying so after the pack is approved, and one registered as approved must
    not keep saying so after approval is withdrawn. A change of approval is therefore a new unit."""
    body = json.dumps(
        {"pack": pack_id, "version": pack_version, "passage": passage.passage_id,
         "source": passage.source_ref, "position": passage.locator, "text": passage.text,
         "approved": bool(approved)},
        sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:DIGEST_CHARS]


def unit_locator(pack_id: str, pack_version: str, passage: Passage, *, approved: bool = False) -> str:
    return f"{LOCATOR_PREFIX}{unit_digest(pack_id, pack_version, passage, approved=approved)}"


def unit_dedupe_key(pack_id: str, pack_version: str, passage: Passage, *, approved: bool = False) -> str:
    return f"{UNIT_KEY_PREFIX}{unit_digest(pack_id, pack_version, passage, approved=approved)}"


# --- what a unit is, and how much of its work was read ------------------------------------------
#
# A unit is a piece of a work, not the work. ``source_access`` says how much of the work the
# deployment holds in this unit, so "the abstract was read" can never be reported as "the paper
# was read". The values are derived from what the pack says about the unit's source and position,
# never from the unit's text.

ABSTRACT_ONLY = "abstract_only"
CAPTION_ONLY = "caption_only"
RECORD_SUMMARY = "record_summary"
EXCERPT_ONLY = "excerpt_only"
PAGE_TEXT = "page_text"
#: Reserved for a unit that carries the whole text of its work. No packaged unit does today.
FULL_TEXT = "full_text"

#: The depths at which an *article* has been cited without its text having been read.
ARTICLE_NOT_READ = frozenset({ABSTRACT_ONLY, CAPTION_ONLY, RECORD_SUMMARY, EXCERPT_ONLY})

_CAPTION_POSITIONS = ("fig:", "figure:", "table-wrap:", "table:")


def unit_kind(source: Source | None, passage: Passage) -> str:
    position = passage.locator.lower()
    if position.startswith("abstract"):
        return "abstract"
    if position.startswith(_CAPTION_POSITIONS):
        return "caption"
    if source is not None and source.kind == "database":
        return "record_summary"
    if source is not None and source.kind in ("regulatory", "documentation"):
        return "page"
    return "excerpt"


def source_access(source: Source | None, passage: Passage) -> str:
    return {"abstract": ABSTRACT_ONLY, "caption": CAPTION_ONLY, "record_summary": RECORD_SUMMARY,
            "page": PAGE_TEXT, "excerpt": EXCERPT_ONLY}[unit_kind(source, passage)]
