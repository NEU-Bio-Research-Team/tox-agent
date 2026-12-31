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
from .model import Passage

LOCATOR_PREFIX = "kp:v1:"
#: The shape of a unit locator, for the answer wire. 32 hex digits are 128 bits: collisions
#: between the few thousand units a deployment serves are not a concern.
LOCATOR_PATTERN = r"kp:v1:[0-9a-f]{32}"
DIGEST_CHARS = 32


def unit_digest(pack_id: str, pack_version: str, passage: Passage) -> str:
    body = json.dumps(
        {"pack": pack_id, "version": pack_version, "passage": passage.passage_id,
         "source": passage.source_ref, "position": passage.locator, "text": passage.text},
        sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:DIGEST_CHARS]


def unit_locator(pack_id: str, pack_version: str, passage: Passage) -> str:
    return f"{LOCATOR_PREFIX}{unit_digest(pack_id, pack_version, passage)}"


def unit_dedupe_key(pack_id: str, pack_version: str, passage: Passage) -> str:
    return f"{UNIT_KEY_PREFIX}{unit_digest(pack_id, pack_version, passage)}"
