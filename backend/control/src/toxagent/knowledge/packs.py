"""Loading and checking a knowledge pack.

A pack is a directory: ``manifest.json``, ``sources.jsonl``, ``passages.jsonl``
and, when it carries figures or tables, ``assets.jsonl``. The manifest holds the
pack's identity, its approval and the SHA-256 of the three data files, so a pack
that was edited after it was reviewed does not load: a reviewed pack that
changed silently is the thing a manifest is for.

Loading is strict and reports every problem at once. A passage that a pack's
curator gave more permission than its kind allows, a quotation longer than its
source's licence lets be kept, or a principle that claims to be about one
compound is a curation error, and the loader says which.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .model import (
    DEFAULT_ALLOWED,
    VERDICT_CLAIMS,
    Approval,
    Asset,
    ClaimType,
    Pack,
    PackManifest,
    Passage,
    PassageKind,
    RightState,
    Rights,
    Source,
    SourceVersion,
)

#: The packs shipped with the product.
PACKAGED_DIR = Path(__file__).parent / "packs"

#: What a source whose licence we do not hold may be quoted at: a short
#: excerpt and a link, never a copy.
LINK_ONLY_QUOTE_CHARS = 400
MAX_PASSAGE_CHARS = 4_000
_DATA_FILES = ("sources.jsonl", "passages.jsonl", "assets.jsonl")


class PackError(ValueError):
    """The pack is not fit to load; ``problems`` lists every reason."""

    def __init__(self, pack_id: str, problems: Sequence[str]) -> None:
        self.pack_id, self.problems = pack_id, list(problems)
        super().__init__(f"knowledge pack {pack_id!r} is not valid: " + "; ".join(self.problems))


def content_sha256(directory: Path) -> str:
    """The fingerprint of a pack's data files, in a fixed order."""
    digest = hashlib.sha256()
    for name in _DATA_FILES:
        path = directory / name
        digest.update(name.encode() + b"\0")
        digest.update(path.read_bytes() if path.exists() else b"")
    # A figure a pack keeps as a file is part of what was reviewed.
    folder = directory / "assets"
    for path in sorted(folder.rglob("*")) if folder.exists() else ():
        if path.is_file():
            digest.update(path.relative_to(directory).as_posix().encode() + b"\0")
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _lines(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError as exc:
            raise PackError(path.parent.name, [f"{path.name} line {number} is not JSON: {exc}"]) from exc
    return rows


def _version(raw: Mapping[str, Any] | None) -> SourceVersion | None:
    if not raw:
        return None
    known = {f: raw[f] for f in SourceVersion.__dataclass_fields__ if f in raw}
    return SourceVersion(**known)


def _claims(raw: Iterable[str]) -> tuple[ClaimType, ...]:
    return tuple(ClaimType(item) for item in raw)


def effective_forbidden(passage: Passage) -> frozenset[ClaimType]:
    """What a passage may never be used to say: its own list, and -- for every
    kind but a direct measurement -- the statements that set or override a
    verdict, whatever the pack says."""
    forbidden = set(passage.forbidden_claims)
    if passage.kind is not PassageKind.DIRECT_MEASUREMENT:
        forbidden |= VERDICT_CLAIMS
    return frozenset(forbidden)


def _passage(raw: Mapping[str, Any]) -> Passage:
    kind = PassageKind(raw["kind"])
    # An absent key means "the kind's defaults"; an explicit list, even an empty one, is the
    # curator's decision and is not widened.
    allowed = _claims(raw["allowed_claims"] if "allowed_claims" in raw else [
        c.value for c in sorted(DEFAULT_ALLOWED[kind], key=lambda c: c.value)])
    return Passage(
        passage_id=raw["passage_id"], source_ref=raw["source_ref"], locator=raw["locator"],
        text=raw.get("text", ""), kind=kind, topics=tuple(raw.get("topics") or ()),
        about_subject=raw.get("about_subject"), allowed_claims=allowed,
        forbidden_claims=_claims(raw.get("forbidden_claims") or ()),
        scope_note=raw.get("scope_note", ""), language=raw.get("language", "en"))


_ISO_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _edition_problems(source: Source, refs: set[str]) -> list[str]:
    """A recorded edition must say what it claims: dates are ISO days, an end is not before its
    start, a replaced edition is one the pack holds, and ``verified`` rests on a date that was read."""
    version = source.version
    if version is None:
        return []
    where = f"source {source.source_ref} edition"
    found: list[str] = []
    for name in ("issued_on", "effective_from", "effective_to"):
        value = getattr(version, name)
        if value and not _ISO_DAY.match(value):
            found.append(f"{where}: {name} {value!r} is not a YYYY-MM-DD date")
    if version.effective_from and version.effective_to and version.effective_to < version.effective_from:
        found.append(f"{where} ends before it starts")
    if version.supersedes and version.supersedes not in refs:
        found.append(f"{where} supersedes {version.supersedes}, which the pack does not hold")
    if version.supersedes == source.source_ref:
        found.append(f"{where} supersedes itself")
    if version.verified and not (version.effective_from or version.issued_on):
        found.append(f"{where} is marked verified but records no date it was verified from")
    return found


def validate(manifest: PackManifest, sources: Sequence[Source], passages: Sequence[Passage],
             assets: Sequence[Asset] = ()) -> list[str]:
    """Every reason this pack must not be loaded, or an empty list."""
    problems: list[str] = []
    refs = {s.source_ref for s in sources}
    if len(refs) != len(sources):
        problems.append("two sources share a source_ref")
    for source in sources:
        problems += _edition_problems(source, refs)
    seen: set[str] = set()
    for p in passages:
        where = f"passage {p.passage_id}"
        if p.passage_id in seen:
            problems.append(f"{where} is listed twice")
        seen.add(p.passage_id)
        if p.source_ref not in refs:
            problems.append(f"{where} names source {p.source_ref}, which the pack does not hold")
        if not p.text.strip() and p.kind is not PassageKind.UNRESOLVED:
            problems.append(f"{where} has no text")
        if len(p.text) > MAX_PASSAGE_CHARS:
            problems.append(f"{where} is longer than {MAX_PASSAGE_CHARS} characters")
        if not p.locator:
            problems.append(f"{where} has no locator")
        needs_subject = p.kind in (PassageKind.DIRECT_MEASUREMENT, PassageKind.SAME_SUBJECT_CONTEXT)
        if needs_subject and not p.about_subject:
            problems.append(f"{where} is {p.kind.value} but names no subject")
        if not needs_subject and p.about_subject:
            problems.append(f"{where} is {p.kind.value} and must not be about one subject")
        extra = set(p.allowed_claims) - DEFAULT_ALLOWED[p.kind]
        if extra:
            problems.append(
                f"{where} is allowed {sorted(c.value for c in extra)}, which a {p.kind.value} "
                "passage cannot support")
        overlap = set(p.allowed_claims) & effective_forbidden(p)
        if overlap:
            problems.append(f"{where} both allows and forbids {sorted(c.value for c in overlap)}")
        source = next((s for s in sources if s.source_ref == p.source_ref), None)
        if source is not None:
            keep = source.rights.store_copy
            if keep is RightState.DENIED and p.text.strip():
                problems.append(f"{where}: the source's rights deny keeping any text")
            if keep in (RightState.LINK_ONLY, RightState.UNCHECKED) and len(p.text) > LINK_ONLY_QUOTE_CHARS:
                problems.append(
                    f"{where}: the source's rights allow only a {LINK_ONLY_QUOTE_CHARS}-character "
                    "quotation and a link")
    for a in assets:
        if a.source_ref not in refs:
            problems.append(f"asset {a.asset_ref} names source {a.source_ref}, which the pack does not hold")
        if a.rights.show_figure in (RightState.ALLOWED, RightState.NON_COMMERCIAL) and not (a.file or a.url):
            problems.append(f"asset {a.asset_ref} may be shown but has neither a file nor a link")
    if manifest.approval.status == "approved" and not (manifest.approval.approver and manifest.approval.on):
        problems.append("an approved pack names who approved it and when")
    return problems


def load_pack(directory: Path, *, verify_hash: bool = True) -> Pack:
    pack_id = directory.name
    try:
        raw = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PackError(pack_id, [f"manifest.json cannot be read: {exc}"]) from exc
    manifest = PackManifest(
        pack_id=raw["pack_id"], version=raw["version"], title=raw["title"], owner=raw["owner"],
        description=raw.get("description", ""), approval=Approval(**(raw.get("approval") or {})),
        content_sha256=raw.get("content_sha256", ""), created_on=raw.get("created_on", ""),
        origin=raw.get("origin", "curated"), notes=raw.get("notes", ""))
    problems: list[str] = []
    if verify_hash and manifest.content_sha256 != content_sha256(directory):
        problems.append("the data files do not match the manifest's content_sha256: the pack was "
                        "changed after its manifest was written")
    sources = tuple(Source(
        source_ref=r["source_ref"], title=r["title"], kind=r.get("kind", "article"),
        rights=Rights.from_dict(r.get("rights") or {}), url=r.get("url", ""), doi=r.get("doi"),
        pmid=r.get("pmid"), pmcid=r.get("pmcid"), retrieved_on=r.get("retrieved_on", ""),
        origin=r.get("origin", "verified_api"),
        version=_version(r.get("version"))) for r in _lines(directory / "sources.jsonl"))
    try:
        passages = tuple(_passage(r) for r in _lines(directory / "passages.jsonl"))
    except (KeyError, ValueError) as exc:
        raise PackError(pack_id, [f"passages.jsonl has an unreadable row: {exc!r}"]) from exc
    assets = tuple(Asset(
        asset_ref=r["asset_ref"], source_ref=r["source_ref"], kind=r.get("kind", "figure"),
        label=r.get("label", ""), caption=r.get("caption", ""),
        rights=Rights.from_dict(r.get("rights") or {}), panel=r.get("panel", ""),
        url=r.get("url", ""), file=r.get("file")) for r in _lines(directory / "assets.jsonl"))
    problems += validate(manifest, sources, passages, assets)
    if problems:
        raise PackError(manifest.pack_id, problems)
    return Pack(manifest, sources, passages, assets)


def load_packaged(directory: Path = PACKAGED_DIR) -> tuple[Pack, ...]:
    """Every pack shipped with the product, in a stable order."""
    if not directory.exists():
        return ()
    return tuple(load_pack(child) for child in sorted(directory.iterdir())
                 if (child / "manifest.json").exists())


# --- what a deployment serves ----------------------------------------------------------------------
#
# The plan's three serving modes (docs/plans/agent-layer/knowledge-integration-k1-k5.md, "Chế độ phục vụ
# và quyền"). The packaged packs are a *library*, and some of what is in it is written for tests: K1 is
# four synthetic profiles of a molecule that does not exist, and K4 carries five figures whose only job is
# to be refused. A deployment must never retrieve, cite or show those as if they were sources.

MODE_TEST = "test"
MODE_PILOT = "pilot"
MODE_OFFICIAL = "official"
MODES = (MODE_TEST, MODE_PILOT, MODE_OFFICIAL)


def served(pack: Pack, mode: str = MODE_PILOT) -> Pack | None:
    """``pack`` as ``mode`` serves it, or ``None`` when the mode serves none of it.

    * ``test``: everything, fixtures included -- for the tests that exercise the refusal logic.
    * ``pilot`` (the default): every pack, but nothing whose origin is ``fixture`` -- not a pack written
      for tests, and not a source of a real pack that is one (with its passages and figures). Packs that
      are not approved are served as the previews they are; ``scientific_use`` says so.
    * ``official``: only what a person approved, and never a fixture.
    """
    if mode not in MODES:
        raise ValueError(f"knowledge mode {mode!r} is not one of {MODES}")
    if mode == MODE_TEST:
        return pack
    if pack.manifest.origin == "fixture" or (mode == MODE_OFFICIAL and not pack.manifest.approval.approved):
        return None
    fixture_refs = {s.source_ref for s in pack.sources if s.origin == "fixture"}
    if not fixture_refs:
        return pack
    return Pack(
        manifest=pack.manifest,
        sources=tuple(s for s in pack.sources if s.source_ref not in fixture_refs),
        passages=tuple(p for p in pack.passages if p.source_ref not in fixture_refs),
        assets=tuple(a for a in pack.assets if a.source_ref not in fixture_refs))


def load_served(mode: str = MODE_PILOT, directory: Path = PACKAGED_DIR) -> tuple[Pack, ...]:
    """The packaged packs a deployment in ``mode`` retrieves from."""
    return tuple(found for found in (served(pack, mode) for pack in load_packaged(directory))
                 if found is not None)
