"""Which edition of a guideline a passage is, and whether anyone checked (PR H of the K1-K5 plan).

The shipped K5 records when each page was collected and nothing about when its text was in force; the
tests state both what the loader does with an edition that is recorded and what a result says when none is.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from toxagent.knowledge import PackError, Purpose, load_pack, load_packaged, retrieve
from toxagent.knowledge.model import SourceVersion
from toxagent.knowledge.packs import PACKAGED_DIR, content_sha256

K5 = next(p for p in load_packaged() if p.manifest.pack_id == "K5")


def _copy(tmp_path: Path) -> Path:
    target = tmp_path / "K5"
    shutil.copytree(PACKAGED_DIR / "K5", target)
    return target


def _edit_sources(folder: Path, edit) -> None:
    rows = [json.loads(line) for line in (folder / "sources.jsonl").read_text().splitlines() if line.strip()]
    edit(rows)
    (folder / "sources.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["content_sha256"] = content_sha256(folder)
    (folder / "manifest.json").write_text(json.dumps(manifest))


def _two_editions(tmp_path: Path, *, verified=True):
    folder = _copy(tmp_path)

    def edit(rows):
        rows[0]["version"] = {"document_family": "ICH E14/S7B Q&A", "issuer": "FDA", "jurisdiction": "US",
                              "revision": "R0", "effective_from": "2022-02-01", "effective_to": "2026-10-22",
                              "verified": verified}
        rows[1]["version"] = {"document_family": "ICH E14/S7B Q&A", "issuer": "FDA", "jurisdiction": "US",
                              "revision": "R1", "effective_from": "2026-10-23", "supersedes": rows[0]["source_ref"],
                              "verified": verified}

    _edit_sources(folder, edit)
    return load_pack(folder), json.loads((folder / "sources.jsonl").read_text().splitlines()[0])["source_ref"], \
        json.loads((folder / "sources.jsonl").read_text().splitlines()[1])["source_ref"]


# ---- the shipped pack says what it does not know ---------------------------------------------------

def test_no_shipped_source_claims_an_edition_it_does_not_have():
    assert {s.edition_state for s in K5.sources} == {"unknown"}
    assert all(s.retrieved_on for s in K5.sources)


def test_a_result_from_an_unrecorded_edition_says_unknown_and_when_the_text_was_collected():
    from toxagent.tools.definitions.knowledge import _edition_of

    hit = retrieve([K5], Purpose.PRINCIPLE, "QT prolongation guidance", limit=1).hits[0]
    assert _edition_of(hit) == {"edition": {"state": "unknown", "collected_on": hit.source.retrieved_on}}


# ---- a recorded edition ---------------------------------------------------------------------------

def test_an_edition_covers_the_days_between_its_dates_and_says_nothing_outside_what_it_verified():
    v = SourceVersion(effective_from="2022-02-01", effective_to="2026-10-22", verified=True)
    assert v.covers("2024-01-01") is True and v.covers("2026-10-23") is False and v.covers("2021-12-31") is False
    assert SourceVersion(effective_from="2026-10-23", verified=True).covers("2030-01-01") is True
    assert SourceVersion(effective_from="2022-02-01", verified=False).covers("2024-01-01") is None
    assert SourceVersion().covers("2024-01-01") is None


def test_a_pack_with_two_recorded_editions_loads_and_reports_them_verified(tmp_path):
    pack, old, new = _two_editions(tmp_path)
    assert {s.source_ref: s.edition_state for s in pack.sources}[old] == "verified"
    assert next(s for s in pack.sources if s.source_ref == new).version.supersedes == old


# ---- asking as of a day ------------------------------------------------------------------------

def _refs(pack, as_of):
    found = retrieve([pack], Purpose.PRINCIPLE, "QT", limit=200, per_work=None, as_of=as_of)
    return {h.source.source_ref for h in found.hits}


def test_asked_as_of_a_day_only_the_edition_in_force_that_day_and_the_unrecorded_ones_come_back(tmp_path):
    pack, old, new = _two_editions(tmp_path)
    assert old in _refs(pack, None) and new in _refs(pack, None)
    assert old in _refs(pack, "2026-06-01") and new not in _refs(pack, "2026-06-01")
    assert new in _refs(pack, "2026-12-01") and old not in _refs(pack, "2026-12-01")


def test_an_edition_whose_dates_were_never_verified_is_kept_not_trusted_and_not_dropped(tmp_path):
    pack, old, new = _two_editions(tmp_path, verified=False)
    assert {old, new} <= _refs(pack, "2026-06-01")
    assert all(s.edition_state == "recorded_unverified" for s in pack.sources if s.version)


# ---- what the loader refuses ---------------------------------------------------------------------

@pytest.mark.parametrize("version,match", [
    ({"effective_from": "1 Feb 2022"}, "not a YYYY-MM-DD date"),
    ({"effective_from": "2026-10-23", "effective_to": "2022-01-01"}, "ends before it starts"),
    ({"supersedes": "web:nowhere"}, "which the pack does not hold"),
    ({"verified": True}, "records no date"),
])
def test_an_edition_that_contradicts_itself_does_not_load(tmp_path, version, match):
    folder = _copy(tmp_path)
    _edit_sources(folder, lambda rows: rows[0].update(version=version))
    with pytest.raises(PackError, match=match):
        load_pack(folder)


def test_an_edition_that_supersedes_itself_does_not_load(tmp_path):
    folder = _copy(tmp_path)
    _edit_sources(folder, lambda rows: rows[0].update(version={"supersedes": rows[0]["source_ref"]}))
    with pytest.raises(PackError, match="supersedes itself"):
        load_pack(folder)
