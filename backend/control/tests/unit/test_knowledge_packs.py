"""The knowledge packs: what loads, what is refused, what a passage may be used for (M2)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from toxagent.knowledge import (
    ClaimType,
    PackError,
    Passage,
    PassageKind,
    Purpose,
    assess_use,
    load_pack,
    load_packaged,
    retrieve,
)
from toxagent.knowledge.packs import LINK_ONLY_QUOTE_CHARS, PACKAGED_DIR, content_sha256

PACKS = load_packaged()


def _copy(tmp_path: Path, pack_id: str) -> Path:
    target = tmp_path / pack_id
    shutil.copytree(PACKAGED_DIR / pack_id, target)
    return target


def _rewrite(folder: Path, filename: str, edit) -> None:
    rows = [json.loads(line) for line in (folder / filename).read_text().splitlines() if line.strip()]
    edit(rows)
    (folder / filename).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def _resign(folder: Path) -> None:
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["content_sha256"] = content_sha256(folder)
    (folder / "manifest.json").write_text(json.dumps(manifest))


# ---- loading ---------------------------------------------------------------------------------


def test_the_shipped_packs_load_and_none_of_them_claims_an_approval_it_does_not_have():
    assert {p.manifest.pack_id for p in PACKS} == {"K1", "K1R", "K2", "K3", "K4", "K5"}
    for pack in PACKS:
        assert pack.manifest.approval.status == "proposed" and not pack.manifest.approval.approved
        assert pack.manifest.content_sha256 == content_sha256(PACKAGED_DIR / pack.manifest.pack_id)


def test_a_pack_edited_after_its_manifest_was_written_does_not_load(tmp_path):
    folder = _copy(tmp_path, "K2")
    _rewrite(folder, "passages.jsonl", lambda rows: rows[0].update(text=rows[0]["text"] + " (edited)"))
    with pytest.raises(PackError, match="content_sha256"):
        load_pack(folder)


def _broken(tmp_path, edit, *, filename="passages.jsonl", pack="K2"):
    folder = _copy(tmp_path, pack)
    _rewrite(folder, filename, edit)
    _resign(folder)
    with pytest.raises(PackError) as caught:
        load_pack(folder)
    return " | ".join(caught.value.problems)


def test_a_principle_that_claims_to_be_about_one_compound_is_refused(tmp_path):
    problems = _broken(tmp_path, lambda rows: rows[0].update(about_subject="fixture:Y-04"))
    assert "must not be about one subject" in problems


def test_a_measurement_that_names_no_subject_is_refused(tmp_path):
    problems = _broken(tmp_path, lambda rows: rows[0].pop("about_subject"), pack="K1")
    assert "names no subject" in problems


def test_a_pack_may_narrow_what_a_principle_supports_but_not_widen_it(tmp_path):
    problems = _broken(tmp_path, lambda rows: rows[0].update(
        allowed_claims=["explain_assay_limit", "measured_on_subject"]))
    assert "cannot support" in problems


def test_a_licence_that_allows_only_a_link_and_a_short_quote_is_enforced(tmp_path):
    problems = _broken(tmp_path, lambda rows: rows[0].update(text="x " * LINK_ONLY_QUOTE_CHARS))
    assert f"{LINK_ONLY_QUOTE_CHARS}-character quotation" in problems


def test_a_passage_must_belong_to_a_source_the_pack_holds(tmp_path):
    problems = _broken(tmp_path, lambda rows: rows[0].update(source_ref="PMID0"))
    assert "which the pack does not hold" in problems


def test_an_approved_pack_names_who_approved_it(tmp_path):
    folder = _copy(tmp_path, "K2")
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["approval"] = {"status": "approved", "approver": "", "on": ""}
    (folder / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(PackError, match="names who approved it"):
        load_pack(folder, verify_hash=False)


# ---- retrieval -------------------------------------------------------------------------------


def test_a_good_paper_on_the_limits_of_an_assay_is_found_without_the_compound_being_named():
    found = retrieve(PACKS, Purpose.PRINCIPLE, "Can androgen receptor assay signals be artefacts?")
    ids = [h.passage.passage_id for h in found.hits]
    assert "K2:PMID25904095:abstract" in ids and found.empty_reason is None
    assert all(h.passage.about_subject is None for h in found.hits)


def test_a_vietnamese_question_meets_the_english_passages_through_the_glossary():
    found = retrieve(PACKS, Purpose.PRINCIPLE, "hoạt tính thụ thể androgen có thể bị nhiễu không")
    ids = [h.passage.passage_id for h in found.hits]
    # The question is in Vietnamese and every passage is in English: the glossary is what meets them. The
    # assay-definition pack still answers; agency text on the androgen pathway model may now rank beside it.
    assert "K2:PMID25904095:abstract" in ids and any(i.startswith("K3:") for i in ids)


def test_the_assay_behind_nr_ar_is_not_the_one_behind_nr_ar_lbd():
    found = retrieve(PACKS, Purpose.PRINCIPLE, "NR-AR-LBD BLA assay definition", topics=["nr_ar_lbd"])
    ids = [h.passage.passage_id for h in found.hits]
    # The record's overview and the misreading examples drafted from it -- and nothing from the
    # MDA-kb2 record behind NR-AR (AID 743040), however similar the two assays sound.
    assert "K3:PubChemAID743053:overview" in ids
    assert {h.passage.source_ref for h in found.hits} == {"PubChemAID743053"}
    overview = next(h.passage for h in found.hits if h.passage.passage_id.endswith(":overview"))
    assert "not the assay behind NR-AR" not in overview.scope_note
    assert "different assay from NR-AR" in overview.scope_note


def test_asking_about_a_subject_looks_only_at_passages_that_name_it():
    found = retrieve(PACKS, Purpose.ABOUT_SUBJECT, "hERG IC50", subject="fixture:X-17")
    assert [h.passage.passage_id for h in found.hits] == [
        "K1:fixture-X-17-D1", "K1:fixture-X-17-D2"]


def test_a_subject_nobody_has_a_record_about_is_an_empty_answer_not_a_similar_one():
    found = retrieve(PACKS, Purpose.ABOUT_SUBJECT, "hERG IC50 potassium channel", subject="fixture:Y-04")
    assert found.hits == () and found.empty_reason == "no pack holds a record about this subject"
    # The principle flow is a separate call: an empty first one never closes it.
    assert retrieve(PACKS, Purpose.PRINCIPLE, "hERG potassium channel arrhythmia").hits


def test_with_no_subject_bound_the_subject_flow_says_so_and_looks_at_nothing():
    found = retrieve(PACKS, Purpose.ABOUT_SUBJECT, "hERG", subject=None)
    assert found.hits == () and "no subject is bound" in found.empty_reason


def test_a_receipt_says_what_was_searched_even_when_nothing_matched():
    found = retrieve(PACKS, Purpose.PRINCIPLE, "zzzz qqqq")
    assert found.hits == () and found.empty_reason
    assert {s["pack_id"] for s in found.searched} == {"K1", "K1R", "K2", "K3", "K4", "K5"}
    assert all("approved" in s and "version" in s for s in found.searched)


# ---- what a passage may be used for ----------------------------------------------------------


def _principle() -> Passage:
    return next(p for pack in PACKS for p in pack.passages if p.kind is PassageKind.GENERAL_PRINCIPLE)


def test_a_principle_explains_an_assay_but_is_not_a_measurement_of_the_subject():
    passage = _principle()
    assert assess_use(passage, ClaimType.EXPLAIN_ASSAY_LIMIT).allowed
    for forbidden in (ClaimType.MEASURED_ON_SUBJECT, ClaimType.OVERRIDE_PREDICTION, ClaimType.SET_VERDICT):
        verdict = assess_use(passage, forbidden, subject="fixture:Y-04")
        assert not verdict.allowed and "cannot support" in verdict.reason


def test_a_measurement_supports_a_statement_about_its_own_subject_only():
    passage = next(p for p in PACKS[0].passages if p.about_subject == "fixture:X-17")
    assert assess_use(passage, ClaimType.MEASURED_ON_SUBJECT, subject="fixture:X-17").allowed
    other = assess_use(passage, ClaimType.MEASURED_ON_SUBJECT, subject="fixture:Y-04")
    assert not other.allowed and "another subject" in other.reason


def test_the_verdict_statements_stay_forbidden_whatever_a_pack_says():
    from toxagent.knowledge.packs import effective_forbidden

    lenient = Passage("p", "s", "abstract", "t", PassageKind.GENERAL_PRINCIPLE, forbidden_claims=())
    assert {ClaimType.SET_VERDICT, ClaimType.OVERRIDE_PREDICTION,
            ClaimType.MEASURED_ON_SUBJECT} <= effective_forbidden(lenient)


def test_the_fixture_pack_says_it_is_synthetic_in_every_passage_a_reader_could_see():
    k1 = next(p for p in PACKS if p.manifest.pack_id == "K1")
    assert k1.manifest.origin == "fixture" and "SYNTHETIC" in k1.manifest.title
    assert all("FIXTURE" in p.text and "not a measurement of any molecule" in p.text for p in k1.passages)


# ---- K0: computed from what is served ---------------------------------------------------------


def _catalogue():
    from tests.support.predictor import COMPARABLE_CATALOGUE
    return COMPARABLE_CATALOGUE


def test_k0_has_a_passage_for_every_served_combination_and_says_when_it_was_never_evaluated():
    from toxagent.knowledge import model_foundation
    from toxagent.predictor.contract import TOX21_TASKS

    pack = model_foundation.build(_catalogue(), TOX21_TASKS, today="2026-12-30")
    ids = {p.passage_id for p in pack.passages}
    # Two loaded models, each with hERG and twelve Tox21 assays: nothing is left out.
    for model in ("herg-tox21-chemberta-v1", "herg-tox21-chemberta-v2"):
        assert f"K0:{model}:herg:explainer" in ids
        for task in TOX21_TASKS:
            assert f"K0:{model}:tox21:{task}:explainer" in ids
    measured = next(p for p in pack.passages if p.passage_id == "K0:herg-tox21-chemberta-v1:herg:explainer")
    assert "determinism 42/42" in measured.text and "15/34" in measured.text
    unmeasured = next(p for p in pack.passages if p.passage_id == "K0:herg-tox21-chemberta-v2:herg:explainer")
    assert "has not been evaluated" in unmeasured.text and "unvalidated" in unmeasured.text


def test_k0_does_not_describe_a_model_that_is_not_served():
    from toxagent.knowledge import model_foundation

    pack = model_foundation.build(_catalogue(), ["NR-AR"], today="2026-12-30")
    blocked = [p for p in pack.passages if "clintox-smilesgnn-v1" in p.passage_id]
    assert [p.passage_id for p in blocked] == ["K0:clintox-smilesgnn-v1:catalogue"]
    assert "not served" in blocked[0].text and "the original tokenizer" in blocked[0].text


def test_k0_passages_are_documentation_that_cannot_be_used_to_say_anything_about_a_compound():
    from toxagent.knowledge import model_foundation

    pack = model_foundation.build(_catalogue(), ["NR-AR"], today="2026-12-30")
    assert pack.manifest.origin == "computed" and pack.manifest.approval.approved
    for passage in pack.passages:
        assert passage.kind is PassageKind.MODEL_DOCUMENTATION and passage.about_subject is None
        assert not assess_use(passage, ClaimType.MEASURED_ON_SUBJECT, subject="x").allowed
        assert assess_use(passage, ClaimType.STATE_MODEL_SCOPE).allowed
    found = retrieve([pack], Purpose.PRINCIPLE, "was the explainer validated for herg")
    assert found.hits and "explainer" in found.hits[0].passage.text


# ---- PR A of the K1-K5 plan: what a pack promises once its units are stored and cited --------------
# docs/plans/agent-layer/knowledge-integration-k1-k5.md. These began as ``xfail(strict=True)``
# reproductions in PR A and became plain guards when PR B fixed them.

def _every_passage():
    return [(pack.manifest.pack_id, passage) for pack in PACKS for passage in pack.passages]


def test_the_packaged_passage_ids_are_unique_across_all_packs():
    ids = [passage.passage_id for _, passage in _every_passage()]
    assert len(ids) == len(set(ids))


def test_every_passage_names_a_source_its_own_pack_declares():
    for pack in PACKS:
        refs = {s.source_ref for s in pack.sources}
        assert {p.source_ref for p in pack.passages} <= refs, pack.manifest.pack_id


def test_every_unit_is_served_under_a_locator_the_evidence_tables_hold():
    from toxagent.knowledge.identity import unit_locator

    longest = max(len(unit_locator(pack.manifest.pack_id, pack.manifest.version, p))
                  for pack in PACKS for p in pack.passages)
    assert longest <= 80


def test_every_unit_is_served_under_a_locator_a_claim_may_cite():
    from pydantic import ValidationError

    from toxagent.knowledge.identity import unit_locator
    from toxagent.validation.answer.draft_wire import EvidenceSpanV2

    refused = []
    for pack in PACKS:
        for passage in pack.passages:
            try:
                EvidenceSpanV2(evidence_id="evd_" + "0" * 32,
                               locator=unit_locator(pack.manifest.pack_id, pack.manifest.version, passage))
            except ValidationError:
                refused.append(passage.passage_id)
    assert refused == []


def test_no_two_units_of_the_library_share_a_locator():
    from toxagent.knowledge.identity import unit_locator

    locators = [unit_locator(pack.manifest.pack_id, pack.manifest.version, p)
                for pack in PACKS for p in pack.passages]
    assert len(locators) == len(set(locators))


def test_a_unit_whose_text_changes_is_a_different_unit():
    from dataclasses import replace

    from toxagent.knowledge.identity import unit_digest

    pack = PACKS[2]
    one = pack.passages[0]
    assert unit_digest(pack.manifest.pack_id, pack.manifest.version, one) != unit_digest(
        pack.manifest.pack_id, pack.manifest.version, replace(one, text=one.text + " (edited)"))
    assert unit_digest(pack.manifest.pack_id, pack.manifest.version, one) != unit_digest(
        pack.manifest.pack_id, "next-version", one)


def test_an_explicit_empty_list_of_allowed_claims_stays_empty(tmp_path):
    folder = _copy(tmp_path, "K2")
    _rewrite(folder, "passages.jsonl", lambda rows: rows[0].update(allowed_claims=[]))
    _resign(folder)
    first = load_pack(folder).passages[0]
    assert first.allowed_claims == ()


def test_a_passage_that_names_no_allowed_claims_at_all_gets_its_kinds_defaults(tmp_path):
    folder = _copy(tmp_path, "K2")
    _rewrite(folder, "passages.jsonl", lambda rows: rows[0].pop("allowed_claims", None))
    _resign(folder)
    first = load_pack(folder).passages[0]
    assert set(first.allowed_claims) and not assess_use(first, ClaimType.SET_VERDICT).allowed
