"""What the shipped packs hold, as data (M2/M3 corpus expansion, 2026-12-30).

``test_knowledge_packs`` checks that packs load and obey the rules. These tests check the *content*
that was collected from public sources: sizes the pilot asked for, that every record can be traced
to its source, that the real records are labelled as real and the fixtures as fixtures, and that the
drafted material says it is drafted. None of it says a pack is approved -- none is.
"""
from __future__ import annotations

import re

import pytest

from toxagent.knowledge import Display, PassageKind, Purpose, asset_file, decide_display, load_packaged, retrieve
from toxagent.knowledge.packs import PACKAGED_DIR

PACKS = {p.manifest.pack_id: p for p in load_packaged()}


# --- K2: principles and methods ---------------------------------------------------------------

def test_k2_holds_about_the_pilots_twenty_five_sources_each_traceable():
    k2 = PACKS["K2"]
    assert 25 <= len(k2.sources) <= 40
    for source in k2.sources:
        assert source.url.startswith("https://"), source.source_ref
        assert source.doi or source.pmid or source.source_ref.startswith("arXiv"), source.source_ref
        assert source.origin == "verified_api"
    assert all(p.kind is PassageKind.GENERAL_PRINCIPLE and p.about_subject is None for p in k2.passages)


def test_k2_covers_the_topics_the_p0_cases_need():
    topics = {t for p in PACKS["K2"].passages for t in p.topics}
    assert {"herg", "applicability_domain", "calibration", "xai", "assay_interference", "luciferase",
            "read_across", "threshold", "tox21", "cipa"} <= topics


def test_a_closed_licence_keeps_only_a_short_quotation():
    for source, passage in zip(PACKS["K2"].sources, PACKS["K2"].passages):
        if source.rights.store_copy.value == "link_only":
            assert len(passage.text) <= 401, source.source_ref


# --- K3: Tox21 NR-AR --------------------------------------------------------------------------

def test_k3_holds_twelve_misreading_examples_each_quoting_its_record_and_saying_it_is_a_draft():
    k3 = PACKS["K3"]
    examples = [p for p in k3.passages if "misreading" in p.topics]
    assert len(examples) >= 10
    for p in examples:
        assert p.text.startswith("Misreading: ") and "What the record supports:" in p.text
        assert re.search(r"In AID \d+: \u201c[^\u201d]+\u201d", p.text), p.passage_id
        assert "no curator has reviewed it" in p.scope_note
        assert p.kind is PassageKind.GENERAL_PRINCIPLE and p.about_subject is None


def test_a_question_about_reading_a_nr_ar_label_finds_the_misreading_examples():
    found = retrieve(PACKS.values(), Purpose.PRINCIPLE, "does a positive NR-AR result mean the compound binds the androgen receptor")
    assert any("misreading" in h.passage.topics for h in found.hits)


# --- K1R: real hERG records -------------------------------------------------------------------

def test_k1r_is_real_data_and_k1_stays_the_fixture():
    assert PACKS["K1R"].manifest.origin == "curated" and PACKS["K1"].manifest.origin == "fixture"
    assert all(s.origin == "verified_api" for s in PACKS["K1R"].sources)
    assert all("fixture" not in p.passage_id.lower() for p in PACKS["K1R"].passages)


def test_k1r_holds_about_thirty_compounds_with_a_record_per_paper():
    k1r = PACKS["K1R"]
    subjects = {p.about_subject for p in k1r.passages}
    assert 28 <= len(subjects) <= 40
    assert all(s and s.startswith("smiles:") for s in subjects)
    direct = [p for p in k1r.passages if p.kind is PassageKind.DIRECT_MEASUREMENT]
    context = [p for p in k1r.passages if p.kind is PassageKind.SAME_SUBJECT_CONTEXT]
    assert len(direct) > 100 and len(context) == len(subjects)
    assert all("hERG" in p.text and " nM" in p.text for p in direct)


def test_every_k1r_record_names_its_paper_or_database_entry():
    sources = {s.source_ref: s for s in PACKS["K1R"].sources}
    for passage in PACKS["K1R"].passages:
        source = sources[passage.source_ref]
        assert source.url.startswith("https://www.ebi.ac.uk/chembl/"), source.source_ref
        assert "CC BY-SA" in source.rights.license
    documents = [s for s in sources.values() if re.match(r"ChEMBL:CHEMBL\d+$", s.source_ref)]
    assert sum(1 for s in documents if s.doi or s.pmid) > 40


def test_k1r_says_where_documents_disagree_and_never_which_one_to_believe():
    cisapride = [p for p in PACKS["K1R"].passages if p.passage_id == "K1R:CHEMBL1729:summary"]
    assert len(cisapride) == 1
    text = cisapride[0].text
    assert "-fold" in text and "does not say which one to believe" in text
    assert cisapride[0].kind is PassageKind.SAME_SUBJECT_CONTEXT      # context, never a measurement


def test_k1r_is_found_by_exact_structure_and_by_nothing_else():
    cis = next(p for p in PACKS["K1R"].passages if p.passage_id == "K1R:CHEMBL1729:summary")
    found = retrieve(PACKS.values(), Purpose.ABOUT_SUBJECT, "hERG IC50", subject=cis.about_subject)
    assert found.hits and all(h.passage.about_subject == cis.about_subject for h in found.hits)
    other = retrieve(PACKS.values(), Purpose.ABOUT_SUBJECT, "hERG IC50", subject="smiles:CCO")
    assert other.hits == ()


def test_the_structure_keys_are_the_canonical_form_the_predictor_produces():
    chem = pytest.importorskip("rdkit.Chem")
    for subject in {p.about_subject for p in PACKS["K1R"].passages}:
        smiles = subject.removeprefix("smiles:")
        mol = chem.MolFromSmiles(smiles)
        assert mol is not None and chem.MolToSmiles(mol) == smiles, subject


# --- K4: figures and their rights ------------------------------------------------------------

def test_k4_holds_ten_or_more_real_assets_and_labels_its_five_synthetic_refusals():
    k4 = PACKS["K4"]
    real = [a for a in k4.assets if not a.asset_ref.startswith("K4:fixture-")]
    assert len(real) >= 10
    assert sum(1 for a in k4.assets if a.asset_ref.startswith("K4:fixture-")) == 5
    sources = {s.source_ref: s for s in k4.sources}
    assert all(sources[a.source_ref].origin == "verified_api" for a in real)
    assert all(a.caption.startswith("SYNTHETIC FIXTURE") for a in k4.assets if a.asset_ref.startswith("K4:fixture-"))


def test_the_product_embeds_only_the_files_it_holds_and_the_rights_allow():
    k4 = PACKS["K4"]
    root = PACKAGED_DIR / "K4"
    embedded = {a.asset_ref for a in k4.assets
                if decide_display(a, k4.source(a.source_ref), file_root=root).mode is Display.EMBED}
    assert embedded == {"K4:commons-caffeine", "K4:commons-terfenadine", "K4:commons-cisapride"}
    for ref in embedded:
        asset = next(a for a in k4.assets if a.asset_ref == ref)
        held = asset_file(asset, root)
        assert held is not None and held.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_a_non_commercial_paper_may_be_shown_in_the_project_but_never_re_exported():
    k4 = PACKS["K4"]
    nc = [a for a in k4.assets if a.source_ref == "PMID23651875"]
    assert len(nc) == 3
    for asset in nc:
        assert asset.rights.show_figure.value == "non_commercial" and asset.rights.reexport.value == "non_commercial"
        decision = decide_display(asset, k4.source(asset.source_ref), file_root=PACKAGED_DIR / "K4", purpose="export")
        assert decision.mode is not Display.EMBED and "re-exported" in decision.reason


def test_a_figure_of_an_open_paper_the_product_holds_no_copy_of_is_a_link_with_its_licence():
    k4 = PACKS["K4"]
    asset = next(a for a in k4.assets if a.asset_ref == "K4:PMID25738806:pone.0118432.g001")
    decision = decide_display(asset, k4.source(asset.source_ref), file_root=PACKAGED_DIR / "K4")
    assert decision.mode is Display.LINK_ONLY and "CC BY" in decision.attribution


# --- all packs --------------------------------------------------------------------------------

def test_no_shipped_pack_is_approved_and_the_drafted_ones_say_so():
    assert all(not p.manifest.approval.approved for p in PACKS.values())
    assert "DRAFTED" in PACKS["K3"].manifest.notes and "not been reviewed" in PACKS["K3"].manifest.notes
