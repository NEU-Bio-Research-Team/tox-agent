"""What comes back for a question, and from how many documents (PR F of the K1-K5 plan).

``evals/search/pack_retrieval.py`` is the measurement; the tests here pin its floor and the three rules
behind it: a passage is scored on its source's title too, no document takes more than two of the five
places, and Vietnamese phrases are widened with the English terms a passage would use.
"""
from __future__ import annotations

from collections import Counter

from evals.search.pack_retrieval import evaluate, load_vi
from toxagent.knowledge import Purpose, load_packaged, retrieve
from toxagent.knowledge.glossary import expand
from toxagent.knowledge.retrieval import PER_WORK, RANKING_VERSION, _work_of

PACKS = load_packaged()


def _hits(query, **kw):
    return retrieve(PACKS, Purpose.PRINCIPLE, query, **kw).hits


# ---- the floor: what was found before is still found -------------------------------------------

def test_the_development_set_does_not_fall_below_what_this_ranking_reached():
    got = evaluate(PACKS)
    # (Hit@1, Hit@5) on 20 papers, 4 PubChem assays, 6 agency pages, in English and in Vietnamese.
    floor = {("en", "paper"): (19, 20), ("en", "pubchem_assay"): (3, 4), ("en", "agency_page"): (4, 5),
             ("vi", "paper"): (16, 18), ("vi", "pubchem_assay"): (3, 4), ("vi", "agency_page"): (5, 5)}
    for (language, group), (at1, at5) in floor.items():
        row = got[language][group]
        assert row["hit_at_1"] >= at1 and row["hit_at_5"] >= at5, (language, group, row)


def test_the_two_question_sets_are_the_same_questions_in_the_same_order():
    from evals.search.run import load_gold

    assert list(load_vi()) == [q["id"] for q in load_gold()]


def test_the_ranking_version_names_the_title_and_the_cap():
    assert RANKING_VERSION == "bm25-knowledge-2"


# ---- one document does not take the page --------------------------------------------------------

def test_no_document_holds_more_than_two_of_the_five_places():
    for query in ("androgen receptor pathway model built from many high-throughput assays",
                  "guidance", "assay", "Tox21 screening", "hERG QT prolongation guidance"):
        hits = _hits(query)
        works = Counter(_work_of(h.source, h.passage) for h in hits)
        assert max(works.values(), default=0) <= PER_WORK, (query, works)


def test_the_cap_gives_the_places_it_frees_to_the_next_best_documents():
    capped = _hits("androgen receptor pathway model built from many high-throughput assays")
    open_ = _hits("androgen receptor pathway model built from many high-throughput assays", per_work=None)
    assert len({_work_of(h.source, h.passage) for h in capped}) >= len(
        {_work_of(h.source, h.passage) for h in open_})
    assert any(h.source and h.source.pmid == "27933809" for h in capped)


def test_reading_one_document_in_depth_is_not_capped():
    open_ = retrieve(PACKS, Purpose.PRINCIPLE, "assay", limit=8, per_work=None).hits
    capped = retrieve(PACKS, Purpose.PRINCIPLE, "assay", limit=8).hits
    assert max(Counter(_work_of(h.source, h.passage) for h in open_).values()) > PER_WORK
    assert max(Counter(_work_of(h.source, h.passage) for h in capped).values()) <= PER_WORK


def test_the_cap_does_not_touch_what_is_about_the_subject():
    """Every passage about the subject names it; rows of one document are different measurements."""
    k1r = next(p for p in PACKS if p.manifest.pack_id == "K1R")
    subject = next(p.about_subject for p in k1r.passages if p.about_subject)
    rows = retrieve(PACKS, Purpose.ABOUT_SUBJECT, "hERG IC50", subject=subject, limit=8).hits
    assert len(rows) == len([p for p in k1r.passages if p.about_subject == subject][:8])


# ---- the title counts ---------------------------------------------------------------------------

def test_a_question_made_of_words_from_a_title_finds_the_document_whose_title_has_them():
    paper = next(s for pack in PACKS if pack.manifest.pack_id == "K2" for s in pack.sources
                 if s.pmid == "27933809")
    hits = _hits(paper.title)
    assert hits and any(h.source and h.source.pmid == "27933809" for h in hits[:2])


# ---- the glossary --------------------------------------------------------------------------------

def test_vietnamese_phrases_are_widened_and_english_passes_through_unchanged():
    assert "agonist" in expand("phép thử chủ vận thụ thể androgen")
    assert "calibration" in expand("hiệu chuẩn xác suất")
    english = "androgen receptor agonist assay"
    assert expand(english) == english


def test_a_word_that_merely_contains_a_glossary_key_is_not_widened():
    assert "agonist" not in expand("chu vanh")


def test_a_document_that_fills_the_top_twenty_does_not_hide_the_one_that_matches_after_it():
    from dataclasses import replace

    from toxagent.knowledge.model import ClaimType, Pack, Passage, PassageKind

    template = next(p for p in PACKS if p.manifest.pack_id == "K2")
    big, small = template.sources[0], replace(template.sources[1], source_ref="other-doc", doi=None, pmid=None)
    big = replace(big, source_ref="big-doc", doi=None, pmid=None)

    def passage(pid, ref, text):
        return Passage(passage_id=pid, source_ref=ref, locator=pid, text=text, kind=PassageKind.GENERAL_PRINCIPLE,
                       allowed_claims=(ClaimType.DEFINE_TERM,))

    many = [passage(f"big-{n:02d}", "big-doc", "assay interference artefact " * 3) for n in range(20)]
    one = [passage("other-1", "other-doc", "assay interference")]
    pack = Pack(template.manifest, (big, small), tuple(many + one))
    found = retrieve([pack], Purpose.PRINCIPLE, "assay interference artefact", limit=5).hits
    assert [h.source.source_ref for h in found].count("big-doc") == 2
    assert "other-doc" in {h.source.source_ref for h in found}


def test_a_question_naming_a_task_and_another_topic_is_not_a_request_for_the_tasks_definition():
    mixed = retrieve(PACKS, Purpose.PRINCIPLE, "hERG cardiac risk", topics=["nr_ar", "herg"], limit=3).hits
    assert mixed and all(h.score > 0 for h in mixed)
    alone = retrieve(PACKS, Purpose.PRINCIPLE, "hERG cardiac risk", topics=["nr_ar"], limit=3).hits
    assert alone and alone[0].passage.locator.startswith(("description:", "protocol"))
