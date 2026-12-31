"""A Tox21 task is looked up by key; its definition comes before examples about it (PR E).

docs/plans/agent-layer/knowledge-integration-k1-k5.md, "K3". Facts about the assays are read from the
shipped K3 pack, never from this file.
"""
from __future__ import annotations

import json

import pytest

from toxagent.knowledge import Purpose, load_packaged, retrieve
from toxagent.knowledge.task_cards import (
    CARD_DIR,
    TaskCardError,
    _card,
    cards_citing,
    load_cards,
    problems,
)
from toxagent.knowledge.tasks import TASK_BY_KEY, TASKS, is_definition, task_of, topic_key
from toxagent.predictor.contract import TOX21_TASKS

PACKS = load_packaged()
K3 = next(p for p in PACKS if p.manifest.pack_id == "K3")


# ---- a task is a key ---------------------------------------------------------------------------

@pytest.mark.parametrize("written", ["NR-AR", "nr_ar", "NR_AR", "nr ar", " Nr-Ar ", "nr/ar"])
def test_every_way_of_writing_nr_ar_is_one_key(written):
    assert topic_key(written) == "nr_ar" and task_of(written) == "NR-AR"


def test_nr_ar_lbd_is_its_own_task_and_nr_ar_is_not_a_prefix_of_it():
    assert task_of("NR-AR-LBD") == "NR-AR-LBD" and task_of("nr_ar_lbd") == "NR-AR-LBD"
    assert topic_key("NR-AR") != topic_key("NR-AR-LBD")


def test_the_twelve_tasks_are_the_products_twelve_and_a_name_that_is_not_one_is_none():
    assert TASKS == TOX21_TASKS  # the knowledge layer cannot import the contract, so it is held equal here
    assert set(TASK_BY_KEY.values()) == set(TOX21_TASKS) and len(TASK_BY_KEY) == 12
    assert task_of("herg") is None and task_of("NR-AR-extra") is None


def test_the_definition_convention_is_the_packs_own_locators():
    assert is_definition("description:overview") and is_definition("protocol")
    assert not is_definition("curation:misreading-01") and not is_definition("abstract")


# ---- looking a task up -------------------------------------------------------------------------

def _ids(topics, query="what is the assay", limit=8):
    found = retrieve([K3], Purpose.PRINCIPLE, query, topics=topics, limit=limit)
    return [h.passage.passage_id for h in found.hits]


def test_a_task_named_in_capitals_finds_what_the_pack_tags_in_lower_case():
    assert _ids(["NR-AR"]) and _ids(["NR-AR"]) == _ids(["nr_ar"])


def test_the_assays_own_description_comes_before_any_example_about_it():
    ids = _ids(["NR-AR"])
    definitions = [i for i in ids if i.endswith(":overview") or i.endswith(":protocol")]
    assert definitions == ids[:len(definitions)] and definitions
    assert all(not i.split(":")[-1].startswith("misreading") for i in ids[:len(definitions)])


def test_the_definition_comes_first_whatever_the_question_says():
    for query in ("false positives and interference", "x", "androgen"):
        assert _ids(["nr_ar"], query)[0].endswith((":overview", ":protocol"))


def test_nr_ar_does_not_return_the_ligand_binding_domain_assays_own_description():
    ids = _ids(["NR-AR"], limit=20)
    assert "K3:PubChemAID743053:overview" not in ids      # tagged nr_ar_lbd only
    assert "K3:PubChemAID743040:overview" in ids
    assert "K3:PubChemAID743053:overview" in _ids(["NR-AR-LBD"], limit=20)


def test_a_topic_that_is_not_a_task_still_matches_by_spelling_alone():
    assert _ids(["glucocorticoid-receptor"]) == _ids(["glucocorticoid_receptor"]) != []


def test_without_a_task_the_ranking_is_the_scores_as_before():
    plain = retrieve([K3], Purpose.PRINCIPLE, "androgen receptor luciferase", limit=5)
    assert plain.hits and plain.hits[0].score >= plain.hits[-1].score


# ---- the cards ---------------------------------------------------------------------------------

CARDS = load_cards(PACKS)


def test_the_shipped_cards_load_against_the_packs_they_cite_and_are_reference_only():
    assert {c.task_id for c in CARDS} == {"NR-AR", "NR-AR-LBD"}
    assert {c.mapping_status for c in CARDS} == {"reference_only"}
    assert {c.challenge_aid: c.assay_role for c in CARDS} == {"743040": "agonist", "743053": "agonist"}


def test_an_antagonist_record_is_related_context_and_never_a_label_source():
    for card in CARDS:
        assert card.label_sources == (card.challenge_aid,)
        assert all(r.assay_role == "antagonist" and r.is_label_source is False for r in card.related_aids)
    assert {c.task_id: [r.aid for r in c.related_aids] for c in CARDS} == {
        "NR-AR": ["743054"], "NR-AR-LBD": ["743063"]}


def test_every_ref_of_a_card_is_a_passage_of_the_aid_it_names():
    for card in CARDS:
        aids = {a for a in (card.challenge_aid, *(r.aid for r in card.related_aids))}
        for ref in card.refs:
            assert any(f"AID{a}" in ref for a in aids), ref


def test_what_a_card_says_about_the_assay_is_in_the_text_it_cites():
    text = {p.passage_id: p.text for p in K3.passages}
    nr_ar = next(c for c in CARDS if c.task_id == "NR-AR")
    nr_ar_lbd = next(c for c in CARDS if c.task_id == "NR-AR-LBD")
    assert "MDA-kb2" in text["K3:PubChemAID743040:overview"] and "MDA-kb2" in nr_ar.target_form
    assert "luciferase reporter" in text["K3:PubChemAID743040:overview"] and "luciferase" in nr_ar.readout
    assert "ONE-Glo" in text["K3:PubChemAID743040:protocol"] and "ONE-Glo" in nr_ar.readout
    assert "HEK293" in text["K3:PubChemAID743053:overview"] and "HEK293" in nr_ar_lbd.target_form
    assert "beta-lactamase" in text["K3:PubChemAID743053:overview"] and "beta-lactamase" in nr_ar_lbd.readout


def test_a_passage_a_card_cites_knows_its_card_and_another_does_not():
    assert {c.task_id for c in cards_citing(CARDS, "K3:PubChemAID743054:overview")} == {"NR-AR"}
    assert cards_citing(CARDS, "K3:PubChemAID743040:misreading-01") == ()


def _raw():
    return json.loads((CARD_DIR / "k3-task-cards.json").read_text())


def _cards_from(raw):
    return [_card(c, order=raw["task_order_version"], release=raw["dataset_release"]) for c in raw["cards"]]


def test_a_card_cannot_claim_a_verified_mapping_without_a_person_a_date_and_a_basis():
    raw = _raw()
    raw["cards"][0]["mapping_status"] = "verified_for_dataset"
    assert any("without who, when and on what basis" in p for p in problems(_cards_from(raw), PACKS))
    raw["cards"][0].update(verified_by="a curator", verified_on="2027-01-05",
                           verification_basis="loader, labels and missing-value handling matched")
    assert problems(_cards_from(raw), PACKS) == []


def test_a_card_that_marks_a_related_record_as_a_label_is_refused():
    raw = _raw()
    raw["cards"][0]["related_aids"][0]["is_label_source"] = True
    assert any("never a label" in p for p in problems(_cards_from(raw), PACKS))


def test_a_card_that_cites_nothing_the_packs_hold_is_refused():
    raw = _raw()
    raw["cards"][0]["refs"] = ["K3:no-such-passage"]
    found = problems(_cards_from(raw), PACKS)
    assert any("which no pack holds" in p for p in found)


def test_a_card_must_cite_the_record_of_its_own_aid():
    raw = _raw()
    raw["cards"][1]["refs"] = ["K3:PubChemAID743063:overview"]
    assert any("cites no passage of its own AID 743053" in p for p in problems(_cards_from(raw), PACKS))


def test_a_task_outside_the_twelve_is_refused_and_so_is_a_repeated_one():
    raw = _raw()
    raw["cards"][0]["task_id"] = "NR-XX"
    assert any("not one of the twelve" in p for p in problems(_cards_from(raw), PACKS))
    raw = _raw()
    raw["cards"].append(replace_card(raw["cards"][0]))
    assert any("appears twice" in p for p in problems(_cards_from(raw), PACKS))


def replace_card(card):
    return json.loads(json.dumps(card))


def test_a_file_with_a_defect_loads_nothing(tmp_path):
    raw = _raw()
    raw["cards"][0]["refs"] = []
    (tmp_path / "bad.json").write_text(json.dumps(raw))
    with pytest.raises(TaskCardError, match="cites nothing"):
        load_cards(PACKS, tmp_path)


def test_a_file_of_another_schema_is_not_read(tmp_path):
    raw = _raw()
    raw["schema_version"] = "task-card-v0"
    (tmp_path / "old.json").write_text(json.dumps(raw))
    with pytest.raises(TaskCardError, match="schema_version"):
        load_cards(PACKS, tmp_path)


# ---- a brief is blocked only by the standing of its own prediction -------------------------------

def _standing(endpoint, mode, **extra):
    from types import SimpleNamespace

    from toxagent.tools.definitions.theory import STANDING_SCHEMA

    return SimpleNamespace(schema_version=STANDING_SCHEMA,
                           canonical_payload={"mode": mode, "prediction": {"endpoint": endpoint, **extra}})


def test_a_herg_standing_does_not_decide_whether_an_nr_ar_brief_may_stand_on_principles():
    from toxagent.tools.definitions.theory import standing_for_brief

    herg = _standing("herg", "direct")
    assert standing_for_brief([herg], "tox21", "NR-AR") is None
    assert standing_for_brief([herg], "herg", None) is herg


def test_the_latest_standing_of_the_same_endpoint_wins_and_a_named_task_must_match():
    from toxagent.tools.definitions.theory import standing_for_brief

    old, new = _standing("tox21", "none", task="NR-AR"), _standing("tox21", "direct", task="NR-AR")
    other_task = _standing("tox21", "direct", task="NR-AR-LBD")
    assert standing_for_brief([old, new], "tox21", "NR-AR") is new
    assert standing_for_brief([old, other_task], "tox21", "NR-AR") is old
    assert standing_for_brief([other_task], "tox21", "NR-AR") is None
