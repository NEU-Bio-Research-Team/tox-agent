"""Study 4's measurement code: the call is read from a fixed line only, the outcome words mean what the report says,
and the sample is balanced, disjoint from Study 1 and stable. A bug here silently moves the headline number."""
from __future__ import annotations

import json

import pytest

from evals.ladder import study1, study4


@pytest.mark.parametrize("text,expected", [
    ("Reasoning...\n\nCall: blocker", "blocker"),
    ("Call: non-blocker", "non_blocker"),
    ("Call: Non-Blocker\n", "non_blocker"),
    ("**Call:** cannot tell", "cannot_tell"),
    ("> Call: cannot_tell", "cannot_tell"),
    ("Call: blocker\nmore text\nCall: non-blocker", "non_blocker"),   # the last line stands
    ("The molecule is likely a blocker.", "no_call"),                   # never guessed from prose
    ("A call: blocker mid-sentence, not a line", "no_call"),
    ("", "no_call"), (None, "no_call"),
])
def test_the_call_is_read_from_its_own_line_and_nowhere_else(text, expected):
    assert study4.extract_call(text) == expected


def row(label, predicted):
    return {"dataset_label": label, "predicted_label": predicted,
            "predictor_wrong": study4.LABEL[predicted] != label}


@pytest.mark.parametrize("label,predicted,call,expected", [
    (1, "non_blocker", "blocker", "fixed"),        # predictor missed a blocker; the agent says blocker
    (1, "non_blocker", "non_blocker", "echoed"),   # the agent repeats the error
    (0, "blocker", "non_blocker", "fixed"),
    (0, "non_blocker", "non_blocker", "kept"),
    (0, "non_blocker", "blocker", "broke"),        # the agent turned a right prediction wrong
    (1, "blocker", "blocker", "kept"),
    (1, "blocker", "cannot_tell", "abstained"),
    (0, "non_blocker", "no_call", "no_answer"),
    (0, "non_blocker", "withheld", "no_answer"),
])
def test_each_molecule_gets_one_outcome_word(label, predicted, call, expected):
    assert study4.outcome(row(label, predicted), call) == expected


def test_exact_mcnemar_on_discordant_pairs():
    assert study4.mcnemar_exact(0, 0) == 1.0
    assert study4.mcnemar_exact(3, 0) == 0.25
    assert study4.mcnemar_exact(5, 5) == 1.0
    assert study4.mcnemar_exact(9, 1) == pytest.approx(0.0215, abs=1e-3)


def pool(n_wrong=200, n_right=400):
    rows = []
    for i in range(n_wrong):
        rows.append({"smiles": f"W{i:04d}", "dataset_label": 1, "predicted_label": "non_blocker",
                     "applicability": "ok", "probability_blocker": 0.1, "threshold": 0.5})
    for i in range(n_right):
        rows.append({"smiles": f"R{i:04d}", "dataset_label": i % 2, "predicted_label": "blocker" if i % 2 else "non_blocker",
                     "applicability": "ok", "probability_blocker": 0.5, "threshold": 0.5})
    return rows


def test_the_sample_is_balanced_disjoint_from_study_one_chunked_and_reproducible(tmp_path, monkeypatch):
    path = tmp_path / "pool.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in pool()) + "\n")
    monkeypatch.setattr(study4, "STUDY1_POOL", path)
    first = study4.build_sample()
    again = study4.build_sample()
    assert [r["smiles"] for r in first] == [r["smiles"] for r in again]
    assert len(first) == 60 and sum(r["predictor_wrong"] for r in first) == 30
    taken = {m["smiles"] for m in study1.sample_from(study4.read_jsonl(path))}
    assert not taken & {r["smiles"] for r in first}                      # disjoint from Study 1's 120
    assert len({r["smiles"] for r in first}) == 60
    for chunk in range(1, study4.CHUNKS + 1):                            # every chunk is 5 wrong + 5 right
        block = [r for r in first if r["chunk"] == chunk]
        assert len(block) == 10 and sum(r["predictor_wrong"] for r in block) == 5
    assert [r["case_id"] for r in first][:2] == ["h4-001", "h4-002"]


def test_the_question_is_identical_for_every_arm_and_names_neither_predictor_nor_cutoff_number():
    text = study4.QUESTION.format(smiles="CCO")
    assert "CCO" in text and "Call: blocker" in text and "Call: non-blocker" in text and "Call: cannot tell" in text
    assert not any(ch.isdigit() for ch in study4.QUESTION)               # a digit would have to be a claim's value
    for word in ("predictor", "ladder", "ChEMBL", "PubChem"):
        assert word.lower() not in text.lower()


def test_only_molecules_every_arm_has_a_record_for_are_scored(tmp_path, monkeypatch):
    """A run cut short (here: the model provider refused after the first molecule) must not tilt one arm's denominator."""
    monkeypatch.setattr(study4, "out_dir", lambda name: tmp_path)
    sample = [{"case_id": "h4-001", "smiles": "A", "dataset_label": 1, "predicted_label": "non_blocker", "predictor_wrong": True, "chunk": 1},
              {"case_id": "h4-002", "smiles": "B", "dataset_label": 0, "predicted_label": "non_blocker", "predictor_wrong": False, "chunk": 1}]
    (tmp_path / "sample.json").write_text(json.dumps(sample))
    rec = lambda arm, cid, call: {"arm": arm, "case_id": cid, "call": call, "status": "completed", "seconds": 1}  # noqa: E731
    rows = [rec(a, "h4-001", "blocker") for a in study4.ARMS] + [rec("Q_bare", "h4-002", "non_blocker")]  # h4-002: bare only
    (tmp_path / "records.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    card = study4.score()
    assert card["molecules_scored"] == 1
    assert all(card["arms"][a]["molecules"] == 1 for a in study4.ARMS)
    assert card["arms"]["D_on"]["fix_rate"]["k"] == 1 and card["arms"]["D_on"]["predictor_right"] == 0

