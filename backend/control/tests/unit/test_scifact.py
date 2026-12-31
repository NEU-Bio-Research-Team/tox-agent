"""SciFact adapter: the official metrics port, retrieval, judge parsing, runner (Wave 7)."""
from __future__ import annotations

import json
from fractions import Fraction

import pytest
from evals.external.scifact import judges, retrieval
from evals.external.scifact.data import Claim, Document, gold_of
from evals.external.scifact.metrics import compute_metrics
from evals.external.scifact.run import run, select

pytestmark = pytest.mark.anyio


def _close(value: float, fraction: Fraction) -> bool:
    return abs(value - float(fraction)) < 1e-12


def test_the_official_worked_example_scores_as_documented():
    """doc/evaluation.md, 'Detailed scoring example' (claim 52)."""
    gold = {52: {11: {"label": "SUPPORT", "rationales": [[0, 1], [11]]},
                 15: {"label": "SUPPORT", "rationales": [[4]]}}}
    predictions = {52: {11: {"label": "SUPPORT", "sentences": [1, 11, 13]},
                        16: {"label": "CONTRADICT", "sentences": [18, 20]}}}
    m = compute_metrics(predictions, gold)
    for key in ("precision", "recall", "f1"):
        assert _close(m["abstract_rationalized"][key], Fraction(1, 2))
    assert _close(m["sentence_selection"]["precision"], Fraction(1, 5))
    assert _close(m["sentence_selection"]["recall"], Fraction(1, 4))
    assert _close(m["sentence_selection"]["f1"], Fraction(2, 9))


def test_only_the_first_three_sentences_count_at_abstract_level():
    gold = {1: {7: {"label": "SUPPORT", "rationales": [[9]]}}}
    late = {1: {7: {"label": "SUPPORT", "sentences": [0, 1, 2, 9]}}}
    m = compute_metrics(late, gold)
    assert m["abstract_label_only"]["f1"] == 1.0
    assert m["abstract_rationalized"]["f1"] == 0.0
    # Sentence level counts every predicted sentence.
    assert _close(m["sentence_selection"]["precision"], Fraction(1, 4))


def test_a_wrong_label_scores_nothing_at_either_level_that_needs_the_label():
    gold = {1: {7: {"label": "SUPPORT", "rationales": [[2]]}}}
    wrong = {1: {7: {"label": "CONTRADICT", "sentences": [2]}}}
    m = compute_metrics(wrong, gold)
    assert m["abstract_label_only"]["f1"] == 0.0
    assert m["sentence_selection"]["f1"] == 1.0  # selection ignores the label
    assert m["sentence_label"]["f1"] == 0.0


def test_nei_predictions_are_ignored_and_empty_claims_still_count_in_recall():
    gold = {1: {7: {"label": "SUPPORT", "rationales": [[2]]}}, 2: {}}
    predictions = {1: {7: {"label": "NOT_ENOUGH_INFO", "sentences": [2]}}, 2: {}}
    m = compute_metrics(predictions, gold)
    assert m["counts"]["abstract"].get("retrieved", 0) == 0
    assert m["abstract_label_only"]["recall"] == 0.0
    assert m["counts"]["abstract"]["relevant"] == 1


def test_every_claim_needs_a_prediction_line():
    gold = {1: {}, 2: {}}
    with pytest.raises(ValueError, match="missing"):
        compute_metrics({1: {}}, gold)


def test_oracle_retrieval_matches_the_official_script():
    claims = [
        Claim(1, "c", {7: {"label": "SUPPORT", "rationales": [[0]]}}, (7, 8)),
        Claim(2, "nei", {}, (9, 10)),
    ]
    assert retrieval.oracle(claims) == {1: [7], 2: [9]}
    assert retrieval.oracle(claims, include_nei=False) == {1: [7], 2: []}


def test_tfidf_ranks_the_matching_abstract_first():
    # The official retriever is scikit-learn's, an eval-time import the control
    # plane itself does not depend on.
    pytest.importorskip("sklearn")
    corpus = {1: Document(1, "Aspirin and platelets", ("Aspirin inhibits platelet aggregation.",)),
              2: Document(2, "Soil bacteria", ("Nitrogen fixation in legumes.",))}
    claims = [Claim(1, "Aspirin inhibits platelet aggregation", {}, ())]
    assert retrieval.tfidf(claims, corpus, k=1) == {1: [1]}


@pytest.mark.parametrize("text, expected", [
    ('{"label": "SUPPORT", "sentences": [1, 2, 99, "x", 1]}', ("SUPPORT", [1, 2], None)),
    ('Here you go: {"label": "contradict", "sentences": []} done', ("CONTRADICT", [], None)),
    ("no json", ("NOT_ENOUGH_INFO", [], "no JSON object in the output")),
    ('{"label": "MAYBE"}', ("NOT_ENOUGH_INFO", [], "unknown label 'MAYBE'")),
])
def test_judge_output_is_parsed_strictly(text, expected):
    assert judges.parse(text, 5) == expected


def test_the_prompt_numbers_sentences_from_zero():
    text = judges.render(Claim(1, "A claim.", {}, ()), Document(3, "T", ("First.", "Second.")))
    assert "[0] First.\n[1] Second." in text and "Claim: A claim." in text


def test_a_subset_is_deterministic_for_a_seed():
    claims = [Claim(i, "c", {}, ()) for i in range(20)]
    assert [c.id for c in select(claims, limit=5, seed=1)] == [c.id for c in select(claims, limit=5, seed=1)]
    assert len(select(claims, limit=None, seed=1)) == 20


class FakeJudge:
    name = "fake:judge"

    def describe(self):
        return {"judge": "fake"}

    async def judge(self, claim, document):
        if document.doc_id == 99:
            raise RuntimeError("provider down")
        label = "SUPPORT" if claim.id == 1 else "NOT_ENOUGH_INFO"
        return judges.Judgment(label, [0], '{"label": "%s"}' % label, model={"model_id_resolved": "fake-1"})


async def test_the_runner_writes_the_official_format_and_counts_failures(tmp_path):
    corpus = {7: Document(7, "t", ("s0", "s1")), 8: Document(8, "t", ("s0",)),
              99: Document(99, "t", ("s0",))}
    claims = [Claim(1, "c1", {7: {"label": "SUPPORT", "rationales": [[0]]}}, (7,)),
              Claim(2, "c2", {}, (8,)), Claim(3, "c3", {}, (99,))]
    result = await run(claims=claims, corpus=corpus, retrieved=retrieval.oracle(claims),
                       judge=FakeJudge(), out=tmp_path, parallel=2)
    lines = [json.loads(l) for l in (tmp_path / "predictions.jsonl").read_text().splitlines()]
    assert lines == [{"id": 1, "evidence": {"7": {"label": "SUPPORT", "sentences": [0]}}},
                     {"id": 2, "evidence": {}}, {"id": 3, "evidence": {}}]
    statuses = sorted(j["status"] for j in result["judgments"])
    assert statuses == ["error", "ok", "ok"]
    metrics = compute_metrics(result["predictions"], gold_of(claims))
    assert metrics["abstract_rationalized"]["f1"] == 1.0


async def test_a_codex_judge_can_name_its_model_and_effort_and_the_default_leaves_the_configuration_alone(monkeypatch, tmp_path):
    from pathlib import Path

    from evals.investigation.adapters import platform_cli

    seen: list[list[str]] = []

    async def fake_run(command, prompt, cwd):
        seen.append(command)
        Path(command[command.index("--output-last-message") + 1]).write_text("{}")
        return 0, '{"model": "gpt-6-luna"}\n', ""

    monkeypatch.setattr(platform_cli, "_run_process", fake_run)
    await platform_cli.CodexCLIAdapter().ask("p", tmp_path)
    _, model, _ = await platform_cli.CodexCLIAdapter("gpt-6-luna", "low").ask("p", tmp_path)
    assert "-m" not in seen[0] and "-c" not in seen[0]                     # the user's configuration decides
    assert seen[1][seen[1].index("-m") + 1] == "gpt-6-luna"
    assert 'model_reasoning_effort="low"' in seen[1]
    assert model["model_id_requested"] == "gpt-6-luna" and model["reasoning_effort"] == "low"
    assert judges.make_judge("codex:gpt-6-luna:low").name == "openai:codex:gpt-6-luna:low"
    assert judges.make_judge("codex").name == "openai:codex"
    assert judges.make_judge("claude:sonnet").name == "anthropic:sonnet"


async def test_a_stopped_run_resumes_from_its_own_judgments_and_asks_only_for_the_rest(tmp_path):
    from evals.external.scifact.data import Document as Doc

    claims = [Claim(id=1, claim="a", evidence={}, cited_doc_ids=()), Claim(id=2, claim="b", evidence={}, cited_doc_ids=())]
    doc = Doc(doc_id=10, title="t", sentences=("s0", "s1"))
    asked: list[tuple[int, int]] = []

    class StubJudge:
        name = "stub"

        async def judge(self, claim, document):
            asked.append((claim.id, document.doc_id))
            return judges.Judgment("SUPPORT", [0], "{}", duration_s=0.0)

    (tmp_path / "judgments.jsonl").write_text(
        json.dumps({"claim_id": 1, "doc_id": 10, "status": "ok", "label": "SUPPORT", "sentences": [0]}) + "\n"
        + json.dumps({"claim_id": 2, "doc_id": 10, "status": "error", "error": "boom", "label": "NOT_ENOUGH_INFO"}) + "\n")
    result = await run(claims=claims, corpus={10: doc}, retrieved={1: [10], 2: [10]}, judge=StubJudge(), out=tmp_path)
    assert asked == [(2, 10)]                       # the finished judgment is not asked again; the failed one is
    assert result["resumed"] == 1 and len(result["judgments"]) == 2
    assert result["predictions"][1][10]["label"] == "SUPPORT" and result["predictions"][2][10]["label"] == "SUPPORT"



def test_the_oracle_corpus_serves_only_what_the_stand_alone_judges_are_handed():
    from evals.external.scifact.data import Document as Doc
    from evals.external.scifact.product import restrict_to_oracle

    corpus = {i: Doc(doc_id=i, title=f"t{i}", sentences=("s",)) for i in (10, 11, 20, 21, 30)}
    claims = [Claim(id=1, claim="a", evidence={10: {"label": "SUPPORT", "rationales": [[0]]}}, cited_doc_ids=(10, 11)),
              Claim(id=2, claim="b", evidence={}, cited_doc_ids=(20, 21))]     # an NEI claim: its first cited abstract
    assert sorted(restrict_to_oracle(corpus, claims)) == [10, 20]               # 11, 21 and 30 are not served
