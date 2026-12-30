"""A repair is a patch to the draft the model sent (application/investigation/claim_patch.py).

Each rule here is one the repair used to leave to the model's care: what it may touch, that it
addresses what was refused, that removing a claim takes what is computed from it, and that what
the reviewer already judged is not judged again.
"""
from __future__ import annotations

from types import SimpleNamespace

from toxagent.application.investigation import claim_patch, release_gate


def claim(ref, text="x", kind="scientific", **extra):
    return {"local_ref": ref, "kind": kind, "text": text, "transform": "identity",
            "citation_ids": [], "input_local_refs": [], **extra}


def draft(**overrides):
    base = {
        "schema_version": "grounded-answer-v2",
        "answer_markdown": "{{a}} {{b}} {{c}}",
        "claims": [claim("a", "A"), claim("b", "B"), claim("c", "C")],
        "limitations": [{"code": "evidence_scope_limited", "text": ""}],
        "recommended_next_steps": [],
        "evidence_relations": [{"proposition": "p", "source_id": "evd_1"}],
        "development_posture": None,
    }
    return {**base, **overrides}


def repair(base, blocking, edits, **kw):
    return claim_patch.apply_repair(base, blocking=blocking, edits=edits, **kw)


def codes(result):
    return sorted(v.code for v in result.violations)


# -- what a repair may touch --------------------------------------------------------------

def test_a_revision_changes_that_claim_and_nothing_else():
    base = draft()
    result = repair(base, ["b"], [{"local_ref": "b", "action": "revise", "text": "B, narrowed"}])
    assert result.ok and result.revised == ("b",)
    texts = {c["local_ref"]: c["text"] for c in result.draft["claims"]}
    assert texts == {"a": "A", "b": "B, narrowed", "c": "C"}
    # Everything it did not name is the model's own copy: relations, limitations, markdown.
    assert result.draft["evidence_relations"] == base["evidence_relations"]
    assert result.draft["limitations"] == base["limitations"]
    assert result.draft["answer_markdown"] == base["answer_markdown"]


def test_the_input_draft_is_never_mutated():
    base = draft()
    snapshot = repr(base)
    repair(base, ["b"], [{"local_ref": "b", "action": "revise", "text": "new"}])
    assert repr(base) == snapshot


def test_a_claim_the_reviewer_accepted_may_not_be_edited():
    result = repair(draft(), ["b"], [
        {"local_ref": "b", "action": "remove"},
        {"local_ref": "a", "action": "revise", "text": "A, sneakily changed"},
    ], answer_markdown="{{a}} {{c}}")
    assert not result.ok and codes(result) == ["repair_out_of_scope"]
    assert result.draft is None


def test_an_unknown_claim_is_named_with_the_ones_that_exist():
    result = repair(draft(), ["b"], [{"local_ref": "zzz", "action": "remove"}])
    assert "repair_unknown_claim" in codes(result)
    assert "['a', 'b', 'c']" in next(v.message for v in result.violations
                                     if v.code == "repair_unknown_claim")


def test_a_claim_computed_from_a_blocked_one_may_be_edited_because_its_basis_moved():
    base = draft(claims=[claim("a"), claim("b"), claim("d", kind="comparison",
                                                       input_local_refs=["a", "b"])])
    result = repair(base, ["a"], [
        {"local_ref": "a", "action": "revise", "text": "A2"},
        {"local_ref": "d", "action": "revise", "text": "D follows"},
    ])
    assert result.ok and result.revised == ("a", "d")


def test_every_blocked_claim_has_to_be_addressed():
    result = repair(draft(), ["a", "b"], [{"local_ref": "a", "action": "remove"}],
                    answer_markdown="{{b}} {{c}}")
    assert codes(result) == ["repair_blocking_unaddressed"]
    assert "['b']" in result.violations[0].message


def test_an_edit_twice_and_an_empty_revision_are_refused():
    result = repair(draft(), ["a"], [
        {"local_ref": "a", "action": "remove"},
        {"local_ref": "a", "action": "revise", "text": "again"},
    ])
    assert "repair_claim_edited_twice" in codes(result)
    empty = repair(draft(), ["a"], [{"local_ref": "a", "action": "revise"}])
    assert "repair_empty_revision" in codes(empty)


def test_a_revision_may_change_what_the_claim_cites_but_not_its_kind():
    result = repair(draft(), ["a"], [{
        "local_ref": "a", "action": "revise", "citation_ids": ["evd_9"],
        "evidence_spans": [{"evidence_id": "evd_9", "locator": "abstract"}],
        "kind": "numeric",  # not a revisable field: ignored, never applied
    }])
    assert result.ok
    patched = next(c for c in result.draft["claims"] if c["local_ref"] == "a")
    assert patched["citation_ids"] == ["evd_9"] and patched["kind"] == "scientific"
    assert patched["evidence_spans"] == [{"evidence_id": "evd_9", "locator": "abstract"}]
    assert patched["text"] == "A"


# -- removal --------------------------------------------------------------------------------

def test_removing_a_claim_takes_what_is_computed_from_it():
    base = draft(
        answer_markdown="{{a}} {{b}}",
        claims=[claim("a"), claim("b"), claim("d", kind="comparison", input_local_refs=["a", "b"]),
                claim("e", kind="comparison", input_local_refs=["d", "b"])],
    )
    result = repair(base, ["a"], [{"local_ref": "a", "action": "remove"}], answer_markdown="{{b}}")
    assert result.ok
    assert [c["local_ref"] for c in result.draft["claims"]] == ["b"]
    assert result.removed == ("a",) and result.cascaded == ("d", "e")  # transitively


def test_the_prose_may_not_keep_the_placeholder_of_a_removed_claim():
    result = repair(draft(), ["b"], [{"local_ref": "b", "action": "remove"}])
    assert codes(result) == ["repair_markdown_names_removed_claim"]
    assert "['b']" in result.violations[0].message
    fixed = repair(draft(), ["b"], [{"local_ref": "b", "action": "remove"}],
                   answer_markdown="{{a}} {{c}}")
    assert fixed.ok and fixed.draft["answer_markdown"] == "{{a}} {{c}}"


def test_the_prose_is_checked_against_the_claims_removed_with_the_one_removed():
    base = draft(claims=[claim("a"), claim("b"),
                         claim("d", kind="comparison", input_local_refs=["a", "b"])],
                 answer_markdown="{{a}} {{d}}")
    result = repair(base, ["a"], [{"local_ref": "a", "action": "remove"}],
                    answer_markdown="{{d}} only")
    assert codes(result) == ["repair_markdown_names_removed_claim"]
    assert "'d'" in result.violations[0].message and "removed with them" in result.violations[0].message


def test_a_recommendation_that_rested_only_on_a_removed_claim_goes_with_it_and_is_reported():
    base = draft(
        answer_markdown="{{a}}",
        recommended_next_steps=[
            {"text": "only on b", "basis_local_refs": ["b"]},
            {"text": "on both", "basis_local_refs": ["a", "b"]},
            {"text": "no basis stated", "basis_local_refs": []},
        ],
    )
    result = repair(base, ["b"], [{"local_ref": "b", "action": "remove"}],
                    answer_markdown="{{a}}")
    assert result.ok and result.dropped == ("recommended_next_steps[0]",)
    assert [s["text"] for s in result.draft["recommended_next_steps"]] == ["on both", "no basis stated"]
    assert result.draft["recommended_next_steps"][0]["basis_local_refs"] == ["a"]


def test_a_posture_that_lost_its_whole_basis_is_dropped_and_reported_otherwise_it_is_pruned():
    posture = {"value": "hold", "scope": "unknown", "confidence_band": "weak",
               "basis_local_refs": ["b"], "contrary_local_refs": ["a"], "rationale": "r"}
    gone = repair(draft(answer_markdown="{{a}}", development_posture=posture), ["b"],
                  [{"local_ref": "b", "action": "remove"}], answer_markdown="{{a}}")
    assert gone.draft["development_posture"] is None and gone.dropped == ("development_posture",)

    wide = {**posture, "basis_local_refs": ["a", "b"], "contrary_local_refs": ["b"]}
    kept = repair(draft(answer_markdown="{{a}}", development_posture=wide), ["b"],
                  [{"local_ref": "b", "action": "remove"}], answer_markdown="{{a}}")
    assert kept.draft["development_posture"]["basis_local_refs"] == ["a"]
    assert kept.draft["development_posture"]["contrary_local_refs"] == []
    assert kept.dropped == ()


def test_limitations_are_replaced_only_when_the_repair_sends_them():
    kept = repair(draft(), ["a"], [{"local_ref": "a", "action": "revise", "text": "A2"}])
    assert kept.draft["limitations"] == [{"code": "evidence_scope_limited", "text": ""}]
    sent = repair(draft(), ["a"], [{"local_ref": "a", "action": "revise", "text": "A2"}],
                  limitations=[{"code": "uncalibrated_probability", "text": "t"}])
    assert sent.draft["limitations"] == [{"code": "uncalibrated_probability", "text": "t"}]


def test_every_violation_is_reported_at_once_not_one_per_attempt():
    result = repair(draft(), ["a", "b"], [
        {"local_ref": "c", "action": "revise", "text": "out of scope"},
        {"local_ref": "nope", "action": "remove"},
    ])
    assert codes(result) == ["repair_blocking_unaddressed", "repair_out_of_scope",
                             "repair_unknown_claim"]


# -- the dependency walk ----------------------------------------------------------------------

def test_computed_from_is_transitive_and_survives_a_cycle():
    claims = [claim("a"), claim("b", input_local_refs=["a"]), claim("c", input_local_refs=["b"]),
              claim("x", input_local_refs=["y"]), claim("y", input_local_refs=["x"])]
    assert claim_patch.computed_from(claims, ["a"]) == {"a": ["b", "c"]}
    assert claim_patch.computed_from(claims, ["x"]) == {"x": ["y"]}  # no loop, no self
    assert claim_patch.computed_from(claims, ["c"]) == {"c": []}


# -- what was judged again ----------------------------------------------------------------------

def committed(*claims):
    """A committed answer: claim ids are the server's, labels the model's."""
    return SimpleNamespace(claims=tuple(claims))


def made(claim_id, ref, text="t", inputs=(), **kw):
    return SimpleNamespace(
        claim_id=claim_id, local_ref=ref, text=text, observation_id=kw.get("observation_id"),
        field_path=kw.get("field_path"), transform=kw.get("transform", "identity"),
        citation_ids=kw.get("citation_ids", ()), evidence_spans=kw.get("evidence_spans", ()),
        input_claim_ids=tuple(inputs),
    )


def test_only_the_claims_a_repair_changed_are_judged_again_with_their_dependents():
    before = committed(made("c1", "a", "A"), made("c2", "b", "B"), made("c3", "c", "C"),
                       made("c4", "d", "D", inputs=["c1", "c3"]))
    after = committed(made("n1", "a", "A"), made("n2", "b", "B, narrowed"), made("n3", "c", "C"),
                      made("n4", "d", "D", inputs=["n1", "n3"]))
    assert claim_patch.changed_claims(before, after) == {"b"}

    after = committed(made("n1", "a", "A"), made("n2", "b", "B"), made("n3", "c", "C2"),
                      made("n4", "d", "D", inputs=["n1", "n3"]))
    assert claim_patch.changed_claims(before, after) == {"c", "d"}  # d is computed from c


def test_a_new_ids_alone_do_not_make_a_claim_changed():
    before = committed(made("c1", "a", "A", citation_ids=("evd_1",)))
    after = committed(made("zzz", "a", "A", citation_ids=("evd_1",)))
    assert claim_patch.changed_claims(before, after) == set()


def test_a_changed_citation_makes_the_claim_changed_even_with_the_same_words():
    before = committed(made("c1", "a", "A", citation_ids=("evd_1",)))
    after = committed(made("n1", "a", "A", citation_ids=("evd_2",)))
    assert claim_patch.changed_claims(before, after) == {"a"}


def test_without_labels_nothing_is_carried_across_a_match_it_cannot_make():
    before = committed(made("c1", None, "A"))
    after = committed(made("n1", None, "A"))
    assert claim_patch.changed_claims(before, after) is None


def test_the_reviewers_earlier_verdicts_follow_the_claims_it_left_alone():
    before = committed(made("c1", "a"), made("c2", "b"), made("c3", "c"))
    after = committed(made("n1", "a"), made("n3", "c"), made("n9", "e"))
    first = [
        {"claim_id": "c1", "verdict": "supported", "reason": "r1", "checked_by": "reviewer"},
        {"claim_id": "c2", "verdict": "not_supported", "reason": "r2", "checked_by": "reviewer"},
        {"claim_id": "c3", "verdict": "partially_supported", "reason": "r3", "checked_by": "reviewer"},
        {"claim_id": "c1", "verdict": "supported", "reason": "r", "checked_by": "code"},
    ]
    carried = claim_patch.carried_verdicts(first, before, after, changed={"c", "e"})
    # a carries (unchanged); b is gone; c changed, so it is judged again; code's are recomputed.
    assert carried == [{"claim_id": "n1", "verdict": "supported", "reason": "r1",
                        "checked_by": "reviewer", "carried_from": "c1"}]


# -- what the repair is shown ---------------------------------------------------------------------

def test_the_repair_brief_grows_with_what_is_wrong_not_with_the_answer():
    base = draft(
        claims=[claim("a", "A", kind="numeric", observation_id="obs_1", field_path="p.x"),
                claim("b", "B", citation_ids=["evd_1"]),
                claim("d", "D", kind="comparison", input_local_refs=["a", "b"])],
        limitations=[{"code": "evidence_scope_limited", "text": "long text"}],
    )
    brief = release_gate.scoped_repair_brief(
        base, blocking=[{"local_ref": "b", "review": "its sources do not state this"}],
        sources={"b": [{"ref": "evidence:evd_1", "excerpt": "what the paper says"}]},
    )
    (blocked,) = brief["blocking"]
    assert blocked["local_ref"] == "b" and blocked["text"] == "B"
    assert blocked["cites"] == {"citation_ids": ["evd_1"]}
    assert blocked["sources_the_reviewer_saw"] == [{"ref": "evidence:evd_1",
                                                    "excerpt": "what the paper says"}]
    assert blocked["review"] == "its sources do not state this"
    assert blocked["computed_from_it"] == ["d"]  # removing b would take d with it
    # The claims that stand are a label, a kind and a text: nothing to retype.
    assert brief["kept"] == [
        {"local_ref": "a", "kind": "numeric", "text": "A"},
        {"local_ref": "d", "kind": "comparison", "text": "D", "computed_from": ["a", "b"]},
    ]
    assert brief["limitations"] == ["evidence_scope_limited"]
    assert brief["answer_markdown"] == base["answer_markdown"]
