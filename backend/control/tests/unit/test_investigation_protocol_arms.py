"""#50: the four arms of protocol v2, and the fairness contract between them.

The completion condition: the four arms run from one case file under one
manifest, and the diff between two arm configs contains exactly the variable
under study. These tests hold the configs to that, and the runner's check to
refusing arms whose deployments differ in anything they must share.
"""
from __future__ import annotations

from dataclasses import replace

from evals.investigation.systems import (
    PROTOCOL_V2_DIR,
    SYSTEMS,
    arm_config,
    fairness_problems,
    product_mismatch,
    protocol_arms,
)


def _clone():
    """A second agent arm for the fairness checks, which compare two."""
    return replace(SYSTEMS["D2_investigator"], system_id="D2_clone")


def _arm(letter: str) -> dict:
    return arm_config(PROTOCOL_V2_DIR / f"{letter}.json")






def test_the_agent_arms_share_the_gates_the_budget_and_the_sources():
    for letter in "D":
        arm = _arm(letter)
        flags = arm["required_flags"]
        assert flags["activity_replay_v1"] and flags["subject_binding_v1"]
        assert arm["budget_preset"] == "investigator-pilot-v2"
        assert arm["required_product"] == {"contracts.release_policy": "strict-reviewed-v1"}
        assert {"runtime.model_id", "budget", "contracts"} <= set(arm["same_across_arms"])
        assert "budget" in arm["mandatory_pins"]


def test_the_v2_arms_are_registered_beside_the_historical_ones():
    v2 = protocol_arms()
    assert set(v2) == {"A2_template", "D2_investigator"}
    assert set(v2) <= set(SYSTEMS)
    assert SYSTEMS["A2_template"].adapter == "template_v2"


def _product(model: str = "gpt-x", preset: str = "investigator-pilot-v2", *,
             deadline_s: int = 360, max_tool_calls: int = 20, **flags) -> dict:
    return {
        "runtime": {"provider_id": "openai", "model_id": model},
        "intents": {"decision_support": {"budget": {
            "preset": preset, "deadline_s": deadline_s, "max_tool_calls": max_tool_calls}}},
        "contracts": {"release_policy": "strict-reviewed-v1", "release_policy_sha256": "p",
                      "run_subject_binding": "run-subject-binding-v1"},
        "providers": {"research_provider": "snapshot", "activity_replay": {"sha256": "abc"}},
        "hashes": {"static_policy_text": "h"},
        "flags": {name: {"enabled": value} for name, value in flags.items()},
    }


def test_arms_on_different_backbones_are_refused():
    specs = [_clone(), SYSTEMS["D2_investigator"]]
    same = {s.system_id: _product() for s in specs}
    assert fairness_problems(specs, same) == []
    different = {"D2_clone": _product(model="gpt-x"),
                 "D2_investigator": _product(model="gpt-y")}
    (problem,) = fairness_problems(specs, different)
    assert "runtime.model_id" in problem


def test_a_deployment_on_another_budget_is_not_the_arm():
    spec = SYSTEMS["D2_investigator"]
    flags = dict(spec.required_flags)
    assert product_mismatch(spec, {**_product(**flags),
                                   "scientific_skills": {"mode": "dynamic"}}) == []
    problems = product_mismatch(spec, {**_product(preset=None, **flags),
                                       "scientific_skills": {"mode": "dynamic"}})
    assert problems == ["budget preset is None, the arm needs investigator-pilot-v2"]


def test_an_arm_under_another_release_policy_is_not_the_arm():
    spec = _clone()
    product = {**_product(**dict(spec.required_flags)), "scientific_skills": {"mode": "dynamic"}}
    assert product_mismatch(spec, product) == []
    product["contracts"] = {**product["contracts"], "release_policy": "legacy"}
    assert product_mismatch(spec, product) == [
        "contracts.release_policy is 'legacy', the arm needs 'strict-reviewed-v1'"]


def test_one_preset_label_with_different_limits_is_two_budgets():
    """The probe the master plan quotes: B at 360 s / 20 calls and D at
    900 s / 50 calls, both labelled with the same preset, were comparable."""
    specs = [_clone(), SYSTEMS["D2_investigator"]]
    products = {"D2_clone": _product(),
                "D2_investigator": _product(deadline_s=900, max_tool_calls=50)}
    (problem,) = fairness_problems(specs, products)
    assert "budget differs across arms" in problem


def test_a_pin_no_arm_reports_is_missing_not_agreed():
    specs = [_clone(), SYSTEMS["D2_investigator"]]
    products = {s.system_id: _product() for s in specs}
    for product in products.values():
        product["providers"]["activity_replay"] = None
    (problem,) = fairness_problems(specs, products)
    assert "mandatory pin providers.activity_replay" in problem


def test_a_flag_that_differs_and_is_not_a_treatment_is_refused():
    specs = [_clone(), SYSTEMS["D2_investigator"]]
    products = {"D2_clone": _product(router_v2=True),
                "D2_investigator": _product(router_v2=False)}
    (problem,) = fairness_problems(specs, products)
    assert "flag router_v2 differs" in problem


def test_an_arm_that_reaches_a_live_activity_lookup_is_refused_beside_one_that_does_not():
    """2026-10-29: ChEMBL has no frozen form, so an arm that has it is not on
    the protocol's frozen inputs."""
    specs = [_clone(), SYSTEMS["D2_investigator"]]
    live = _product()
    live["providers"]["activity_lookup"] = "chembl"
    problems = fairness_problems(specs, {"D2_investigator": _product(),
                                         "D2_clone": live})
    assert any("providers.activity_lookup" in p for p in problems), problems
