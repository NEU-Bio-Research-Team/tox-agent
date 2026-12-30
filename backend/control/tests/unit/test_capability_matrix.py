"""The checked-in capability matrix matches the code (RETHINK §6 P0).

When this fails, what a default deployment can do changed — a model admitted or
blocked, a flag added, a tool moved between profiles, an instruction file
grown. Regenerate with ``python -m evals.capability_matrix --write`` and review
the diff: it is the capability change, stated once.
"""
from __future__ import annotations

from evals.capability_matrix import (
    JSON_PATH,
    MARKDOWN_PATH,
    build_matrix,
    render_json,
    render_markdown,
)
from toxagent.platform import flags as rollout
from toxagent.tools.registry import FLAG_GATED_TOOLS, PROFILES


def test_the_checked_in_matrix_is_current():
    matrix = build_matrix()
    assert JSON_PATH.read_text() == render_json(matrix), (
        "docs/reference/capability-matrix.json is stale; run `python -m evals.capability_matrix --write`"
    )
    assert MARKDOWN_PATH.read_text() == render_markdown(matrix), (
        "docs/reference/capability-matrix.md is stale; run `python -m evals.capability_matrix --write`"
    )


def test_a_blocked_model_says_why_and_serves_nothing():
    matrix = build_matrix()
    for model in matrix["predictor_models"]:
        if model["status"] == "blocked":
            assert model["blocked_reason"]
            for endpoint in model["endpoints"]:
                entry = matrix["endpoints"][endpoint]
                assert entry["status"] == "blocked" or entry["model_id"] != model["model_id"]


def test_the_served_hERG_model_is_chemberta_not_a_gnn():
    """RETHINK §2: GNN/GNNExplainer is research history, not the served capability."""
    endpoints = build_matrix()["endpoints"]
    assert endpoints["herg"] == {"status": "served", "model_id": "herg-tox21-chemberta-v1"}
    assert endpoints["tox21"] == {"status": "served", "model_id": "herg-tox21-chemberta-v1"}


def test_clintox_is_served_by_the_smilesgnn_v2_network_and_the_v1_checkpoint_stays_blocked():
    """ClinTox had no served model: the v1 checkpoint needs a tokenizer nobody can identify. The v2
    release (ADR 0019) is a complete one, with its own calibration; v1 is not resurrected by it."""
    matrix = build_matrix()
    assert matrix["endpoints"]["clintox"] == {
        "status": "served", "model_id": "smilesgnn-v2-clintox-p1d-comp-aug"}
    models = {m["model_id"]: m for m in matrix["predictor_models"]}
    assert models["clintox-smilesgnn-v1"]["status"] == "blocked"
    assert models["clintox-smilesgnn-v1"]["blocked_reason"]


def test_every_flag_gated_tool_names_a_real_flag_and_a_real_profile():
    names = {flag.name for flag in rollout.FLAGS}
    for tool, flag_name in FLAG_GATED_TOOLS.items():
        assert flag_name in names, (tool, flag_name)
        assert any(tool in tools for tools in PROFILES.values()), tool


def test_a_flag_gated_tool_is_never_reported_as_a_default_capability():
    for profile in build_matrix()["tool_profiles"].values():
        assert not set(profile["default"]) & set(FLAG_GATED_TOOLS)
