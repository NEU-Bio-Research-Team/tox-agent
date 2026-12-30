"""Contract tests for the v1 API.

These run against the real registry and the real ChemBERTa artifact, so they
also pin the semantics — not just the shape — of what the service returns.
"""
import json
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from toxpred.api.app import create_app  # noqa: E402
from toxpred.settings import Settings  # noqa: E402

from ..conftest import MODELS_ROOT  # noqa: E402

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
ARTIFACT_HERG_THRESHOLD = 0.4133453071117401
#: ClinTox has a served model only where the SMILESGNN v2 artifacts are provisioned.
SERVES_CLINTOX = (MODELS_ROOT / "smilesgnn_v2").is_dir()
SERVED = {"herg", "tox21"} | ({"clintox"} if SERVES_CLINTOX else set())


@pytest.fixture(scope="module")
def client():
    try:
        with TestClient(create_app(Settings.from_env())) as c:
            yield c
    except Exception as exc:  # artifact or torch unavailable in this environment
        pytest.skip(f"cannot start the app: {exc}")


# --- health and inventory --------------------------------------------------

def test_liveness_says_nothing_about_models(client):
    body = client.get("/health/live").json()
    assert body == {"status": "alive"}


def test_readiness_reports_served_endpoints(client):
    body = client.get("/health/ready").json()
    assert body["ready"] is True
    assert set(body["served_endpoints"]) == SERVED


def test_models_inventory_lists_the_blocked_model_with_its_reason(client):
    body = client.get("/v1/models").json()
    by_id = {m["model_id"]: m for m in body["models"]}
    assert by_id["herg-tox21-chemberta-v1"]["loaded"] is True
    clintox = by_id["clintox-smilesgnn-v1"]
    assert clintox["loaded"] is False
    assert clintox["required"] is False
    assert "tokenizer.pkl" in clintox["blocked_reason"]


# --- prediction ------------------------------------------------------------

def test_prediction_shape_and_provenance(client):
    body = client.post("/v1/predictions", json={"smiles": ASPIRIN}).json()
    assert body["canonical_smiles"] == ASPIRIN
    assert set(body["predictions"]) == SERVED

    herg = body["predictions"]["herg"]
    assert 0.0 <= herg["probability_blocker"] <= 1.0
    assert herg["threshold"] == pytest.approx(ARTIFACT_HERG_THRESHOLD)
    assert herg["threshold_source"] == "artifact"
    assert herg["label"] in {"blocker", "non_blocker"}

    tox21 = body["predictions"]["tox21"]
    assert tox21["task_order_version"] == "tox21-12task-v1"
    assert len(tox21["assays"]) == 12

    prov = body["provenance"]
    for field in ("request_id", "predictor_version", "policy_version", "artifacts"):
        assert field in prov
    artifact = prov["artifacts"][0]
    assert len(artifact["weights_sha256"]) == 64


def test_response_never_carries_a_clinical_field_for_herg(client):
    # hERG's answer, asked for alone: ClinTox, when served, is a different endpoint and says "clinical".
    payload = json.dumps(
        client.post("/v1/predictions", json={"smiles": ASPIRIN, "endpoints": ["herg"]}).json())
    assert "clinical" not in payload
    assert "p_toxic" not in payload


def test_no_aggregate_verdict(client):
    payload = json.dumps(client.post("/v1/predictions", json={"smiles": ASPIRIN}).json())
    for banned in ("final_verdict", "assay_hits", "mechanistic_alert"):
        assert banned not in payload


def test_endpoint_selection_is_honoured(client):
    body = client.post("/v1/predictions", json={"smiles": ASPIRIN, "endpoints": ["herg"]}).json()
    assert set(body["predictions"]) == {"herg"}


def test_unserved_endpoint_is_503_not_a_substitute(tmp_path, monkeypatch):
    """A deployment with no ClinTox model must refuse ClinTox, not answer it with another endpoint's
    model. Built from a manifest that lists only the ChemBERTa release, so it holds wherever the
    SMILESGNN v2 artifacts are or are not provisioned."""
    registry = Path(__file__).resolve().parents[2] / "registry"
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(
        f"schema_version: 1\nmodels_root: {MODELS_ROOT}\nincludes:\n"
        f"  - {registry / 'models' / 'herg-tox21-chemberta-v1.yaml'}\n")
    monkeypatch.setenv("TOXPRED_MANIFEST", str(manifest))
    try:
        with TestClient(create_app(Settings.from_env())) as only_chemberta:
            res = only_chemberta.post(
                "/v1/predictions", json={"smiles": ASPIRIN, "endpoints": ["clintox"]})
    except Exception as exc:  # artifact or torch unavailable in this environment
        pytest.skip(f"cannot start the app: {exc}")
    assert res.status_code == 503
    assert res.json()["error"] == "model_not_ready"


# --- request validation ----------------------------------------------------

def test_unknown_request_field_is_rejected(client):
    """The legacy API silently dropped clinical_threshold. This one does not."""
    res = client.post("/v1/predictions", json={"smiles": ASPIRIN, "clinical_threshold": 0.3})
    assert res.status_code == 422


def test_invalid_smiles_is_a_typed_400_not_a_zero_probability(client):
    res = client.post("/v1/predictions", json={"smiles": "not_a_smiles"})
    assert res.status_code == 400
    body = res.json()
    assert body["error"] == "invalid_smiles"
    assert "predictions" not in body


def test_empty_smiles_is_rejected(client):
    assert client.post("/v1/predictions", json={"smiles": ""}).status_code == 422


def test_threshold_override_is_labelled(client):
    body = client.post(
        "/v1/predictions",
        json={"smiles": ASPIRIN, "endpoints": ["herg"],
              "threshold_overrides": {"herg": 0.2}},
    ).json()
    herg = body["predictions"]["herg"]
    assert herg["threshold"] == pytest.approx(0.2)
    assert herg["threshold_source"] == "request_override"


def test_unknown_tox21_task_override_is_rejected(client):
    res = client.post(
        "/v1/predictions",
        json={"smiles": ASPIRIN, "threshold_overrides": {"tox21": {"NOT-A-TASK": 0.5}}},
    )
    assert res.status_code == 422


# --- batch -----------------------------------------------------------------

def test_batch_preserves_order_and_reports_per_item_errors(client):
    body = client.post(
        "/v1/predictions:batch",
        json={"smiles": ["CCO", "not_a_smiles", ASPIRIN], "endpoints": ["herg"]},
    ).json()
    assert body["count"] == 3
    assert [r["input_smiles"] for r in body["results"]] == ["CCO", ASPIRIN]
    assert len(body["errors"]) == 1
    assert body["errors"][0]["index"] == 1
    assert body["errors"][0]["error"] == "invalid_smiles"


def test_batch_matches_single_prediction(client):
    single = client.post(
        "/v1/predictions", json={"smiles": ASPIRIN, "endpoints": ["herg"]}
    ).json()["predictions"]["herg"]["probability_blocker"]
    batch = client.post(
        "/v1/predictions:batch", json={"smiles": [ASPIRIN], "endpoints": ["herg"]}
    ).json()["results"][0]["predictions"]["herg"]["probability_blocker"]
    assert single == pytest.approx(batch, abs=1e-9)


# --- attribution -----------------------------------------------------------

def test_attribution_returns_numbers_not_an_image(client):
    body = client.post(
        "/v1/attributions", json={"smiles": ASPIRIN, "endpoint": "herg"}
    ).json()
    assert body["status"] == "completed"
    assert body["metadata"]["method"] == "integrated_gradients_v1"
    assert body["metadata"]["deterministic"] is True
    assert body["tokens"] and "importance" in body["tokens"][0]
    assert "heatmap_base64" not in json.dumps(body)


def test_the_previous_attribution_method_is_still_available_by_name(client):
    body = client.post(
        "/v1/attributions",
        json={"smiles": ASPIRIN, "endpoint": "herg", "method": "grad_x_input"},
    ).json()
    assert body["status"] == "completed"
    assert body["metadata"]["method"] == "grad_x_input_v2"


def test_tox21_attribution_requires_a_task(client):
    res = client.post("/v1/attributions", json={"smiles": ASPIRIN, "endpoint": "tox21"})
    assert res.status_code == 400
    assert "requires a task" in res.json()["message"]


def test_tox21_attribution_with_a_task_works(client):
    body = client.post(
        "/v1/attributions",
        json={"smiles": ASPIRIN, "endpoint": "tox21", "task": "NR-ER"},
    ).json()
    assert body["status"] == "completed"
    assert body["task"] == "NR-ER"


def test_attribution_probability_matches_the_prediction(client):
    predicted = client.post(
        "/v1/predictions", json={"smiles": ASPIRIN, "endpoints": ["herg"]}
    ).json()["predictions"]["herg"]["probability_blocker"]
    attributed = client.post(
        "/v1/attributions", json={"smiles": ASPIRIN, "endpoint": "herg"}
    ).json()["probability"]
    assert predicted == pytest.approx(attributed, abs=1e-6)


# --- OpenAPI ---------------------------------------------------------------

def test_openapi_exposes_only_the_prediction_surface(client):
    paths = set(client.get("/openapi.json").json()["paths"])
    assert paths == {
        "/health/live", "/health/ready", "/v1/models",
        "/v1/predictions", "/v1/predictions:batch", "/v1/attributions",
        # A neutral structure drawing. Model-free, so it is not an inference
        # route, but it is RDKit's job and RDKit lives here (REP-02).
        "/v1/explanations", "/v1/depictions",
    }


def test_openapi_carries_no_agent_or_chat_schema(client):
    spec = json.dumps(client.get("/openapi.json").json()).lower()
    for banned in ("agent", "chat", "report_state", "adk", "session_id"):
        assert banned not in spec, f"{banned!r} leaked into the OpenAPI document"


# --- depiction -------------------------------------------------------------

def test_a_depiction_is_neutral_svg_with_no_attribution_colours(client):
    """REP-02: the structure figure states identity, not model behaviour.

    Reusing the explanation heat map here would invite a reader to take the
    colours as a property of the compound rather than of one model on one
    endpoint, so this drawing carries neither of the signed palette's hues.
    """
    from toxpred.application.depiction import (
        NEGATIVE_COLOR,
        POSITIVE_COLOR,
        STRUCTURE_RENDERER_VERSION,
    )

    body = client.post("/v1/depictions", json={"smiles": ASPIRIN}).json()
    svg = body["depiction_svg"]
    assert svg.startswith("<svg")
    assert 'xmlns="http://www.w3.org/2000/svg"' in svg
    assert POSITIVE_COLOR not in svg.upper() and NEGATIVE_COLOR not in svg.upper()
    assert body["depiction"]["renderer_version"] == STRUCTURE_RENDERER_VERSION
    assert body["depiction"]["atom_numbering"] == "false"


def test_atom_numbering_is_opt_in(client):
    plain = client.post("/v1/depictions", json={"smiles": ASPIRIN}).json()
    numbered = client.post(
        "/v1/depictions", json={"smiles": ASPIRIN, "atom_numbering": True}
    ).json()
    assert numbered["depiction"]["atom_numbering"] == "true"
    # The indices belong to a contributor table; the identity figure only
    # carries them when someone asks, so the two drawings must differ.
    assert numbered["depiction_svg"] != plain["depiction_svg"]


def test_an_undepictable_smiles_is_a_typed_error_not_a_blank_image(client):
    response = client.post("/v1/depictions", json={"smiles": "not-a-molecule"})
    assert response.status_code in (400, 422)
    assert "depiction_svg" not in response.json()


@pytest.mark.skipif(not SERVES_CLINTOX, reason="the SMILESGNN v2 artifacts are not provisioned")
def test_a_model_with_no_explainer_is_a_409_with_its_own_code_not_a_503(client):
    """Retrying a model that has no explainer can never help, so it must not read as "not ready"."""
    res = client.post(
        "/v1/attributions",
        json={"smiles": ASPIRIN, "endpoint": "herg", "model_id": "smilesgnn-v2-herg-c8-gp2"},
    )
    assert res.status_code == 409
    assert res.json()["error"] == "attribution_not_supported"
