"""Opening the original of a figure through the API (M3, U45)."""
from __future__ import annotations

import pytest

from tests.support.api import AUTH, api_client
from tests.support.predictor import StubPredictor

pytestmark = pytest.mark.anyio


async def test_the_packs_say_what_they_are_and_that_none_is_approved_yet(db):
    async with api_client(db, StubPredictor()) as client:
        body = (await client.get("/v1/knowledge/packs", headers=AUTH)).json()
    packs = {p["pack_id"]: p for p in body["packs"]}
    # A deployment serves the pilot library: nothing written for tests (PR I of the K1-K5 plan).
    assert {"K1R", "K2", "K3", "K4", "K5"} <= set(packs) and "K1" not in packs
    assert all(packs[k]["approval"]["status"] != "approved" for k in ("K1R", "K2", "K3", "K4"))
    assert packs["K1R"]["origin"] == "curated"
    assert packs["K4"]["assets"] == 17          # the five figures that exist only to be refused are not served
    assert all(p["origin"] != "fixture" for p in packs.values())


async def test_in_test_mode_the_fixtures_are_served_and_say_what_they_are(db, monkeypatch):
    monkeypatch.setenv("TOXAGENT_KNOWLEDGE_MODE", "test")
    async with api_client(db, StubPredictor()) as client:
        packs = {p["pack_id"]: p for p in (await client.get("/v1/knowledge/packs", headers=AUTH)).json()["packs"]}
    assert packs["K1"]["origin"] == "fixture" and packs["K4"]["assets"] == 22


async def test_a_figure_that_exists_only_to_be_refused_is_neither_listed_nor_served_in_pilot_mode(db):
    async with api_client(db, StubPredictor()) as client:
        listed = (await client.get("/v1/knowledge/assets", headers=AUTH, params={
            "source_ref": "fixture-refusals"})).json()["assets"]
        served = await client.get("/v1/knowledge/assets/K4:fixture-denied/file", headers=AUTH)
    assert listed == [] and served.status_code == 404


async def test_a_figure_is_found_by_its_source_and_its_own_label(db):
    async with api_client(db, StubPredictor()) as client:
        found = (await client.get("/v1/knowledge/assets", headers=AUTH, params={
            "pmid": "26811972", "label": "Figure 4"})).json()["assets"]
    (figure,) = found
    assert figure["label"] == "Figure 4" and "AUC-ROC" in figure["caption"]
    assert figure["display"]["mode"] == "link_only"
    assert figure["source"]["doi"] == "10.1038/ncomms10425"
    assert figure["pack"]["approved"] is False


async def test_a_figure_the_product_holds_and_may_show_is_served_and_nothing_else_is(db):
    async with api_client(db, StubPredictor()) as client:
        shown = await client.get("/v1/knowledge/assets/K4:commons-caffeine/file", headers=AUTH)
        linked = await client.get("/v1/knowledge/assets/K4:PMID26811972:f1/file", headers=AUTH)
        refused = await client.get("/v1/knowledge/assets/K4:fixture-denied/file", headers=AUTH)
        missing = await client.get("/v1/knowledge/assets/K4:nope/file", headers=AUTH)
    assert shown.status_code == 200 and shown.headers["content-type"] == "image/png"
    assert shown.content[:8] == b"\x89PNG\r\n\x1a\n"
    # A figure the product does not hold, one the rights refuse and one that does not
    # exist are the same answer: there is no figure to serve.
    assert linked.status_code == refused.status_code == missing.status_code == 404


async def test_the_export_view_refuses_what_the_project_view_allows(db, monkeypatch):
    monkeypatch.setenv("TOXAGENT_KNOWLEDGE_MODE", "test")        # the figure that proves it is a fixture
    async with api_client(db, StubPredictor()) as client:
        project = (await client.get("/v1/knowledge/assets", headers=AUTH, params={
            "source_ref": "fixture-refusals", "label": "Figure (project-only)"})).json()["assets"][0]
        export = (await client.get("/v1/knowledge/assets", headers=AUTH, params={
            "source_ref": "fixture-refusals", "label": "Figure (project-only)",
            "purpose": "export"})).json()["assets"][0]
    assert "not re-exported" in export["display"]["reason"]
    assert "not re-exported" not in project["display"]["reason"]
