"""A name goes in, candidate structures come out, and a person chooses (live, 2026-12-30).

"thế phân tích xyanua phát" was told to provide a SMILES. The product now looks the
name up on PubChem, but never chooses for the person: it returns every record it
holds under the name and the person picks one into the ordinary analysis.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pytest
from toxagent.domain.errors import EvidenceUnavailable
from toxagent.platform.config import CompoundSettings
from toxagent.research.compound import CompoundCandidate, NameLookup

from tests.support.api import AUTH, api_client, settings
from tests.support.predictor import StubPredictor

pytestmark = pytest.mark.anyio

NOW = datetime(2026, 12, 30, 9, 0, tzinfo=timezone.utc)
RECORDS = {
    "cyanide": (5975, "Cyanide", "[C-]#N", "CN-", -1, 2),
    "hydrogen cyanide": (768, "Hydrogen Cyanide", "C#N", "CHN", 0, 2),
    "sodium cyanide": (8929, "Sodium cyanide", "[C-]#N.[Na+]", "CNNa", 0, 3),
    "aspirin": (2244, "Aspirin", "CC(=O)OC1=CC=CC=C1C(=O)O", "C9H8O4", 0, 13),
}


class _Names:
    name = "stub"

    def __init__(self, fail=None):
        self.calls: list[tuple[str, ...]] = []
        self.fail = fail

    async def resolve(self, *, canonical_smiles):  # pragma: no cover - unused here
        raise AssertionError("the name lookup must not go through structure resolution")

    async def find_by_name(self, terms, *, limit=6):
        self.calls.append(tuple(terms))
        if self.fail:
            raise self.fail
        found = []
        for term in terms:
            if term in RECORDS:
                cid, title, smiles, formula, charge, heavy = RECORDS[term]
                found.append(CompoundCandidate(
                    cid=cid, name=title, matched_term=term, smiles=smiles, formula=formula,
                    molecular_weight=26.0, inchikey="K" * 14 + "-" + "A" * 10 + "-N", charge=charge,
                    heavy_atoms=heavy, canonical_url=f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}",
                ))
        return NameLookup(provider="pubchem", terms=tuple(terms), candidates=tuple(found),
                          not_found=tuple(t for t in terms if t not in RECORDS), retrieved_at=NOW)


async def _post(client, name, **extra):
    return await client.post("/v1/compounds/resolve-name", json={"name": name, **extra}, headers=AUTH)


async def test_a_vietnamese_name_gives_every_candidate_it_may_mean(db):
    names = _Names()
    async with api_client(db, StubPredictor(), compound_provider=names) as client:
        response = await _post(client, "xyanua")
        assert response.status_code == 200, response.text
        body = response.json()
    assert body["status"] == "found" and body["query"] == "xyanua"
    assert body["terms"] == ["cyanide", "hydrogen cyanide", "sodium cyanide", "potassium cyanide"]
    assert [c["cid"] for c in body["candidates"]] == [5975, 768, 8929]
    assert body["not_found"] == ["potassium cyanide"] and body["truncated"] is False
    first = body["candidates"][0]
    assert first["smiles"] == "[C-]#N" and first["name"] == "Cyanide" and first["formula"] == "CN-"
    assert first["matched_term"] == "cyanide" and first["caution_codes"] == ["charged", "very_small"]
    assert first["canonical_url"] == "https://pubchem.ncbi.nlm.nih.gov/compound/5975"
    assert body["candidates"][2]["caution_codes"] == ["multi_component", "very_small"]
    assert body["source"] == {"provider": "pubchem", "retrieved_at": "2026-12-30T09:00:00+00:00"}
    assert names.calls == [("cyanide", "hydrogen cyanide", "sodium cyanide", "potassium cyanide")]


async def test_an_ordinary_name_is_looked_up_as_typed(db):
    names = _Names()
    async with api_client(db, StubPredictor(), compound_provider=names) as client:
        body = (await _post(client, " aspirin ")).json()
    assert body["query"] == "aspirin" and names.calls == [("aspirin",)]
    assert body["candidates"][0]["caution_codes"] == []


async def test_a_name_nobody_holds_is_not_found_not_an_error(db):
    async with api_client(db, StubPredictor(), compound_provider=_Names()) as client:
        response = await _post(client, "zzqqxx")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "not_found" and body["candidates"] == [] and body["not_found"] == ["zzqqxx"]


async def test_an_outage_says_so_and_does_not_pretend_nothing_exists(db):
    async with api_client(db, StubPredictor(), compound_provider=_Names(EvidenceUnavailable("down"))) as client:
        response = await _post(client, "aspirin")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "unavailable" and body["candidates"] == [] and body["source"] is None


@pytest.mark.parametrize("text", ["CC(=O)Oc1ccccc1C(=O)O", "BSYNRYMUTXBXSQ-UHFFFAOYSA-N", "a", "x" * 150, "bad?name"])
async def test_what_is_not_a_name_is_refused_before_anything_is_sent(db, text):
    names = _Names()
    async with api_client(db, StubPredictor(), compound_provider=names) as client:
        response = await _post(client, text)
    assert response.status_code == 400, response.text
    assert response.json()["error"]["code"] == "invalid_request"
    assert names.calls == []


async def test_an_unknown_field_is_refused(db):
    async with api_client(db, StubPredictor(), compound_provider=_Names()) as client:
        assert (await _post(client, "aspirin", smiles="CCO")).status_code == 400


async def test_it_needs_a_signed_in_user(db):
    names = _Names()
    async with api_client(db, StubPredictor(), compound_provider=names) as client:
        response = await client.post("/v1/compounds/resolve-name", json={"name": "aspirin"})
    assert response.status_code == 401
    assert names.calls == []


async def test_a_deployment_without_a_compound_provider_says_it_is_unavailable(db):
    config = settings(compound=CompoundSettings(provider=""))
    async with api_client(db, StubPredictor(), config=config) as client:
        response = await _post(client, "aspirin")
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "capability_unavailable"


async def test_a_request_naming_a_substance_carries_the_name_to_the_card(db):
    """The router hands the name on; the lookup itself happens only when the person asks."""
    names = _Names()
    async with api_client(db, StubPredictor(), compound_provider=names) as client:
        session = await client.post("/v1/sessions", json={"preferred_language": "vi"}, headers=AUTH)
        session_id = session.json()["session_id"]
        accepted = await client.post(
            f"/v1/sessions/{session_id}/messages",
            json={"content": [{"type": "text", "text": "thế phân tích xyanua phát"}]}, headers=AUTH,
        )
        body = accepted.json()
        stored = (await client.get(f"/v1/sessions/{session_id}/messages", headers=AUTH)).json()["messages"]
    assert body["clarification"]["code"] == "molecule_missing"
    assert body["clarification"]["name_hint"] == "xyanua"
    card = next(p["content"] for m in stored if m["role"] == "assistant" for p in m["parts"] if p["type"] == "text")
    assert card["name_hint"] == "xyanua"
    assert names.calls == [], "nothing may be sent to PubChem until the person asks"
