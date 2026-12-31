"""PubChem name lookup: names in, candidate structures out, nothing guessed.

The provider answers one question, "which records does PubChem hold under these
names?". It does not choose between them and it does not translate: a name that
PubChem does not know is reported as not found, never replaced by a neighbour
(report spec section 5.4: a report must not name a *similar* molecule).
"""
from __future__ import annotations

import httpx
import pytest
from toxagent.domain.errors import EvidenceUnavailable, ProviderRateLimited
from toxagent.platform.config import CompoundSettings
from toxagent.research.compound import CompoundNameResolver
from toxagent.research.providers.pubchem import PubChemCompoundProvider

pytestmark = pytest.mark.anyio

PROPS = {
    5975: {"CID": 5975, "MolecularFormula": "CN-", "MolecularWeight": "26.017", "SMILES": "[C-]#N",
           "ConnectivitySMILES": "[C-]#N", "InChIKey": "XFXPMWWXUTWYJX-UHFFFAOYSA-N", "Charge": -1,
           "HeavyAtomCount": 2, "Title": "Cyanide"},
    768: {"CID": 768, "MolecularFormula": "CHN", "MolecularWeight": "27.025", "SMILES": "C#N",
          "ConnectivitySMILES": "C#N", "InChIKey": "LELOWRISYMNNSU-UHFFFAOYSA-N", "Charge": 0,
          "HeavyAtomCount": 2, "Title": "Hydrogen Cyanide"},
    8929: {"CID": 8929, "MolecularFormula": "CNNa", "MolecularWeight": "49.007", "SMILES": "[C-]#N.[Na+]",
           "ConnectivitySMILES": "C(#N)[Na]", "InChIKey": "MNNHAPBLZZVQHP-UHFFFAOYSA-N", "Charge": 0,
           "HeavyAtomCount": 3, "Title": "Sodium cyanide"},
    2244: {"CID": 2244, "MolecularFormula": "C9H8O4", "MolecularWeight": "180.16",
           "SMILES": "CC(=O)OC1=CC=CC=C1C(=O)O", "ConnectivitySMILES": "CC(=O)OC1=CC=CC=C1C(=O)O",
           "InChIKey": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N", "Charge": 0, "HeavyAtomCount": 13,
           "Title": "Aspirin"},
}
CIDS = {"cyanide": [5975], "hydrogen cyanide": [768], "sodium cyanide": [8929], "aspirin": [2244],
        "glucose": [5793, 107526]}


def _provider(handler) -> PubChemCompoundProvider:
    return PubChemCompoundProvider(CompoundSettings(retry_attempts=1), transport=httpx.MockTransport(handler))


def _pubchem(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if "/compound/name/" in path:
        name = httpx.URL(str(request.url)).path.split("/compound/name/")[1].split("/cids")[0]
        from urllib.parse import unquote
        cids = CIDS.get(unquote(name).lower())
        if cids is None:
            return httpx.Response(404, json={"Fault": {"Code": "PUGREST.NotFound", "Message": "No CID found"}})
        return httpx.Response(200, json={"IdentifierList": {"CID": cids}})
    if "/compound/cid/" in path and path.endswith("/JSON"):
        wanted = [int(c) for c in path.split("/compound/cid/")[1].split("/")[0].split(",")]
        rows = [PROPS[c] for c in wanted if c in PROPS]
        return httpx.Response(200, json={"PropertyTable": {"Properties": rows}})
    return httpx.Response(500)


async def test_the_provider_satisfies_the_name_resolver_contract():
    provider = _provider(_pubchem)
    assert isinstance(provider, CompoundNameResolver)
    await provider.aclose()


async def test_a_name_gives_the_record_pubchem_holds_for_it():
    provider = _provider(_pubchem)
    lookup = await provider.find_by_name(["aspirin"])
    [candidate] = lookup.candidates
    assert candidate.cid == 2244 and candidate.name == "Aspirin"
    assert candidate.smiles == "CC(=O)OC1=CC=CC=C1C(=O)O"
    assert candidate.formula == "C9H8O4" and candidate.molecular_weight == 180.16
    assert candidate.matched_term == "aspirin"
    assert candidate.canonical_url == "https://pubchem.ncbi.nlm.nih.gov/compound/2244"
    assert candidate.caution_codes == ()
    assert lookup.not_found == () and lookup.truncated is False and lookup.provider == "pubchem"
    await provider.aclose()


async def test_several_terms_give_several_candidates_in_term_order_and_say_what_was_missing():
    provider = _provider(_pubchem)
    lookup = await provider.find_by_name(["cyanide", "hydrogen cyanide", "sodium cyanide", "xyanua"])
    assert [c.cid for c in lookup.candidates] == [5975, 768, 8929]
    assert [c.matched_term for c in lookup.candidates] == ["cyanide", "hydrogen cyanide", "sodium cyanide"]
    assert lookup.not_found == ("xyanua",)
    await provider.aclose()


async def test_a_record_found_under_two_names_is_listed_once():
    provider = _provider(_pubchem)
    lookup = await provider.find_by_name(["aspirin", "Aspirin"])
    assert [c.cid for c in lookup.candidates] == [2244]
    await provider.aclose()


async def test_ions_salts_and_tiny_molecules_carry_a_caution_not_a_verdict():
    provider = _provider(_pubchem)
    lookup = await provider.find_by_name(["cyanide", "sodium cyanide"])
    by_cid = {c.cid: c for c in lookup.candidates}
    assert by_cid[5975].caution_codes == ("charged", "very_small")
    assert by_cid[8929].caution_codes == ("multi_component", "very_small")
    await provider.aclose()


async def test_a_name_with_no_record_is_not_found_and_not_an_error():
    provider = _provider(_pubchem)
    lookup = await provider.find_by_name(["zzqqxx"])
    assert lookup.candidates == () and lookup.not_found == ("zzqqxx",)
    await provider.aclose()


async def test_a_name_that_matches_many_records_is_cut_and_says_so():
    def handler(request):
        if "/compound/name/" in request.url.path:
            return httpx.Response(200, json={"IdentifierList": {"CID": [1, 2, 3, 4, 5, 6, 7, 8]}})
        rows = [{"CID": c, "SMILES": "C" * c, "Title": f"n{c}", "HeavyAtomCount": c} for c in range(1, 9)]
        return httpx.Response(200, json={"PropertyTable": {"Properties": rows}})
    provider = _provider(handler)
    lookup = await provider.find_by_name(["carbon chain"], limit=3)
    assert len(lookup.candidates) == 3 and lookup.truncated is True
    await provider.aclose()


async def test_the_name_travels_as_one_encoded_path_segment():
    seen = []
    def handler(request):
        seen.append(str(request.url))
        return httpx.Response(404, json={})
    provider = _provider(handler)
    await provider.find_by_name(["2,4-dinitro phenol/../../x?y=1#z"])
    [url] = seen
    assert "/compound/name/2%2C4-dinitro%20phenol%2F..%2F..%2Fx%3Fy%3D1%23z/cids/JSON" in url
    await provider.aclose()


async def test_a_record_without_a_structure_is_not_offered():
    def handler(request):
        if "/compound/name/" in request.url.path:
            return httpx.Response(200, json={"IdentifierList": {"CID": [11, 12]}})
        return httpx.Response(200, json={"PropertyTable": {"Properties": [
            {"CID": 11, "Title": "has no structure"},
            {"CID": 12, "SMILES": "CCO", "Title": "Ethanol", "HeavyAtomCount": 3}]}})
    provider = _provider(handler)
    lookup = await provider.find_by_name(["mixture"])
    assert [c.cid for c in lookup.candidates] == [12]
    await provider.aclose()


async def test_a_row_for_a_record_nobody_asked_about_is_ignored():
    def handler(request):
        if "/compound/name/" in request.url.path:
            return httpx.Response(200, json={"IdentifierList": {"CID": [12]}})
        return httpx.Response(200, json={"PropertyTable": {"Properties": [
            {"CID": 999, "SMILES": "CCCC", "Title": "unrelated"},
            {"CID": 12, "SMILES": "CCO", "Title": "Ethanol", "HeavyAtomCount": 3}]}})
    provider = _provider(handler)
    lookup = await provider.find_by_name(["ethanol"])
    assert [c.cid for c in lookup.candidates] == [12]
    await provider.aclose()


async def test_a_missing_title_is_left_empty_not_filled_from_the_search_term():
    def handler(request):
        if "/compound/name/" in request.url.path:
            return httpx.Response(200, json={"IdentifierList": {"CID": [9055]}})
        return httpx.Response(200, json={"PropertyTable": {"Properties": [
            {"CID": 9055, "SMILES": "CCO", "MolecularFormula": "C2H6O", "HeavyAtomCount": 3}]}})
    provider = _provider(handler)
    [candidate] = (await provider.find_by_name(["rutin"])).candidates
    assert candidate.name is None and candidate.matched_term == "rutin"
    await provider.aclose()


async def test_an_outage_is_reported_as_unavailable_not_as_not_found():
    provider = _provider(lambda request: httpx.Response(503))
    with pytest.raises(EvidenceUnavailable):
        await provider.find_by_name(["aspirin"])
    await provider.aclose()


async def test_rate_limiting_is_reported_as_such():
    provider = _provider(lambda request: httpx.Response(429, headers={"retry-after": "2"}))
    with pytest.raises(ProviderRateLimited):
        await provider.find_by_name(["aspirin"])
    await provider.aclose()


async def test_a_non_json_answer_is_an_outage_not_an_empty_result():
    provider = _provider(lambda request: httpx.Response(200, text="<html>maintenance</html>",
                                                        headers={"content-type": "text/html"}))
    with pytest.raises(EvidenceUnavailable):
        await provider.find_by_name(["aspirin"])
    await provider.aclose()
