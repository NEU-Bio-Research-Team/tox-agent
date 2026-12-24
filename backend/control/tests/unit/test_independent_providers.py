"""ChEMBL and openFDA providers, against payloads shaped like the real services'.

The fixtures below are trimmed from live responses taken on 2026-12-24 (sotalol's
four hERG rows in ChEMBL, a November-2026 label's cardiac section, a 2024
complete response letter). The assertions are about what each provider refuses
to claim, not only what it parses.
"""
from __future__ import annotations

import json

import httpx
import pytest
from toxagent.domain.errors import EvidenceUnavailable
from toxagent.platform.config import IndependentEvidenceSettings
from toxagent.research.providers.chembl import ChemblProvider
from toxagent.research.providers.openfda import OpenFdaProvider, passages

pytestmark = pytest.mark.anyio

SETTINGS = IndependentEvidenceSettings(retry_attempts=1)

SOTALOL = {"molecule_chembl_id": "CHEMBL471", "pref_name": "SOTALOL",
           "molecule_hierarchy": {"parent_chembl_id": "CHEMBL471"},
           "molecule_structures": {"standard_inchi_key": "ZBMZVLHSJCTVON-UHFFFAOYSA-N"}}


def row(activity_id, **over):
    base = {"activity_id": activity_id, "molecule_chembl_id": "CHEMBL471",
            "parent_molecule_chembl_id": "CHEMBL471", "target_chembl_id": "CHEMBL240",
            "standard_type": "IC50", "standard_value": "2300.0", "standard_units": "nM",
            "standard_relation": "=", "assay_type": "F", "assay_chembl_id": "CHEMBL1",
            "assay_description": "Inhibition of human ERG expressed in HEK293 cells by patch clamp",
            "document_chembl_id": "CHEMBL2", "document_year": 2011,
            "potential_duplicate": 0, "data_validity_comment": None}
    return {**base, **over}


def serve(handler):
    return httpx.MockTransport(handler)


async def test_the_molecule_is_found_by_the_whole_inchikey_and_a_miss_is_none():
    seen = []

    def handler(request):
        seen.append(request.url.path)
        if "ZBMZVLHSJCTVON-UHFFFAOYSA-N" in request.url.path:
            return httpx.Response(200, json=SOTALOL)
        return httpx.Response(404)

    provider = ChemblProvider(SETTINGS, transport=serve(handler))
    found = await provider.molecule_by_inchikey("ZBMZVLHSJCTVON-UHFFFAOYSA-N")
    assert found.chembl_id == "CHEMBL471" and found.parent_id == "CHEMBL471"
    assert seen == ["/chembl/api/data/molecule/ZBMZVLHSJCTVON-UHFFFAOYSA-N.json"]
    assert await provider.molecule_by_inchikey("AAAAAAAAAAAAAA-BBBBBBBBBB-C") is None


async def test_a_server_error_is_unavailable_never_an_empty_answer():
    provider = ChemblProvider(SETTINGS, transport=serve(lambda r: httpx.Response(500)))
    with pytest.raises(EvidenceUnavailable):
        await provider.molecule_by_inchikey("ZBMZVLHSJCTVON-UHFFFAOYSA-N")


async def test_neighbours_are_one_per_parent_and_a_stereoisomer_keeps_its_own_parent():
    body = {"molecules": [
        {"molecule_chembl_id": "CHEMBL1700", "similarity": "100",
         "molecule_hierarchy": {"parent_chembl_id": "CHEMBL471"}},   # the HCl salt: same parent
        {"molecule_chembl_id": "CHEMBL471", "similarity": "100",
         "molecule_hierarchy": {"parent_chembl_id": "CHEMBL471"}},
        {"molecule_chembl_id": "CHEMBL252312", "similarity": "100", "pref_name": "DEXSOTALOL",
         "molecule_hierarchy": {"parent_chembl_id": "CHEMBL252312"}},   # an enantiomer
        {"molecule_chembl_id": "CHEMBL9", "similarity": "81.5",
         "molecule_hierarchy": {"parent_chembl_id": "CHEMBL9"}},
    ]}
    provider = ChemblProvider(SETTINGS, transport=serve(lambda r: httpx.Response(200, json=body)))
    found = await provider.neighbours(smiles="CC(C)NCC(O)c1ccc(NS(C)(=O)=O)cc1", cutoff_percent=70)
    assert [n.molecule.parent_id for n in found] == ["CHEMBL252312", "CHEMBL471", "CHEMBL9"]
    assert found[-1].similarity == pytest.approx(0.815)


async def test_the_smiles_is_url_encoded_into_the_path():
    seen = []

    def handler(request):
        seen.append(str(request.url))
        return httpx.Response(200, json={"molecules": []})

    provider = ChemblProvider(SETTINGS, transport=serve(handler))
    await provider.neighbours(smiles="CC(=O)O#N", cutoff_percent=70)
    assert "/similarity/CC%28%3DO%29O%23N/70.json" in seen[0]


async def test_activity_rows_become_hits_in_chembls_own_field_names():
    provider = ChemblProvider(SETTINGS, transport=serve(
        lambda r: httpx.Response(200, json={"activities": [row(1)], "page_meta": {"total_count": 1}})))
    lookup = await provider.herg_activities(parent_ids=["CHEMBL471"], same_parent="CHEMBL471",
                                            names={"CHEMBL471": "SOTALOL"})
    hit = lookup.hits[0]
    assert hit.normalized_facts["standard_value"] == "2300.0"
    assert hit.normalized_facts["standard_units"] == "nM"
    assert hit.normalized_facts["molecule_match"] == "same"
    assert hit.canonical_url.startswith("https://www.ebi.ac.uk/")


async def test_a_row_the_database_distrusts_is_an_exclusion_with_its_reason():
    rows = [row(1, potential_duplicate=1),
            row(2, data_validity_comment="Potential transcription error"), row(3)]
    provider = ChemblProvider(SETTINGS, transport=serve(
        lambda r: httpx.Response(200, json={"activities": rows, "page_meta": {"total_count": 3}})))
    lookup = await provider.herg_activities(parent_ids=["CHEMBL471"], same_parent="CHEMBL471")
    assert [h.provider_record_id for h in lookup.hits] == ["chembl-activity-3"]
    assert {e.activity_id: e.reason for e in lookup.excluded} == {
        "1": "ChEMBL flags it as a potential duplicate",
        "2": "ChEMBL data validity: Potential transcription error"}


async def test_a_neighbour_is_stamped_with_its_similarity_and_not_called_the_same_molecule():
    neighbour = row(7, parent_molecule_chembl_id="CHEMBL9", molecule_chembl_id="CHEMBL9")
    provider = ChemblProvider(SETTINGS, transport=serve(
        lambda r: httpx.Response(200, json={"activities": [neighbour], "page_meta": {"total_count": 1}})))
    lookup = await provider.herg_activities(
        parent_ids=["CHEMBL9"], same_parent="CHEMBL471", similarity={"CHEMBL9": 0.815})
    facts = lookup.hits[0].normalized_facts
    assert facts["molecule_match"] == "neighbour" and facts["similarity"] == 0.815
    assert "similarity 0.81" in lookup.hits[0].abstract_or_excerpt


async def test_a_row_with_no_value_keeps_the_databases_comment_and_states_no_number():
    silent = row(4, standard_value=None, standard_units=None, standard_relation=None,
                 activity_comment="Inhibition < 50% @ 10 uM and thus dose-reponse curve not measured")
    provider = ChemblProvider(SETTINGS, transport=serve(
        lambda r: httpx.Response(200, json={"activities": [silent], "page_meta": {"total_count": 1}})))
    hit = (await provider.herg_activities(parent_ids=["CHEMBL471"], same_parent="CHEMBL471")).hits[0]
    assert "standard_value" not in hit.normalized_facts
    assert "Inhibition < 50% @ 10 uM" in hit.abstract_or_excerpt


# ── openFDA ───────────────────────────────────────────────────────────────

LABEL = {
    "set_id": "619b658a-c202-48d7-9b4c-0c0891e52cca", "effective_time": "20261204",
    "openfda": {"application_number": ["NDA219758"], "generic_name": ["TIRABRUTINIB"],
                "brand_name": ["Velexbru"]},
    "clinical_pharmacology": [
        "12.2 Pharmacodynamics The exposure-response relationships have not been fully "
        "characterized. Cardiac Electrophysiology At the recommended dose of 480 mg once "
        "daily under fasted conditions, a mean increase in the QTc interval >20 ms was not "
        "observed. 12.3 Pharmacokinetics Tirabrutinib pharmacokinetics were determined "
        "following a single dose."],
    "indications_and_usage": ["Tirabrutinib is indicated for something that mentions QT once."],
}

LETTER = {
    "file_name": "CRL_NDA215455_20240808.pdf", "company_name": "Lykos Therapeutics",
    "letter_date": "08/08/2024", "application_number": ["NDA 215455"],
    "letter_type": "COMPLETE RESPONSE", "approval_status": "Unapproved",
    "text": ("Incorporation of these assessments may also be considered. We also note that the "
             "in vitro hERG assessment is inadequate to support an integrated risk assessment for "
             "midomafetamine. We recommend the evaluation of major metabolites on hERG current. "
             "Further, we recommend a dedicated pharmacodynamic study."),
}


def test_a_passage_is_the_regulators_sentence_with_its_neighbours_not_a_summary():
    found = passages(LABEL["clinical_pharmacology"][0])
    assert len(found) == 1
    assert "mean increase in the QTc interval >20 ms was not observed" in found[0]
    # Verbatim: every character of a passage is the source's, in the source's order.
    assert found[0] in " ".join(LABEL["clinical_pharmacology"][0].split())


def test_text_without_a_cardiac_term_yields_no_passage():
    assert passages("The drug is a kinase inhibitor. It is taken orally.") == []


async def test_a_label_yields_cardiac_passages_with_section_application_and_scope():
    def handler(request):
        assert request.url.path == "/drug/label.json"
        assert 'openfda.generic_name:"tirabrutinib"' in request.url.params["search"]
        # On the wire the terms are joined by an encoded space, never by a literal plus.
        assert "%2B" not in str(request.url) and " OR " in request.url.params["search"]
        return httpx.Response(200, json={"results": [LABEL]})

    provider = OpenFdaProvider(SETTINGS, transport=serve(handler))
    hits = await provider.labels(names=["tirabrutinib"])
    assert [h.normalized_facts["label_section"] for h in hits] == ["clinical_pharmacology"]
    facts = hits[0].normalized_facts
    assert facts["application_number"] == "NDA219758" and facts["record_kind"] == "label_passage"
    # A label says what happened in patients. It must not read as hERG potency.
    assert facts["endpoint_scope"] == "clinical_or_labelling"
    assert "standard_value" not in facts
    assert hits[0].source_type.value == "regulatory"
    assert hits[0].canonical_url.startswith("https://api.fda.gov/")


async def test_no_label_is_an_answer_not_a_failure():
    provider = OpenFdaProvider(SETTINGS, transport=serve(lambda r: httpx.Response(404)))
    assert await provider.labels(names=["nonexistent"]) == []


async def test_an_openfda_outage_is_unavailable():
    provider = OpenFdaProvider(SETTINGS, transport=serve(lambda r: httpx.Response(503)))
    with pytest.raises(EvidenceUnavailable):
        await provider.labels(names=["tirabrutinib"])


async def test_a_response_letter_keeps_what_the_regulator_said_about_the_hERG_study():
    provider = OpenFdaProvider(SETTINGS, transport=serve(
        lambda r: httpx.Response(200, json={"results": [LETTER]})))
    hits = await provider.response_letters(names=["midomafetamine"])
    assert hits and "in vitro hERG assessment is inadequate" in hits[0].abstract_or_excerpt
    facts = hits[0].normalized_facts
    assert facts["application_number"] == "NDA 215455"
    assert facts["approval_status"] == "Unapproved"
    assert facts["endpoint_scope"] == "regulatory_assessment"
    assert "standard_value" not in facts


async def test_only_product_names_are_sent_never_a_structure():
    sent = []

    def handler(request):
        sent.append(request.url.params["search"])
        return httpx.Response(404)

    provider = OpenFdaProvider(SETTINGS, transport=serve(handler))
    await provider.labels(names=["CC(C)NCC(O)c1ccc(NS(C)(=O)=O)cc1", "ab", "sotalol"])
    assert len(sent) == 1 and "sotalol" in sent[0] and "NCC" not in sent[0]
    assert json.dumps(sent).count("sotalol") >= 1


def test_only_names_a_regulator_could_have_written_are_searched():
    from toxagent.research.providers.openfda import product_names

    synonyms = [
        "6-Amino-9-(1-(but-2-ynoyl)pyrrolidin-3-yl)-7-(4-phenoxyphenyl)-7H-purin-8(9H)-one",
        "1351636-25-3", "LXG44NDL2T", "C07AA07", "DTXSID0023589", "BEZUCLASTINIB [INN]",
        "SCHEMBL14797943", "MFCD27988059", "AKOS025289898", "AS-52148", "ONO-4059",
        "Tirabrutinib", "Velexbru", "tirabrutinib", "ab", "CHEMBL3544919",
    ]
    assert product_names(synonyms) == ["Tirabrutinib", "Velexbru"]


async def test_the_names_on_a_stereo_defined_record_are_found_by_connectivity():
    """A structure submitted without stereochemistry resolves to PubChem's unspecified record,
    whose synonyms are systematic names. The drug's own name is on the stereo-defined one."""
    from toxagent.research.providers.pubchem import PubChemCompoundProvider
    from toxagent.platform.config import CompoundSettings

    seen = []

    def handler(request):
        seen.append(request.url.path)
        if request.url.path.endswith("/fastidentity/smiles/cids/JSON"):
            return httpx.Response(200, json={"IdentifierList": {"CID": [111, 54755438]}})
        if "/cid/54755438/synonyms" in request.url.path:
            return httpx.Response(200, json={"InformationList": {"Information": [
                {"Synonym": ["Tirabrutinib", "Velexbru"]}]}})
        return httpx.Response(200, json={"InformationList": {"Information": [
            {"Synonym": ["6-Amino-9-(1-(but-2-ynoyl)pyrrolidin-3-yl)-purin-8-one"]}]}})

    provider = PubChemCompoundProvider(CompoundSettings(retry_attempts=1), transport=serve(handler))
    names = await provider.same_connectivity_names(canonical_smiles="CC#CC(=O)N1CCC(C1)N2C=NC2")
    assert "Tirabrutinib" in names and "Velexbru" in names
    assert seen[0].endswith("/fastidentity/smiles/cids/JSON")


async def test_a_pubchem_outage_while_looking_for_names_loses_names_not_the_identity():
    from toxagent.research.providers.pubchem import PubChemCompoundProvider
    from toxagent.platform.config import CompoundSettings

    provider = PubChemCompoundProvider(CompoundSettings(retry_attempts=1),
                                       transport=serve(lambda r: httpx.Response(503)))
    assert await provider.same_connectivity_names(canonical_smiles="CCO") == []


async def test_a_passage_repeated_in_two_fields_or_by_a_generic_is_one_statement():
    twin = {**LABEL, "set_id": "other-generic-label",
            "pharmacodynamics": LABEL["clinical_pharmacology"]}
    provider = OpenFdaProvider(SETTINGS, transport=serve(
        lambda r: httpx.Response(200, json={"results": [LABEL, twin]})))
    hits = await provider.labels(names=["tirabrutinib"])
    assert len(hits) == 1 and hits[0].normalized_facts["label_section"] == "clinical_pharmacology"


async def test_a_shorter_window_of_the_same_passage_is_not_a_second_statement():
    shorter = {**LABEL, "set_id": "pd-only", "clinical_pharmacology": None,
               "pharmacodynamics": [
                   "Cardiac Electrophysiology At the recommended dose of 480 mg once daily under "
                   "fasted conditions, a mean increase in the QTc interval >20 ms was not observed."]}
    provider = OpenFdaProvider(SETTINGS, transport=serve(
        lambda r: httpx.Response(200, json={"results": [LABEL, shorter]})))
    assert len(await provider.labels(names=["tirabrutinib"])) == 1


async def test_a_structure_pubchem_holds_no_record_of_is_unresolved_not_a_nameless_compound():
    """PubChem answers an unknown structure with CID 0 and no properties, not with a 404."""
    from toxagent.platform.config import CompoundSettings
    from toxagent.research.providers.pubchem import PubChemCompoundProvider

    provider = PubChemCompoundProvider(
        CompoundSettings(retry_attempts=1),
        transport=serve(lambda r: httpx.Response(200, json={"PropertyTable": {"Properties": [{"CID": 0}]}})))
    record = await provider.resolve(canonical_smiles="CCCNS(=O)(=O)c1cc[C@@H]2CC")
    assert record.resolved is False and record.identifiers.get("inchikey") is None
