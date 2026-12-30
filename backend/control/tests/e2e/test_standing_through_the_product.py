"""The evidence ladder through the product: tool, observation, claim, validator.

Stub providers answer in the shape of the real ChEMBL and openFDA payloads
(captured 2026-12-24). What these tests establish is the rule the product keeps
whatever a source says, not that the sources are right:

* a measurement of THIS molecule decides the verdict, and a claim can cite it;
* a neighbour's number, a label's clinical QT sentence, and a source that could
  not be asked each leave the verdict ``undetermined`` -- for different reasons.
"""
from __future__ import annotations

import pytest
from toxagent.domain.errors import EvidenceUnavailable
from toxagent.domain.evidence import SourceIdentifier, SourceType
from toxagent.platform.config import IndependentEvidenceSettings
from toxagent.research.interfaces import SearchHit
from toxagent.research.providers.chembl import ActivityLookup, ChemblMolecule, Neighbour

from tests.e2e.test_scientific_case_e2e import _post
from tests.e2e.test_scripted_runtime import _analyse, _install_scripted_runtime, _new_session
from tests.support.api import api_client, settings
from tests.support.predictor import StubPredictor

pytestmark = pytest.mark.anyio

SMILES = "CC(C)NCC(O)c1ccc(NS(C)(=O)=O)cc1"
LADDER = IndependentEvidenceSettings(enabled=True)


def _activity(activity_id, *, value, unit="nM", relation="=", readout="IC50", same=True,
              parent="CHEMBL471", similarity=None, document="CHEMBL2"):
    facts = {"database": "ChEMBL", "molecule_chembl_id": parent, "parent_molecule_chembl_id": parent,
             "target_chembl_id": "CHEMBL240", "target_organism": "Homo sapiens",
             "standard_type": readout, "standard_value": value, "standard_units": unit,
             "standard_relation": relation, "assay_type": "F", "document_chembl_id": document,
             "molecule_match": "same" if same else "neighbour", "similarity": similarity}
    return SearchHit(
        provider_record_id=f"chembl-activity-{activity_id}", source_type=SourceType.DATABASE,
        title=f"ChEMBL activity {activity_id}",
        canonical_url=f"https://www.ebi.ac.uk/chembl/api/data/activity/{activity_id}.json",
        identifier=SourceIdentifier(other=f"chembl_activity:{activity_id}"),
        abstract_or_excerpt=f"hERG {readout} {relation} {value} {unit}",
        normalized_facts={k: v for k, v in facts.items() if v is not None})


def _label(section="clinical_pharmacology"):
    return SearchHit(
        provider_record_id=f"fda-label-x-{section}-0", source_type=SourceType.REGULATORY,
        title="Sotalol label", canonical_url="https://api.fda.gov/drug/label.json?search=set_id:x",
        identifier=SourceIdentifier(other=f"fda_label:x:{section}:0"),
        abstract_or_excerpt="A mean increase in the QTc interval was observed at the labelled dose.",
        normalized_facts={"record_kind": "label_passage", "label_section": section,
                          "application_number": "NDA000000", "endpoint_scope": "clinical_or_labelling",
                          "label_set_id": "x"})


class StubChembl:
    name = "chembl"
    allowed_hosts = ("www.ebi.ac.uk",)

    def __init__(self, *, mine=(), neighbours=(), down=False, similarity_down=False):
        self.mine, self.neighbour_rows, self.down, self.calls = list(mine), list(neighbours), down, 0
        self.similarity_down = similarity_down

    async def molecule_by_inchikey(self, inchikey):
        self.calls += 1
        if self.down:
            raise EvidenceUnavailable("ChEMBL answered 500")
        return ChemblMolecule("CHEMBL471", "CHEMBL471", "SOTALOL", inchikey)

    async def neighbours(self, *, smiles, cutoff_percent, limit=100):
        if self.similarity_down:
            raise EvidenceUnavailable("ChEMBL answered 500")
        return [Neighbour(ChemblMolecule("CHEMBL9", "CHEMBL9", "NEIGHBOUR", None), 0.82)] \
            if self.neighbour_rows else []

    async def herg_activities(self, *, parent_ids, same_parent=None, similarity=None, names=None):
        rows = self.mine if parent_ids == ["CHEMBL471"] else self.neighbour_rows
        return ActivityLookup(tuple(rows), (), len(rows))


class StubFda:
    name = "openfda"
    allowed_hosts = ("api.fda.gov",)

    def __init__(self, labels=()):
        self.label_rows = list(labels)

    async def labels(self, *, names, limit_per_name=3):
        return list(self.label_rows)

    async def response_letters(self, *, names, application_numbers=(), limit=5):
        return []


class StubCompound:
    name = "pubchem"

    async def resolve(self, *, canonical_smiles):
        from datetime import datetime, timezone

        from toxagent.research.compound import CompoundRecord

        return CompoundRecord(provider="pubchem", query_smiles=canonical_smiles, resolved=True,
                              retrieved_at=datetime.now(timezone.utc), preferred_name="sotalol",
                              synonyms=("Betapace",),
                              identifiers={"pubchem_cid": 5253,
                                           "inchikey": "ZBMZVLHSJCTVON-UHFFFAOYSA-N"})


async def _run(db, chembl, fda, ask):
    """One run: the model calls the tool, then answers with whatever `ask` builds."""
    seen = {}

    async def script(turn):
        if turn.tool_context.profile == "claim_review":
            return
        seen["tool"] = await turn.call_tool("assess_prediction_standing", {})
        seen["answer"] = await ask(turn, seen["tool"])

    async with api_client(db, StubPredictor(), independent_evidence_providers=(chembl, fda),
                          compound_provider=StubCompound(),
                          config=settings(independent_evidence=LADDER)) as client:
        await _install_scripted_runtime(client, script)
        session_id = await _new_session(client)
        await _analyse(client, session_id, SMILES)
        run = await _post(client, session_id, "Should we trust the hERG prediction for sotalol?")
        seen["run"] = run
    return seen


async def _say_nothing(turn, tool):
    return await turn.call_tool("submit_grounded_answer", {
        "answer_markdown": "Checked.", "claims": [],
        "limitations": [{"code": "evidence_scope_limited", "text": ""}]})


async def test_a_measurement_of_this_molecule_sets_the_verdict_and_a_claim_can_cite_it(db):
    # The stub predictor says "blocker" (0.73); ChEMBL holds IC50 = 45 µM for this molecule.
    chembl = StubChembl(mine=[_activity(1, value="45000")])
    state = await _run(db, chembl, StubFda(), _say_nothing)
    view = state["tool"]["model_view"]
    assert state["tool"]["status"] == "completed", state["tool"]
    assert view["verdict"] == "defer" and view["mode"] == "direct"
    finding = view["rungs"]["measured_here"]["findings"][0]
    assert finding["value"] == 45000.0 and finding["unit"] == "nM" and finding["side"] == "inactive"
    assert view["must_not_say"] == []
    # The default explanation method is Integrated Gradients since 2026-12-31. The deletion benchmark
    # was never run on it ("not measured"); what is recorded is its agreement with token masking.
    assert view["explainer_standing"]["faithfulness_vs_random_control"] == "not_measured"
    assert view["explainer_standing"]["agreement_with_token_masking"] == "better_than_previous_default"


async def test_a_neighbours_number_is_a_proposal_and_the_verdict_stays_undetermined(db):
    chembl = StubChembl(neighbours=[_activity(5, value="60000", same=False, parent="CHEMBL9",
                                              similarity=0.82)])
    view = (await _run(db, chembl, StubFda(), _say_nothing))["tool"]["model_view"]
    assert view["verdict"] == "undetermined" and view["mode"] == "indirect"
    assert view["why_undetermined"] == "no_direct_measurement"
    assert view["proposal"]["direction"] == "opposes"
    neighbour = view["rungs"]["measured_nearby"]["findings"][0]
    assert "verdict" not in neighbour and neighbour["similarity"] == 0.82
    assert any("contradicts" in rule for rule in view["must_not_say"])


async def test_a_label_sentence_about_qt_is_context_and_never_a_verdict(db):
    view = (await _run(db, StubChembl(), StubFda([_label()]), _say_nothing))["tool"]["model_view"]
    assert view["verdict"] == "undetermined" and view["mode"] == "indirect"
    assert view["rungs"]["recorded_here"]["state"] == "found"
    assert view["recorded_here"]["shown"][0]["source"] == "openfda"
    assert view["rungs"]["measured_here"]["state"] == "empty"
    assert view["regulator_excerpts"][0]["trust_envelope"]
    assert any("clinical QT" in rule for rule in view["must_not_say"])


async def test_a_source_that_could_not_be_asked_is_not_reported_as_empty(db):
    view = (await _run(db, StubChembl(down=True), StubFda(), _say_nothing))["tool"]["model_view"]
    assert view["lookups"]["chembl_this_molecule"]["state"] == "unavailable"
    assert view["why_undetermined"] == "source_unavailable"
    assert any("could not be asked" in item for item in view["missing"])
    assert view["rungs"]["measured_here"]["state"] == "unavailable"


async def test_a_value_the_model_reads_is_checked_against_the_record_it_cites(db):
    chembl = StubChembl(
        mine=[_activity(1, value="45000")],
        neighbours=[_activity(5, value="60000", same=False, parent="CHEMBL9", similarity=0.82)])
    seen = {}

    async def script(turn):
        if turn.tool_context.profile == "claim_review":
            return
        first = await turn.call_tool("assess_prediction_standing", {})
        mine, near = (first["canonical"]["lookups"]["chembl_this_molecule"],
                      first["canonical"]["lookups"]["chembl_neighbours"])
        assert mine["records"] == 1 and near["records"] == 1

        def item(evidence_id, value, subject):
            return {"evidence_id": evidence_id, "value": value, "unit": "µM", "readout": "IC50",
                    "subject": subject}

        seen["wrong_number"] = await turn.call_tool("assess_prediction_standing", {
            "transcribed": [item(seen["paper"], "123", "this_molecule")]})
        # A paper assessed as contextual (about the class, not this compound) cannot be this molecule's.
        seen["wrong_owner"] = await turn.call_tool("assess_prediction_standing", {
            "transcribed": [item(seen["class_paper"], "0.9", "this_molecule")]})
        seen["unknown"] = await turn.call_tool("assess_prediction_standing", {
            "transcribed": [item("evd_nope", "1", "other_molecule")], "theory_evidence_ids": ["evd_nope"]})
        await _say_nothing(turn, None)

    async with api_client(db, StubPredictor(), independent_evidence_providers=(chembl, StubFda()),
                          compound_provider=StubCompound(),
                          config=settings(independent_evidence=LADDER)) as client:
        await _install_scripted_runtime(client, script)
        session_id = await _new_session(client)
        await _analyse(client, session_id, SMILES)
        seen["paper"] = await _literature(
            client, session_id, text="Sotalol blocked hERG with an IC50 of 0.9 µM in HEK293 cells.")
        seen["class_paper"] = await _literature(
            client, session_id, relevance="contextual",
            text="Methanesulphonanilides block hERG, with an IC50 of 0.9 µM for dofetilide.")
        await _post(client, session_id, "Check it")

    wrong_number = seen["wrong_number"]["model_view"]["refused_transcriptions"]
    assert "123 is not written in" in wrong_number[0]["reason"]
    wrong_owner = seen["wrong_owner"]["model_view"]["refused_transcriptions"]
    assert "cannot be this molecule's" in wrong_owner[0]["reason"]
    unknown = seen["unknown"]["model_view"]["refused_transcriptions"]
    assert {r["evidence_id"] for r in unknown} == {"evd_nope"} and len(unknown) == 2
    # None of the refusals changed what the ladder says.
    assert seen["wrong_number"]["model_view"]["verdict"] == "defer"


async def test_the_second_call_does_not_ask_a_slow_source_again(db):
    chembl = StubChembl(mine=[_activity(1, value="45000")])
    seen = {}

    async def script(turn):
        if turn.tool_context.profile == "claim_review":
            return
        await turn.call_tool("assess_prediction_standing", {})
        seen["after_first"] = chembl.calls
        await turn.call_tool("assess_prediction_standing", {})
        seen["after_second"] = chembl.calls
        await turn.call_tool("assess_prediction_standing", {"refresh": True})
        seen["after_refresh"] = chembl.calls
        await _say_nothing(turn, None)

    async with api_client(db, StubPredictor(), independent_evidence_providers=(chembl, StubFda()),
                          compound_provider=StubCompound(),
                          config=settings(independent_evidence=LADDER)) as client:
        await _install_scripted_runtime(client, script)
        session_id = await _new_session(client)
        await _analyse(client, session_id, SMILES)
        await _post(client, session_id, "Check it")
    assert seen["after_first"] == 1 and seen["after_second"] == 1 and seen["after_refresh"] == 2


async def test_a_researcher_who_withheld_the_compound_gets_no_lookup(db):
    chembl = StubChembl(mine=[_activity(1, value="45000")])
    seen = {}

    async def script(turn):
        if turn.tool_context.profile == "claim_review":
            return
        seen["result"] = await turn.call_tool("assess_prediction_standing", {})
        await turn.call_tool("submit_grounded_answer", {
            "answer_markdown": "No lookup was made.", "claims": [],
            "limitations": [{"code": "evidence_scope_limited", "text": ""}]})

    from tests.e2e.test_scientific_case_e2e import _post as post
    from tests.support.api import AUTH

    async with api_client(db, StubPredictor(), independent_evidence_providers=(chembl, StubFda()),
                          compound_provider=StubCompound(),
                          config=settings(independent_evidence=LADDER)) as client:
        await _install_scripted_runtime(client, script)
        session_id = await _new_session(client)
        await _analyse(client, session_id, SMILES)
        await post(client, session_id, "First look")
        case_id = (await client.get(f"/v1/sessions/{session_id}/cases", headers=AUTH)
                   ).json()["cases"][0]["case_id"]
        await client.post(f"/v1/sessions/{session_id}/cases/{case_id}/scope", headers=AUTH,
                          json={"external_search": False, "reason": "private structure"})
        chembl.calls = 0
        await post(client, session_id, "Look again")
    assert seen["result"]["status"] == "error" and seen["result"]["error"]["code"] == "tool_denied"
    assert chembl.calls == 0


async def test_a_chembl_row_in_another_readout_is_context_and_says_which_source_it_is(db):
    """Terfenadine, live 2026-12-24: the rung and the source are not the same list.
    A Ki of this molecule stands on recorded_here, and must not read as a regulator's
    sentence or as an IC50."""
    chembl = StubChembl(mine=[_activity(1, value="45000"),
                              _activity(2, value="30", readout="Ki")])
    view = (await _run(db, chembl, StubFda([_label()]), _say_nothing))["tool"]["model_view"]
    kinds = {(d["source"], d["kind"]) for d in view["recorded_here"]["shown"]}
    assert ("chembl", "chembl_ki") in kinds and ("openfda", "label_passage") in kinds
    assert view["recorded_here"]["shown"][0]["source"] == "openfda"  # the regulator first
    assert view["verdict"] == "defer"  # the Ki did not move it
    assert set(view["lookups"]) == {"chembl_this_molecule", "chembl_neighbours", "openfda"}
    assert "claim_recipes" in view["how_to_cite"] and view["claim_recipes"]["claims"]
    # A qualifier or an argument the record does not make is reasoning in prose, not a claim's text.
    assert "answer_markdown, not in a claim" in view["how_to_cite"] and "in vitro" in view["how_to_cite"]


async def test_the_reviewer_is_shown_the_rule_and_the_findings_behind_a_verdict(db):
    """A verdict is a rule over findings; the reviewer judges it as it judges a margin and its inputs."""
    from toxagent.application.investigation import claim_review
    from toxagent.domain.observation import ObservationKind

    chembl = StubChembl(mine=[_activity(1, value="45000", document="D1"),
                              _activity(2, value="30000", document="D2")])
    seen = {}

    async def script(turn):
        if turn.tool_context.profile == "claim_review":
            return
        seen["tool"] = await turn.call_tool("assess_prediction_standing", {})
        await _say_nothing(turn, None)

    async with api_client(db, StubPredictor(), independent_evidence_providers=(chembl, StubFda()),
                          compound_provider=StubCompound(),
                          config=settings(independent_evidence=LADDER)) as client:
        await _install_scripted_runtime(client, script)
        session_id = await _new_session(client)
        await _analyse(client, session_id, SMILES)
        await _post(client, session_id, "Check it")
        async with client.app.state.database.unit_of_work() as uow:
            observation = await uow.observations.get(
                seen["tool"]["observation_ids"][0], session_id=session_id)
            bundle = await claim_review._what_it_was_made_of(
                uow, session_id, type("A", (), {"run_id": "r"})(), observation)
    assert observation.kind is ObservationKind.CALCULATION
    standing = bundle["standing"]
    assert "Another molecule's value or a clinical statement never sets the verdict" in standing["rule"]
    assert [f["value"] for f in standing["this_molecule"]["findings"]] == [45000.0, 30000.0]
    assert standing["this_molecule"]["summary"]["count"] == 2
    # Every field a claim can cite is in front of the reviewer, not only the findings.
    assert standing["rung_states"] == {"measured_here": "found", "recorded_here": "empty",
                                       "measured_nearby": "empty", "mechanism": "not_run"}
    assert standing["mechanism"]["state"] == "not_run"
    assert standing["explainer_standing"]["faithfulness_vs_random_control"] == "not_measured"
    assert standing["explainer_standing"]["agreement_with_token_masking"] == "better_than_previous_default"
    assert standing["verdict"] == "defer" and standing["mode"] == "direct"
    assert "context" in standing["how_to_judge"]


async def test_when_no_product_name_can_be_established_openfda_is_unavailable_not_empty(db):
    """Live 2026-12-24: every name PubChem gave was systematic or a registry number, nothing
    was searched, and the lookup still said "empty". Not asked is not nothing found."""
    from datetime import datetime, timezone

    from toxagent.research.compound import CompoundRecord

    class Nameless(StubCompound):
        async def resolve(self, *, canonical_smiles):
            return CompoundRecord(
                provider="pubchem", query_smiles=canonical_smiles, resolved=True,
                retrieved_at=datetime.now(timezone.utc),
                preferred_name="6-Amino-9-(1-(but-2-ynoyl)pyrrolidin-3-yl)-purin-8-one",
                synonyms=("1351636-25-3", "LXG44NDL2T"),
                identifiers={"inchikey": "SEJLPXCPMNSRAM-UHFFFAOYSA-N"})

    seen = {}

    async def script(turn):
        if turn.tool_context.profile == "claim_review":
            return
        seen["tool"] = await turn.call_tool("assess_prediction_standing", {})
        await _say_nothing(turn, None)

    async with api_client(db, StubPredictor(), independent_evidence_providers=(StubChembl(), StubFda([_label()])),
                          compound_provider=Nameless(),
                          config=settings(independent_evidence=LADDER)) as client:
        await _install_scripted_runtime(client, script)
        session_id = await _new_session(client)
        await _analyse(client, session_id, SMILES)
        await _post(client, session_id, "Check it")
    view = seen["tool"]["model_view"]
    assert view["lookups"]["openfda"]["state"] == "unavailable"
    assert "not by structure" in view["lookups"]["openfda"]["detail"]
    assert view["regulator_excerpts"] == []


async def test_a_regulators_passage_is_stored_as_a_text_that_was_read_so_a_claim_can_quote_it(db):
    """Live 2026-12-24 (tirabrutinib): a claim quoting the label failed evidence_span_not_read
    twice, because nothing could ever have read an openFDA passage."""
    seen = {}

    async def script(turn):
        if turn.tool_context.profile == "claim_review":
            return
        seen["tool"] = await turn.call_tool("assess_prediction_standing", {})
        await _say_nothing(turn, None)

    async with api_client(db, StubPredictor(), independent_evidence_providers=(StubChembl(), StubFda([_label()])),
                          compound_provider=StubCompound(),
                          config=settings(independent_evidence=LADDER)) as client:
        await _install_scripted_runtime(client, script)
        session_id = await _new_session(client)
        await _analyse(client, session_id, SMILES)
        await _post(client, session_id, "Check it")
        evidence_id = seen["tool"]["model_view"]["regulator_excerpts"][0]["evidence_id"]
        async with client.app.state.database.unit_of_work() as uow:
            stored = await uow.evidence_text.get(evidence_id, session_id=session_id)
    assert stored is not None and stored.was_read
    assert stored.passage("sec:1/p:1").text.startswith("A mean increase in the QTc interval")
    assert stored.provenance["served_by"] == "openfda"
    assert evidence_id in seen["tool"]["observation_ids"]


async def _literature(client, session_id, *, text, relevance="direct", provider="europepmc"):
    """An accepted literature record in the session, as a search would have stored it."""
    from toxagent.domain.evidence import EvidenceRecord, EvidenceStatus

    record = EvidenceRecord.create(
        session_id=session_id, provider=provider, provider_record_id=f"lit-{abs(hash(text))}",
        source_type=SourceType.ARTICLE, title="hERG block by a methanesulphonanilide",
        retrieved_at=__import__("datetime").datetime.now(__import__("datetime").timezone.utc),
        identifier=SourceIdentifier(pmid=str(abs(hash(text)) % 10**7)), abstract_or_excerpt=text,
        normalized_facts={"journal": "J Test"})
    from dataclasses import replace

    record = replace(record.to_status(EvidenceStatus.NORMALIZED).to_status(EvidenceStatus.ACCEPTED),
                     relevance_assessment={"relevance": relevance})
    async with client.app.state.database.unit_of_work() as uow:
        await uow.evidence.add_if_absent(record)
        await uow.commit()
    return record.id


async def test_a_literature_value_is_accepted_only_for_the_readout_the_record_writes(db):
    """Sotalol, live 2026-12-24: a qHTS Potency of 4466.8 nM was declared an IC50 for this
    molecule and turned a non-blocker prediction into "defer". The readout is checked like the
    number: it has to be written beside it."""
    seen = {}

    async def script(turn):
        if turn.tool_context.profile == "claim_review":
            return
        item = {"evidence_id": seen["ic50_record"], "value": "0.9", "unit": "µM",
                "subject": "this_molecule"}
        potency = {"evidence_id": seen["potency_record"], "value": "4.47", "unit": "µM",
                   "subject": "this_molecule"}
        seen["good"] = await turn.call_tool("assess_prediction_standing", {
            "transcribed": [{**item, "readout": "IC50"}]})
        seen["wrong_readout"] = await turn.call_tool("assess_prediction_standing", {
            "transcribed": [{**item, "readout": "Ki"}]})
        seen["potency_as_ic50"] = await turn.call_tool("assess_prediction_standing", {
            "transcribed": [{**potency, "readout": "IC50"}]})
        seen["potency_as_other"] = await turn.call_tool("assess_prediction_standing", {
            "transcribed": [{**potency, "readout": "other"}]})
        await _say_nothing(turn, None)

    async with api_client(db, StubPredictor(), independent_evidence_providers=(StubChembl(), StubFda()),
                          compound_provider=StubCompound(),
                          config=settings(independent_evidence=LADDER)) as client:
        await _install_scripted_runtime(client, script)
        session_id = await _new_session(client)
        await _analyse(client, session_id, SMILES)
        seen["ic50_record"] = await _literature(
            client, session_id, text="Sotalol blocked hERG tail current with an IC50 of 0.9 µM in HEK293 cells.")
        seen["potency_record"] = await _literature(
            client, session_id, text="In the qHTS thallium-flux screen the potency was 4.47 µM (active).")
        await _post(client, session_id, "Check it")

    good = seen["good"]["model_view"]
    assert good["verdict"] == "corroborated" and good["mode"] == "direct"   # stub predicts blocker
    assert good["rungs"]["measured_here"]["findings"][0]["value"] == 0.9
    wrong = seen["wrong_readout"]["model_view"]["refused_transcriptions"]
    assert "does not name Ki beside that number" in wrong[0]["reason"]
    assert seen["wrong_readout"]["model_view"]["verdict"] == "undetermined"
    refused = seen["potency_as_ic50"]["model_view"]["refused_transcriptions"]
    assert "does not name IC50 beside that number" in refused[0]["reason"]
    assert seen["potency_as_ic50"]["model_view"]["verdict"] == "undetermined"
    # Declared for what it is, the same number is context and sets nothing.
    other = seen["potency_as_other"]["model_view"]
    assert "refused_transcriptions" not in other and other["verdict"] == "undetermined"


async def test_a_value_from_a_source_the_tool_already_read_is_not_transcribed_again(db):
    chembl = StubChembl(mine=[_activity(1, value="45000")])
    seen = {}

    async def script(turn):
        if turn.tool_context.profile == "claim_review":
            return
        first = await turn.call_tool("assess_prediction_standing", {})
        ref = first["canonical"]["rungs"]["measured_here"]["findings"][0]["ref"]
        seen["again"] = await turn.call_tool("assess_prediction_standing", {"transcribed": [{
            "evidence_id": ref, "value": "45000", "unit": "nM", "readout": "IC50",
            "subject": "this_molecule"}]})
        await _say_nothing(turn, None)

    async with api_client(db, StubPredictor(), independent_evidence_providers=(chembl, StubFda()),
                          compound_provider=StubCompound(),
                          config=settings(independent_evidence=LADDER)) as client:
        await _install_scripted_runtime(client, script)
        session_id = await _new_session(client)
        await _analyse(client, session_id, SMILES)
        await _post(client, session_id, "Check it")
    refused = seen["again"]["model_view"]["refused_transcriptions"]
    assert "would count twice" in refused[0]["reason"]
    assert seen["again"]["model_view"]["independent_origins"] == 1


async def test_an_answer_built_only_from_the_claim_recipes_passes_the_validator(db):
    """The recipes exist because nine live runs lost their drafts to the answer contract. If a
    draft assembled from them alone is refused, they are worse than nothing."""
    chembl = StubChembl(mine=[_activity(1, value="45000", document="D1"),
                              _activity(2, value="30000", document="D2")])
    seen = {}

    async def script(turn):
        if turn.tool_context.profile == "claim_review":
            return
        tool = await turn.call_tool("assess_prediction_standing", {})
        recipes = tool["model_view"]["claim_recipes"]
        seen["recipes"] = recipes
        claims = [{**recipe, "observation_id": recipes["observation_id"],
                   "text": f"From the standing result: {recipe['local_ref']}."}
                  for recipe in recipes["claims"]]
        refs = {c["local_ref"] for c in claims}
        seen["answer"] = await turn.call_tool("submit_grounded_answer", {
            "answer_markdown": ("Verdict {{verdict}} in mode {{mode}}; {{measured_here_count}} "
                                "measurements from {{measured_here_min_nm}} to "
                                "{{measured_here_max_nm}} nM against a cut-off of {{cutoff_um}} "
                                "uM. {{verdict_means}}"),
            "claims": claims, "limitations": [{"code": "evidence_scope_limited", "text": ""}]})
        seen["refs"] = refs

    async with api_client(db, StubPredictor(), independent_evidence_providers=(chembl, StubFda()),
                          compound_provider=StubCompound(),
                          config=settings(independent_evidence=LADDER)) as client:
        await _install_scripted_runtime(client, script)
        session_id = await _new_session(client)
        await _analyse(client, session_id, SMILES)
        await _post(client, session_id, "Check it")

    answer = seen["answer"]
    assert answer["status"] == "completed", answer
    assert not answer["model_view"]["is_fallback"]
    assert {"verdict", "mode", "measured_here_state", "measured_here_count", "cutoff_um",
            "explainer", "chembl_this_molecule_state", "openfda_state"} <= seen["refs"]
    assert len(str(seen["recipes"])) < 2500


async def test_a_failing_similarity_search_does_not_make_the_exact_molecule_unknown(db):
    """Study 1, 2026-12-24: one failing ChEMBL call marked both rungs unavailable, so a molecule
    ChEMBL holds with fifty hERG measurements came back as nothing found."""
    chembl = StubChembl(mine=[_activity(1, value="45000")], similarity_down=True)
    view = (await _run(db, chembl, StubFda(), _say_nothing))["tool"]["model_view"]
    assert view["lookups"]["chembl_this_molecule"]["state"] == "found"
    assert view["lookups"]["chembl_neighbours"]["state"] == "unavailable"
    assert view["verdict"] == "defer" and view["mode"] == "direct"


async def test_a_structure_with_no_inchikey_still_has_its_neighbours_asked(db):
    from datetime import datetime, timezone

    from toxagent.research.compound import CompoundRecord

    class NoKey(StubCompound):
        async def resolve(self, *, canonical_smiles):
            return CompoundRecord(provider="pubchem", query_smiles=canonical_smiles, resolved=True,
                                  retrieved_at=datetime.now(timezone.utc), preferred_name=None,
                                  identifiers={"inchikey": None})

    seen = {}

    async def script(turn):
        if turn.tool_context.profile == "claim_review":
            return
        seen["tool"] = await turn.call_tool("assess_prediction_standing", {})
        await _say_nothing(turn, None)

    chembl = StubChembl(neighbours=[_activity(5, value="60000", same=False, parent="CHEMBL9", similarity=0.82)])
    async with api_client(db, StubPredictor(), independent_evidence_providers=(chembl, StubFda()),
                          compound_provider=NoKey(), config=settings(independent_evidence=LADDER)) as client:
        await _install_scripted_runtime(client, script)
        session_id = await _new_session(client)
        await _analyse(client, session_id, SMILES)
        await _post(client, session_id, "Check it")
    view = seen["tool"]["model_view"]
    assert view["lookups"]["chembl_this_molecule"]["state"] == "unavailable"
    assert view["lookups"]["chembl_neighbours"]["state"] == "found"
    assert view["proposal"]["direction"] == "opposes"
    assert view["verdict"] == "undetermined"
