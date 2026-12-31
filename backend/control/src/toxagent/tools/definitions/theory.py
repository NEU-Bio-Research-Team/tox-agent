"""``submit_theory_brief``: the contract for a compound with no measurement (M2, Y-04).

The model proposes hypotheses; the server checks every structural claim a
hypothesis makes (``domain/theory_brief``) against what the run actually read,
refuses a brief that does not meet the contract, and stores the accepted one as
an observation the answer can cite and the page can draw.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ...application.conversation.subject_resolution import binding_of
from ...domain import theory_brief as tb
from ...domain.errors import AnalysisNotFound, InvalidRequest
from ...domain.evidence import EvidenceStatus
from ...domain.observation import Observation, ObservationKind, Producer
from ...domain.standing import SCHEMA_VERSION as STANDING_SCHEMA
from ...validation.public_facts import prediction_facts
from ..registry import ToolContext, ToolDefinition, ToolOutput

TOOL_NAME = "submit_theory_brief"


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TheoryHypothesisInput(_Input):
    statement: str = Field(min_length=10, max_length=300, description="One way the result could be read.")
    principle_evidence_ids: list[str] = Field(
        min_length=1, max_length=3,
        description="Evidence ids of reviewed knowledge passages (search_knowledge, then "
                    "get_evidence_record) that make this reading possible.")
    bridge: list[str] = Field(
        min_length=1, max_length=4,
        description="What must be assumed to apply the principle to THIS compound. Each is "
                    "recorded as unverified.")
    support: list[str] = Field(default_factory=list, max_length=4,
                               description="obs_/evd_ ids of records you read that support it.")
    challenge: list[str] = Field(default_factory=list, max_length=4,
                                 description="obs_/evd_ ids of records you read that challenge it.")
    alternative: str | None = Field(default=None, max_length=200,
                                    description="The competing reading, only if there truly is one.")
    decision_limit: str = Field(min_length=10, max_length=250,
                                description="What is still NOT concluded.")
    next_question: str = Field(min_length=10, max_length=250,
                               description="The one thing the researcher could supply that would "
                                           "change the assessment.")


class SubmitTheoryBriefInput(_Input):
    endpoint: str = Field(description="herg, clintox or tox21: the prediction the brief starts from.")
    task: str | None = Field(default=None, description="Required for tox21: the assay.")
    hypotheses: list[TheoryHypothesisInput] = Field(min_length=1, max_length=tb.MAX_HYPOTHESES)


def standing_for_brief(run_observations, endpoint: str, task: str | None):
    """The latest standing check *of the prediction the brief starts from*, or ``None``.

    A standing is about one endpoint (and, where it names one, one task). A hERG measurement that
    settled a hERG prediction must not decide whether an NR-AR brief may stand on principles alone:
    a different question, a different assay. A standing that names no task is the endpoint's own."""
    for observation in reversed(list(run_observations)):
        if observation.schema_version != STANDING_SCHEMA:
            continue
        about = (observation.canonical_payload or {}).get("prediction") or {}
        if about.get("endpoint") != endpoint:
            continue
        if about.get("task") not in (None, task):
            continue
        return observation
    return None


def build(database) -> list[ToolDefinition]:
    async def submit(context: ToolContext, payload: SubmitTheoryBriefInput) -> ToolOutput:
        if payload.endpoint not in ("herg", "clintox", "tox21"):
            raise InvalidRequest("endpoint must be herg, clintox or tox21")
        if payload.endpoint == "tox21" and not payload.task:
            raise InvalidRequest("a tox21 brief names its assay in task")
        binding = binding_of(context)
        async with database.unit_of_work() as uow:
            analysis_id = binding.analysis_id if binding is not None else None
            if analysis_id is None and binding is None:
                session = await uow.sessions.get_unscoped(context.session_id)
                analysis_id = session.active_analysis_id if session is not None else None
            if not analysis_id:
                raise InvalidRequest("a theory brief starts from a prediction, and this run has no "
                                     "analysis")
            snapshot = await uow.analyses.get(analysis_id, session_id=context.session_id)
            if snapshot is None:
                raise AnalysisNotFound("no such analysis in this session", analysis_id=analysis_id)
            analysis_obs = list(await uow.observations.list_for_analysis(analysis_id))
            run_obs = list(await uow.observations.list_for_run(context.run_id))
            read_ids: set[str] = set()
            for call in await uow.tool_calls.list_for_run(context.run_id):
                if call["tool_name"] == "get_evidence_record" and call["status"] == "completed":
                    read_ids.update(call.get("observation_ids") or ())
            records: dict[str, Any] = {}
            wanted = {e for h in payload.hypotheses
                      for e in (*h.principle_evidence_ids, *h.support, *h.challenge)
                      if str(e).startswith("evd_")}
            for evidence_id in wanted:
                records[evidence_id] = await uow.evidence.get(evidence_id, session_id=context.session_id)

        prediction = next((o for o in analysis_obs if o.kind is ObservationKind.PREDICTION), None)
        if prediction is None:
            raise AnalysisNotFound("this analysis has no stored prediction", analysis_id=analysis_id)
        standing = standing_for_brief(run_obs, payload.endpoint, payload.task)
        mode = str((standing.canonical_payload or {}).get("mode")) if standing is not None else "unchecked"

        def principle_ref(evidence_id: str) -> tb.PrincipleRef:
            record = records.get(evidence_id)
            if record is None or record.status is not EvidenceStatus.ACCEPTED:
                raise InvalidRequest(f"{evidence_id} is not an accepted record of this session")
            knowledge = (record.normalized_facts or {}).get("knowledge")
            if record.provider != "knowledge_pack" or not isinstance(knowledge, dict):
                raise InvalidRequest(
                    f"{evidence_id} is not a passage of a reviewed knowledge pack; a principle "
                    "comes from search_knowledge")
            if evidence_id not in read_ids:
                raise InvalidRequest(f"{evidence_id} was not read in this run: call "
                                     "get_evidence_record on it first")
            return tb.PrincipleRef(
                evidence_id=evidence_id, title=record.title, pack_id=str(knowledge.get("pack_id")),
                pack_approved=bool(knowledge.get("pack_approved")),
                kind=str(knowledge.get("kind")), locator=str(knowledge.get("locator")))

        support_views: dict[str, dict[str, Any]] = {}

        def resolve_ref(ref: str) -> None:
            if ref.startswith("obs_"):
                found = next((o for o in (*run_obs, *analysis_obs) if o.id == ref), None)
                if found is None:
                    raise InvalidRequest(f"{ref} is not an observation of this run")
                support_views[ref] = {"kind": found.kind.value, "title": found.schema_version}
                return
            record = records.get(ref)
            if record is None or record.status is not EvidenceStatus.ACCEPTED:
                raise InvalidRequest(f"{ref} is not an accepted record of this session")
            if record.provider == "knowledge_pack":
                raise InvalidRequest(
                    f"{ref} is a principle passage: it says what an assay can show, so it cannot "
                    "support or challenge this compound's result")
            if ref not in read_ids:
                raise InvalidRequest(f"{ref} was not read in this run: call get_evidence_record first")
            support_views[ref] = {"kind": record.source_type.value, "title": record.title}

        try:
            drafts = []
            for h in payload.hypotheses:
                for ref in (*h.support, *h.challenge):
                    resolve_ref(ref)
                drafts.append(tb.HypothesisDraft(
                    statement=h.statement,
                    principles=tuple(principle_ref(e) for e in h.principle_evidence_ids),
                    bridge=tuple(h.bridge), support=tuple(h.support), challenge=tuple(h.challenge),
                    alternative=h.alternative, decision_limit=h.decision_limit,
                    next_question=h.next_question))
            drafts = tb.validate(drafts, evidence_mode=mode)
        except tb.InvalidBrief as exc:
            raise InvalidRequest(str(exc)) from None

        facts_all = prediction_facts(
            prediction, language=context.language, endpoints=[payload.endpoint],
            tasks=[payload.task] if payload.task else None)
        facts = [{"text": f.text, "observation_id": f.observation_id, "field_path": f.field_path,
                  "value": f.rendered} for f in facts_all]
        if not facts:
            raise InvalidRequest(f"the stored prediction holds nothing for {payload.endpoint}"
                                 f"{' ' + payload.task if payload.task else ''}")
        brief = tb.build(drafts, subject={"analysis_id": analysis_id,
                                          "canonical_smiles": snapshot.canonical_smiles},
                         facts=facts, evidence_mode=mode, support_views=support_views)
        observation = Observation.create(
            session_id=context.session_id, run_id=context.run_id, producer=Producer.POLICY,
            kind=ObservationKind.CALCULATION, schema_version=tb.SCHEMA_VERSION,
            canonical_payload=brief,
            model_projection={"hypotheses": len(brief["hypotheses"]), "evidence_mode": mode,
                              "hypothesis_ids": [h["id"] for h in brief["hypotheses"]],
                              "decision_limit_all": brief["decision_limit_all"]},
            provenance={"analysis_id": analysis_id, "schema_version": tb.SCHEMA_VERSION},
            now=datetime.now(timezone.utc),
            # A brief built on principles of a pack nobody has approved is a preview all the way
            # down: the claim that cites it owes the reader that label.
            required_limitations=(
                "background_not_measurement",
                *(("knowledge_pack_not_approved",) if any(
                    not p.pack_approved for d in drafts for p in d.principles) else ())))
        async with database.unit_of_work() as uow:
            await uow.observations.add(observation, analysis_id=analysis_id)
            await uow.commit()
        view = {"observation_id": observation.id, "evidence_mode": mode,
                "hypotheses": [{"id": h["id"], "gaps": h["gaps"], "next_question": h["next_question"]}
                               for h in brief["hypotheses"]],
                "note": "Stored. The page draws this as a diagram beside your answer; state what is "
                        "still not concluded and ask the one question. It does not change the "
                        "model's score or the verdict."}
        return ToolOutput(canonical=brief, model_view=view, ui_view=brief,
                          observation_ids=(observation.id,),
                          provenance={"observation_id": observation.id})

    return [ToolDefinition(
        name=TOOL_NAME, title="Record a theory brief for a compound with no measurement",
        description=(
            "When no comparable measurement of this compound exists, set out the ways the result "
            "could be read: per hypothesis, the reviewed principle it rests on, what must be "
            "assumed to apply it to this compound, what supports or challenges it, the competing "
            "reading if there is one, what is not concluded, and the one question that would "
            "change the assessment. The server checks each part against what you read and "
            "refuses a brief that skips one; it draws the diagram. Refused when a comparable "
            "measurement exists. At most three hypotheses; do not add one to fill the shape."),
        input_model=SubmitTheoryBriefInput, handler=submit,
        profiles=frozenset({"decision_support"}), soft_timeout_s=10.0, hard_timeout_s=30.0,
        idempotent=False, cost_class="cheap")]
