"""``assess_prediction_standing``: what independent evidence licenses about one prediction.

The server does the climb (``domain/standing.py``): it reads the bound analysis's
own prediction, resolves the molecule's identity, asks ChEMBL and openFDA, and
turns what came back into one observation a claim can cite. The model supplies
only what a server cannot: values it **read** in literature (each verified to
appear in the cited record as written), and the theory records it retrieved for
the mechanism rung. It never names the prediction, the cut-off, the molecule or
a rung -- a model that could would be able to steer the verdict.

Why one tool and not four: the old shape was "search, read, normalise, compare",
each step a model turn. The work here is deterministic once the sources have
answered, so the server does all of it and the model's turns go to reading
papers, which is the part that needs a reader.

What the tool will not do: say ``defer`` or ``corroborated`` from anything but a
comparable measurement of this molecule; send a structure anywhere (only the
InChIKey and SMILES go to ChEMBL, the product *names* go to openFDA); treat a
source that could not be asked as one that had nothing.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ...application.investigation.standing_assessment import (
    AssessStanding,
    StandingRequest,
)
from ...domain.evidence import EvidenceRecord
from ...platform.config import IndependentEvidenceSettings
from .. import trust
from ..registry import ToolContext, ToolDefinition, ToolOutput

TOOL_NAME = "assess_prediction_standing"


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TranscribedValue(_Input):
    """A value you read in a record, so the server can check you read it right."""

    evidence_id: str = Field(description="An accepted record of this session that states it.")
    value: str = Field(min_length=1, max_length=24,
                       description="The number as the record writes it, e.g. '0.204'.")
    unit: Literal["pM", "nM", "µM", "uM", "mM", "M"]
    relation: Literal["=", "<", ">", "<=", ">=", "~"] = "="
    readout: Literal["IC50", "Ki", "other"] = Field(
        description="Only IC50 sets against the predictor's label.")
    subject: Literal["this_molecule", "other_molecule"] = Field(
        description="Whose value it is. this_molecule needs a record assessed as direct.")
    molecule_name: str | None = Field(default=None, max_length=120,
                                      description="For other_molecule: which molecule.")


class AssessStandingInput(_Input):
    analysis_id: str | None = Field(
        default=None,
        description="Omit it: the run's own subject is used.")
    target: str = Field(default="herg", pattern="^herg$")
    transcribed: list[TranscribedValue] = Field(
        default_factory=list, max_length=8,
        description="Values you read in records; the server verifies each against its record.")
    theory_evidence_ids: list[str] = Field(
        default_factory=list, max_length=8,
        description="Accepted records you retrieved about the mechanism; listed, never judged.")
    refresh: bool = Field(
        default=False, description="Ask the sources again instead of reusing this run's answers.")


def build(database, chembl, openfda, compound_provider,
          settings: IndependentEvidenceSettings) -> list[ToolDefinition]:
    standing = AssessStanding(database, chembl, openfda, compound_provider, settings,
                              project=_projection)

    async def assess(context: ToolContext, payload: AssessStandingInput) -> ToolOutput:
        outcome = await standing.execute(context, StandingRequest(
            analysis_id=payload.analysis_id, target=payload.target,
            transcribed=payload.transcribed, theory_evidence_ids=payload.theory_evidence_ids,
            refresh=payload.refresh,
        ))
        observation = outcome.observation
        return ToolOutput(canonical=outcome.canonical, model_view=dict(observation.model_projection),
                          ui_view=outcome.canonical, observation_ids=outcome.observation_ids,
                          provenance={**observation.provenance, "observation_id": observation.id})

    return [ToolDefinition(
        name=TOOL_NAME, title="Check a prediction against independent evidence",
        description=(
            "What independent evidence licenses about this run's own hERG prediction. The server "
            "reads the prediction, resolves the molecule, asks ChEMBL and openFDA, and returns "
            "one citable observation: verdict (corroborated / defer / undetermined; only a "
            "comparable measurement of THIS molecule can set it), mode (direct / indirect / "
            "none), each rung with its search state, what is missing, and the words allowed "
            "(may_say) and forbidden (must_not_say). Other molecules' values and clinical QT "
            "statements are proposals and context, never a verdict. Call it with no arguments; "
            "after reading literature call again with `transcribed` (numbers the server checks "
            "against the record) and `theory_evidence_ids`."),
        input_model=AssessStandingInput, handler=assess,
        profiles=frozenset({"decision_support"}),
        soft_timeout_s=60.0, hard_timeout_s=150.0, idempotent=False, cost_class="moderate",
    )]


def _projection(canonical: dict[str, Any], evidence: dict[str, EvidenceRecord]) -> dict[str, Any]:
    """What the model sees: the verdict and its reasons in full, the evidence as
    ids with a clipped, enveloped excerpt. A passage a regulator wrote is
    untrusted external content like any abstract."""
    rungs: dict[str, Any] = {}
    for name, rung in canonical["rungs"].items():
        entry: dict[str, Any] = {"state": rung["state"]}
        if rung.get("findings"):
            shown = 5
            entry["summary"] = rung["summary"]
            # Index i here is index i of the canonical list, which is what a
            # claim's field_path names. Origin and the written form are in the
            # canonical payload; the model needs the side, the value and the unit.
            entry["findings"] = [{k: v for k, v in f.items()
                                   if k not in ("written", "origin", "smiles")}
                                 for f in rung["findings"][:shown]]
            if len(rung["findings"]) > shown:
                entry["findings_not_shown"] = len(rung["findings"]) - shown
        if rung.get("refs"):
            entry["refs"] = rung["refs"][:8]
        rungs[name] = entry
    detail = canonical["recorded_here_detail"]
    recorded = {"count": len(detail), "shown": detail[:6]}
    if len(detail) > 6:
        recorded["not_shown"] = len(detail) - 6
    excerpts = []
    for item in [d for d in detail if d["source"] == "openfda"][:4]:
        record = evidence.get(item["ref"])
        if record is None:
            continue
        excerpts.append(trust.wrap_evidence_view(
            {"evidence_id": record.id, "title": record.title,
             "abstract_or_excerpt": (record.abstract_or_excerpt or "")[:420]},
            provider=record.provider, record_id=record.provider_record_id))
    view: dict[str, Any] = {
        "schema_version": canonical["schema_version"], "verdict": canonical["verdict"],
        "mode": canonical["mode"], "prediction": canonical["prediction"],
        "predictor": canonical["predictor"], "rungs": rungs, "recorded_here": recorded,
        "independent_origins": canonical["independent_origins"], "missing": canonical["missing"],
        "may_say": canonical["may_say"], "must_not_say": canonical["must_not_say"],
        "lookups": {name: {k: v for k, v in lookup.items() if k != "excluded"}
                    | ({"excluded_count": len(lookup["excluded"])} if lookup.get("excluded") else {})
                    for name, lookup in canonical["lookups"].items()},
        "readings": canonical["readings"],
        "labels": canonical["labels"],
        "label_definition": canonical["policy"]["label_definition"],
        "explainer_standing": canonical["explainer_standing"],
        "regulator_excerpts": excerpts,
        "how_to_cite": (
            "Copy a claim from claim_recipes (its observation_id is claim_recipes.observation_id) "
            "and give it a text; the server renders the value. A claim about what a verdict, mode "
            "or state MEANS is the scientific recipe on readings.*, never your own gloss on a "
            "classification. Anything a record says is cited by its evidence_id; to quote a "
            "regulator's passage, read it first with read_evidence_text (locator sec:1/p:1). A "
            "claim's text restates the record in its own terms (readout, relation, value, unit, "
            "side of the cut-off); a qualifier it does not state (in vitro, weak, potent) or an "
            "argument about what a compound should be used as is your reasoning, in "
            "answer_markdown, not in a claim. In the prose a reader sees, say what a key "
            "means in words, using `labels` (for example labels.rungs.measured_here), and "
            "never write a machine key such as measured_here, not_run, no_direct_measurement "
            "or mode names as if they were words; `readings` and `labels` are already in the "
            "answer's language, so quote them as they stand. The page already shows this check "
            "above your answer (a summary card with the verdict) and below it (three figures: the "
            "ladder rung by rung, the measured values against the cut-off, the neighbours). Do not "
            "restate the rung-by-rung states in a table or a list; say what the verdict rests on "
            "in a sentence or two with the key values cited, and what would change it."),
    }
    if canonical.get("why_undetermined"):
        view["why_undetermined"] = canonical["why_undetermined"]
    if canonical.get("proposal"):
        view["proposal"] = canonical["proposal"]
    if canonical.get("refused_transcriptions"):
        view["refused_transcriptions"] = canonical["refused_transcriptions"]
    if canonical["identity"].get("properties"):
        view["structure_properties"] = canonical["identity"]["properties"]
    return view
