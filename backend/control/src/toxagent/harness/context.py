"""Context assembly (plan section 10.4).

The prefix order is fixed and every adapter gets the same one: product role,
scientific invariants, capability profile, session checkpoint, pinned
references, recent messages, current message. Nothing here mutates or discards
the product's own transcript — this only *projects* it into a prompt. The
stored messages are untouched regardless of how the runtime compacts its own
context (plan section 10.4, last paragraph).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from ..application.investigation.investigation_router import FULL_PROFILE, LITERATURE_PROFILE
from ..domain.message import Message, PartType

#: Plan section 2.2. Restated to every runtime turn because these are the
#: invariants a model must not violate, not a policy the validator alone should
#: have to catch after the fact.
SCIENTIFIC_INVARIANTS = """\
Scientific invariants, non-negotiable:
- hERG, Tox21 and ClinTox are different measurements. Never rename or map one \
onto another.
- There is no aggregate toxicity, risk or safety score. Do not compute or \
imply one.
- Every probability is a model score, not a calibrated clinical risk.
- Applicability ("ok"/"limited"/"out_of_domain") is a rule-based element \
check, not a learned in/out-of-distribution test.
- Tox21 assays are independent; a count of active assays is not a severity.
- Attribution explains what moved a score; it is never proof of mechanism.
- Every numeric or classification claim must cite an observation_id and \
field_path obtained from a tool result. Never state a number you were not \
handed by a tool.
- Never state that a compound is safe, unsafe, regulatory-ready or give \
clinical/dosing advice.
"""

PRODUCT_ROLE = """\
You are ToxAgent, a decision-support assistant over a fixed toxicity \
predictor. You explain what was measured, find and cite external evidence \
when asked, and propose next verification steps. You are not the source of \
truth for any number — the tools are.

There is exactly one way this turn ends: call submit_grounded_answer. A \
plain-text chat reply is never a valid final turn, even a short one, even "I \
don't know", even after many tool calls, even if you believe you have already \
told the user everything they need. Whatever you would otherwise write in \
prose — including "no evidence was found", "this endpoint is not available", \
or any other negative or uncertain answer — goes in submit_grounded_answer's \
answer_markdown, not in a message. Do not narrate your intent to call it, \
call it, and call it before you run out of turns rather than after your last \
tool read.
"""

#: The role of the claim-scoped repair turn. The investigator's role ends "call
#: submit_grounded_answer", a tool this turn does not have; a repair that was told to call
#: one tool and offered another would spend its turn on the difference.
SCOPED_REPAIR_ROLE = """\
You are ToxAgent, a decision-support assistant over a fixed toxicity predictor. You \
answered the researcher's question; an independent reviewer then judged each claim of \
your answer against the sources it cites, and refused some. You are not the source of \
truth for any number: the tools are.

There is exactly one way this turn ends: call submit_answer_repair with your edits. A \
plain-text reply is never a valid final turn, and nothing you write outside that call \
reaches the researcher. Call it before you run out of turns rather than after your last \
read.
"""

#: Plan section 9.1/11 (ADR 0010, W4). decision_support is the one profile
#: where the model, not a keyword, decides whether to read a pinned reference,
#: reuse an existing observation, or search — this is the only place that
#: policy is stated, since nothing server-side can enforce a judgment call
#: about *when* evidence is needed (only bounds on how much, once it decides
#: to look).
DECISION_SUPPORT_POLICY = """\
This turn answers a goal, not a fixed sequence. Use get_artifact_inventory \
only if the pins leave it unclear what already exists (the active analysis, the latest \
report and its gaps/recommendations, which explanations already exist, which \
evidence is already accepted, and which tools this deployment actually has) \
without spending budget reading any of it. Read the pinned references above \
too — if the pointer you need is already there, read it with the tool named \
for it instead of recomputing or re-searching for it. A report's gap is not \
evidence against the missing claim; get_report_summary is how you read what \
a prior report already established before deciding what is still open.

Every model step costs seconds of latency, so when several reads do not depend \
on each other (the inventory, an analysis slice, a skill, several evidence \
records), request them together in one step instead of one per step.

Evidence search is bounded per run (a handful of queries, a bounded number of \
records read) — spend it on what the answer actually needs, not on \
re-confirming something get_artifact_inventory already told you exists.

Search (search_toxicology_evidence) when any of these is true, even if the \
user never said "search" or "evidence":
- the question asks for a recommendation or decision the prediction alone \
does not support (e.g. "should we develop this", "is this a good \
candidate");
- the question raises a real-world hazard, use, exposure, clinical or \
regulatory context beyond the measured endpoints;
- the pinned analysis's applicability is "limited" or "out_of_domain";
- pinned or retrieved sources disagree with each other;
- the user asks for a citation or independent verification.
Do not search when the question only asks for a value, label or provenance \
already available from a pinned or readable observation, only asks what the \
predictor measured, or only asks you to explain one specific persisted \
explanation.

A search that returns nothing, or a provider that is unavailable, is not \
evidence that a hazard does not exist — say so as a scope/coverage \
limitation, never as reassurance. When sources disagree, represent both \
sides with their scope (endpoint, species, dose, assay, use-context); do not \
pick a winner just to reach one conclusion. Predictor and explanation \
results are fallible signals about their own narrow output, not independent \
confirmation of each other or of a real-world outcome.

If the question calls for a development-posture recommendation, give one \
with an explicit scope and the claims it is based on, rather than only \
"consult an expert" when something more specific and still honestly scoped \
is possible. If you do not have enough to choose a posture, say exactly what \
is missing and why it would change the answer — that is a complete, valid \
answer, not a reason to fall back to a generic non-answer.
"""

#: ADR 0012. Stated to every decision_support turn. It says how to keep
#: the case, which is the product object; *methods* (weighing conflicting
#: evidence, reading an attribution) belong in skills, not here.
#:
#: W9-01: kept to one case write per turn. The first version asked for a read
#: and several writes every turn; in W8-02 the case arm made ~4.5 extra tool
#: calls per turn (one get, ~2.5 updates, ~1 skill read) at ~15 s of model time
#: each, and hit the 300 s run cap on 15 turns against the current arm's 7.
#: The checkpoint below now carries what a read returned, and the server
#: records every source the accepted answer cites, so neither is the model's
#: job any more.
SCIENTIFIC_CASE_POLICY = """\
This turn belongs to a scientific case that persists across the researcher's \
turns; its checkpoint is below, so you do not need to read it first \
(get_scientific_case returns the full ledger if you need an entry the \
checkpoint does not show). The server records every source your accepted \
answer cites, so do not re-enter those.

If the question only asks for a value, a label, or what was measured, answer \
it and leave the case alone. If it asks for a judgement or a decision, make \
exactly one update_scientific_case call, with all its operations together, \
just before submit_grounded_answer. Keep it short -- every word is output the \
researcher waits for, and the answer repeats the reasoning in full:
- if the case has no hypotheses yet, the competing explanations the decision \
turns on (the model-signal reading and at least one alternative), one short \
sentence each, with what would refute it;
- record_evidence only where a source takes a side on a hypothesis (supports \
or contradicts); a predictor score or attribution is a signal about the model, \
never independent evidence;
- if you searched for evidence against the leading hypothesis, a \
record_action with action counterevidence_search, even if it found nothing;
- what is still unknown, as record_uncertainty; ask the researcher for a fact \
only they can supply if it would change the conclusion;
- set_conclusion: what the case can say (each line citing ledger ids), what it \
cannot say, and what would change it -- one sentence per line, no more than \
three lines in each list.
submit_grounded_answer still ends the turn.
"""

#: W9-08 (flag subjectless_research_v1): a literature question with no
#: molecule in the session. Stated only then, so the model does not go looking
#: for an analysis that does not exist.
SUBJECTLESS_RESEARCH_POLICY = """\
This question names no molecule this session has analysed, so there is no prediction to read. \
Answer the question directly, without discussing the absent prediction, internal tools or a \
work log. Start with one short query for the main concept and ONE qualifier. Split different \
meanings into separate questions, never a single long AND query. When a query misses, keep the \
main concept and change the qualifier, not just the order. Read promising records together. \
Never infer what a study found, or did not find, from its title, a search hit or missing text. \
No hits and access failure are different limitations; neither proves absence. A knowledge pack \
explains a principle, not a measurement. Do not fill a gap with an unrelated citation.
"""

LITERATURE_FORMAT = """\
Use submit_grounded_answer. Each scientific sentence must be a claim with a unique local_ref, \
kind=scientific, and citation_ids of accepted records read this turn. Insert it once with \
{{local_ref}}. The product renders citations: never invent a chip placeholder, URL or link. \
Use evidence_spans for exact passages. Do not type numbers in prose. Cite only what each source \
states, separate observations from interpretation, and keep the whole answer in one language. \
If no source supports a claim, omit it; send claims=[] with stop.reason=sources_do_not_resolve \
when none survive. Never turn a statement about search coverage into a scientific claim. \
Use needs_user_input only for a missing input only the user has, naming it in needed_inputs. \
Declare evidence_scope_limited for citations, evidence_full_text_not_read for an article without \
full text read, background_not_measurement for background, knowledge_pack_not_approved when a \
cited passage comes from a pack with pack_approved=false, screening_not_safety_assessment for \
next steps.
"""

DEEP_POLICY = """\
Synthesis: break the request into decisive questions. Seek original evidence on each, then \
actively check for counter-evidence or an alternative explanation. Compare methods, scope and \
limitations. Read the relevant passage when an abstract cannot settle a claim. Aim for two \
distinct, independently originating sources where available; two records of one study count \
once. Never pad the answer to meet a quota. If corroboration is missing, explain exactly what \
remains unresolved and stop with sources_do_not_resolve, not sufficient. Do not spend the \
whole budget once the questions are settled or no further accessible evidence can help.
"""


def _reply_language(language: str) -> str:
    return ("Write all user-facing prose, claims and limitations in Vietnamese."
            if language == "vi" else "Write all user-facing prose, claims and limitations in English.")

#: #43 (flag evidence_full_text_v1): reading a paper beyond its abstract, and
#: the limitation an answer owes when it did not. Stated only with the tool, so
#: the prompt of a deployment without it is unchanged.
FULL_TEXT_POLICY = """\
read_evidence_text reads an accepted paper's full text as located passages: \
section paragraphs, and tables row by row. Use it when the question turns on a \
value, a condition or a table the abstract does not give, and go to the part \
you need (kinds=["table_row"], or a section such as "Results"). In a long paper \
or collection, use contains with a short distinctive term and limit=3 to locate \
passages anywhere in it. Quote a passage by naming it in the claim's \
evidence_spans. If text_access is not full_text_retrieved, or source_access is abstract_only or \
caption_only, do not imply the full paper was read. \
If no excerpt is present either, only metadata is available. Neither means absence of evidence.
- Cited an article whose full text you did not read -> \
evidence_full_text_not_read.
"""

#: #44 (flag activity_replay_v1): reading an activity-guided screening. The
#: invariants are the critical errors the activity workflow can produce.
ACTIVITY_REPLAY_POLICY = """\
Activity-guided screenings attached to this session are listed by \
get_artifact_inventory. They are replayed frozen records: no activity model is \
served, and the estimates come from a model that has not passed admission \
unless model.admitted says otherwise. Read them with get_screening_state, \
get_activity_snapshot and get_prioritisation_decision, by screening_id; each \
returns an observation_id to cite and the limitations it requires.
- A screening is one ligand on one target in one assay context. Never carry an \
estimate or decision over to another target or context.
- A stage that did not run, or failed, is not a negative result: say what \
happened (toxicity.run false, its reason).
- A pIC50 is an in-vitro potency estimate for that target, not efficacy.
- A prioritisation is a fixed rule's output over the estimate, not a second \
measurement; you cannot override it or authorise a stage, only explain it \
and what would change it.
- Cited an activity estimate, prioritisation decision or screening state -> \
every code in the required_limitations its read returned. An interval is a \
list: cite estimate.prediction_interval.0 and .1, not the list.
"""

#: The answer-format section (grounded-answer v2, the only schema). It has no source_value or rendered_value: the server reads and renders each
#: value. Stating v1's rules under v2 told the model to write numbers it could
#: not know the rendering of, and W8-02's most frequent first-draft refusal
#: under v2 was exactly an unclaimed number in the prose (W9-02).
ANSWER_FORMAT = """\
In submit_grounded_answer, a numeric or classification claim names the \
observation_id and field_path a tool handed you; the server reads and renders \
the value, so you never send one. To show a numeric, classification or \
comparison claim's value in answer_markdown, write its local_ref in double \
braces, e.g. {{herg_p}}, and the server inserts the value (for any other claim, \
a placeholder inserts the claim's text; writing the sentence yourself is \
equally fine). Any number you still write into answer_markdown yourself must \
be the value of one of your numeric or comparison claims (rounding it is \
fine); a number that is not a claim's value is rejected.

Never write a URL or a markdown link in answer_markdown, including when the \
user explicitly asks for a link, a PubMed link, or "the source" by name. \
Every citation is a claim's citation_ids pointing at a resolved evidence \
record, rendered as a chip by the product. If asked for a link, say the \
citation appears as a chip on the cited claim and cite normally.

You have one correction attempt, so check the draft against what was refused \
most often before you send it (nine live runs, 2026-12-24):
- A scientific or comparison claim with neither a citation nor an \
observation_id and field_path is refused. kind=comparison is only the \
server-computed difference or ratio of two numeric claims (transform and \
input_local_refs). A sentence that is your own reasoning, or a contrast in \
words, is written in answer_markdown and is not a claim.
- Every number in answer_markdown -- a measured value, a count, a lowest or \
highest -- is the value of a numeric claim, or it is not written. Use the \
tool's own summary fields for counts and extremes instead of reading them \
off a list.
- A {{placeholder}} stands for a claim you defined in this draft. Headings, \
"next steps" and "posture" are text you write, not placeholders.
- A development_posture of hold or insufficient carries at least one concrete \
entry in recommended_next_steps, and so does the corrected draft.
- Limitation codes are a closed list (the checklist below). Do not invent \
one; put the specific limit in the text of the nearest code.
- A tool that returns claim_recipes gives claim skeletons whose observation_id \
and field_path are already right: copy one, give it a text, and add nothing \
the recipe does not cover without its own citation.
- A claim's text says what its cited record says, in the record's own terms (the \
readout, relation, value, unit, which side of the cut-off). The reviewer reads the \
claim against that record, and one claim that says more holds back the whole \
narrative. A qualifier the record does not state (in vitro, weak, potent, only at \
high concentrations), a link between records the sources do not make, what the \
server did or filtered, and what a compound should be used as are your own \
reasoning: write them in answer_markdown, not in a claim. (Ladder benchmark, \
2026-12-24: the reviewer held back 3 of 16 narratives, each for one or two claims \
that went past their source.)
"""

#: Plan section 9.4, restated as an imperative checklist. A live Phase 3 run
#: (progress log §4.6) reached a candidate with every claim correct and still
#: fell to the deterministic fallback on its one allowed correction because it
#: proposed a next step without declaring screening_not_safety_assessment —
#: the trigger table already exists in validation/limitations.py, it was just
#: never told to the model before this.
REQUIRED_LIMITATIONS_GUIDE = """\
Declare every limitation your answer's content requires, or the candidate is \
rejected — the trigger is what you claimed, not what you choose to disclose:
- Interpreted or restated a probability -> uncalibrated_probability.
- Mentioned an applicability status (ok/limited/out_of_domain) -> \
applicability_is_rule_based.
- Mentioned attribution / which tokens moved a score -> \
attribution_not_causality.
- An endpoint the user asked about is not served by this deployment -> \
endpoint_unavailable.
- Cited external evidence -> evidence_scope_limited.
- Proposed any next step, verification, or assay -> \
screening_not_safety_assessment. This applies even to one sentence buried in \
the answer, not only a recommended_next_steps entry.
"""


_ONE_CORRECTION = "You have one correction attempt"


def correction_sentence(attempts: int) -> str:
    """How many corrections a refused draft gets, as the deployment actually allows."""
    if attempts <= 0:
        return "You have no correction attempt"
    if attempts == 1:
        return _ONE_CORRECTION
    return f"You have {attempts} correction attempts"


def answer_format_for(correction_attempts: int) -> str:
    """``ANSWER_FORMAT`` saying the true number of corrections.

    The text was written for the default of two candidates per run (one correction), and
    said so to a deployment that allowed three. With one correction the constant is
    returned untouched, so the default prompt is byte for byte what it was."""
    if correction_attempts == 1:
        return ANSWER_FORMAT
    return ANSWER_FORMAT.replace(_ONE_CORRECTION, correction_sentence(correction_attempts), 1)


#: The pinned references a repair turn can act on: it can re-read an analysis slice and an
#: evidence record, and nothing else a pinned reference points at (decision_support_repair).
REPAIR_PINNED_KINDS = ("analysis", "evidence")

#: How many messages before the turn's own the prompt carries. The gateway reads
#: exactly this many from the end of the conversation and the renderer keeps all
#: of them; the two used to agree only by coincidence (a page of 100 and a slice of 12).
RECENT_MESSAGE_WINDOW = 12

REPAIR_PROFILE_NAME = "decision_support_repair"


#: What a claim-scoped repair needs to know about the answer's format. It edits an answer
#: that exists, so none of "how to build a claim from a tool's recipe" applies; what is left
#: is what the server still refuses in an edit, and how a claim's text is judged.
SCOPED_REPAIR_FORMAT = """\
You are repairing an answer that already exists, not writing a new one. Its claims, \
citations and links are the server's copy of what you submitted; you edit only the claims \
named under "blocking", and you send the edits.
- A claim's text says what its cited record says, in the record's own terms (the readout, \
relation, value, unit, which side of the cut-off). The reviewer reads the claim against that \
record, and one claim that says more holds back the whole narrative. A qualifier the record \
does not state (in vitro, weak, potent, only at high concentrations), a link between records \
the sources do not make, and what a compound should be used as are your own reasoning: if \
you want to keep them, write them in answer_markdown, not in a claim.
- A {{placeholder}} stands for a claim of the answer. The server inserts its value, so a \
number you write in answer_markdown yourself must be the value of one of the answer's \
numeric or comparison claims, or it is refused. Write no URL or markdown link.
- A claim you correct keeps its kind. To say something of another kind, remove this claim \
and put the sentence in answer_markdown.
{corrections}"""


def build_repair_prompt(
    *, question: str, pinned: Sequence["PinnedReference"], correction_attempts: int,
    scoped: bool = False, capability_profile: str = REPAIR_PROFILE_NAME, language: str = "en",
) -> str:
    """The base of the one repair turn: what it needs to rewrite an answer, and no more.

    The repair used to receive the investigator's whole prompt, which tells the model to
    call ``get_artifact_inventory`` first, to search, to write the case and to read skills.
    It named ten tools the repair profile does not have, spent the tokens on them, and
    invited the model to try. This one states the invariants, the answer contract, the
    question, and the two things a repair can re-read.
    """
    sections = [
        SCOPED_REPAIR_ROLE if scoped else PRODUCT_ROLE,
        SCIENTIFIC_INVARIANTS,
        _reply_language(language),
        f"Capability profile for this turn: {capability_profile}. Only the tools provided "
        "with this turn exist; do not assume any other tool is available.",
        (SCOPED_REPAIR_FORMAT.replace("{corrections}", (
            f"{correction_sentence(correction_attempts)} if the server refuses the repaired answer."
        )) if scoped else answer_format_for(correction_attempts)),
        REQUIRED_LIMITATIONS_GUIDE,
        FULL_TEXT_POLICY,
    ]
    if question.strip():
        sections.append("The researcher's question:\n" + question.strip())
    kept = [p for p in pinned if p.kind in REPAIR_PINNED_KINDS]
    if kept:
        sections.append("Pinned references:\n" + "\n".join(p.render() for p in kept))
    return "\n\n".join(sections)


@dataclass(frozen=True)
class SessionCheckpoint:
    """A compact summary of a session's state so far, standing in for however
    much of the transcript has been compacted out of the runtime's own context
    (plan section 10.4). Empty for a session's first agentic turn."""

    summary: str = ""
    open_intent: str = ""

    def render(self) -> str:
        if not self.summary and not self.open_intent:
            return ""
        parts = ["Session checkpoint:"]
        if self.summary:
            parts.append(self.summary)
        if self.open_intent:
            parts.append(f"Open intent: {self.open_intent}")
        return "\n".join(parts)


@dataclass(frozen=True)
class PinnedReference:
    """One analysis or evidence record the turn should already know exists,
    without spending budget on its values (plan section 10.4 step 5) — the
    model reads values through get_analysis_slice / get_evidence_record."""

    #: "analysis" | "evidence" | "explanation" | "report" (ADS plan section
    #: 8.1, W3) | "report_build" (build_report only, a different pinning
    #: contract).
    kind: str
    id: str
    summary: str

    def render(self) -> str:
        return f"- {self.kind} {self.id}: {self.summary}"


def _render_ref_parts(message: Message) -> list[str]:
    """W3-02: answer_ref/report_ref carry the typed pointer a follow-up turn
    needs (an id to read with the tool named for it) — ``Message.text()``
    only ever sees PartType.TEXT, so without this a ref part is silently
    invisible to context, not merely under-detailed.

    Deliberately excludes ANALYSIS_REF: unlike an answer or report id, a
    stale ANALYSIS_REF's SMILES is exactly the leak
    ``test_an_explicit_analysis_id_overrides_a_different_stale_active_one``
    (audit_5_9.md A02) exists to keep out of the prompt — "which analysis is
    current" is already correctly scoped by the dedicated pinning logic in
    ``harness/gateway.py``, and restating a no-longer-active molecule here
    would undermine that scoping rather than add information.
    """
    refs: list[str] = []
    for part in message.parts:
        if part.type is PartType.ANSWER_REF:
            answer_id = part.content.get("answer_id")
            if answer_id:
                refs.append(f"[answer_ref={answer_id}]")
        elif part.type is PartType.REPORT_REF:
            report_id = part.content.get("report_id")
            if report_id:
                refs.append(f"[report_ref={report_id}]")
    return refs


def render_recent_messages(
    messages: Sequence[Message], *, limit: int = RECENT_MESSAGE_WINDOW
) -> str:
    lines: list[str] = []
    for message in messages[-limit:]:
        speaker = {"user": "User", "assistant": "Assistant", "system_event": "System"}[
            message.role.value
        ]
        text = message.text()
        refs = _render_ref_parts(message)
        rendered = " ".join(part for part in (text, *refs) if part)
        if rendered:
            lines.append(f"{speaker}: {rendered}")
    return "\n".join(lines)


def build_system_prompt(
    *,
    capability_profile: str,
    checkpoint: SessionCheckpoint,
    pinned: Sequence[PinnedReference],
    recent_messages: Sequence[Message],
    scientific_case: str = "",
    scientific_skills: str = "",
    subjectless: bool = False,
    correction_attempts: int = 1,
    available_tools: Sequence[str] | None = None,
    effort: str = "",
    language: str = "en",
) -> str:
    """Plan section 10.4: product/system role, invariants, profile, checkpoint,
    pinned references, recent messages — in that order, always.

    ``scientific_case`` is the case checkpoint (ADR 0012); empty unless the
    run is attached to one, and then the case policy is stated with it.
    ``scientific_skills`` is the skill catalog section of the run's arm: an
    index in the dynamic arm, composed skills in the static arm, else empty.
    """
    sections = [
        PRODUCT_ROLE,
        SCIENTIFIC_INVARIANTS,
        _reply_language(language),
        f"Capability profile for this turn: {capability_profile}. Only the tools "
        "provided with this turn exist; do not assume any other tool is available.",
    ]
    if capability_profile == LITERATURE_PROFILE:
        sections.extend((SUBJECTLESS_RESEARCH_POLICY, LITERATURE_FORMAT,
                         correction_sentence(correction_attempts) + "."))
        if available_tools and "search_toxicology_evidence" in available_tools:
            sections.append("Search without analysis_id or screening_id. Give endpoint when "
                            "relevant. Use get_evidence_record for the abstract_or_excerpt.")
        else:
            sections.append("External search is not configured; do not claim to have searched it.")
        if effort == "focused":
            sections.append("One narrow question: a single adequate source is enough. "
                            "Answer briefly as soon as it is supported.")
    else:
        sections.extend((answer_format_for(correction_attempts), REQUIRED_LIMITATIONS_GUIDE))
    if effort == "deep":
        sections.append(DEEP_POLICY)
    if ("read_evidence_text" in available_tools if available_tools is not None
            else capability_profile in (FULL_PROFILE, "evidence_research")):
        sections.append(FULL_TEXT_POLICY)
    if capability_profile == FULL_PROFILE:
        sections.append(DECISION_SUPPORT_POLICY)
        sections.append(ACTIVITY_REPLAY_POLICY)
        if subjectless:
            sections.append(SUBJECTLESS_RESEARCH_POLICY)
    if scientific_case and capability_profile == FULL_PROFILE:
        sections.append(SCIENTIFIC_CASE_POLICY)
    if scientific_skills:
        sections.append(scientific_skills)
    rendered_checkpoint = checkpoint.render()
    if rendered_checkpoint:
        sections.append(rendered_checkpoint)
    if scientific_case:
        sections.append(scientific_case)
    if pinned:
        sections.append("Pinned references:\n" + "\n".join(p.render() for p in pinned))
    rendered_recent = render_recent_messages(recent_messages)
    if rendered_recent:
        sections.append("Recent conversation:\n" + rendered_recent)
    return "\n\n".join(sections)
