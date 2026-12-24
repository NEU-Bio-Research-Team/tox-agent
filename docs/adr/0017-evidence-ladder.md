# ADR 0017 — One evidence ladder, not a known-compound mode and a new-compound mode

**Status:** accepted · **Date:** 2026-12-24

## Context

[Evidence-based deferral](../research/evidence-based-deferral.md) turns one measured
value of a molecule into a three-valued verdict on one prediction. That works for a
compound somebody has measured. The owner wanted the agent to serve two situations:

1. a compound with a long literature, where the knowledge base can be set against
   the predictor and its explainer;
2. a compound a regulator just announced, approved or rejected, where no database
   holds a value for it and the agent has to work from foundational knowledge, as a
   proposal.

A review of the first draft of this plan, which read the project's result files
before answering, made four points that this decision follows:

- The agent does not know at submission time which situation it is in. Deciding
  that *is* the work. A classifier at the head of two branches commits to a story
  and then looks for support.
- A third outcome is needed beside "corroborated" and "defer": **undetermined**.
- "Predictor wrong" and "explainer wrong" are different instruments. The first is
  refuted by a measured value; the second cannot be, and the project has already
  measured the served explainer to be no better than random atom deletion on hERG
  (15 of 34 molecules, `backend/predictor/evals/xai/results/herg-20260909.json`).
- An agent that draws "what the number should be" without a measurement behind it
  is the failure the false-alarm rate exists to catch.

What was measured on 2026-12-24 about the sources:

| Source | Finding |
|---|---|
| openFDA labels of seven drugs approved 2026-11-09 to 2026-12-04 | Each has a clinical QTc statement; none mentions hERG |
| openFDA complete response letters, 44 dated 2026 | None mentions QT, hERG or torsades; nine letters over all years mention hERG, QT prolongation or QTc |
| ChEMBL, sotalol (CHEMBL471 and its hydrochloride) on hERG | Four rows, none an IC50 with a value |
| ChEMBL, terfenadine on hERG | 31 rows kept: 20 comparable IC50 rows from 16 documents (8.9 to 1200 nM) and 11 in other readouts (Ki, percent inhibition, potency); rows ChEMBL flags as potential duplicates (at least five) were excluded |
| ChEMBL web service | A lookup took 28 s, an activity query 35 s, a similarity search 1 s, one filtered query answered 500 |

## Decision

**One path.** `assess_prediction_standing` climbs four rungs for every subject and
reports all of them, searched-and-empty included. "Known" and "new" are the
*outcome* of the climb (`mode`: `direct`, `indirect`, `none`), never a decision
taken before it.

| Rung | Holds | May become |
|---|---|---|
| `measured_here` | a comparable measurement of this molecule | the only source of a verdict |
| `recorded_here` | a label or letter about it, or a row of it in another readout | context |
| `measured_nearby` | another molecule's measurement, with similarity | a proposal |
| `mechanism` | retrieved theory | a proposal |

**Verdict and proposal use different words.** The verdict is `corroborated`,
`defer` or `undetermined` (`domain/deferral.py` over `measurement_value.py`). A
neighbour's reading carries a side (`active`/`inactive`/`unsettled`) and a vote
direction (`supports`/`opposes`/`mixed`/`silent`), never `defer`. A clinical QT
statement is not a hERG potency: sotalol is a weak blocker and a torsadogen.

**The rule is code.** `domain/standing.py` has no model and no network. The tool
reads the prediction from the run's own artifact (the model cannot name it or the
cut-off), resolves identity from the structure (InChIKey through PubChem, then
ChEMBL's parent molecule, so a salt is the same molecule and an enantiomer is not),
and persists the result as an observation a claim can cite. The reviewer is given
the rule and the findings, as it is for an exposure margin and its inputs.

**The model reads; the server checks.** Values the model finds in literature go
back through `transcribed`: the number must appear in the cited record as written,
and `this_molecule` is accepted only for a record the relevance policy assessed as
direct.

**A source that could not be asked is not an empty source.** Each lookup ends
`found`, `empty`, `unavailable` or `not_run`. openFDA is searched by product name
only; when no name can be established the lookup is `unavailable`.

**The explainer is stated, not interpreted.** The result carries
`explainer_standing` from `domain/explainer_validation.py`. There is no code that
refutes an explainer from a measured value, and none was written.

## Consequences

- A newly approved compound will usually come back `indirect` or `none` and
  `undetermined`. That is the honest result, and the answer says what would settle it.
- Rung four is not computed. The server records that theory was retrieved and
  by which records; the argument from structure is the model's, labelled a proposal.
  The reviewer can refuse it; no code can.
- Names from the question are not used to search: a name steers identity. Names
  come from PubChem records of the *same connectivity* as the submitted structure.
- Structure and InChIKey go to ChEMBL (EBI) in a GET path, and product names go
  to openFDA. Both are off when `TOXAGENT_INDEPENDENT_EVIDENCE=off` and refused for a
  case the researcher restricted to internal data.
- `assess-prediction-standing` is written as a skill candidate and **not shipped**:
  the catalog holds only skills that passed their ablation. The tool result and the
  goal contract carry the rules the product depends on.
- Enforcement is partial and is stated in
  [evidence-standing.md](../agent-layer/evidence-standing.md#what-is-enforced-and-what-is-not).

## Alternatives rejected

- **Two branches behind a classifier.** Rejected above.
- **A verdict from an analogue.** A close analogue can differ by one group that
  dominates hERG potency. A vote of neighbours is reported with their values, and
  `mixed` is an answer.
- **Four tools (search, read, normalise, compare).** Each step was a model turn on
  work that is deterministic once the sources answer. The tool schemas were already
  most of the investigator's prompt.
- **RDKit in the control plane** for structure features and similarity. It would
  cross the boundary of [ADR 0001](0001-three-boundary-topology.md). ChEMBL's own
  similarity search and PubChem's properties were used instead.
- **Reading the FDA review PDFs** (Drugs@FDA), where in vitro hERG IC50s sit. Not
  built; it is the largest known gap for the regulator-announced case.
