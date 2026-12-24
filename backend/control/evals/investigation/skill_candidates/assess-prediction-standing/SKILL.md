---
name: assess-prediction-standing
description: Use when the question is whether a hERG prediction can be trusted, whether hERG liability is a concern for a compound, or what independent evidence says about the predicted label -- for a drug with a long literature or one a regulator announced last month. Helps climb the evidence ladder in order, keep a neighbour's number or a clinical QT sentence from becoming a verdict, and say plainly what is missing.
---

# Assess a prediction's standing

The predictor gives a number. This skill is about the second question: does
independent evidence, from outside the model, bear on **that number**? It is not
a safety assessment and not a ruling on the compound.

## When this applies

- "Should we trust this hERG result?", "is hERG a concern for X?", "is the
  prediction wrong?" -- for any compound, famous or just announced.
- Not for a question that only asks for the predicted value or the label.

## One path, not two modes

Do not decide first whether the compound is "known" or "new". Call
`assess_prediction_standing` with no arguments. The server climbs four rungs and
reports every one, searched-and-empty included; the **mode** it returns
(`direct`, `indirect`, `none`) is what the climb found, not a guess made before it.

| Rung | What it holds | What it may become |
|---|---|---|
| `measured_here` | a comparable measurement of **this** molecule (IC50, human hERG, a number) | the only thing that yields a verdict |
| `recorded_here` | a label or a regulator's letter about this molecule | context |
| `measured_nearby` | another molecule's measurement, with its similarity | a proposal |
| `mechanism` | theory you retrieved | a proposal |

## What to do with each mode

**`direct`** -- a measurement of this molecule decides. Say what it says, with
its relation and unit, and cite the observation field (for example
`rungs.measured_here.findings.0.value`). If the verdict is `undetermined` anyway,
say why from `why_undetermined`: a bound that straddles the cut-off settles
nothing; two direct measurements on opposite sides are for a person to weigh, and
you do not choose between assays.

**`indirect` or `none`** -- no measurement of this molecule settles it. Before
you stop, there are two things worth the budget:

1. *Literature values.* Names for the molecule are in the result's `identity`.
   Search with them, read the records, and if a paper states this molecule's hERG
   IC50, call the tool again with `transcribed` -- the number exactly as written,
   its unit, relation and readout. The server checks the number is in the record
   and that the record was assessed as about this compound. An IC50 is the only
   readout that sets against the label.
2. *Mechanism.* Retrieve theory (see `references/herg-mechanism-retrieval.md`),
   read it, and pass the record ids as `theory_evidence_ids`. Then argue from the
   structure -- which features the retrieved records name, and whether this
   molecule has them -- as a **proposal**. The server cannot judge that argument,
   so it is yours to state with the limits visible.

## Words

Use what the result's `may_say` allows; avoid what `must_not_say` lists.

- A **determinate verdict** may be said as "corroborated" or "contradicted by a
  measured value of this molecule", with the value.
- An **undetermined verdict** is not a failure: "no comparable measurement of this
  molecule settles the prediction; <why>". A neighbour's value is "suggests", with
  its similarity and molecule beside it, never "the prediction is wrong".
- A **label's QTc sentence** says what happened in patients at a dose. It is not
  the channel's potency: sotalol is a weak hERG blocker and a torsadogen. Report
  it as context, in the regulator's words, and never as a hERG IC50.
- A **regulator's remark** that a sponsor's in vitro hERG study was inadequate is
  a statement about that data, not a potency.
- **Recently approved or rejected compounds:** the sources read here are the
  label text and complete response letters. They rarely hold an in vitro hERG
  number; that sits in the review documents, which are not read. Say so.

## The explainer is a second, separate instrument

The result carries `explainer_standing`. State it as a statement of how well the
highlight has been shown to track the model, without interpreting the highlight.
Do not use the highlight as evidence for or against the prediction, and do not
let a clinical or neighbour finding "explain" it.

## What to say at the end

1. The predictor's value, with its applicability limitation.
2. The explainer's standing.
3. The verdict and mode, and the state of each rung (`found`, `empty`,
   `unavailable`, `not_run`) -- an `unavailable` source is one that could not be
   asked, which is not the same as one with nothing.
4. If `undetermined`, what is missing, from `missing`.

## Signs to change direction

- A source is `unavailable`: say so, and do not reason as if it were empty. The
  tool reuses answers within a run; `refresh` asks again.
- The researcher restricted the compound to internal data: the tool is refused.
  Answer from the predictor and say nothing was looked up.
- You are about to write "contradicts" or "confirms" about a neighbour, a class or
  a label: stop and use `may_say`.
