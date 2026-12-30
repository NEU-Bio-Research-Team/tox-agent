# The evidence ladder: what the agent can say about a prediction

Written for the people who read the agent's answers and the engineers who maintain
it. Decision record: [ADR 0017](../adr/0017-evidence-ladder.md). Code:
`domain/standing.py`, `application/investigation/standing_assessment.py` (the workflow),
`tools/definitions/standing.py` (the tool's schema and the view the model is shown),
`research/providers/chembl.py`, `research/providers/openfda.py`.

## The question it answers

The predictor gives a number. The agent's job, for one hERG prediction, is to say
whether independent evidence from outside the model bears on **that number**, and
to say how far that evidence is allowed to go. It is not a safety assessment of the
compound.

It works the same way whether the compound has fifty years of literature or was
announced by a regulator last week, because the agent cannot know which at the
start: finding out is the work. So there is one path and four rungs, and the
answer reports every rung, including the ones that found nothing.

## The four rungs

| Rung | What is on it | What it can become |
|---|---|---|
| `measured_here` | A **comparable measurement of this molecule**: same structure, human hERG, an IC50, a number | The only source of a verdict |
| `recorded_here` | A label passage or regulator's letter about this molecule, or a ChEMBL row of it in another readout (Ki, percent inhibition) | Context |
| `measured_nearby` | A comparable measurement of **another molecule**, with its similarity | A proposal |
| `mechanism` | Theory the agent retrieved (pharmacophore, binding-site structure, guidance) | A proposal |

Each rung ends in one of four states: `found`, `empty` (asked, answered, nothing
usable), `unavailable` (could not be asked; says nothing about the world) and
`not_run`. The agent must not reason about an `unavailable` rung as if it were empty.

## The three outcomes

| Verdict | Means |
|---|---|
| `corroborated` | A comparable measurement of this molecule is on the same side of the cut-off as the prediction |
| `defer` | A comparable measurement of this molecule is on the other side |
| `undetermined` | None exists, or none settles it (a bound that straddles the cut-off, a unit the product cannot place), or two direct measurements disagree |

The cut-off is the project's declared label rule, `IC50 < 10 µM`. It is a property
of the label, not a safety threshold. `> 30 µM` against it is a determinate no; `<
30 µM` is undetermined.

`mode` says what the climb found: `direct` (a comparable measurement of this
molecule exists), `indirect` (only records about it in another form, other
molecules' values, or theory), `none` (nothing on any rung).

## What the agent can and cannot do

| Situation | What the agent can do | What it cannot do |
|---|---|---|
| **A known compound with measurements** (terfenadine: 20 comparable IC50 rows from 16 documents, 8.9 to 1200 nM) | Give a verdict from the measured values, with their relation, unit and source; say how many independent documents; list the rows ChEMBL itself distrusts as excluded | Choose between assays that disagree. It says they disagree and lists both |
| **A known compound whose measurements are not IC50** (sotalol: four ChEMBL rows, none an IC50 with a value) | Say that no comparable measurement was found, show the rows that exist and their readouts, and show what the label says clinically | Turn a label's QT warning into a potency, or the absence of an IC50 into "not a blocker" |
| **A compound a regulator just approved** (seven labels from 2026-11 and 2026-12 read) | Quote the label's cardiac electrophysiology sentence, with its section and application number, as context | Find an in vitro hERG number in it: none of the seven mentions hERG. Those numbers sit in the FDA review documents, which are not read |
| **A compound a regulator rejected** | Quote what a complete response letter says about cardiac safety when it says anything | Expect much: none of the 44 letters dated 2026 mentions QT or hERG |
| **A compound nobody has measured** | Say `undetermined`, name what would settle it (an IC50 at the cut-off), show close neighbours' values as a proposal, and argue from retrieved mechanism as a proposal | Say the prediction is wrong or right |
| **Any compound, the explainer** | State how the explainer has been measured (on hERG its top atoms did not beat random atom deletion: 15 of 34 molecules) | Use the highlight as evidence, or refute the explainer from a measured value: nothing in the product does |

Two limits apply to every row:

- The agent's reading of a structure for rung four is its own, not a tool's. The
  server records that theory was retrieved and by which records; it cannot judge the
  argument. The reviewer can refuse the argument; no code can.
- A new compound's neighbours come from ChEMBL's fingerprint similarity at 70 % or
  more. A fingerprint scores a stereoisomer at 100 %, so an enantiomer appears as a
  neighbour at similarity 1.0 with its own parent id, never as the same molecule.

## What the answer contains

1. The predictor's value, with its rule-based applicability limitation.
2. The explainer's standing, as a statement.
3. The verdict and mode, and the state of every rung and lookup.
4. If `undetermined`, what is missing.

## How it runs

```
the run's bound analysis ──► its hERG prediction (read by the server, not named by the model)
        │
        ├─ PubChem ──► InChIKey; names of every record with the same connectivity
        │
        ├─ ChEMBL  ──► molecule by InChIKey ──► hERG rows of its parent        (rung 1, 2)
        │          └─► similar molecules    ──► their hERG rows                 (rung 3)
        │
        ├─ openFDA ──► label passages and complete response letters, by name   (rung 2)
        │
        └─ model   ──► `transcribed` values (checked against their record), `theory_evidence_ids`
                       │
                       ▼
          domain/standing.py (no model, no network)
                       │
                       ▼
   one observation: verdict, mode, rungs, readings, explainer standing, may_say / must_not_say
```

Calling the tool with no arguments does the lookups. A second call that only adds
`transcribed` or `theory_evidence_ids` reuses the first call's answers within the
run (an `unavailable` source is asked again; `refresh` asks all again).

**Identity.** A molecule is the same when ChEMBL's parent molecule for the
submitted structure's InChIKey is the row's parent: a salt is the same molecule, an
enantiomer is not. openFDA has no structure, so it is searched by product name,
and only names that a regulator could have written (letters and hyphens; no CAS,
UNII, ATC, systematic or vendor catalogue name). Names come from PubChem records
of the same connectivity, not from the question. If none can be established the
lookup is `unavailable`, not `empty`.

**Comparable.** The prediction's scope is human hERG, readout IC50. A record is
comparable when `EvidenceScope.compare(measurement=True)` finds no differing axis
and every group (outcome, subject, method) is covered. A Ki, an AC50 or a percent
inhibition of the same molecule is not, and sits on `recorded_here`.

**Words.** The result carries `may_say` and `must_not_say`; and `readings`, short
sentences saying what each verdict, mode and state means, so that a claim about
meaning cites a field instead of adding a gloss the reviewer will hold back.

## What is enforced and what is not

| Rule | Enforced by |
|---|---|
| Only a comparable measurement of this molecule yields a verdict | Code: `standing.assess`, with unit tests per rule |
| The prediction and the cut-off are the server's, not the model's | Code: the tool takes neither |
| A transcribed number appears in its record; `this_molecule` needs a record assessed `direct` | Code, checked per call |
| A neighbour's reading has no verdict field | Code and test |
| Searched-and-empty differs from could-not-ask | Code; four states |
| A researcher's data scope blocks every lookup | Code: `tool_denied` before any request |
| The answer uses `may_say` and avoids `must_not_say` | **Not code.** The result states it; the reviewer judges the claims; a model can still over-claim in prose |
| A claim about a verdict is supported | The reviewer, which is given the rule and the findings (`claim_review._standing_bundle`) |
| The argument from mechanism is sound | Nobody. It is labelled a proposal |

## Known gaps

- **No in vitro hERG numbers for just-approved drugs.** They are in the FDA review
  PDFs (Drugs@FDA), which openFDA does not serve. Reading them is the largest gap.
- **A paper can count twice.** A value the model reads in a Europe PMC record and the
  same experiment curated into ChEMBL carry different origins (a PMID and a ChEMBL
  document), so `independent_origins` can overstate. Mapping one to the other needs
  ChEMBL's document-to-PMID table.
- **Names only.** A label without a PubChem synonym match is not found.
- **Stereochemistry.** A structure submitted without stereo resolves to ChEMBL only
  if ChEMBL holds the unspecified form; a stereo-defined ChEMBL record appears as a
  neighbour at 1.0.
- **ChEMBL is slow and erratic**: 28 s and 35 s lookups and a 500 were seen on one
  day. The tool budget is 150 s; failure is `unavailable`.
- **The unavailable source is not yet written to the gap ledger**, so a run that
  ends with a source down reports `insufficient_evidence` rather than
  `provider_failure`.
- **No progress label in the interface.** The tool shows as the generic "processing"
  activity; the frontend has no translation key for it.
- **The tool schema adds to a prompt that is already mostly tool schemas** (the
  investigator's prompt was 22,483 estimated tokens against a 2,500 target, 81 % of it
  schemas, on 2026-12-24). The description was shortened, not removed.
- **A structure PubChem has no record of cannot reach rung one** (10% of a med-chem test set).
  The InChIKey comes from PubChem; without it ChEMBL's exact-molecule lookup is not asked,
  although ChEMBL probably holds the molecule. Neighbours are still asked.
- **Benchmarked once, 2026-12-24** (report: `docs/results/ladder-benchmark-2026-12-24.md`, kept with the internal measurement reports): the rule
  matches ChEMBL's data on known compounds (circular by construction), and on eight
  predictor-error cases the ladder arm's narratives were withheld more often than without it.
  Read the report before relying on either.
- **Nothing here is benchmarked on a compound nobody has measured.** No arm, no false-alarm rate, no catch rate. The
  live checks below are existence proofs, not measurements.

## Live checks, 2026-12-24

Real predictor, real model (the operator's `qwen/qwen4-35b-a3b`), real PubChem,
ChEMBL, openFDA and Europe PMC, `strict-reviewed-v2`. Every figure below is a
count from one run, not a rate.

| Compound | Ladder result | Answer |
|---|---|---|
| Terfenadine | `corroborated`, `direct`: 16 documents, all active, 8.9 to 1200 nM; openFDA `empty` (no current label); nine neighbour rows | Three runs. The first ended in the deterministic fallback after two rejected drafts. In the other two the model wrote a complete answer, but the reviewer still held three claims (then one) after the single repair, so the policy withheld the narrative and the researcher would have been shown the confirmed facts only: 13 of them in the second run, each with its field path |
| Sotalol (the repo's predictor false-negative case) | `undetermined`, `indirect`: ChEMBL answered with four rows, none an IC50, so `measured_here` is `empty` and the rows sit on `recorded_here`; ten openFDA label passages (a boxed warning on life-threatening proarrhythmia with QT prolongation among them) | Two runs. The first exposed two flaws (below); the model had declared a qHTS potency of 4.47 µM to be an IC50 and the ladder said `defer`. After the fixes the second run published a full answer that passed review after one repair (13 of 13 claims supported): the score is "an unverified in-silico signal", the boxed warning is "context only, cannot corroborate or contradict", the explainer is stated, and "do not let the non-blocker score stand in for verification" |
| Tirabrutinib (approved 2026-12-03) | `undetermined`, `indirect`, `no_direct_measurement`; ChEMBL `empty`; openFDA `found`: one label passage (clinical pharmacology, QTc > 20 ms not observed) | Four runs, all ended in the fallback: the model's drafts failed the hard validator on answer format (placeholder names, a comparison claim with no citation, an invented limitation code). The drafts' content said what the architecture intends: no measurement settles it, the label sentence is context and not potency, measure an IC50 |

### After the answer-contract guidance (same day, same model)

The first nine runs lost 26 drafts to the answer contract (7 claims with no basis, 6
numbers in prose that were not claims, 4 postures without next steps, 3 invented
limitation codes, 2 unread quotations, 2 unknown placeholders, 2 others). Three
things were added, by where the model reads them:

1. **The refusal message carries the fix.** `claim_has_no_basis` says what a
   comparison claim is and what to do with a sentence that has no source;
   `unknown_limitation_code` lists the valid codes; `answer_placeholder_unknown`
   and `development_posture_invalid` say what to send instead.
2. **A checklist in the answer-format section of the system prompt**
   (`ANSWER_FORMAT`): the six refusals that recurred, and "you have one correction
   attempt".
3. **`claim_recipes` in the tool result**: claim skeletons (kind, observation,
   field path) for the verdict, the mode, every rung and lookup state, the counts and
   extremes, the cut-off, the meaning of each outcome, and the explainer. A draft
   built only from them is accepted by the validator (a test).

And the reviewer was given what it had been missing: every rung's state, the
mechanism rung, and the explainer standing.

Four reruns of the same questions: 3 refusals in total (two comparison claims with no
basis, one unread quotation), each fixed by the one correction; three published
with every claim supported (22 of 22 for tirabrutinib, 18 of 18 for terfenadine, 21
of 21 for sotalol); the fourth, before the reviewer fix, published its confirmed
facts only. Four runs on one model are not a benchmark, and the changes went in
together, so which one did the work is not known.

What these runs found in this implementation, all fixed and each covered by a test
afterwards: a rung reported `found` because its source answered, so sotalol came back
`mode: direct` beside `no_direct_measurement`; a number's readout was whatever the model
declared, so a Potency became an IC50 and set a verdict (the readout must now be written
beside the number in its record); a value could be transcribed again from a record the
tool had already read; an openFDA query
written with `+OR+` that matched nothing; a name list filled with vendor catalogue
numbers before the drug's own name; a "searched by name" detail that listed names
which were never sent; claims held back because a verdict's meaning, its unit, and
its extremes were not fields; regulator passages that could never be quoted.

What they did not settle: whether a stronger model passes the answer validator on
a compound with no measurement. That is the question for the first ablation.

## Configuration

| Variable | Default | Effect |
|---|---|---|
| `TOXAGENT_INDEPENDENT_EVIDENCE` | `on` | `off` removes the tool; nothing is sent to ChEMBL or openFDA |
| `TOXAGENT_CHEMBL_URL`, `TOXAGENT_OPENFDA_URL` | public endpoints | Service roots |
| `TOXAGENT_INDEPENDENT_EVIDENCE_HOSTS` | `www.ebi.ac.uk,api.fda.gov` | Hosts a lookup may reach |
| `TOXAGENT_INDEPENDENT_EVIDENCE_SIMILARITY` | `70` | Neighbourhood floor, in percent. A policy choice, recorded on every result |
| `TOXAGENT_INDEPENDENT_EVIDENCE_NEIGHBOURS` | `8` | At most this many neighbouring molecules are kept |

The structure's SMILES and InChIKey go to ChEMBL (EBI) in the request path; product
names go to openFDA. A case the researcher restricted to internal data sends neither.
