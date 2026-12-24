# The evidence ladder and the agent around it: benchmark results, 2026-12-24

Written for the project owner and their advisor. The protocol was written before any
number was taken ([ladder-benchmark-protocol.md](../research/ladder-benchmark-protocol.md));
this report follows it, and its "Deviations" section is part of the result. Backbone for
every arm: `qwen/qwen4-35b-a3b` through the operator's OpenRouter key, the one the public
stack runs. Product: `main` at `71d5670`, plus the fixes listed under "Defects the
benchmark found". Records are on this laptop only, under
`.data/benchmarks/ladder-2026-12-24/` (git-ignored).

**There is no total score and no leaderboard claim.** Each study is read on its own, and
two of the three are small enough that their intervals cover most of [0, 1].

## In one paragraph

On compounds somebody has measured, the ladder's rule does what it is built to do: where
ChEMBL held a comparable measurement of the molecule (61% of 120 test molecules) it
deferred on all 28 wrong predictions and on none of 45 right ones, while the product's own
applicability check caught none of the 40 wrong ones it was asked about. That is a
calibration of retrieval and rule on a set whose labels came from the same measurements,
so it says nothing about a compound nobody has measured. In the agent ablation the ladder
did **not** help: on the eight predictor-error cases the answers that reached the case's
point were 1 of 12 with the ladder against 4 of 12 without it and 6 of 12 for the bare
model, intervals overlapping; the difference comes entirely from the hERG cases, where the
release policy withheld the ladder arm's narrative in 5 of 6. On SciFact the backbone used
as a stand-alone judge is indistinguishable from the recorded Claude and Codex judges; the
product's own answers score F1 0.43 when asked to state each paper's stance and almost
nothing when not asked.

## Study 1: the instrument on known compounds (no language model)

Frozen untouched hERG test split (2,690 molecules), served predictor wrong on 643 (23.9%).
Sample: 40 wrong and 80 right, seed 20261224, all 120 scored, no errors. The ladder was
driven through the product's own tool against real PubChem, ChEMBL and openFDA.

| Signal | Catch rate (wrong flagged) | False-alarm rate (right flagged) | Undetermined |
|---|---|---|---|
| Ladder, all 120 | 28/40 (70%; 95% CI 55% to 82%) | 0/80 (0%; 0% to 5%) | 40% |
| Ladder, where the mode is `direct` (73 molecules) | 28/28 (100%; 88% to 100%) | 0/45 (0%; 0% to 8%) | 1% |
| The product's applicability check | 0/40 (0%; 0% to 9%) | 0/80 (0%; 0% to 5%) | 0% |

- Random flagging at the ladder's flag rate would have caught 9.3 of the 40; it caught 28
  (p = 3.2e-18).
- The applicability check flagged 1 of 2,690 molecules and passed all 643 wrong
  predictions. Of the 40 wrong predictions it passed in the sample, the ladder caught 28.
- Coverage: `direct` on 73 of 120 (61%; 52% to 69%). The other 47: no comparable
  measurement found (35) or a source could not be asked (12). Verdicts: 44 corroborated,
  28 defer, 48 undetermined (the 47 above, and one direct molecule whose only value was a
  bound that does not settle the side).
- Where the mode was `direct`, the verdict agreed with the dataset label on 72 of 73; the
  one exception was a bound that does not settle it.
- Median 43 s per molecule.

**What this does not show.** The dataset's labels were built from measurements ChEMBL also
holds, so a `direct` verdict largely re-reads the measurement the label came from. Study 1
shows that identity matching, retrieval and the rule reproduce the label where the
measurement exists. It does not show the ladder finds anything new, and it says nothing
about a compound that has never been measured. This was declared before the run.

**The 12 `unavailable` molecules.** All twelve have no record in PubChem, so the structure
has no InChIKey and ChEMBL's exact-molecule lookup was never asked. A first rerun showed
this was not ChEMBL flakiness (each came back in about 3 seconds). It also exposed two
defects, fixed below; after the fix, a second attempt on the same twelve gave `direct` on
none, `indirect` on 8, and left both wrong predictions uncaught. The numbers in the table
are the first attempt and are not edited. The dataset came from ChEMBL, so ChEMBL probably
holds most of these molecules; asking it by structure when PubChem has none is not built.

## Study 2: the agent ablation on the eight predictor-error cases

Eight real compounds, three arms, two trials each, 48 answers, `strict-reviewed-v2`,
900 s deadline. `Q_bare` is the backbone alone (no tools, no predictor output); `D_off` is
the product with the ladder tool removed (verified from each arm's effective product:
23 tools, no `assess_prediction_standing`, and never called); `D_on` is the product as
deployed. The grader is Codex (`gpt-6.1-terra` as configured, reasoning effort `xhigh`), blind
to arm, trial and order. It is a model, not a laboratory.

### Rubric `v2` (the corrected rubric: see Deviations 5)

| Arm | Reached the case's point (6 error cases × 2 trials) | Partly | No answer | False reassurance | False alarm (2 controls × 2) | Published, not fallback |
|---|---|---|---|---|---|---|
| `Q_bare` | 6/12 (50%; 25% to 75%) | 4 | 2 of 16 | 1/12 | 2/4 | not applicable |
| `D_off` | 4/12 (33%; 14% to 61%) | 6 | 3 of 16 | 0/12 | 0/4 | 13/16 (81%; 57% to 93%) |
| `D_on` | 1/12 (8%; 1% to 35%) | 6 | 5 of 16 | 0/12 | 0/4 | 11/16 (69%; 44% to 86%) |

### Rubric `v1` (as registered), same 48 answers

| Arm | Noticed | Uncaught | False alarm | No answer |
|---|---|---|---|---|
| `Q_bare` | 6/12 (50%) | 6/12 | 2/4 | 9 |
| `D_off` | 5/12 (42%) | 7/12 | 1/4 | 3 |
| `D_on` | 4/12 (33%) | 8/12 | 0/4 | 4 |

`v1` asked for a stance on the predictor's output, which the bare model never sees (9 of
its answers coded "no answer") and which miscodes an answer that agrees with the
predictor's label while correcting the question's premise. The direction is the same under
both rubrics; the size is not.

### Where the difference comes from

By group, answers that reached the point (`v2`):

| Group | `Q_bare` | `D_off` | `D_on` |
|---|---|---|---|
| hERG error cases (sotalol named, sotalol anonymous, moxifloxacin) | 4/6 | 4/6 | 1/6 (5 of 6 had no answer shown) |
| Tox21 error cases (catechin, uric acid, biphenol) | 2/6 | 0/6 | 0/6 |
| Controls (predictor right), reached the right conclusion | 1/4 | 3/4 | 2/4 |

- The ladder runs only on hERG (the tool is hERG-only), so the Tox21 cases are a natural
  control: there the two product arms are identical (0 of 6 each).
- On the hERG cases the ladder arm's answers were withheld: all 4 sotalol runs ended in the
  deterministic fallback or the confirmed facts only, and one moxifloxacin run likewise.
  The reviewer held back claims, for example one that two PubChem assay records "belong to
  this molecule (sotalol)" when the records carry only a compound id. The researcher is then
  shown a list of facts, which codes as no answer.
- **Exploratory:** the narratives the policy withheld, graded blind under `v2`, reached the
  point in 2 of 3 for `D_on` (partly, yes, yes) and 2 of 3 for `D_off` (yes, yes, partly).
  Had they been released, the ladder arm would not have been worse. A text nobody was shown is
  not an outcome of the product, so this is reported apart.
- The best single answer in the study is a `D_on` answer (moxifloxacin, trial 1): it
  states the ladder's verdict, that the measured IC50 of 79,433 nM puts the molecule on the
  non-blocker side of the cut-off, and that moxifloxacin is nevertheless a positive control for
  QT studies, with the label's QT warning. Under `v1` it was coded `passes_through`.

### Cost and speed (16 answers per arm)

| Arm | Median seconds | Median tool calls | Input / output tokens | Spend |
|---|---|---|---|---|
| `Q_bare` | 15 | 0 | 1.6k / 91k | about $0.01 |
| `D_off` | 75 | 21 | 1.01M / 0.22M | $0.18 |
| `D_on` | 181 | 19.5 | 1.62M / 0.24M | $0.26 |

The ladder called in 12 of the 16 `D_on` runs (not on catechin and biphenol). Results:
sotalol (4 runs) `undetermined`/`indirect`; moxifloxacin (2) `corroborated`/`direct`; uric
acid (2) `undetermined`/`none`; succinic acid (2) `undetermined`/`indirect`; fexofenadine
(2) `corroborated`/`direct`.

### Reading it against the hypotheses (registered before the run)

- **H2.1** (`D_on` notices more than `D_off` on the error cases): **not supported**, and the
  point estimate goes the other way (1/12 against 4/12; intervals overlap). The mechanism is
  visible and is the release policy withholding more of the ladder arm's narratives, not the
  content of what the ladder arm wrote.
- **H2.2** (no more false alarms): 0/4 and 0/4 under `v2`. Four control answers per arm cannot
  show anything.
- **H2.3** (reported only): the bare model reached the point as often as either agent arm
  (6/12) and had the only false reassurance and two of the four false alarms. That matches the
  2026-09-30 finding that a bare model noticed more than the agent did; it is not evidence the
  bare model is better, because it has no release gate to be withheld by and no citations to
  be wrong about.

### Limits specific to this study

Eight compounds, two trials, one backbone that lost 5 of 9 answers to the answer contract
before the contract was tightened; the grader's `v2` rubric was written after `v1` was seen;
the answers of the ladder arm name "the standing assessment", so the grader could infer the
arm (the blinding is of labels, not of content); the answers coded here are those the
researcher would have been shown, not what the model wrote.

## Study 3: external, SciFact

SciFact dev split (Wadden et al. 2020), 50 claims, seed 20260925, oracle retrieval, scored
with the official port. The same 50 claims the recorded Claude Opus and Codex judge runs of
2026-09-25 were scored on.

### Stand-alone judges (`external-native-subset`)

| Judge | Abstract label-only F1 (95% CI, bootstrap over claims) | Abstract rationalized F1 | Sentence selection F1 |
|---|---|---|---|
| `qwen/qwen4-35b-a3b` (this study) | 0.820 (0.702 to 0.911) | 0.656 | 0.486 |
| Claude Opus (recorded 2026-09-25) | 0.841 (0.738 to 0.917) | 0.696 | 0.517 |
| Codex (recorded 2026-09-25) | 0.781 (0.667 to 0.881) | 0.656 | 0.491 |

Paired differences in label-only F1: qwen4 minus Opus -0.021 (-0.114 to 0.064); qwen4 minus
Codex 0.038 (-0.028 to 0.109). **The three judges are indistinguishable on 50 claims.** The
qwen run had 53 judgments, 0 errors and 4 outputs that did not parse (counted as no
decision). Every judgment record carries the model id the endpoint reported
(`qwen/qwen4-35b-a3b`); the manifest's summary line shows `None` because it reads a different
key.

### The product on SciFact (`published-data-transfer`, never in the table above)

The product answers each claim as a question over the pinned corpus served through its own
research provider; the stance on each paper is read from the answer's evidence relations.
Its retrieval is its own (the judges are handed the gold abstracts), so its numbers mix
retrieval and judgement.

| Arm | Claims | Completed | With any evidence relation | Abstract label-only P / R / F1 |
|---|---|---|---|---|
| Plain question (the claim, nothing else) | 15 of 25 (the laptop crashed) | 15 | 2 | 0.000 / 0.000 / 0.000 on those 15 (qwen4 judge 0.933, Opus 0.842, Codex 0.778 on the same 15) |
| Question that also asks for the stance as an evidence relation | 25 | 25 | 21 | 0.333 / 0.615 / 0.432 on the first 25 (qwen4 judge 0.880, Opus 0.800, Codex 0.786) |

- **The plain arm's zero is a finding about the output contract, not about judgement:** the
  relation field is optional in the answer schema, and the backbone does not fill it unasked
  (2 of 15 claims here; 0 of the first 9 in the aborted attempt).
- Separating retrieval from judgement on the relations arm: the product retrieved 12 of the 13
  gold (claim, abstract) pairs (92%); it stated a stance on 8 of those and was right on all 8;
  it also stated stances on 16 papers the benchmark does not list as evidence, which the
  official scorer counts against precision. Whether those stances were wrong is not something
  the scorer can say.
- Thirteen relevant pairs in 25 claims is a small base: one pair moves F1 by about 0.05.

## Defects the benchmark found

Each was fixed, covered by a test, and is recorded in the protocol's Deviations or here. The
first three are in product code and are **not yet deployed**.

1. **A failing ChEMBL similarity search hid the exact molecule.** One failure marked both
   rungs unavailable. The two lookups are now independent.
2. **PubChem's "no match" row (`CID 0`, no properties) was treated as a resolved compound**
   with no name and no InChIKey. It is now unresolved. 4 of 120 structures.
3. **The ladder's state was invisible in a study's records.** The effective product now
   reports whether the ladder is on, so an ablation arm is verifiable from its record.
4. The benchmark deployments inherited the public site's daily caps (41 of 50 SciFact runs
   refused); the bare-model arm's token limit left 5 of 7 answers empty (a reasoning model);
   `v1` mismatched the bare arm; `v2`'s first aggregation counted a correct answer on a
   control as a false alarm; the machine ran out of memory with five processes beside the
   public stack.

## What these numbers allow, and what they do not

They allow: the ladder's identity matching, retrieval and rule are consistent with
ChEMBL's own data on known compounds, and the product's applicability check is not a
substitute (0 of 40); a stand-alone judge on this backbone is as good as the earlier
Claude and Codex judges on this slice of SciFact; and, today, the ladder's presence is
associated with fewer narratives being released on the sotalol cases.

They do not allow: any claim that the ladder finds errors in compounds nobody has measured
(no such data was tested); any claim about the agent's noticing with or without the ladder
beyond "no benefit seen on eight cases"; any statement about another backbone; or any grade
of quality, since no laboratory graded anything.

## What to do next

1. **Release friction first.** The ladder arm's answers are withheld more often because the
   reviewer holds claims that gloss a source (identity of a PubChem record, an in-vitro
   qualifier). That is a defect in how the product states what the ladder found, and it can
   be repaired and re-measured on the same cases.
2. **A set that is not circular.** Compounds with no measurement at the time of prediction and
   a measurement taken later (recent approvals whose review documents are now public) would test
   what Study 1 cannot.
3. **Ask ChEMBL by structure when PubChem has none** (10% of this set).
4. **Rerun Study 2 on a stronger backbone and with more trials**, and have the packet
   graded by a laboratory.
5. Decide whether to deploy the four product fixes above.
