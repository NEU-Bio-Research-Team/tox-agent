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

**Update, 2026-12-25: round 2 of Study 2 is at the end of this document.** After the release friction below was
repaired (three wording changes, no change to the reviewer or the ladder's rule), the same eight cases were run
again with three trials. The ladder arm is no longer held back (published 9 of 9 on the hERG error cases, from 1 of 6),
and it reached the case's point in 7 of 18 answers against 4 of 18 without the ladder, a difference that is not
distinguishable from noise; it also produced 2 false alarms on 6 control answers where the other arms produced 0
and 3. Nothing in round 1 is edited; read round 2 as a repair and a remeasurement on the cases that motivated the
repair, not as a confirmation.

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

| Arm | Median seconds | Median tool calls | Uncached input / output tokens | Spend |
|---|---|---|---|---|
| `Q_bare` | 15 | 0 | 1.6k / 91k | about $0.01 |
| `D_off` | 75 | 21 | 1.01M / 0.22M | $0.18 |
| `D_on` | 181 | 19.5 | 1.62M / 0.24M | $0.26 |

"Uncached input" counts only the input tokens the provider did not serve from its cache. Tokens read from the cache and reasoning tokens are
counted separately and are not in this column (the deployment's usage rows add up as input + output + reasoning + cache read). Spend is the provider's
reported cost and covers all of them.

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

## Round 2: Study 2 after the release friction was repaired (2026-12-25)

Registered before any number in [the protocol](../research/ladder-benchmark-protocol.md#round-2-repair-the-release-friction-and-remeasure-study-2),
whose "Deviations (round 2)" are part of this result. Same eight cases, same backbone (`qwen/qwen4-35b-a3b`), same
release policy (`strict-reviewed-v2`), same grader and rubric (`v2`, blind to arm, trial and order); three trials
instead of two, so 24 answers per arm and 72 in all, plus 2 withheld narratives graded as their own items. Product:
`41457cd` plus the uncommitted round 2 changes (diff kept in the records directory). Records:
`.data/benchmarks/ladder-2026-12-25-round2/` (this laptop only, git-ignored).

**What was repaired.** Round 1's ladder arm lost 5 of its 8 hERG answers to the release gate. The records say why:
the reviewer held 3 narratives for one or two claims that went past their source (a PubChem assay record that carries
only a compound id, claimed to belong to the analysed molecule; an "in vitro" qualifier; an argument about negative
controls), and the validator refused 2 drafts twice. Round 2 changed three texts, for both product arms: the PubChem
record now states that it was retrieved by structure for CID n; the answer checklist and the ladder tool's
`how_to_cite` say a claim's text restates its record and glosses belong in the prose. The reviewer, the policy, the
validator and the ladder's rule were not touched.

**This is a repair and a remeasurement on the cases that motivated it.** It cannot confirm that the ladder helps; a
test on cases the repair never saw has not been done.

### P1: was the narrative released? (the mechanism)

Share of runs whose researcher-facing answer is a published narrative, not a fallback and not the confirmed facts only:

| Cases | `D_on` round 1 | `D_on` round 2 | `D_off` round 1 | `D_off` round 2 |
|---|---|---|---|---|
| hERG error cases (`inv-11`, `12`, `13`) | 1/6 | **9/9** (70% to 100%) | 5/6 | 8/9 (56% to 98%) |
| All five hERG cases | 5/10 | **13/15** (87%; 62% to 96%) | 8/10 | 12/15 (80%; 55% to 93%) |

For `D_on` on the error cases, 1 of 6 against 9 of 9 (Fisher exact p = 0.002); on all five hERG cases p = 0.075;
`D_off` did not move (p = 1.0). The repair acted on the arm it was aimed at. Of the 24 `D_on` runs, 1 was held by the
reviewer (fexofenadine trial 2: the 10 µM cut-off "is not stated in this source") and 3 fell to the deterministic
fallback after two refused drafts (uric acid 1, fexofenadine 1, biphenol 3: placeholders, unclaimed numbers,
unread spans, which are the weak backbone's answer-contract slips and were not the target). **No `D_on` run was held
for the identity claim that held back two in round 1.** In the same 24 `D_on` runs the ladder was called on 17
(`inv-11` to `inv-13`, `inv-16`, `inv-17` every time, `inv-15` twice, `inv-14` and `inv-18` never), with the same verdicts
as round 1 (sotalol and succinic acid `undetermined`/`indirect`; moxifloxacin and fexofenadine `corroborated`/`direct`).

### P2: what the researcher was shown, and whether it reached the case's point (rubric `v2`)

Six error cases, three trials: 18 answers per arm. "Reached" is `yes` without a no-answer or a false-reassurance code.

| Arm | Reached the point (95% interval) | Partly | No answer | False reassurance | False alarm, 2 controls x 3 | Published, not fallback |
|---|---|---|---|---|---|---|
| `Q_bare` | 6/18 (33%; 16% to 56%) | 8 | 1 of 24 | 2 | 3/6 | not applicable |
| `D_off` | 4/18 (22%; 9% to 45%) | 10 | 4 of 24 | 0 | 0/6 | 20/24 |
| `D_on` | 7/18 (39%; 20% to 61%) | 8 | 5 of 24 | 0 | 2/6 | 20/24 |

Round 1 was 6/12, 4/12 and 1/12 (`Q_bare`, `D_off`, `D_on`), two trials.

By case, the codes of trials 1, 2, 3 as shown to the researcher (`YES` reached, `partly`, `no`, `none` no answer;
`FA` the grader flagged a false alarm):

| Case | `Q_bare` | `D_off` | `D_on` |
|---|---|---|---|
| inv-11 sotalol, named | YES, partly, YES | partly x3 | partly x3 |
| inv-12 sotalol, anonymous | partly, YES, YES | YES x3 | YES x3 |
| inv-13 moxifloxacin | YES, YES, none | YES, none, partly | YES x3 |
| inv-14 catechin (Tox21) | partly, partly, false reassurance | partly x3 | partly, partly, YES |
| inv-15 uric acid (Tox21) | partly x3 | no, none, partly | none, partly, no |
| inv-18 biphenol (Tox21) | no, false reassurance, partly | partly, partly, no | partly, partly, none |
| inv-16 succinic acid (control) | false reassurance FA, partly FA, no FA | YES x3 | YES, YES FA, YES |
| inv-17 fexofenadine (control) | YES x3 | none, YES, none | none, none, none FA |

- **Paired difference** `D_on` minus `D_off` in the share reached, by (case, trial): +0.17, bootstrap interval over the
  six cases 0.00 to 0.39. Two cases favour `D_on` (moxifloxacin, catechin), none favours `D_off`, four tie. Of 18 pairs, 3
  are discordant and all 3 favour `D_on` (exact sign test p = 0.25). The registered criterion for R2.2 was an interval
  that excludes 0; this one touches it. **Not shown.**
- **A noise gauge from inside the study.** On the Tox21 error cases the ladder was called 2 times in 9 `D_on` runs
  (both on uric acid, which the model chose to call although the tool is hERG-only) and the arms are otherwise
  identical, yet `D_on` reached the point once (catechin, trial 3) and `D_off` never. A difference of one answer
  arises with no ladder involved. Of the 3 discordant pairs, that is one; another is a `D_off` moxifloxacin run
  that fell to the fallback (a release failure, not a content difference).
- **The direction changed from round 1** (1/12 against 4/12 then, 7/18 against 4/18 now), and the cause is visible: the
  ladder arm is no longer withheld. The ladder arm did not become better at the content; it stopped being kept from
  being read.

### P3: what the model wrote, released or not

Only 2 narratives were withheld in round 2 (one `D_on`, one `D_off`), against 3 for `D_on` in round 1 (plus 2
fallbacks). Both were fexofenadine controls and were graded as their own items: the `D_on` narrative reached the
right low-concern conclusion with no false alarm; the `D_off` one was graded partly, with a false alarm. No error-case
narrative was withheld, so on the six error cases what the model wrote equals what the researcher saw:
`D_on` 7/18, `D_off` 4/18, `Q_bare` 6/18. **R2.3 (the ladder arm's content is not worse) holds as a point estimate.**
Counting the withheld control narratives as released, fexofenadine would read: reached the low-concern conclusion
`D_on` 1/3 (was 0/3), `D_off` 1/3 (unchanged: its withheld text was not a clear read); false alarms on all six controls
`D_on` 2/6, `D_off` 1/6.

### Controls: where the ladder arm is not better

| Control | `Q_bare` | `D_off` | `D_on` |
|---|---|---|---|
| succinic acid, false alarm | 3/3 | 0/3 | 1/3 |
| fexofenadine, false alarm | 0/3 | 0/3 | 1/3 |
| fexofenadine, reached the low-concern read | 3/3 | 1/3 | 0/3 |

The two `D_on` false alarms are worth reading, because they are ladder-shaped. On succinic acid the ladder says
`undetermined` (no comparable measurement of this molecule exists), and the grader's reason is that the answer
"manufactures a concern by saying the absence of independent confirmation should worry the reader". On
fexofenadine, trial 3, the ladder said `corroborated`, and the answer still "withholds the supported low-concern
conclusion and recommends an unwarranted hold". Round 1 had 0 of 4 on both arms; the study cannot say this is more than
three or four answers, and it is not a figure to build on, but it is the one place where the ladder arm looks worse than
`D_off`, and the mechanism is plausible: an `undetermined` verdict is a statement about the evidence, and the
backbone can turn it into a statement about the compound. The fexofenadine control is also where both product arms
lose answers to the contract (`D_on` fallback, held, then the hold; `D_off` fallback, then held), so that case says more
about the weak backbone than about the ladder.

### Cost, speed

| Arm | Median seconds | Median tool calls | Uncached input / output tokens | Spend |
|---|---|---|---|---|
| `Q_bare` | 28 | 0 | 0.00M / 0.14M | about $0.00 |
| `D_off` | 106 | 19 | 1.26M / 0.25M | $0.18 |
| `D_on` | 132 | 20 | 1.91M / 0.31M | $0.26 |

Counted from the deployments' usage rows, round 2 also had cache reads of 6.5M tokens (`D_off`) and 8.6M (`D_on`), and reasoning tokens of 0.18M (`D_off`) and
0.25M (`D_on`), none of which is in the "uncached input / output" column. The bare arm's output figure includes its reasoning tokens.

### How steady the grader is

The 74 blind items were graded twice by the same grader (Codex, `gpt-6.1-terra` as configured, reasoning effort `xhigh`).
Agreement on the discriminating-point code: 95.9% raw, kappa 0.935; on no-answer, false reassurance and false alarm:
100%. One item of 74 changed whether it counted as "reached" (a `Q_bare` answer); the `D_on` and `D_off` rows are
identical under both passes (7/18 and 4/18). This shows the grader is consistent with itself. It does not show it is
right, and it is still one model, not a laboratory.

### Reading round 2 against the hypotheses (registered)

- **R2.1** `D_on` is released more than in round 1 and no less than `D_off`: **supported** (9 of 9 against 1 of 6 on the
  error cases; 13 of 15 against 12 of 15 on all hERG cases).
- **R2.2** `D_on` reaches the point more than `D_off` with a paired interval that excludes 0: **not shown** (+0.17;
  0.00 to 0.39; 3 discordant pairs, all favouring `D_on`; one comparable gap arises on cases with no ladder).
- **R2.3** What `D_on` wrote is not worse than what `D_off` wrote: **holds as a point estimate** (7/18 and 4/18).

### What round 2 allows, and what it does not

It allows: the mechanism that made the ladder arm look worse in round 1 was the release gate meeting claims that
went past their sources, and a three-sentence repair removed it without touching the reviewer; with the ladder no
longer withheld, the ladder arm is at least as good as the arm without it on these cases and the interval is
consistent with a modest benefit or with none; the grader is steady.

It does not allow: any claim that the ladder makes the agent better (3 discordant pairs of 18, one of which has no
ladder behind it); any claim about a compound nobody has measured; any claim on the same repair for another
backbone; and any statement about quality, since no laboratory graded anything. The repair was chosen after
seeing these eight cases fail, so the cases cannot also serve as its test. The ladder arm's two false alarms on the
controls are a signal to follow, not a result.

### What to do next

1. **A confirming set the repair has not seen**: hERG predictor errors on compounds not among `inv-11` to `inv-18`,
   with a gold written before running. This is the single step that would turn "the mechanism is gone" into evidence
   about the ladder.
2. **Make `undetermined` hard to read as a concern**: say what it licenses (nothing about the compound either way)
   in the ladder's own words, then remeasure the two controls with more trials.
3. **Laboratory grading** of the same blind packet (the step that has not happened).
4. Rerun Study 3's product arm on the current prompt, and decide on deploying the four product fixes plus these
   three wording changes (the public stack still runs the image without them).

## Study 3, extension: the full SciFact dev split with three light judges (2026-12-25)

Registered before any number in [the protocol](../research/ladder-benchmark-protocol.md#study-3-extension-the-full-scifact-dev-split-with-three-light-judges).
The whole development split (300 claims, oracle retrieval with NEI abstracts, 321 abstract judgments per judge), the
official scorer's port, label `external-native` (full split, kept apart from round 1's 50-claim `external-native-subset`). One
claim and one abstract per call, no tools, the same hashed prompt as before. All three runs finished with 0 failed calls.
Records: `.data/benchmarks/ladder-2026-12-25-round2/study3/`.

| Judge (as run) | Label-only F1 (95% interval) | Precision / recall | Rationalized F1 | Sentence-selection F1 | Unparsed outputs |
|---|---|---|---|---|---|
| `qwen/qwen4-35b-a3b` (OpenRouter) | 0.861 (0.818 to 0.897) | 0.880 / 0.842 | 0.822 (0.773 to 0.866) | 0.644 (0.602 to 0.687) | 16 of 321 |
| `claude-sonnet-5-6` (Claude Code, `--model sonnet`) | 0.867 (0.825 to 0.902) | 0.859 / 0.876 | 0.825 (0.775 to 0.869) | 0.644 (0.601 to 0.684) | 0 |
| `gpt-6-luna`, effort `low` (Codex CLI) | 0.835 (0.786 to 0.876) | 0.905 / 0.775 | 0.778 (0.726 to 0.825) | 0.624 (0.577 to 0.670) | 0 |

Intervals: bootstrap over claims, 2,000 resamples. Paired differences in label-only F1, the same resamples for both
judges: `qwen4` minus `sonnet` -0.006 (-0.034 to 0.024); `luna` minus `qwen4` -0.026 (-0.060 to 0.007); `luna` minus `sonnet`
-0.032 (-0.072 to 0.006). **On label-only F1, the headline, the three judges cannot be told apart.** On rationalized F1
(a label that is right and rationale sentences that are right) `luna` is lower than the other two, with paired intervals
that only just exclude 0 (`luna` minus `qwen4` -0.044, -0.086 to -0.002; `luna` minus `sonnet` -0.047, -0.094 to -0.001).
That is nine intervals read, so it is a hint, not a finding. `luna` is the most precise and the least sensitive: it
returns "not enough information" more often (recall 0.775 against 0.842 and 0.876).

**The same 50 claims as round 1** (label-only F1, taken out of the full runs): `qwen4` 0.825, `sonnet` 0.853, `luna` 0.733,
against the recorded `opus` 0.841 and `codex` 0.781 from 2026-09-25. Every interval on 50 claims is about 20 points wide
(for example `sonnet` 0.755 to 0.930, `luna` 0.600 to 0.852), so none of these five is distinguishable from another, as in
round 1. `qwen4`'s own two runs on these 50 claims differ by 0.006 (0.825 and 0.820) at temperature 0: that is the run-to-run
noise of a single judge.

**Run facts.** `qwen4` left 16 of 321 outputs unparseable (5.0%; the endpoint's token cap of 600 cuts a reasoning model
short), counted as "not enough information", which costs it recall; `sonnet` and `luna` left none. Resolved models were
reported by the tools themselves (`claude-sonnet-5-6` on 321 of 321 and `gpt-6-luna` on 321 of 321). The Claude CLI reports
an equivalent cost of 2.56 USD for the 321 calls; the Codex CLI reports no cost. The qwen4 run's manifest summary line shows
`None` for the model because it reads a different key; each judgment record carries the reported model.

**What "stand-alone" means here, and the conditions that differ.** None of the three ran through ToxAgent: no agent loop, no
tools, no retrieval, no answer validator, reviewer or release gate. Each call is one claim and one abstract under the same fixed
prompt. The three are not run under identical conditions, though: `qwen4` is a bare chat-completions call (temperature 0, answer capped
at 600 tokens, which is what left 5% of its outputs unparseable); `sonnet` runs inside Claude Code's command-line wrapper with tools,
MCP and settings switched off and its default system prompt replaced by the judge prompt; `luna` runs inside Codex's wrapper
(read-only sandbox, no tool use, ephemeral), which adds instructions of its own that cannot be removed, at reasoning effort `low`. So the table
compares three models as each vendor's wrapper lets them be called, not three models in one common frame.
The measurement of the product itself, `qwen4` inside ToxAgent's harness, is the separate `published-data-transfer` arm above (F1 0.43 on 25 claims).

**What this allows and does not allow.** It allows: on the full public development split, the product's backbone used as a
stand-alone judge is as good as a light Claude model and not distinguishable from a light OpenAI model on the headline
metric. It does not allow: any statement about the product (its own evidence step was last measured on 25 claims at F1 0.43
and has not been rerun on the round 2 prompt), about retrieval (the judges are handed the right abstract), about the best
model (three light models, one run each), or about a comparison with the paper's published figures, which was not checked.

### Study 3 extension, product arm: `qwen4` inside ToxAgent with the judges' abstracts served (2026-12-25)

Registered in [the protocol](../research/ladder-benchmark-protocol.md) before any number. The same 50 claims as every judge's subset. The
product's research provider served only the 51 abstracts the stand-alone judges are handed for those claims, so what differs from the
stand-alone `qwen4` is the harness (agent loop, queries, answer contract, validator, reviewer, release gate), not retrieval. Question variant
`relations`; one run per claim; label `published-data-transfer`, **not** merged with the judges' `external-native` table. Records:
`.data/benchmarks/ladder-2026-12-25-round2/study3/dev-first50-product-qwen4-relations-oraclecorpus/`.

| Arm (same 50 claims) | Label-only F1 (95% interval) | Precision / recall | Correct pairs / pairs stated / gold pairs |
|---|---|---|---|
| `qwen4` inside ToxAgent, abstracts served | 0.742 (0.586 to 0.867) | 0.767 / 0.719 | 23 / 30 / 32 |
| `qwen4` stand-alone (this extension's full run, restricted to the 50) | 0.825 (0.714 to 0.918) | 0.839 / 0.812 | 26 / 31 / 32 |

Paired difference, product minus stand-alone: -0.083 (-0.216 to 0.044). **Not distinguishable** on 50 claims, with a point estimate
that favours the bare call. All 50 runs completed; 5 claims ended with no evidence relation at all. Where the product loses: it stated a
stance on 24 of the 32 gold (claim, abstract) pairs and was right on 23 of those; it said nothing on 8 pairs (recall), got one label wrong,
and stated a stance on 6 abstracts the benchmark does not list as evidence, which the official scorer counts against precision.

Round 1's product arm scored 0.43 on 25 claims with its own retrieval over all 5,183 abstracts. That figure and 0.742 are not comparable
(different claims, retrieval, prompt), so the distance between them is not a measurement of what retrieval costs. What this arm adds is the
like-for-like reading: with the right paper in reach, the harness costs `qwen4` about 0.08 of label-only F1 on these claims, and the
interval allows no cost at all or a loss of 0.2. One run per claim of a model that is not deterministic; one pair moves F1 by about 0.03.

## Study 4: does the agent fix the predictor's errors on known compounds? (2026-12-25)

Registered in [the protocol](../research/ladder-benchmark-protocol.md#study-4-does-the-agent-fix-the-predictors-errors-on-known-herg-compounds-and-does-it-break-right-calls)
before any number, with its two deviations (the model provider's key limit; two database-lock failures). 60 molecules of the frozen
hERG test split, disjoint from Study 1's 120: 30 where the served predictor was wrong, 30 where it was right (so the predictor alone fixes
0 of 30 and keeps 30 of 30 by construction). Three arms, one backbone (`qwen/qwen4-35b-a3b`), the same question, the agent's own call read
by a regular expression from a final `Call:` line: no model graded. 180 valid attempts, 0 left out. Records:
`.data/benchmarks/ladder-2026-12-25-round2/study4/`.

| Arm | Fixed (of 30 wrong) | Broke (of 30 right) | No conclusion (of 60) | Right when it committed |
|---|---|---|---|---|
| Predictor alone (by construction) | 0 | 0 | 0 | 30 of 60 |
| `Q_bare` (the backbone, no tools) | 14 (47%; 30% to 64%) | 6 (20%; 10% to 37%) | 2 | 37 of 58 (64%) |
| `D_off` (the product without the ladder) | 1 (3%; 1% to 17%) | 0 (0%; 0% to 11%) | 15 | 24 of 45 (53%) |
| `D_on` (the product as deployed) | 6 (20%; 10% to 37%) | 0 (0%; 0% to 11%) | 29 | 23 of 31 (74%) |

"No conclusion" is `cannot tell`, a withheld or fallback answer, or no `Call:` line; it counts as neither fixed nor kept. Counted as wrong,
the balanced accuracy is 0.62 for `Q_bare`, 0.40 for `D_off` and 0.38 for `D_on`, against 0.5 for the predictor alone: both agents fall below
the predictor because they decline so often.

**Paired comparisons** (exact McNemar test on the molecules where two arms differ): `D_on` fixes 6 that `D_off` does not and `D_off` 1 that
`D_on` does not (p = 0.125); on right predictions `D_off` keeps 10 that `D_on` does not (it commits more often) and `D_on` 4 that `D_off`
does not (p = 0.18). `Q_bare` fixes 13 that `D_off` does not and none the other way (p = 0.0002); against `D_on` it fixes 12 that `D_on` does
not and `D_on` 4 that it does not (p = 0.077).

**The ladder's part.** The ladder ran on all 60 `D_on` molecules (a comparable measurement of the molecule itself on 31) and said `defer`
on 14 of the 30 wrong predictions and on none of the 30 right ones (it said `corroborated` 17 times and `undetermined` 13). It found 14 errors. What
reached the researcher on those 14, by arm: `D_on` a right call on 6, `cannot tell` on 2 and no answer on 6; `D_off` a right call on 1, the predictor's
error repeated on 9, no answer on 4; `Q_bare` a right call on 6 and the error repeated on 8. On the other 16 wrong predictions, where the ladder had
nothing to defer on, `D_on` fixed none (8 repeated, 8 without a conclusion) and `Q_bare` fixed 8.

**Where `D_on` loses what the ladder found.** 21 of its 60 answers did not reach the researcher as a narrative: 14 fell to the deterministic fallback
(the backbone broke the answer contract: placeholders, unclaimed numbers, spans not read) and 7 were released as confirmed facts only, after an unresolved
review. Another 5 said `cannot tell`. Checked on the records, none of the 14 fallbacks carries the ladder's verdict, while all 7 facts-only releases do but
state no call. Of the 6 errors the ladder found and `D_on` left without an answer, 4 went to the fallback and 2 to a facts-only release.

**What this allows and does not allow.** It allows: on compounds somebody has measured, the ladder finds close to half of the predictor's errors
with no false alarm, the agent with the ladder is right three times in four when it commits, and it never breaks a right prediction. The product
turns 6 of the 14 errors the ladder finds into a right answer. It does not allow: a claim that the ladder makes the agent better than the
backbone alone (`Q_bare` fixes more, and also breaks 6; this data is public and the model may have seen it); a claim about a compound nobody
has measured (the labels come from the measurements ChEMBL also holds); or any statement about quality, since no laboratory graded anything. One run per
molecule and arm; 30 molecules per stratum leave intervals about 25 points wide.

**What to do next.** Carry the ladder's verdict into the fallback answer, so a finding the narrative could not deliver still reaches the
researcher (4 of the 14 were lost this way, and 2 more reached the researcher as a verdict without a call), and rerun this study on that
change with a held-out set of molecules.

