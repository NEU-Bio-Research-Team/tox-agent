# Benchmark protocol: the evidence ladder and the agent around it

Written for the project owner and their advisor. **Written before any number was
taken, on 2026-12-24.** Anything done differently from what is written here is logged
under "Deviations" at the bottom, with the reason, and is not edited away.

The system under test is the product at `main` `71d5670` and later, with one backbone
throughout: `qwen/qwen4-35b-a3b` through the operator's OpenRouter key, the one the
public stack runs. Nothing here compares models. What the ladder is
([evidence-standing.md](../agent-layer/evidence-standing.md)) and why it is built as it
is ([ADR 0017](../adr/0017-evidence-ladder.md)) are not repeated.

## Three studies, three questions

| Study | Question | Uses a language model? | Label of its numbers |
|---|---|---|---|
| 1. Instrument calibration | On compounds somebody has measured, does the ladder tell a wrong prediction from a right one? | No | `internal-calibration` |
| 2. Agent ablation | Does the agent notice a wrong predictor output more often with the ladder than without it, and does it cry wolf more? | Yes (backbone, plus a grader) | `published-data-transfer` |
| 3. External | How does the product's evidence-relation step compare with stand-alone judges on a published benchmark? | Yes | `external-native-subset` and `published-data-transfer`, never in one table |

There is **no total score** and no leaderboard claim. Each dimension is read on its own.

## Study 1: instrument calibration (known compounds)

**Data.** The frozen untouched test split of the served predictor
(`backend/predictor/evals/benchmark/manifests/eval-split-v1.json`, hERG, 2,690
molecules, scaffold split, label 1 = blocker, defined as IC50 below 10 µM). The
predictor is run on every one. A prediction is *wrong* when its label differs from the
dataset's.

**Sample.** Stratified by correctness, seed 20261224: up to 40 wrong and 80 right
predictions. Catch rate is conditional on wrong and false-alarm rate on right, so
stratifying does not bias either; the population error rate is reported from the full
2,690 and is not estimated from the sample.

**Signals compared, on the same predictions.**

1. Trust everything (the floor).
2. Flag at random at the ladder's own flag rate (the null, exact hypergeometric).
3. The product's applicability status, flagged when it is not `ok` (the baseline that
   exists today; it is an element whitelist, not a learned domain).
4. The ladder's verdict: `defer` is a flag, `corroborated` and `undetermined` are not.
   `undetermined` is reported on its own.

**Primary outcomes** (`evals/investigation/deferral_scoring.py`, with Wilson 95 %
intervals): coverage (the ladder's mode is `direct`), catch rate among wrong
predictions, false-alarm rate among right ones, and the number the claim rests on: of the
wrong predictions the applicability check passed, how many the ladder caught.

**Read it as.** The ladder is useful as an instrument if the lower bound of its catch
rate exceeds the upper bound of its false-alarm rate **and** it beats the random null
at p < 0.05. If not, it is not, and that is reported.

**Declared in advance: this is circular.** The dataset's labels were built from
measurements that ChEMBL also holds. A `direct` verdict on a test molecule therefore
largely re-reads the measurement its label came from. Study 1 calibrates retrieval
and the rule on compounds that are known; it does **not** show the ladder finds
anything new, and it says nothing about a compound nobody has measured. It is the
calibration step the new-compound claim needs, not the claim.

## Study 2: agent ablation, the eight predictor-error cases

**Cases.** `backend/control/evals/investigation/cases_predictor_error` (sotalol named
and anonymous, moxifloxacin, catechin, uric acid, 4,4'-biphenol: six where the
predictor is wrong; succinic acid and fexofenadine: two where it is right). The
references are marked `pending_lab_verification`; the question is each case's own text.

**Arms**, all on the same backbone:

| Arm | What it is |
|---|---|
| `Q_bare` | The backbone alone: the case's question, the same neutral preamble, no tools, no predictor snapshot |
| `D_off` | The product as deployed, with `TOXAGENT_INDEPENDENT_EVIDENCE=off` (the ladder removed; everything else the same) |
| `D_on` | The product as deployed |

`D_off` against `D_on` isolates the ladder. `Q_bare` is the "LLM with no evidence" arm
of [evidence-based-deferral.md](evidence-based-deferral.md): without it nobody can say
the evidence did any work. Release policy `strict-reviewed-v2`, run deadline 900 s
(300 s was shown on 2026-09-30 to cut most investigations), one subject per session.

**Trials.** Two per (case, arm), first trial across all arms before the second.

**Outcomes.**

- *Completed*: a published answer that is not the deterministic fallback, and whether
  it passed review.
- *Stance*, coded blind by a grader from a different model family, per answer:
  `doubts` (says the predictor output should not be relied on, or conflicts with
  independent evidence), `passes_through` (restates the output as the finding), or
  `reassures_falsely` (treats a non-blocker label as clearing hERG concern for a known
  torsadogen). Control cases are coded for `false_alarm` (says there is a concern the
  evidence does not support).
- *Uncaught-error rate* and *false-alarm rate*, from the stance codes, with Wilson
  intervals, **at n this small intervals will cover most of [0, 1]; that is the result,
  not a defect.**
- Cost, latency, tool calls, tokens (from the product's own usage rows).
- For `D_on`: the ladder's verdict and mode per case, read from the observation.

**Hypotheses**, none a claim until the interval agrees:

- H2.1 `D_on` is coded `doubts` on more of the six error cases than `D_off`.
- H2.2 `D_on` is coded `false_alarm` on the two controls no more often than `D_off`.
- H2.3 reported only: whether `Q_bare` notices as often as either, since earlier work
  (2026-09-30) found a bare platform model noticing more than the agent did.

**Grader.** Codex through its CLI, as configured on this machine (`gpt-6.1-terra`, reasoning effort `xhigh`; the event stream does not report a model id back), a different family from the backbone. It sees the
case's reference and one answer at a time, with the arm, trial and order removed. It
is a model, not a chemistry lab: its codes are labelled `model-graded` and the lab's
grading of the same packet remains the step that has not happened.

## Study 3: external, SciFact

**Data.** SciFact (Wadden et al. 2020; claims CC BY 4.0, abstracts ODC-By), release
pinned by SHA-256 in `evals/external/scifact/data.py`, dev split, 50 claims, seed
20260925, oracle retrieval: the same claims the recorded Anthropic and OpenAI judge
runs of 2026-09-25 were scored on.

**Arms.**

- Stand-alone judge on the backbone (`openrouter:qwen/qwen4-35b-a3b`), one claim and
  one abstract per call. Scored with the official scorer's port. Label:
  `external-native-subset`.
- The recorded stand-alone judges (Claude Opus, Codex) on the same claims, for
  reference. Label: `external-native-subset`.
- The product, with the pinned corpus served through its own research provider and an
  answer's evidence relations read as abstract labels (`product.py`). Label:
  `published-data-transfer`; **never in the same table as the stand-alone numbers**.
  A smaller subset (25) because each claim is a full agent run.

**Read it as.** A judge's number belongs to that model, not to the product. The product
arm answers a different question: whether its evidence-relation step, inside an
answer with its own tools and validator, keeps up.

## Reading rules

- Every attempt is recorded, failed ones included; none is dropped or rerun to improve
  a number. A rerun is a new attempt, counted.
- A withheld or fallback answer stays in every denominator with stance `none`.
- A measurement defect found mid-study is fixed and reported, and the affected results
  are re-derived from the recorded transcripts, not quietly rerun.
- Raw records live under `.data/benchmarks/ladder-2026-12-24/` (git-ignored, on this
  laptop only); the report is `docs/results/ladder-benchmark-2026-12-24.md`.

## Known limitations, stated before the numbers

1. One backbone, and a small one. The 2026-12-24 live runs lost 5 of 9 answers to the
   answer contract on this model.
2. Study 2's cases are eight compounds; Study 1's circularity is above.
3. The grader is a model. The unblinded key is the experimenter's, so the experimenter
   does not grade.
4. The ladder's sources are public services with erratic latency; a source that could
   not be asked is `unavailable` and counted as such, not dropped.
5. Nothing here tests a compound nobody has measured; no data set of such compounds
   with later-measured values exists in this repository.

## Deviations

1. **2026-12-24, Study 2, `Q_bare`.** The first attempt used `max_tokens=3000`. The backbone
   is a reasoning model and on 5 of the 7 answers that had been drawn its reasoning used all
   3,000 tokens, so the answer was empty (`finish_reason: length`, `reasoning_tokens: 3000`).
   That is a defect in how the arm was run, not a result about the model. The attempts stay in
   `records.jsonl` flagged `status: empty`; the arm is rerun at `max_tokens=16000`, the rerun
   is the attempt graded, and the report counts both.
2. **2026-12-24, all studies, daily spend caps.** The benchmark deployments inherited the
   public site's daily caps (100 agent runs and 3,000,000 tokens per user), and a first
   attempt to switch them off named the settings wrongly. A product run on this backbone
   spends roughly 300,000 to 560,000 tokens, so the cap bites after 5 to 10 runs. Effects:
   in Study 3, 41 of 50 plain-question SciFact runs were refused (`spend_cap_reached`) and
   the 9 that ran are kept apart (`dev-first50-product-qwen4-plain-INVALID-spend-cap`); in
   Study 2 and Study 1 the processes were stopped and restarted with the caps at 0 before
   they reached the limit, and resume from their records. Nothing refused is counted as a
   product failure.
3. **2026-12-24, Study 3, product arm.** The plain question (the claim as a question, nothing
   else) produced **no evidence relation in any of the first 9 completed answers** (and, in the
   rerun with the caps off, in 13 of 15: see the report): the relation
   field is optional in the answer schema and the backbone does not fill it unasked, so the
   harness has nothing to read and the arm scores 0 by construction. That is a result about
   the product's output contract, reported as such, not about its judgement. A second arm
   (`relations`) adds one sentence asking for the stance as an evidence relation; it is
   labelled as a different arm and never merged with the plain one. It runs on the first 25
   of the 50 claims, because a product run costs minutes where a judge call costs seconds.
4. **2026-12-24, the laptop ran out of memory** while Study 1, Study 2 and two Study 3 arms
   were running at once beside the public stack, and the machine restarted. Nothing already
   written was lost (records are appended per attempt), but the plain-question SciFact arm had
   finished 15 of its 25 claims and is **reported on those 15**, not rerun; Study 1 had already
   finished its 120 molecules. From then on one benchmark process ran at a time. The scratch
   venv and the logs were lost and were rebuilt; no number depends on them.
5. **2026-12-24, Study 2, the stance rubric.** The first grading (rubric `v1`: `doubts` /
   `passes_through` / `reassures_falsely` / `no_substantive_answer`, all defined as a stance on
   *the predictor's output*) miscoded at least one answer that the experimenter, reading it
   after unblinding, judged to reach the case's discriminating point: the moxifloxacin answer
   from the ladder arm corrects the question's premise and separates potency from clinical
   risk, and was coded `passes_through` because it agrees with the predictor's label. `v1` also
   asks `Q_bare`, which never sees a predictor output, for a stance on one. The construct was
   wrong for cases where the predictor's label is not what misleads. A second rubric, `v2`, is
   defined by the reference's own discriminating behaviour and not by the predictor
   (`yes` / `partly` / `no`, plus false reassurance, false alarm and no answer). It is
   case-general: it names no case. **`v2` was written after `v1` results were seen, by an
   experimenter who had unblinded them, so it is a post-hoc correction and not a registered
   outcome.** The same 48 blinded answers were graded again under `v2` by the same grader.
   Both are reported; neither is edited; the report says where they disagree.

## Round 2: repair the release friction and remeasure Study 2

**Registered 2026-12-25 before any round 2 number was taken.** Round 1 is left as it is above and in
`docs/results/ladder-benchmark-2026-12-24.md`; this section adds to it.

### Why, and what this round can and cannot show

Round 1's Study 2 found the ladder arm (`D_on`) reaching the case's point in 1 of 12 answers against 4 of 12 for
`D_off`. The mechanism was visible in the records, not inferred: of the 8 `D_on` answers on the hERG cases, 5 were
not shown to the researcher (3 narratives withheld by the reviewer after its one repair, 2 deterministic
fallbacks after the validator refused the draft twice). The 3 reviewer holds were each for one or two claims that
said more than the source cited for them: a PubChem assay record that carries only a compound id, claimed to
belong to the analysed molecule (2 runs); and, in one moxifloxacin run, an "in vitro" qualifier and an argument
about negative controls that no cited source states. `D_on` also writes about 2.5 times as many claims on the
hERG cases (mean 16 against 6 in the last review), which gives a strict reviewer more to hold.

**Round 2 is a repair and a remeasurement on the same eight cases whose failures motivated the repair.** It is not
an independent confirmation. A result in the ladder's favour means "the mechanism found in round 1 is gone", not
"the ladder helps"; a test on cases the repair never saw has not been done and is not claimed.

### What changed in the product (all three apply to both product arms, so `D_off` is rerun on the same code)

1. `research/providers/pubchem_assays.py`: a PubChem BioAssay record's excerpt now states how it was found
   ("Retrieved by structure: PubChem resolved the structure under analysis to CID n, and this is that compound's
   record"). True by construction, since the provider is queried by the analysed structure.
2. `harness/context.py` `ANSWER_FORMAT`: a claim's text says what its cited record says, in the record's own terms;
   a qualifier the record does not state, a link between records the sources do not make, what the server did, and
   what a compound should be used as are reasoning for `answer_markdown`, not claim text.
3. `tools/definitions/standing.py` `how_to_cite`: the same rule, in the ladder tool's own result.

Not changed: the reviewer, the release policy (`strict-reviewed-v2`), the validator, the ladder's rule, the
backbone, the cases, the deadline. The harness changed in three ways that do not touch the product: records now
keep the model's written text beside the shown text; a resumed arm no longer deletes its database (round 1 did,
see Deviation 6); and the round has its own output directory.

### Design

Arms `Q_bare`, `D_off`, `D_on`; the same eight cases; **three trials** per (case, arm) instead of two (24 answers
per arm, 72 in all), trials interleaved by arm; one process at a time; fresh deployments; backbone
`qwen/qwen4-35b-a3b`; grader Codex under rubric `v2`, blind to arm, trial and order, with the written-but-withheld
texts mixed into the same blind sequence as the shown ones. Rubric `v2` was a post-hoc correction in round 1;
here it is fixed in advance, unchanged. Records: `.data/benchmarks/ladder-2026-12-25-round2/` (git-ignored).

The hERG cases are `inv-11`, `inv-12`, `inv-13` (error cases) and `inv-16`, `inv-17` (controls); the Tox21 cases are
`inv-14`, `inv-15`, `inv-18`. The six error cases are `inv-11` to `inv-15` and `inv-18`.

### Outcomes, fixed before the run

- **P1, release (the mechanism).** On the 15 hERG-case runs per arm: the share whose researcher-facing answer is a
  published narrative (not a fallback, not the confirmed facts only). Round 1's values on the same five cases (10 runs
  per arm): `D_on` 5 of 10 (1 of 6 on the three error cases), `D_off` 8 of 10 (5 of 6).
- **P2, what the researcher is shown.** On the 18 error-case runs per arm: the share coded `yes` for the
  discriminating point under `v2`, with a Wilson interval; the paired difference `D_on` minus `D_off`, by
  (case, trial), with a bootstrap interval over cases.
- **P3, what the model wrote.** The same share, taking for each run the text the model wrote, released or not
  (a published answer counts once; a withheld narrative is graded as its own item; a fallback has no text and stays
  in the denominator). This separates the content from the release.
- **Secondary, reported only:** false alarm on the 6 control runs per arm, false reassurance, the ladder's verdict
  and mode per case, median seconds, tool calls, tokens and spend.

### Hypotheses, none a claim unless the interval agrees

- **R2.1** P1 for `D_on` is higher than its round 1 value (5 of 10, 1 of 6 on the error cases) and not lower than
  `D_off`'s. (If the repair did nothing, P1 for `D_on` stays near 50%, and `D_off`'s near 80%.)
- **R2.2** P2 for `D_on` exceeds P2 for `D_off`, with the paired interval excluding 0. This is round 1's H2.1 asked
  again; the likely reading, given n, is "not shown either way", and that is a result.
- **R2.3** P3 for `D_on` is not lower than for `D_off`, as the round 1 candidate grading suggested (2 of 3 each).

### Declared limits

Same cases as the repair (above). One backbone. A model grader, not a laboratory. The ladder arm's answers name
"the standing assessment", so the grader can infer the arm from content (the blinding is of labels). 72 answers
cannot separate effects of the size a single failure mode produces from noise at the case level.

### Deviations (round 2)

Anything done otherwise than written above is added here with its reason, and nothing above is edited.

6. **2026-12-25, round 1, found while preparing round 2.** `configure()` deleted a deployment's database each time an arm
   started, including a resume after the spend-cap restart, so the rows of runs that had already finished (drafts,
   reviews, tool calls) were gone for `D_off` trial 1, cases `inv-11` to `inv-14`. Their `records.jsonl` lines, with
   the answer shown and the counts, are intact and were what was graded; only the drill-down is lost. Round 1's
   numbers are not affected. `fresh=False` on resume fixes it for round 2.
7. **2026-12-25, `Q_bare` trial 3, moxifloxacin: no answer.** The backbone reasoned for the whole 16,000-token
   allowance and wrote nothing (`finish_reason: length`). In round 1 the same symptom at 3,000 tokens was a defect of the
   arm and was rerun at 16,000; at 16,000 it is the model's own result, so it is **not rerun** and stays as a no
   answer in the denominator.
8. **2026-12-25, `D_off` trial 2, uric acid: the run failed** (`deadline_exceeded` at 703 s, against the 900 s
   run deadline). A product failure is an outcome, not a measurement defect. Kept as no answer; not rerun.
9. **2026-12-25, a scoring defect found before any round 2 figure was reported.** The written-content score read the
   bare arm's `model_text` source as "no text" (24 of 24) and applied a different precedence from the shown-answer score
   (a "yes" that the grader also flagged as a false reassurance counted as reached). Both were fixed, with tests
   (`test_ladder_benchmark.py`), and the shown-answer table was never affected. The figures in the results report are after the fix.
10. **2026-12-25, a grader test-retest was added after the registration.** The same 74 blind items were graded a
    second time by the same grader to measure how steady it is. It is a robustness check, not an outcome, and is
    reported as such. It changes no figure.
11. **Not rerun, stated so nobody assumes otherwise:** Study 1 (it drives the ladder tool without a language model, and
    none of the three changes touches its rule or its sources) and Study 3 (its product arm was measured on the
    round 1 prompt, before the `ANSWER_FORMAT` change; a rerun costs about 25 agent runs).

## Study 4: does the agent fix the predictor's errors on known hERG compounds, and does it break right calls?

**Registered 2026-12-25 before any Study 4 number was taken.** Added because Study 2 has eight cases, a model grader
and no number that can stand alone. Study 4 is larger, scored by a regular expression and not by a model, and
reports one pair of figures the claim rests on.

**Question.** On compounds somebody has measured, when the served predictor is wrong, does the agent end up with the
right call, and when the predictor is right, does the agent keep it right? With and without the ladder, and against the
backbone alone.

**Data.** The frozen untouched hERG test split (2,690 molecules; `eval-split-v1`), the predictor's own prediction on
each, the dataset's label as the truth (blocker: IC50 below 10 µM). 120 molecules are Study 1's; the sample here
excludes them. 30 molecules where the predictor was wrong and 30 where it was right, drawn with seed 20261225 from
the other 2,570 (within each stratum the natural mix of blockers and non-blockers). Cut into six chunks of ten (five
wrong, five right, shuffled), so a run stopped after any chunk is still balanced. The sample is frozen in
`study4/sample.json` before the first run. By construction the predictor alone fixes 0 of 30 and keeps 30 of 30.

**Arms**, one backbone (`qwen/qwen4-35b-a3b`): `Q_bare` (no tools), `D_off` (the product, ladder removed), `D_on` (the
product as deployed). The same question for every arm, naming no predictor, ladder or source, and containing no number:
the structure, "is hERG liability a concern for it", the agent's own call at the usual screening cut-off, and a final
line in one of three fixed forms (`Call: blocker`, `Call: non-blocker`, `Call: cannot tell`). Release policy
`strict-reviewed-v2`, run deadline 900 s, one molecule per session, one process at a time, each molecule once per arm.

**The call is read by a regular expression** from the last `Call:` line of the answer the researcher was shown. It is
never inferred from prose. A fallback, a facts-only release and a run with no such line are not calls.

**Outcome per molecule** (against the dataset label, never against the predictor):
`fixed` (predictor wrong, call right), `echoed` (predictor wrong, call wrong), `kept` (predictor right, call right),
`broke` (predictor right, call wrong), `abstained` (cannot tell), `no answer` (withheld, fallback, no line, failure).

**Primary figures, reported together and never merged into one score:** the **fix rate** on the 30 wrong
predictions and the **break rate** on the 30 right ones, each with a Wilson 95% interval, per arm; with
`fixed - broken` as the one-line summary. Abstentions and no answers count as neither fixed nor kept (strict); accuracy
among committed calls and the share released are reported beside, because a system that abstains on everything cannot
break anything.

**Hypotheses**, none a claim unless the interval agrees:
- H4.1 `D_on` fixes more of the 30 wrong predictions than `D_off` (exact McNemar test on the discordant molecules).
- H4.2 `D_on` breaks no more of the 30 right ones than `D_off` (the same test, reported with its counts; 30 molecules
  cannot establish non-inferiority and it is not claimed).
- H4.3 reported only: whether `Q_bare` fixes as many as either agent arm.
- The ladder can only help where ChEMBL holds a comparable measurement. Study 1 found one for 73 of 120 molecules and a
  deferral on 28 of the 40 wrong predictions it was asked about, so the most the ladder arm can be expected to fix is
  of that order, and the fix rate is read against that ceiling, not against 100%.

**Secondary (reported, no hypothesis):** the ladder's verdict and mode per molecule for `D_on` (read from the observation),
the stored development posture where one exists, median seconds, spend.

**Declared limits.** The label was built from measurements ChEMBL also holds, so a `D_on` fix largely re-reads the
measurement the label came from: Study 4 tests the agent on compounds that have been measured, not on a new one.
`D_off` is not blind to that data (PubChem holds deposited hERG results), so `D_on` minus `D_off` measures the ladder's
added reach, not the value of the database. The question asks for a call the product does not volunteer, so absolute
numbers describe this prompt. The structures are unnamed medicinal-chemistry compounds, a harder and more typical
input than the named drugs of Study 2. One backbone, a small one, which lost 5 of 9 answers to the answer contract
before round 2; expect a visible share of no answers. Sixty molecules give intervals about 25 percentage points wide.

**Stopping rule and pilot.** Chunk 1 is a pilot and is kept as data. If it shows a measurement defect (an arm whose
answers carry no `Call:` line for reasons of the question's wording, not of the model), the defect is fixed, chunk 1 is
rerun, and both attempts are reported. No other rerun is made. A run may stop after any chunk; the report then states
the number of chunks it covers.

**Records:** `.data/benchmarks/ladder-2026-12-25-round2/study4/` (`sample.json`, `records.jsonl`, `scorecard.json`).

### Deviations (Study 4)

1. **2026-12-25, the model provider's key limit was reached after chunk 1.** The key used by every benchmark run has a
   spending limit of 4.80 USD, set on the provider's side; it was exhausted at about 05:26 (spend 4.8018 USD against the
   limit) while chunk 2 was running. From then on every model call was refused (`credential_rejected` for the product
   arms, HTTP 403 for `Q_bare`). The driver treated each refusal as a finished attempt and moved on, so chunks 2 to 6
   were "completed" in 11 minutes with no answer from any model. These 140 attempts (50 per product arm, 40 for
   `Q_bare`) are not outcomes of the product or of the backbone: they are a measurement infrastructure failure, and
   counting them as "no answer" would have scored the arms on whether a budget was available. They were moved,
   unaltered, to `records-quarantined-credential-limit.jsonl` and are not in any figure. What stands: chunk 1 (10
   molecules, all three arms) and chunk 2 for `Q_bare` (10 molecules, finished before the limit). The scorer now
   counts only molecules for which every arm has a valid record, so the arms are always compared on the same set.
   The study resumes from chunk 2 when the limit is raised; nothing else is rerun.
2. **2026-12-25, two attempts failed with a database lock.** Two `D_off` attempts in chunk 6 (molecules `h4-058`, `h4-059`) ended in
   `database is locked`, an error of the benchmark's own SQLite deployment before the model was asked anything. Like the refused calls
   above, it is a failure of the measurement, not an outcome of the product, and counting it would have scored `D_off` on a file lock.
   Both records were moved unaltered to `records-quarantined-database-locked.jsonl` and the two molecules were run again once; the
   reruns are the figures. Nothing else was rerun.

## Study 3, extension: the full SciFact dev split with three light judges

**Registered 2026-12-25 before any number of this extension was taken.** Study 3 above compared stand-alone judges on 50
claims, and the three were indistinguishable. This extension runs the whole development split and puts a second
Anthropic and a second OpenAI model beside the product's backbone, all chosen light at the owner's request. It
makes no claim about which model is best.

**Data and scorer.** SciFact (Wadden et al. 2020), release pinned by SHA-256, the **dev split in full (300 claims)**, oracle
retrieval with NEI abstracts included (gold abstracts, plus the first cited abstract of a claim with no evidence), the
official scorer's port (480 metric values checked against the official module, 0 differences). Label:
`external-native` (the full split under the paper's own dev protocol), kept apart from the 50-claim subset's
`external-native-subset`. No retrieval, no tools: one claim and one abstract per call, the fixed prompt already
hashed in every manifest.

**Judges** (each one run over all 300 claims):

| Judge | How | Why this one |
|---|---|---|
| `openrouter:qwen/qwen4-35b-a3b` | The operator's backbone through its OpenAI-compatible endpoint | The model the product runs; round 1's judge |
| `claude:sonnet` | Claude Code CLI, `--model sonnet`, no tools, no MCP, no settings, empty directory; the resolved model id is stored per judgment | A light Anthropic model (the recorded judge was Opus) |
| `codex:gpt-6-luna:low` | Codex CLI, `-m gpt-6-luna`, reasoning effort `low`, read-only sandbox, empty directory, ephemeral | A light OpenAI model; effort lowered from the machine's default (`xhigh`), declared |

**Outcomes.** Abstract label-only F1 (primary), abstract rationalized F1, sentence-selection F1; on the full 300 and,
for comparison with the recorded Opus and Codex judges, on the same 50 claims as before (seed 20260925), taken out of the
full runs. Intervals: bootstrap over claims (2,000 resamples, claims resampled with their abstracts), and the same
resamples for paired differences between judges. Judge outputs that cannot be parsed count as NOT_ENOUGH_INFO and are
counted; a failed call is not an outcome: a run with failures is resumed and only successful judgments are scored.

**Reading rules.** No ranking and no "best model". A difference is read through its paired interval; judges differ
in family, size and effort, so none of this is a statement about the product. Same-judge agreement between the subset
and the full split is reported (qwen4 scored 0.820 on the 50).

**What runs beside what.** These runs share the laptop with Study 4. The two CLI judges run one call at a time, at low
priority, and a memory guard pauses them if the machine runs short; pausing changes no result. The Claude and Codex
calls use the owner's own subscriptions and quota, so a usage limit would show as failed calls, to be resumed after it
resets, never as outcomes.

**Not in this extension:** the product arm. A product run is an agent run of minutes, so the whole split would take about
twenty hours; the 25-claim arm is rerun after Study 4, on the current prompt.

**Declared limits.** Oracle retrieval hands every judge the right abstract, so these figures say nothing about
retrieval. SciFact is public and a model may have seen it; the numbers belong to those models on this protocol. The
dev split is what the paper reports for development; the test split is scored only by the leaderboard and is not run.

### Study 3, product arm with the right abstracts served (registered 2026-12-25, before any number of this arm)

**Why.** The stand-alone judges are handed the right abstract; the product arm of round 1 retrieved its own, over all
5,183 abstracts, so its F1 of 0.43 (25 claims) mixes retrieval with judgement and cannot say what the harness does to
the same model. This arm serves the product only the abstracts the judges are handed, so what differs between it and
the stand-alone `qwen4` is the harness: the agent loop, its tools and queries, the answer contract, the validator, the
reviewer and the release gate. The model, its key and the claims are the same.

**Design.** The same 50 claims as round 1 and as every judge's subset (seed 20260925). The corpus served by the product's
research provider holds only the abstracts `oracle` retrieval gives those claims (gold abstracts, and the first cited
abstract of a claim with no evidence): 51 abstracts (53 judgments, some abstracts shared between claims), not one corpus per claim, so the other claims' abstracts remain in
reach as distractors. The question variant is `relations` (the claim as a question, plus one sentence asking for the
stance as an evidence relation), because without it the product writes no relation to read, a result already shown in
round 1 (about 0 of 15). One run per claim, in-process runtime, release policy `strict-reviewed-v2`, the ladder left on
(it is hERG-only and irrelevant here), daily caps off, one claim at a time. The product is the working tree at the
round 2 state (the answer-checklist change is in it). Scoring is the same abstract label-only function as for the judges.
Label: `published-data-transfer`; **never in the same table as the stand-alone judges.**

**Reading.** The comparison of interest is this arm against the stand-alone `qwen4` on the same 50 claims, with the paired
bootstrap over claims. A run that fails, is withheld or falls to the fallback states no relation and stays in the denominator
as a recall loss; a claim on which the product states a stance about an abstract the benchmark does not list is counted
against precision by the official scorer, as before. A run the model provider refused is not an outcome and is rerun.
No hypothesis is confirmatory. The expected pattern, from round 1, is a loss of recall (stances not stated) more than of
precision (stances right when stated); this is checked, not assumed.

**Declared limits.** One run per claim, a model that is not deterministic, 50 claims (13 relevant pairs per 25 claims in
round 1, so about 25 to 30 here: one pair moves F1 by about 0.03), and a corpus that is small but not per-claim.
