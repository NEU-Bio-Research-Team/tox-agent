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
