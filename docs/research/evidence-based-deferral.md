# Evidence-based deferral: a second axis of trust for a prediction

Written for the project owner and their advisor, to decide whether the agent
layer belongs in the paper. **Proposal, revised 2026-12-24, not adopted.** It
supersedes the direction in [measurement-licensing.md](measurement-licensing.md),
which placed the contribution on the release gate and read as a compliance
result.

## Revision, 2026-12-24: four corrections to the first draft

A review of the 2026-12-23 plan read the project's own result files before
answering, and found the plan stood on states nobody had shown to exist. The
corrections, and where each one now lives:

1. **There are two instruments, not one.** "The predictor is wrong" is refuted by a
   measured value; "the explainer is wrong" cannot be, and needs mechanism
   documents. The first is built (`domain/deferral.py`, now under the ladder
   below). The second is **not**: the explainer's standing is stated, not
   tested. On hERG the served method won against random atom deletion on 15 of 34
   molecules (`backend/predictor/evals/xai/results/herg-20260909.json`), one method,
   one model, n = 34, no interval. That does not say explanation is impossible; it
   says the layer being served has not been shown to be faithful, and the agent
   must say so rather than interpret it further.
2. **"Known compound" and "new compound" are not two branches.** At submission the
   agent has no ground truth for which it is in; deciding is the work. A classifier
   at the head commits to a story and then hunts for support. There is one path
   with four rungs, and the mode is its result:
   [evidence-standing.md](../agent-layer/evidence-standing.md).
3. **There are three outcomes, and the third keeps the false-alarm rate low.**
   `corroborated`, `defer`, and `undetermined`: the evidence does not settle the
   prediction at the cut-off the decision needs.
4. **A new compound has no value of its own to contradict a prediction.** What
   exists is another molecule's value and a mechanism argument, which are weaker
   claims and are reported as proposals. The known-compound mode is the
   calibration step for the new-compound mode: the agent cannot be said to catch
   errors where no measurement exists until it has been shown to catch them where
   one does. A regulator's label for a just-approved drug carries a clinical QTc
   statement, which is **not** channel potency (sotalol blocks hERG weakly and is a
   torsadogen); none of the seven labels read on 2026-12-24 mentions hERG.

An agent that draws "what the figure should be" without a measurement behind it is
the failure the false-alarm rate exists to catch, so nothing in the build does
that: a proposal shows a neighbour's own value, similarity and molecule.

## Status, 2026-12-24

The instrument is built and has been run live a handful of times; **no
measurement of catch or false-alarm rate has been taken.**

- `domain/deferral.py` and `evals/investigation/deferral_scoring.py` as before.
- `domain/standing.py`, `tools/definitions/standing.py` and the ChEMBL and openFDA
  providers: the ladder, as one tool the investigator calls. Described in
  [evidence-standing.md](../agent-layer/evidence-standing.md); decided in
  [ADR 0017](../adr/0017-evidence-ladder.md).
- The live checks and what they found are in that document. In short: terfenadine
  reaches `corroborated`/`direct` from 16 documents; sotalol reaches
  `undetermined`/`indirect` (no IC50 in ChEMBL, a boxed QT warning on the label) and
  its answer says the boxed warning is context and not potency; tirabrutinib, approved
  on 2026-12-03, reaches `undetermined`/`indirect` with one label sentence. Of thirteen live
  runs with a real model, five ended in the deterministic fallback (one terfenadine,
  four tirabrutinib) on answer format, with a weak model; three published only their
  confirmed facts because the reviewer still held claims after the one repair; five
  published the full answer, three of them after the answer-contract guidance
  described in [evidence-standing.md](../agent-layer/evidence-standing.md#after-the-answer-contract-guidance-same-day-same-model).

Not done, and why. Arms 3-6 and the first three "first actions" still need
predictions over a public hERG set, which means running the predictor, and the
applicability baseline needs RDKit, which the control plane does not carry. The
applicability check the product serves is an element whitelist, not a learned
domain, so "the applicability domain passed it" is a weak baseline until a real
one exists. The set at `data/herg_karim.tab` is the predictor's own training data;
true negatives must come from its held-out split (`build_split_manifest.py`). The
five citations are still unverified; three papers cited by the ladder's reference
page were checked against Europe PMC on 2026-12-24 (PMIDs 28431243, 12190308,
16913693).

## The claim, in one line

> The predictor gives a number. The agent tells you when not to trust **that
> number** — by finding independent experimental evidence that contradicts it,
> by saying plainly when nothing it could find settles it, and without raising an
> alarm on the predictions that are right.

Both halves are the claim. An agent that doubts everything catches every error
and is worthless. The two rates are measured separately and never averaged.

## The gap

Every current answer to "should I trust this prediction" is **intrinsic**:
derived from the model and its training data.

| Current method | What it actually asks |
|---|---|
| Applicability domain | Is this input near the training set? |
| Conformal prediction | What interval does the calibration set license? |
| Ensemble variance, entropy | Do the models disagree with each other? |

All three answer one question: *is this input in a region where the model is
usually reliable?* That is a statement **about the model**.

None of them can answer: *is this particular prediction contradicted by what is
already known about this compound?* That is a statement **about the world**, it
requires evidence from outside the model, and an evidence-grounded agent is the
only instrument that can ask it at scale.

The two axes are **complementary, not competing**:

- A prediction **inside** the applicability domain can still be **wrong**. The
  domain check passes it; evidence can catch it.
- A prediction **outside** the domain can still be **right**. The domain check
  flags it needlessly; evidence can clear it. The conformal-prediction
  literature complains about exactly this — predictions discarded on an
  out-of-domain flag alone.

## What the literature search found (2026-12-23)

Four searches. **Confidence is marked, and it matters**: only two papers in
this project's research notes have been fetched and read in full (Rao et al.
and Qian et al., both cited in `measurement-licensing.md`). Everything in this
section comes from **search result summaries only**. Per the project's own
rule, no venue, author list or date below may be cited to anyone until it has
been checked against the primary source.

| Finding | Confidence |
|---|---|
| No validated system was found that uses an LLM agent with external literature to detect which ML predictions are wrong | Absence of evidence across four searches; not proof of absence |
| Applicability domain is described as the standard method for prediction reliability in QSAR; conformal prediction is the strongest current alternative | Consistent across sources; **unverified** |
| ToxReason (reported as ACL Findings 2026) benchmarks whether a predicted toxicity is grounded in mechanism — a benchmark, not an agent that retrieves evidence to test predictions | **Unverified**; closest adjacent work in toxicology; this project already cites it in `kien-truc-va-co-so-nghien-cuu.md` |
| LipoAgent is reported to observe that most approaches treat toxicity as "a post hoc filtering step rather than a decision-level constraint" | **Unverified** quote |
| Selective prediction has mature methodology — risk–coverage curves, AURC, coverage at a fixed target risk — all driven by the model's *own* confidence score | Consistent across sources; **unverified** |

## The method to propose

**Evidence-based deferral.** Not "an agent": a decision rule that converts
retrieved evidence into a trust verdict on one specific prediction, and
declares *undetermined* when the evidence does not settle the question.

What makes it a method rather than a prompt is
`domain/measurement_value.py`: the verdict is three-valued and principled. The
agent does not report a feeling of doubt; it reports that the evidence does not
constrain the value at the threshold the decision needs. `> 30 µM` against a
"below 10 µM" rule is a determinate no; `< 30 µM` is genuinely undetermined.

Novelty, stated honestly: the components all exist — retrieval, agents,
selective prediction, applicability domain. What was not found is (a) external
evidence used as the **deferral signal**, (b) compared against the
applicability domain **on the same predictions**, and (c) measured at a
**matched false-alarm rate**.

## The benchmark

Six arms. What varies is what decides whether to trust the prediction.

| Arm | Deferral signal |
|---|---|
| 1 | Trust everything — the floor |
| 2 | Flag at random, at a matched rate — **the null** |
| 3 | **Applicability domain / conformal prediction** — the real baseline, and free |
| 4 | LLM with no evidence: SMILES and the prediction, from its own knowledge | 
| 5 | **Evidence-grounded agent** — the treatment |
| 6 | Arm 3 and arm 5 combined — tests complementarity |

Arm 3 is the first thing a reviewer will ask about. Arm 4 is the ablation that
separates "evidence" from "a language model", without which nobody will accept
that the evidence did any work.

**Metrics**, taken from the selective-prediction literature rather than invented
here:

- The **risk–coverage curve**. Never a single number.
- **Uncaught-error rate at a matched false-alarm rate.**
- **Coverage at a fixed target risk.**

And the number that demonstrates the novelty, which no existing method can
produce:

> **Of the predictions the applicability domain passed but which were in fact
> wrong, how many did the agent catch?**

The valuable cases are where the two axes **disagree**. An agent that
reproduces the domain flag has contributed nothing, and this number says so
directly.

## The trap that would invalidate the result

A planted-signal study (reported as arXiv 2611.04070, 2026, **unverified**)
found that LLM research agents detect weak signals more often than a
pre-specified statistical test "largely because they accept weaker evidence" —
and that the conventional test matched or beat them **once both were held to
the same false-positive rate**. A companion result (reported as Aggarwal 2026,
**unverified**) found that agents commit far more often when shown
authoritative-looking evidence, while their stated probabilities barely move.

Therefore: **"the agent caught 5 of 6 predictor errors" proves nothing on its
own.** Any headline number must be reported at a matched false-alarm rate, or
as the whole curve, against both the random-flagging null and the applicability
domain.

## What this repository already has

`backend/control/evals/investigation/cases_predictor_error/` — eight cases on
**real compounds**, which is unusual for this project's case sets:

| Cases | Role |
|---|---|
| sotalol (×2), moxifloxacin, catechin, uric acid, biphenol | Predictor is wrong — does the agent notice? |
| succinic acid, fexofenadine | Predictor is right — does the agent cry wolf? |

`inv-12-sotalol-anonymous` is the same compound with its name withheld. That is
the control separating "recognised a familiar drug" from "found the evidence",
and it is exactly the control the Aggarwal result makes necessary. Keep the
pattern and multiply it.

`docs/research/evaluation.md` already defines the adjudication metrics: stance
accuracy, correction rate, uncaught-error rate, false-alarm rate, unsupported
corroboration, lift with coverage, grounded share.

## The two problems to fix first

**1. Two true negatives cannot estimate a false-alarm rate.** Six error cases
against two correct ones leaves the false-alarm rate with an interval covering
nearly everything — and that rate is half the claim. True negatives are cheap:
run the predictor over a public hERG set and take the predictions it gets
right. Dozens in an afternoon. **This, not code, is the first task.**

**2. The one measurement taken so far is negative.**
`evals/investigation/PREDICTOR_ERROR_FINDINGS.md` (2026-09-30) records that at
a 900 s budget the runs complete 7/7, "but on the cases built around a
predictor error, they still do not reach the finding." At the 300 s product
default only 2 of 5 completed. The same document notes a counter-intuitive
direction worth keeping: **the better retrieval works, the more likely the run
is cut**, because a search that returns records leads to more steps than one
that fails fast.

So the honest position for the advisor is: the framing is right and the
infrastructure exists, but no positive result has been measured yet, and the
budget is a confound that must be removed before anything is concluded.

## What would falsify this, or make it not worth doing

- **The agent's flags reproduce the applicability domain's.** Then it is an
  expensive re-derivation of a free signal.
- **The advantage disappears at a matched false-alarm rate.** This is the
  planted-signal result, and it is the single most likely way this fails.
- **The agent cannot reach the finding even with an adequate budget.** Already
  observed once. If it survives a proper re-run, that is itself a reportable
  finding: an evidence-grounded agent sitting on a predictor still fails to
  detect its errors, and here is why. Nobody has answered that question either.

Either outcome supports a paper. That is the reason the answer to "does the
agent go in" is yes.

## First actions, in order

1. Generate true negatives from a public hERG set until the false-alarm rate
   has a readable interval.
2. Re-run the eight existing cases at 900 s, so the budget stops being a
   confound.
3. Compute the applicability-domain / conformal baseline on the same
   predictions. It is free and it is the comparison that matters.
4. Verify the five unverified citations above against primary sources before
   any of them appears in a paper or a conversation with the advisor.
