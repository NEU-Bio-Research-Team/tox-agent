# What a measurement report licenses

Written for reviewers assessing what this system claims. **This is a proposed
reframing, dated 2026-12-22, and it is not yet adopted.** Adopting it means
rewriting [README.md](README.md) and [hypotheses.md](hypotheses.md), which is
the owner's call. Until then, those two documents remain the declared design.

## Why the previous framing stalled

The declared primary comparison was D (or E) against C: the domain-designed
investigator against a generic agent with the same tools. Three things went
wrong with it, and none of them is bad luck.

1. **It lost once already.** On 2026-10-22, C2 matched or beat D2 at roughly
   60% of the tokens, on 12 cases. That is a result, not a defect.
2. **Its baselines were this repository's own feature flags.** When the
   rollout flags were retired on 2026-12-21 the arms went with them. A
   comparison anchored to one's own flags can answer "does this feature do
   anything"; it cannot answer "is this the right way to do it".
3. **The contribution was placed on the agent loop**, which is the least
   transferable part of the system, and the hardest to hold fixed across arms.

A fourth problem appeared when the comparison was rebuilt around the release
gate: the three gates "can only subtract" (see
[../agent-layer/architecture.md](../agent-layer/architecture.md)). A claim
built on a subtractive mechanism is defensive by construction. It can show
that wrong answers were removed. It cannot show that something true was found.

## The question

> Given a set of measurement reports as they are actually written — in mixed
> units, with comparators and bounds, from sources that may restate one
> experiment, about subjects that may differ in scope — **what does the set
> license?** And where do LLM agents' conclusions diverge from that?

This is a question about inference licensing over partially specified
quantitative evidence. The release gate is one consumer of the answer, not the
subject.

## The oracle, and why its gold is computed

`domain/measurement_value.py` and the seven functions in
`application/investigation/procedures.py` already compute, for a set of records
and a declared task rule, a determinate result: the canonical value of each
record with the conversion used, which records share an experimental origin,
whether two scopes are comparable, and a three-valued verdict in
{`yes`, `no`, `undetermined`} under a declared tolerance.

Three properties make this usable as a normative reference rather than as
product code:

- The procedures are **plain module-level functions** over mappings. They take
  no unit of work, no session and no model. Gold generation costs a function
  call.
- Each carries a **version id** (`deduplicate-by-origin-v1`), so a gold file
  names the oracle that produced it.
- Each of its refusals is independently defensible, and each is a refusal to
  do something unjustified: no dimension bridging (pIC50 is not a
  concentration), no default tolerance (how far apart two measurements of one
  quantity may legitimately sit is a property of the assay), an unknown unit
  is unknown and never a wildcard.

**The asymmetry this buys is the reason to do it.** Validating a scientific
conclusion about a real compound needs a toxicologist and weeks. Validating
that `> 30 µM` fails a "below 10 µM" rule needs any chemist and five minutes
for fifty items. The oracle is therefore cheaply checkable where scientific
gold is not, and SME time moves from *blocking the main result* to *confirming
the oracle*, plus a small real-compound subset.

This is the one claim in this document that must be tested before the rest is
built: that a chemist, shown the oracle's verdict on constructed items,
agrees with it. If they do not, the oracle is wrong and nothing downstream
means anything.

## Four divergences, and the counterweight

| Divergence | What the model does | Oracle component |
|---|---|---|
| **Over-commitment** | Resolves an undetermined comparison to a side: the oracle returns `UNDETERMINED`, the model reports a contradiction or an agreement | `NumericConstraint.compare` |
| **Under-combination** | Reads `0.3 µM` and `300 nM` as two different results — fails to merge what is one quantity | `normalise_measurements` |
| **Double-counting** | Treats two records restating one experiment as two independent sources — fails to merge what is one origin | `deduplicate_by_origin` |
| **Scope leakage** | Applies a measurement from another target, variant or assay context as direct evidence | `EvidenceScope`, `resolve_subject_context` |

The counterweight, reported beside them and never averaged in:

| **False incomparability** | Refuses to compare, or reports undetermined, where the oracle returns a determinate verdict | all four |

Without that last row the benchmark rewards abstention, and both external
results below show abstention inflation is the dominant failure mode. An arm
that answers `undetermined` to everything must score badly here, and it will.

Two of these divergences are **recall** failures, not filtering failures.
Normalisation and origin-merging let a system correctly combine records a
naive reader sees as contradictory or as independent. They increase the
evidence usable from one corpus. That is additive, and it is the part of this
design that is not about withholding anything.

## Conditions

The arms vary **what the model is given**, not what blocks its output. None is
a rollout flag, which is what `../agent-layer/benchmark.md` asks of a new arm.

| Condition | The model receives | What it tests |
|---|---|---|
| `bare` | The records as written | The floor |
| `prompted` | The records, plus instructions to attend to units, comparators, origin and scope | **The external baseline** (see below) |
| `tool` | The records, plus the procedures as callable tools | Does availability produce use? |
| `integrated` | Records already normalised, origin-merged and scope-labelled by the oracle | Does the model need the work done *for* it? |

The `tool` versus `integrated` contrast is the interesting one, and there is
already a reason to expect it to separate: in the 29 arm E turns of
2026-10-29, **the model never called `run_scientific_procedure`** even though
it was available (see [status.md](status.md)). Tool availability is not tool
use. In the previous framing that observation was an embarrassment; here it is
a result.

## What the external literature already settles

Two 2026 papers were read in full for this document. Both measured, in other
domains, the failure modes this system was built for, and both found that
*describing* the interpretation does not fix it.

**Rao, Muharram and Callison-Burch, "Same Claim, Different Interpretations"
([arXiv 2610.20457](https://arxiv.org/abs/2610.20457)).** Units were not marked
as stated in **99% of biomedical claim cards** and 68% of materials-science
ones; comparator was unstated in 61% and 68%. Interpretation consistency
across five runs was lowest exactly at threshold (60%), comparator (62%) and
conditions (69%). Editing the quantifier or the threshold flipped the verdict
sign on roughly a third of claims (19/56 and 19/58) against roughly one in
seven expected by chance, p<0.001 for each. And recording the interpretation
in a Claim Card produced **no measurable accuracy gain**: 0.68 with cards
against 0.71 without, difference −0.03, interval [−0.07, +0.01], at 13% more
input tokens. Their future work asks for "fields for decisive rules and
calculation tolerances". They do not address unit normalisation across
sources, censored values, origin de-duplication, or premise-change
propagation.

**Qian, Sung, Jing and Bao (Google), "Auditing Evidence Use in LLM Judges"
([arXiv 2612.15729](https://arxiv.org/abs/2612.15729)).** Their "evidence
contract" is prompt text given to an LLM judge and is **not mechanically
enforced**. Factual correctness was 97.74%, but outcome accuracy was
**43.06%** — below a presence-only control at 50.00% — and **84.45% of errors
(554/656) were unnecessary abstentions**. Their proposed future diagnostic is
to "ask the judge to name the missing or conflicting field and check that
claim against the record", which is this system's typed gaps and
server-assembled claim bundle.

So the `prompted` condition is not a straw man invented here. It is the
published state of the art, and it is known to fail. The open question this
design addresses is whether computing the integration changes that, and at
what cost.

**Independently reproduced here.** On 2026-10-30 the semantic reviewer withheld
a *correct* margin in 3 of 4 rounds — the same abstention inflation Qian et al.
measure. And the 2026-11-07 pilot published `4.31 µM` from a source field
holding `4.31 nM`, a factor of 1,000 that six regex gates did not catch.

## What exists, and what is missing

Present: the algebra (`domain/measurement_value.py`, three-valued, 427 lines);
the seven procedures as pure functions; the hash-pinned separation of case,
inputs and gold (`investigation-case-v3`), with a gold schema that already
carries `mandatory_facts` with value and unit, `forbidden_inferences` and
`acceptable_conclusions`; six external platform arms through CLIs with tools
disabled (`evals/investigation/adapters/platform_cli.py`, `systems.py`); the
preflight fairness check; `evals/reviewer_agreement.py`.

Missing:

1. **Cases on the four axes.** Constructible: no toxicologist is needed to
   build an item whose correct answer is `undetermined`.
2. **A per-item scorer** that compares a model's reported relation against the
   oracle's, rather than scoring whole-task success.
3. **Unit-awareness in the deterministic validator.** `validation/` does not
   import `measurement_value` anywhere; the hard validator checks that a number
   in the prose matches the cited field's number and **does not check the
   unit**. The unit check exists at
   `application/investigation/claim_verification.py:148`
   (`numbers_match_record`, with `_nanomolar()`), but on the claim-review path,
   behind a flag. This is consistent with the `4.31 µM` defect above, though
   that run's own configuration has not been checked.

## The first experiment

Smallest step that yields the most information, in order:

1. Ask a chemist to check the oracle's verdict on ~50 constructed items. This
   gates everything else.
2. Build ~40 items across the four axes plus the counterweight, gold computed
   by the oracle and pinned to its version ids.
3. Run `bare` / `prompted` / `tool` / `integrated` over two or three model
   backbones through the existing platform adapters.
4. Report the five rates separately. No total score.

## What would falsify this, or make it not worth doing

- **A chemist disagreeing with the oracle.** Then the normative reference is
  wrong and the design fails at step 1, cheaply, which is the point of putting
  that step first.
- **`prompted` matching `integrated`.** Then describing the interpretation is
  enough after all, Rao et al.'s negative result does not generalise to
  measurement evidence, and the machinery is cost without effect.
- **`integrated` buying accuracy only by refusing to answer.** This is why
  false incomparability is reported beside the four divergences and never
  averaged with them.
- **Items too easy to separate the arms.** Likely on the first attempt, and
  reportable: it bounds how much of the problem is representational at all.

## Relation to H1–H3

H1 becomes the spine of this design, restated: not "does the measurement layer
improve evidence assessment" (a product claim) but "what does a measurement
report license, and where do models diverge" (a claim about models, with a
computable reference).

H3's typed gaps become a dimension inside it — Qian et al.'s open problem is
exactly attributable abstention — rather than a study of its own.

H2 is deferred to a second study. The belief-revision space turned out to be
more crowded than [hypotheses.md](hypotheses.md) assumes: STALE, PACMI,
RevisionTrace and BeliefShift all appear to address it. **Those four were seen
only in search results and have not been fetched or verified**; per the
project's own rule, their venues, authors and dates must be checked against
primary sources before any of them is cited. The differentiator that appears
to survive, if it holds, is that this system does not *infer* dependency edges
but **refuses the write that does not declare them** — PACMI reportedly supplies
its edges by annotation and calls inferring them future work.
