# Status

Written for reviewers assessing what this system claims. Mechanisms and open
items are as of 2026-12-17, on `main` at `0b3d3c0` (the first version of this
page was 2026-10-30, at `e5275df`). The measurements below keep the date they
were taken. The two studies of October have not been repeated.

## Summary

The agent layer runs end to end: a question is routed, given a contract and a
case view, investigated with typed tools, validated field by field, reviewed
claim by claim, and released or withheld with a recorded reason. The mechanisms
of H1 and H2 exist and work in a live run; since 2026-11-07 so do per-claim
verification and the gap-driven loop of H3. **No hypothesis has been tested on
scientifically meaningful data.** On 2026-10-30 the semantic reviewer withheld
correct answers often enough to be the main obstacle to measuring anything;
derived numbers are now recomputed by code instead of judged (`b623b6a`), and
no recorded run measures what that did to withholding.

## Mechanisms

| Mechanism | State | Note |
|---|---|---|
| Measurement semantics (H1) | Implemented | Three layers separated; unit and comparator no longer read as identity differences |
| Researcher values as citable versions | Implemented | A value the researcher states is citable, versioned, and declared unverified |
| Claim dependencies (H2) | Implemented | Transitive; a second standing justification keeps the claim; nothing deleted. Currently reachable through one calculation (the exposure margin), because that is the only one the server performs |
| Typed stops and gaps | Implemented | Nine stop reasons (`sources_unresolved` added in `9ba266d`), seven gaps; provider failure separated from insufficient evidence, and an insufficient stop says what is missing and which claim it limits |
| Goal contract, case view | Implemented | Contract cannot be handed gold; view carries refs and counts what it withheld |
| Four serving routes | Implemented | The route selects the capability profile, so a read can do less |
| Scientific procedures | Implemented | Seven operations behind one allowlisted tool: the five of 2026-10-30 plus `resolve_subject_context` and `collect_assay_records` (`694fc23`); a procedure's sub-operations are counted in the run's usage |
| Verification per claim type (§9.1) | Implemented, unmeasured | Since `b623b6a` each claim gets one of six types: code settles artifact facts, derived numbers (the approved calculation re-run from its recorded inputs) and quoted measurements; only scope relations, assessments and what code cannot settle reach the reviewer. `evals/reviewer_agreement.py` measures false accept and false block per checker and type against human gold; that gold does not exist |
| Gap-driven action selection (H3) | Implemented, unmeasured | Since `9ba266d` (flag `decision_loop_v1`) `plan_next_action` ranks admissible actions by the gap they would close and keeps a gap ledger. The H3 benchmark with its controls is not built, and the source-likelihood prior is a development-set prior |
| Workers, caching, model routing, durable resume | Not implemented | Deliberately deferred until traces show the benefit |

## What has been measured

**2026-10-22, four arms, 12 synthetic technical cases, live on
`openai/gpt-6-luna`.** Reported in full in the protocol v2 live report and the
benchmark briefing of that date, kept internally under `docs/results/`.

- 48/48 primary attempts completed without infrastructure error.
- Task success (two graders): A2 3, B2 1–3, C2 7–9, D2 6, of 12.
- **C2 matched or beat D2** at ~60% of the tokens. On this set, the domain
  design showed no advantage.
- Four product or arm defects, not model properties, accounted for most
  failures: the reviewer blocking correct inferential claims; a
  researcher-supplied value being uncitable (T5 was 0/2 for every arm); the
  fallback reading the session's active analysis instead of the run's subject;
  and arm B being unable to retrieve on toxicity-only cases.
- Two *measurement* defects were found by running the study and fixed before
  scoring.

**2026-10-29/30, arm E, same 12 cases, several runs.** Not a graded study; a
check that the new layer runs and a source of defects. Recorded here because
the fixes it produced are in `main`, not because its outcomes are results.

- No infrastructure errors in the final run; no live provider calls.
- The four defects above are fixed. T5 went from 0/2 for every arm to a
  published margin of 30 computed from the researcher's exposure and recorded
  as a derived claim.
- Routes were taken as intended; the read route used 4–6 tool calls against a
  median of 10 for investigate.
- Eight defects were found only by running it live, including two that would
  have invalidated a study: an arm reaching live ChEMBL on a frozen case set,
  and a refused submission recording no reason.

**All of the above used invented compounds and numbers, one trial per case, and
language-model graders — one of them not blind.** It is evidence about
machinery.

**2026-11-07, ToxBench adversarial v2 pilot through the agent layer.** Reported
in `docs/results/toxbench-agent-layer-v2-pilot-2026-11-07.md` (Vietnamese). The
first comparison on real compounds, against ChatGPT and Gemini web outputs. It is
a pilot: ten hand-picked cases, one trial each, two model configurations
(`gpt-5.6-luna`, `gpt-6.1-terra`), a regex evaluator whose flags are not verified
hallucinations, and dataset labels and citations that no expert has verified.

- Valid JSON for the right case: 7/10 and 9/10 for the two agent configurations,
  10/10 for each web platform.
- hERG label correct over all five labelled cases, counting missing JSON and
  `uncertain` as not correct: 3/5 and 3/5 against 4/5 and 4/5.
- Regex-flagged answers: 1/7 and 0/9 against 3/10 and 4/10. The report's own
  limit: this does not measure hallucination, and covers only the answers that
  were JSON.
- Two single-case live runs through the full layer (Astemizole, Terfenadine)
  ended `deadline_exceeded` with no answer released; the second had a draft
  rejected by the validator. The trace shows a live ChEMBL call, so that run was
  not on frozen inputs.
- A 95-case scorecard for the agent layer does not exist; the 95 cases were run
  only for the two web platforms. The report says no system can be ranked on this.

## Open, in the order it matters

1. **The semantic reviewer's error rates are unknown.** On 2026-10-30 it was the
   main cause of withheld answers (arm E: a correct margin withheld in 3 of 4
   rounds), and it limits every measurement taken through the release gate.
   Derived numbers are now recomputed rather than judged; what remains is
   measuring the reviewer's false-accept and false-block rates against human
   gold, and re-measuring how often it still withholds. The November pilot did
   not measure it: its two full-layer runs never reached a release.
2. **SME-verified gold for the pilot.** Until it exists, no number is about
   toxicology.
3. **A tool-matched generic control.** C2 must be raised to a generic agent
   with code execution, dev-tuned to parity, with a scientific owner
   confirming it — the same standard B was held to.
4. **H3 has a mechanism and no experiment.** Action selection now names the gap
   it closes; the benchmark with fixed-schedule, random and ReAct controls is
   not built.
5. **H1 and H2 need their case sets.** The paired axes and the four controls
   are declared; the cases, with gold that includes "undetermined is correct"
   and the second-justification case, are not written.
6. **Routing errors are unmeasured**: no gold states the route a turn should
   take.
7. **Procedures were never chosen by the model** in any live run recorded in
   this repository (as of `694fc23`, 2026-11-07, no turn had called
   `run_scientific_procedure`). Each open gap now names the procedure that closes
   it, in the goal contract and in `plan_next_action`; whether that changes the
   model's behaviour has not been measured. A tool the model does not reach for
   cannot help.
8. **Statistical power.** The technical set is two dependency clusters. A real
   comparison needs enough clusters for its interval to mean something.

## What would change the conclusion

If, with SME gold and a tool-matched C, D or E does not beat C on the paired
cases H1 and H2 are built for, then the domain design does not pay for itself
at this scale, and that is the finding. The design is written so that it can
produce that answer: the mechanisms are flagged, the arms are
configuration-only, and the ablations are declared in advance.
