# Agent layer: what related work already claims (item C8)

Written for the project owner and their advisor. Item C8 of
`docs/plans/paper-readiness-2026-12-27.md`. It replaces "a first web search found
related work only as snippets; nothing was opened" with pages that were opened.
It is **not** a systematic review: four web searches on 2026-12-27, ten papers
opened, and for most of them only part of the text. "Not found" below means not
found in what was read. It never means absent from the literature.

## 1. What was claimed, and what each claim is up against

| # | Claim the project could make | Closest prior work found | Verdict |
|---|---|---|---|
| 1 | A claim-level gate: the answer is split into claims, unsupported ones are withheld or qualified before release | Verification-first agents (materials science), claim-selective certification (medical RAG), EviBound (ML experiments) | **Not novel as a mechanism.** What remains is the domain and the measurement, not the idea |
| 2 | An evidence step that checks a model's prediction for one compound against independent measurements of that compound, and grades how directly they bear on it | Nothing found that does this at answer time. CLADD retrieves text about *similar* molecules; the Frontiers perspective proposes provenance but no compound-level check. The idea is close to weight-of-evidence practice in toxicology, which is established | **No match found in a narrow search; do not write "first".** Place it as an implementation of weight-of-evidence norms |
| 3 | The protocol finding: small changes in the release gate moved the measured effect of the ladder from about -25 to +17 points | Harness-sensitivity audits exist for agent benchmarks (varied tools, templates, faults, context), none in a scientific domain among those read | **The general point is not novel; the specific setting may be.** No paper read varies the release gate and reports how that moves the effect of a *different* component |

## 2. What was opened, and how far

Dates and authors are as shown on each page. "Read" says what the reader had.

| Paper | Read | What it is | Relevant to |
|---|---|---|---|
| Ken Lew, Kantapon E Nakornsri, Bonnie Pang. *From Evidence to Intervention: Verification-First Agents for Scientific Hypothesis Generation*. NeurIPS 2026 workshop "AI for Science: Verification in the Age of AI Scientists", poster | Listing page (abstract) | Routes a question to evidence, checks database queries, drafts a cited answer, compares each claim with its cited evidence, revises failures; claims that persistently fail are "removed or qualified". Task: MPCVD single-crystal diamond growth. Reports 77% of unverified test answers reaching the user with at least one unsupported or contradicted claim, 10% with verification | 1 |
| Shao Kan. *Claim-Selective Certification for High-Risk Medical Retrieval-Augmented Generation*. arXiv 2605.21949, 21 May 2026, v1, preprint | Abstract and sections 1 to 7 verbatim | Splits a medical RAG response into claims, scores them against retrieved evidence (rule-based, lexical overlap plus a cue lexicon), maps to full, partial, conflict or abstain. 2,223 questions (OpenFDA, FAERS, PubMed, PubMedQA, 120 synthetic); main split 1,470 / 314 / 319. Every number is "computed against construction-derived weak labels"; a 100-item re-audit agrees on 73 (kappa 0.50). No user-facing withholding found in the text read | 1 |
| Ruiying Chen. *Evidence-Bound Autonomous Research (EviBound)*. arXiv 2511.05524, 28 Oct 2025, v1, preprint | Abstract | Two gates around code execution; claims propagate only when backed by a queryable run ID and artifacts. 8 tasks, none biomedical. Prompt-only baseline 8/8 claimed and 0/8 verified; with the gates 7/8 verified. A machine check, not a model reviewer | 1 |
| Yin, Du, Prince, Cherukara. *Artifact-centered Claim-aware Observability for Autonomous Scientific Agents*. arXiv 2608.18312, 18 Aug 2026, v1, preprint | Abstract | A proposal for logging claims with evidence bindings and verification records. No experiments | 1 (weak) |
| Nama et al. *What Are We Actually Measuring? A Harness Sensitivity Audit (HSA) for Agent Benchmarks*. arXiv 2612.06911, 4 Dec 2026 (v2 8 Dec), preprint | Abstract, sections 1 to 4.4 and the start of 4.5 verbatim | Changes one harness setting at a time (19 changes in seven categories: registry, template, schema, value, loop, fault, context) and reads task success with four behaviours. SOP-Bench, 11 models. "thirty look-alike tools lower the TSR by up to 9pp (24pp when shuffled in)". None of the 19 changes in its Table 1 is a verifier or release gate. The abstract also says "an abstain option cuts confident wrong answers when results stay empty, at a clean-run cost"; the abstain option is not one of the 19 rows, and how it was tested was not read | 3 |
| Zhang et al. *Stop Comparing LLM Agents Without Disclosing the Harness*. arXiv 2605.23950, 7 May 2026, position paper | Abstract | Argues harness-induced variance "can substantially exceed model-induced variance"; proposes a disclosure standard. No figure in the abstract | 3 |
| Vats and Golev. *The Scaffold Effect in Coding Agents*. arXiv 2607.22585, 8 Jun 2026, under review at a workshop | Abstract | Three harnesses, two models, 50 Terminal-Bench Pro tasks; "up to a 40x difference in tokens per solved task" | 3 (weak) |
| Hardy et al. *Agent Evaluation Reliability: More Tasks Won't (Always) Fix An Agent Leaderboard*. arXiv 2610.00651, 30 Sep 2026, preprint | Abstract | Variance decomposition over 22 leaderboard benchmarks; pooling raises projected reliability from 0.44 to 0.75 | 3 (weak) |
| Lee et al. *RAG-Enhanced Collaborative LLM Agents for Drug Discovery* (CLADD). arXiv 2502.17506, v3 13 Nov 2025, preprint | Abstract, sections 1 to 3 and the start of 4 verbatim | Agents retrieve annotations of structurally similar drugs and answer. Tasks include hERG, DILI, Skin and MLSMR Mtb activity; Tox21 not found. Retrieval is by structural similarity; no check against independent measurements of the query compound and no answer-time withholding found | 2 |
| Luechtefeld and Hartung. *Evidence-based AI: from trailblazer to trustblazer?* Front. Artif. Intell. 9 (2026), 3 Jun 2026, perspective | First ~40,000 characters verbatim | Proposes an agent stack with provenance-linked artifacts and abstain-or-escalate rules. No experiment; no compound-level check in the part read; neither hERG nor Tox21 appears in the part read | 2 (weak) |

Parts of several reads (the later sections of the HSA, claim-selective and CLADD
papers, and the Frontiers perspective) came as a machine-written summary of the
page rather than as verbatim text; none of those statements is used above.

## 3. Leads that were not opened

Seen only as search snippets, so nothing here is evidence yet: *Knowing When Not
to Answer: Abstention-Aware Scientific Reasoning* (arXiv 2602.14189), a
biomedical claim-verification paper called TripleCheck (HCI-NLP 2025, Novo
Nordisk), arXiv 2602.13855 and 2604.17487, and the OECD, EPA and UK Committee on
Toxicity weight-of-evidence guidance pages. The last group matters most: claim 2
should be written against the weight-of-evidence literature, and that has not
been read.

## 4. What this means for the manuscript

* Do not present the release gate or claim-level verification as a contribution.
  Cite the three systems above as the setting the work sits in, and say what the
  gate is *for* here: a measured intervention in a toxicology agent.
* Claim 2 can be described, narrowly, as an agent step that compares a predictor's
  output for one compound with independent measurements of that compound and
  reports how direct they are. Say what was searched ("we did not find an agent
  that does this at answer time in the work we read") and not "to our knowledge,
  first". Before it is written, read the weight-of-evidence guidance and one
  applicability-domain source, because that is where a reviewer will look.
* The protocol finding is the most defensible item, and it is the one that most
  needs the confirming set (C1): a release gate moved a measured effect by more
  than the effect itself, on cases the repair was chosen on. Cite the harness
  sensitivity papers for the general point and be explicit that the specific
  contribution is the release gate as the varied setting, in a scientific domain,
  on a *different* component's effect.
* The claim-selective certification paper is a useful warning about our own
  grading: it reports every number against weak labels and re-audits 100 items
  (kappa 0.50). Our Study 2 grades are a language model with a self-agreement
  check (kappa 0.935); that shows consistency, not correctness (C3).

## 5. Reproduce

Searches (2026-12-27): claim-level verification and release gates for scientific
agents; LLM agents for toxicity and hERG with evidence retrieval; sensitivity of
agent benchmarks to harness choices; weight-of-evidence in toxicology with agents.
Each paper above was opened by its arXiv, NeurIPS or Frontiers URL.
