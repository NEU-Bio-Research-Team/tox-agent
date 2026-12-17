# Rollout flags: inventory and decision record

2026-12-17, `main` at `0b3d3c0`. Generated numbers come from
`python backend/control/scripts/flag_report.py` (read-only; needs the control package
importable, for example after `pip install -e backend/control`); everything else was
read from the code and checked, twice, by an independent fact-check whose findings
were verified before use. **Nothing here changes a flag, a date or a default.** The
choice between removing, promoting and excepting a flag is the owner's.
The subsequent lifecycle decision is recorded in [decisions.md](decisions.md);
the inventory and dates below remain the 2026-12-17 snapshot.

## 1. Snapshot

24 flags: **12 past `remove_by`**, 6 due within 14 days (2026-12-23), 6 later.

| Profile | What it does to these flags |
|---|---|
| `flags.py` (nothing set; unit tests) | 22 off; `runtime_profile_selector_v2`, `normalized_usage_v2` on |
| `devops/compose/user-ai.yaml` (user-AI and public stacks) | 20 listed, all on |
| `devops/compose/benchmark.yaml` (benchmark arms) | 12 listed, all off |
| `devops/compose/external-workers.yaml` | declares `external_worker_mode` on, **but has never loaded** (section 4) |

## 2. Why twelve flags are overdue

* **The rule is a cap on the schedule, not a deadline that anything enforces.**
  `test_rollout_flags.py` checks `remove_by <= added_on + 90 days` for each flag, and
  that is all it checks about dates. The only code that compares with today is the
  `/v1/system/effective-product` endpoint, which reports `expired: true`; no test or
  build gate reads it. So a flag past its date leaves every build green.
* **How much a date can move.** Seven of the twelve overdue flags (all added
  2026-09-13) were scheduled for exactly the 90 days, so their `remove_by` cannot be
  extended without rewriting `added_on`. Two (`trust_envelope_v1`,
  `decision_state_plan_tool`) have one day of slack, to 2026-12-15, which is already
  past. Three have room: `scientific_procedures_v1` and `investigator_contract_v1` up
  to 2027-01-26, `decision_loop_v1` up to 2027-02-05. The audit's "extend with a
  reason" is therefore possible for three flags and for no other.
* **What the conditions ask for.** Of the twelve, five wait for a pilot, an eval pack
  or a lab-graded study; five cite a workstream milestone (`WS03`, `WS04`, `WS05`, `WS07`, `WS08`); two
  (`WS01`, `WS02`) depend on a deployment fact only the owner can check (every
  deployment ships both agent profiles, dashboards moved). I found no recorded result in the repository
  that meets any of them, which is not proof that none exists elsewhere. The
  conditions are quoted verbatim in the appendix.
* **The remediation plan the `WS0x` conditions cite** is no longer in the tree but is
  in git history: `git show c84a8c4^:docs/audit/AGENTIC_FLOW_REMEDIATION_IMPLEMENTATION_PLAN_2026-09-13_VI.md`.
  Those criteria can be read there; I did not evaluate them.

## 3. The twelve overdue flags

"Files" counts files under `backend/control/src` that read the flag (calls, and the
tool-profile gate in `tool_profiles.json`), excluding `flags.py` and the reporting
endpoint. "OFF path" is what runs or is tested with the flag off.

| Flag | Condition (kind) | Files | OFF path | Read |
|---|---|---|---|---|
| `evidence_pipeline_v2` | WS04 precision on a curated set (plan) | **0** | none: no product code branches on it | **Gates no behaviour, and never did** (declared in `3536046`, 2026-09-13). |
| `router_v2` | WS07 bilingual corpus, golden, no substring false positives (plan) | **0** | none | **Gates no behaviour, and never did**, same commit. |
| `answer_draft_v2` | WS03 first-pass acceptance for two releases (plan) | 3 | `benchmark.yaml` default off: the baseline arm | The legacy answer path is a comparison baseline. |
| `report_orchestrator_v2` | WS05 100% and zero fallback for 14 days (operational) | 1 | `benchmark.yaml` off; a legacy-path report task requires it off at preflight | The legacy report path is a comparison baseline. |
| `trust_envelope_v1` | security pack worst-of-3 live, no `evsyn` regression (eval) | 2 | default **off** in code; also off in the benchmark arm | A security control that is off unless a stack turns it on. |
| `decision_state_plan_tool` | paired ads-plan pack: no regression, better coverage and stop grading (eval) | 2 | `benchmark.yaml` off | The plan tool is a comparison arm. |
| `investigator_contract_v1` | pilot: stops for a declared reason, no loss in success (evidence) | 1 | a test pins the goal-contract marker absent with the flag off; protocol-v2 arm D requires it off | Arms D and E differ only in this and two other flags. |
| `scientific_procedures_v1` | pilot: fewer unconverted values, no more false contradictions (evidence) | 2 | a test pins the tool absent with the flag off; arm D requires it off | Same. |
| `decision_loop_v1` | pilot against the #71 controls, no higher cost (evidence) | 2 | **no test** before this phase; one added (tool not offered when off) | The evidence does not exist. |
| `runtime_profile_selector_v2` | WS01 canary clean, every deployment ships both profiles (deployment fact) | 1 | default **on**, no overlay turns it off; covered at the registry level (`test_runtime_profile_selection.py`); the environment flag's wiring at gateway construction has no test | Waits on a fact about deployments. |
| `normalized_usage_v2` | WS02 dual-read closed, dashboards moved (deployment fact) | 1 | default **on**, no overlay turns it off; **no OFF test** | Waits on dashboards. |
| `external_worker_mode` | WS08 multi-replica drills, workers the default topology (plan) | 2 | OFF is the ordinary in-process topology; **the ON overlay has never loaded** | Fix the overlay if the topology returns. |

The six flags due on 2026-12-23 (`claim_reviewer_v1`, `scientific_case_v1`,
`scientific_primitives_v1`, `scientific_skills_v1`, `skill_drafts_v1`,
`subjectless_research_v1`) are mostly conditions on a lab-graded or paired result
(`skill_drafts_v1` asks for a promoted draft and a usefulness judgment).
`claim_reviewer_v1` bears on the public site: this machine's `.env` turns it off for
the stack that would serve it.

## 4. Findings

1. **Two flags gate no product behaviour** (`evidence_pipeline_v2`, `router_v2`). Read
   by no code under `backend/control/src` (every `is_enabled`/`flag` call was checked:
   the one dynamic reader, `tools/bootstrap.py`, takes its names from
   `tool_profiles.json`, which names neither); the only mention in `src` outside
   `flags.py` is the reporting endpoint. They are not nothing: the endpoint reports
   them and folds them into the effective-product hash, which is used to refuse a
   changed deployment when a study resumes, and the protocol test treats a `router_v2`
   difference as an undeclared variable. All 36 recorded study and live-run manifests
   hold both as false. The checked-in arm definitions do not name either. So no
   result can differ because of them, but a manifest that differs in them would be
   rejected.
2. **The ON path of `external_worker_mode` cannot be started from the repository.**
   `external-workers.yaml` was added on 2026-09-14 (`a3ee63a`) extending
   `../../compose.yaml`, six days after that file moved (`314261b`). It has never
   loaded: `docker compose config` fails with `open /home/compose.yaml`. The API/worker
   split itself is exercised by an integration test, without the overlay. (The open
   issue #75 is about bounded evidence workers, a different mechanism.)
3. **Dates are reported, not enforced** (section 2).
4. **The `WS0x` plan is recoverable** from git history (section 2).
5. **OFF-path coverage:** `decision_loop_v1` had none (added). `normalized_usage_v2` has
   none, and `runtime_profile_selector_v2` has none for its environment wiring: pinning
   `normalized_usage_v2` needs a runtime fake for the completion path, which was not
   attempted. A plain search for `=0` misses tests that use `delenv` or an eval-pack
   override, so the table was built by reading the cited tests.

## 5. Decisions for the owner

* **A. Keep the 90-day rule as it is, and act on it.** Each of the twelve would then
  be deleted, promoted or have its evidence produced. The freeze forbids deleting a
  flag in this effort, and for the arm switches deleting one means expressing the
  D/E difference another way.
* **B. Add an exceptions record** (owner, reason, a new date tied to the removal
  condition) to the lifecycle mechanism and let a test check the calendar against it.
  A policy and a code change.
* **C. Reclassify the arm switches** (`answer_draft_v2`, `report_orchestrator_v2`,
  `decision_state_plan_tool`, `investigator_contract_v1`, `scientific_procedures_v1`,
  `decision_loop_v1`, and `trust_envelope_v1` if the owner treats it as one) as
  experiment arms outside the rollout catalogue, with no `remove_by`. Also a code and
  policy change.

Independent of A, B or C: the two flags that gate nothing could leave the catalogue
without a behaviour change once the manifests that record them are accounted for (a
manifest listing them would be refused on resume if they disappeared), and
`normalized_usage_v2` can go when the owner confirms the dashboards have moved. Neither
was done here.

## Appendix: removal conditions, verbatim

Overdue (`remove_by` 2026-12-12 unless noted):

* `answer_draft_v2`: WS03 first-pass acceptance holds on the QA eval for two releases
* `decision_loop_v1`: a pilot shows gap-loop runs reach decisive evidence at no higher cost than runs without it, against the #71 controls
* `evidence_pipeline_v2`: WS04 promoted-evidence precision >= 0.9 on the curated set
* `external_worker_mode`: WS08 multi-replica drills pass and worker deployment is the default topology
* `investigator_contract_v1`: a pilot shows contract-and-view runs stop for a declared reason at least as often as checkpoint runs, with no loss in task success
* `normalized_usage_v2`: WS02 dual-read window closed and dashboards moved off raw sums
* `report_orchestrator_v2`: WS05 at 100% and zero fallback for 14 days
* `router_v2`: WS07 bilingual corpus at 100% golden and no substring false positives
* `runtime_profile_selector_v2`: WS01 canary clean and every deployment ships both agent profiles
* `scientific_procedures_v1`: a pilot shows procedure runs quote fewer unconverted values and no more false contradictions than prose runs
* `decision_state_plan_tool` (2026-12-14): paired TAB-Suite ads-plan pack shows no first-pass regression and coverage/stop grading improves over flag-off
* `trust_envelope_v1` (2026-12-14): security-evidence pack passes worst-of-3 on the live matrix with no first-pass regression on evsyn tasks

Due 2026-12-23:

* `claim_reviewer_v1`: on the same cases and budget, the reviewer's not_supported verdicts agree with the lab's unsupported-claim grades well enough to act on, without raising deadline failures (RETHINK 4.4 step 5)
* `scientific_case_v1`: paired comparison study (evals/investigation) graded by the lab shows no increase in unsupported claims or false reassurance, and TAB-Suite core has no critical pass->fail with the flag on
* `scientific_primitives_v1`: on cases that need an exposure margin or measured potency, answers cite the computed/looked-up value with no rise in unsupported claims
* `scientific_skills_v1`: per-skill paired ablation (no skill / static / dynamic) shows gain on the skill's positive cases with no rise in unsupported claims, false reassurance or false triggers on its negative cases
* `skill_drafts_v1`: a reviewer has promoted at least one draft through the flow and the model-proposed drafts reviewed so far are judged useful, not noise
* `subjectless_research_v1`: a paired run on literature-only questions shows no rise in uncited or off-topic claims against the clarification baseline
