# Recovery decisions, 2026-12-17

Decisions by Codex, at the user's request, based on the Phase 0–6 reports and
targeted checks of the current code, CI and GitHub tracker. They direct follow-up
work; they do not assert that it has happened. The seven PRs are still open and
these decisions are local to this working tree until committed and delivered.
The phase reports preserve their original snapshots.

## Scope and PRs

Accept the derived Phase 1–6 scope in [plan.md](plan.md), subject to the corrected
Phase 6 exit: the status page classifies the results and reports it lists, not
every individual scientific claim in the repository. The original, broader
claim-level exit is not demonstrated. This is acceptance of scope, not a
substitute for reviewing every PR diff. Keep the feature freeze and the
preservation constraints while the recovery stack is reviewed.

Review and merge from #85 upward, checking the base, diff and required checks
after each merge. Do not merge the entire stack unattended. #86 touches
`frontend/**`, so a push containing it to `main` starts the hosting workflow;
if its configuration and readiness checks pass, that workflow can deploy the
live site. Schedule and monitor that event deliberately. The workflow can also
stop before deployment, for example when the API readiness check fails. No PR
was merged or deployment initiated by this decision.

## H1–H10

1. **H1 — runtime contracts.** Keep the deterministic runtime tests on the
   weekly schedule. Run the credentialed live matrix as a separate, explicitly
   named manual job until a suitable private runner or job-local runtime and
   credentials exist. The manual job must fail, and record `not_evaluated`, if
   credentials or runtime are missing; do not repeat the current manual path's
   successful exit on missing credentials. Publish deterministic and live
   results separately so a green schedule cannot be read as a live pass. This
   deliberately removes the live matrix from the weekly schedule, whose current
   failure is honest; implement the change visibly, with tests, before relying
   on the new meaning.
2. **H2 — scientific artifacts.** Use a private GCS bucket and the existing
   `gs://` downloader, consistent with the repository's GCP deployment, with
   short-lived GitHub OIDC credentials and read-only access scoped to the
   necessary objects. Provision the bucket, access and CI client library in
   follow-up work; do not assume an existing bucket is usable. Include the
   weights and `pretrained_2head_herg_tox21_metrics.json`, which is needed by
   the required reproduction check but is not in the model manifest's file
   list. Verify the weights against the manifest and separately pin and verify
   the reference metrics' digest. Make missing, malformed, unavailable or
   corrupt inputs fail this CI lane explicitly; retain required golden and
   full 12-assay benchmark gates. Do not upload weights before confirming the
   destination and permissions. Until provisioned, the weekly job remains red.
3. **H3 — partially supported claims.** For public decision-support runs, make
   `partially_supported` a blocking verdict for a bounded repair: narrow,
   correct or remove the claim; if still unresolved, do not publish the
   original candidate. Implement this as a versioned successor to
   `strict-reviewed-v1` (for example `strict-reviewed-v2`), preserving the
   existing version for historical study arms and recording the new verdict
   rules in the policy identity/hash. The shared `BLOCKING_VERDICTS` affects
   v1 too, so changing that set globally would silently change the study
   protocol. The successor does not exist yet. Measure loss of required
   information and latency as well as false accepts and blocks; use SME gold
   from #53/#72 before revisiting the latency trade. Test `not_supported`,
   `partially_supported`, incomplete review, `cannot_judge`, reviewer failure
   and failed repair through publication. `release_decision` and the legacy
   path can release with no usable verdict; enabling the flags alone does not
   provide the required behaviour. The v1 strict policy already has tests
   withholding an uncleared candidate. Ensure the agreement evaluator measures
   the policy actually deployed.
4. **H4 — public site.** Keep the public backend down for now. Disable Funnel
   while it is intentionally unused. Before any restart, explicitly enable
   answer draft, reviewer and gate; pass `TOXAGENT_RELEASE_POLICY` into the
   control container as the new versioned strict policy from H3 and verify
   the resolved value. The existing Compose overlays do not forward that
   variable, and the successor policy is not implemented yet. Remove the
   public frontend service or bind it to loopback, and verify that public and
   LAN traffic cannot reach the control plane around the gateway. Test the
   gateway's intended route and identity boundaries, the release behaviour in
   H3, a supported and tested Python runtime per H8, readiness, and a rollback
   before turning Funnel back on. A configuration preflight is necessary but
   is not proof that those behaviours work.
5. **H5 — backup.** Maintain an encrypted, access-controlled copy of the cold
   backup on storage outside this laptop and a separate copy of the benchmark
   results. Verify checksums and restore from the off-machine copy into isolated
   PostgreSQL 16. Once the public database is running again, schedule encrypted
   logical backups and periodically restore-test them. Neither an off-machine
   destination nor a successful off-machine copy has been established here.
6. **H6 — flags.** Choose option B: preserve the 90-day rule and historical
   `added_on`/`remove_by`; add per-flag, time-limited exceptions with a named
   accountable maintainer, reason, evidence/removal condition and review date.
   A calendar-aware CI check must fail on an overdue flag without a valid
   exception, or on an expired exception; renewal requires another explicit
   decision. Authorize a temporary exception for each of the twelve listed
   below, expiring **2026-12-31 23:59 UTC**, with review before expiry; an
   actual named owner and registered record are still needed for each. The six
   due on 2026-12-23 need disposition before that date. These decisions do not
   change any flag, rewrite its dates, create exception records or implement a
   CI gate.
7. **H7 — issues and branches.** Keep all unverified issues open, including
   #58; do not invent the missing F1–F4 source. #61 and PR #57 were already
   closed with evidence. The #60 and #69 decisions and the issue grouping are
   below. Preserve branches, worktrees and the cited `Agent_Benchmark` history.
8. **H8 — local environment.** Python 3.10 is the current CI and historical
   reproduction baseline, but it reached end of security support on 2026-10-01
   ([Python release status](https://devguide.python.org/versions/)). Choose
   Python 3.12 as the supported local and deployment migration target; it is
   not yet validated for this repository. First build an isolated 3.12
   environment, test the control and predictor suites and dependencies, and
   repeat the golden and full frozen-split benchmark against the 3.10 baseline.
   Move CI and images only after parity and integration checks. Until then,
   retain 3.10 only as a controlled, temporary reproduction baseline, and
   leave the incomplete 3.13 environment and its contents untouched.
9. **H9 — frozen split.** Keep the byte-for-byte restored frozen split and its
   identity. Preserve the historical committed benchmark report; write any new
   run to a separate dated output with model hashes, split hash and runtime.
   Do not overwrite a historical report or re-freeze to make a check pass.
10. **H10 — RDKit.** Use 2025.09.6 as the common target for the frozen split,
    scientific CI and, after a separate tested rebuild, the served image.
    Assess dependency/security compatibility before moving the image from
    2026.03.6; run the image, frozen split, golden and full benchmark checks.
    Until that happens, document the two versions rather than claim parity of
    canonical forms. Re-freezing the split would be a new scientific artifact.

### The twelve flag dispositions

The temporary exceptions are for the current flags and their existing removal
conditions, not approval to turn any of them on or to change study arms:

* `evidence_pipeline_v2`, `router_v2`: prepare removal only after a compatible
  migration preserves effective-product hashes and historical study resumption.
* `answer_draft_v2`, `report_orchestrator_v2`, `decision_state_plan_tool`,
  `investigator_contract_v1`, `scientific_procedures_v1`, `decision_loop_v1`:
  retain their comparison arms until the stated evidence and a compatible arm
  migration exist.
* `trust_envelope_v1`: keep in the rollout catalogue as a security control;
  do not reclassify it as merely an experiment arm. Obtain the stated security
  evaluation before promotion or removal.
* `runtime_profile_selector_v2`, `normalized_usage_v2`: verify deployment and
  dashboard conditions respectively, and cover the missing environment/OFF
  paths before promotion or removal.
* `external_worker_mode`: keep off; its checked-in overlay has never loaded.
  Repair and test the overlay only if that topology is brought back into scope.

## Tracker and milestones

* **#69: keep open.** The typed capability is implemented when its flag is on,
  but the existing done condition says *every* run and code defaults can turn
  it off. Preserve that distinction; do not silently narrow the criterion to
  close it. Experimental arms that require the flag off need to be considered
  in any future change.
* **#60: do not accept cycle-as-finding as the final behaviour.** Reject a
  newly submitted patch that would introduce a claim dependency cycle, with a
  deterministic test. Continue detecting and reporting cycles in historical
  or imported data. Keep the issue open until all its criteria are checked.
* Create three undated milestones with the following grouping. Each number
  appears once; this is a prioritization map, not evidence of completion or a
  delivery-date commitment. Apply it to GitHub in a separate tracker action.

| Milestone | Issues |
|---|---|
| Product stable: safe, reliable product paths | #43, #44, #47, #59, #60, #62, #63, #68, #69, #70, #73, #74 |
| Research pilot: study design, pilot, grading and scientific agent mechanisms | #50, #51, #52, #53, #56, #58, #64, #65, #66, #67, #71, #72, #78 |
| Predictor science: data, evaluation and model admission | #36, #39, #40, #41, #42, #48, #49, #54, #55 |
| No milestone yet: deferred architecture | #75, #76, #77 |

This covers the 37 issues open when checked. #44 depends on #54 across
milestones; milestone membership does not remove that dependency. Start the
research pilot with SME-verified gold and a locked comparison, rather than
claiming scientific evidence from synthetic runs.

## Dependencies and public-start preflight

* **React Router:** upgrade in its own frontend PR to a current patched 7.x,
  after mapping each relevant advisory to how the static frontend is actually
  used. At least 7.18.5 fixes the cited server-side route-discovery advisory,
  whose documented affected modes do not by themselves establish reachability
  in this static frontend ([GHSA-2rq8-3rm6-2w8f](https://github.com/advisories/GHSA-2rq8-3rm6-2w8f)).
  Check current advisories again when choosing the version. Run frontend tests,
  build and e2e; merging triggers hosting and may deploy. Investigate the
  `websocket-driver` and `@grpc/grpc-js` reachability separately.
* **Torch:** upgrade in a separate predictor PR, choosing a version compatible
  with the validated Python target and addressing the reachable advisories; do
  not assume 2.11 fixes all alerts. Before changing the image, verify artifact
  loading, golden parity at 1e-6, the complete benchmark against the frozen
  split and reference metrics, and the other consumers such as OCR. Parity under
  2.11 is evidence for that runtime only. Preserve the old image and artifact
  hashes for rollback.
  `transformers` and `weasyprint` need separate tokenizer/PDF parity work.
* **`public_readiness.py`:** wire a fail-closed preflight into `up --public`
  before any container is started, after the same environment and Compose
  options have been resolved. Extend it to require the resolved H3 policy,
  reviewer, gate and draft, and no non-loopback ports; fail on missing or
  unrenderable configuration. Test the command path, failure before startup,
  and redaction, not only the pure evaluator. Direct `docker compose up` can
  bypass this CLI guard and must not be described as protected by it. The
  preflight is a necessary guard, not a replacement for H3/H4's behaviour and
  access tests. It is not wired in yet.

## Evidence limits

GitHub showed seven open PRs with successful PR workflow runs; inspected jobs
show `scientific-regression` and `runtime-contracts` skipped on PRs. The
read-only public-readiness command returned reviewer and gate off and frontend
on `0.0.0.0:8088`. The reports record successful local benchmark/XAI runs and
both database restore drills; this decision review did not rerun those heavy
experiments or restores. The committed benchmark report's Tox21 macro is
0.7594; the artifact's reference is 0.7595 and differs by about 0.00007, within
the stated 0.005 tolerance. Identical rounded report values must not be
described as bit-for-bit equality to that separate reference.

## The six flags due 2026-12-23 (decided 2026-12-20)

Taken by Claude Code at the owner's request ("decide it yourself"), under H6.

**Decision:** a temporary exception for each of `claim_reviewer_v1`,
`scientific_case_v1`, `scientific_primitives_v1`, `scientific_skills_v1`,
`skill_drafts_v1` and `subjectless_research_v1`, maintainer `MinhQuangQu`, review by
2026-12-28, expiring 2026-12-31 23:59 UTC like the other twelve.

**Why not remove or promote:** each removal condition in `platform/flags.py` asks for
evidence that does not exist (lab grades, a per-skill ablation, a paired run, or a
reviewer-promoted draft). All six default to on in `devops/compose/user-ai.yaml`
while the code default is off; this decision changes neither.

**What it means:** on 2026-12-28 all eighteen are one review. Nothing here makes the
evidence arrive by then, so expect to decide between another exception and removing
a feature.

## The eighteen flags renewed (decided 2026-12-21)

Taken by Claude Code at the owner's request ("decide it yourself"), under H6, ahead of the
2026-12-28 review the two earlier decisions named.

**Decision:** renew the exception of each of the eighteen flags once, as one record with
a new `decision` reference. Maintainer `MinhQuangQu`, granted 2026-12-21, **review by
2027-01-13, expires 2027-01-20 23:59 UTC**. That is the 30-day cap
(`MAX_EXCEPTION_DAYS`); nothing longer can be written as an exception. The flags'
`added_on` and `remove_by` are unchanged.

**Why not remove, and why not promote.**

* Remove: the recovery freeze forbids deleting a flag in this effort ([flags.md](flags.md),
  section 5, option A), and for the two flags that gate nothing (`evidence_pipeline_v2`,
  `router_v2`) removal needs a migration that keeps effective-product hashes and
  historical study resumption intact; that migration does not exist. Six more are
  comparison arms of the study protocol; removing one changes what a study can be resumed
  as.
* Promote: every removal condition asks for evidence (lab grades, a paired run, a pilot,
  a canary, a deployment fact). I found no such result added to the repository since the
  inventory in [flags.md](flags.md) (no commit since 2026-12-17 touches a study result,
  pilot or lab grade); that is not proof that none exists elsewhere.
* So the only choice that does not change a flag, a study arm or a default is the renewal.
  It is not approval to turn any of them on. `claim_reviewer_v1` and the other
  `user-ai.yaml` defaults stay as H4 left them.

**What this does not fix.** A 30-day exception that is renewed every month is a record of
a flag nobody has removed, not progress. Nothing here makes the evidence arrive by
2027-01-13. When the freeze ends, the choice the inventory called C, reclassifying the
comparison arms as experiment arms outside the rollout catalogue, removes six of the
eighteen from this loop without deleting anything, and the two no-op flags can leave after
their migration. Both are policy and code changes, so they are the owner's.

**Also due.** Six more flags reach `remove_by` on **2027-01-18**: `evidence_full_text_v1`,
`activity_replay_v1`, `release_gate_v1`, `typed_stop_v1`, `subject_binding_v1`,
`fixed_workflow_v1`. They have no exception, and none can be written before they are
overdue to any use (it would expire before the review). `flag-lifecycle` warns from
2027-01-04 and fails from 2027-01-19. The 2027-01-13 review decides them together with the
eighteen, so it covers twenty-four flags.

## One path: the rollout flags are retired (decided 2026-12-21)

The owner's decision, replacing the 30-day renewals above: every rollout flag goes, and the
whole workspace (product, benchmark, tests, development) runs one path. That path is the one
production runs: the flags `devops/compose/user-ai.yaml` turns on become unconditional and
their old paths are deleted. `fixed_workflow_v1` (a study arm) and `external_worker_mode`
(its overlay never loaded) are off in production, so their code goes instead. New flags come
later, each with a benchmark plan; none exists now. The old tree is the tag
`legacy/pre-flag-reset-2026-12-21`.

**How a flag is retired.** It leaves `FLAGS`, its exception leaves `EXCEPTIONS`, and it is
listed in `platform/flags.py` `RETIRED` with the value every deployment has now. Study
manifests and eval records name retired flags, so the effective-product document still reports
them (`retired: true`) and an old record can be read against today's product; nothing reads
one. Studies recorded before the reset do not resume (the effective-product hash changed).

**Order**, one green pull request each: (1) the release chain, (2) the case and skills flags,
(3) the remaining small ones, (4) the code of the two flags that were off, (5) the study arms,
the flag machinery's leftovers, compose, readiness checks and documents.

**(1) Done in this step:** `answer_draft_v2`, `claim_reviewer_v1`, `release_gate_v1`,
`typed_stop_v1`, `evidence_full_text_v1`. What went with them: the `grounded-answer-v1` tool
definition and its prompt section (the tool accepts only the v2 draft, with spans and typed
stop), the observe-only claim review (the reviewer now always runs inside the release gate), the
`TOXAGENT_RELEASE_POLICY` checks that refused to start without the reviewer, the three flag
requirements of `public_readiness.py`, the study arm `Dr_toxagent_investigator_reviewer` (the
reviewer that never changed the answer no longer exists) and the `claim_reviewer_v1` requirement
of the other predictor-error study arms. Two consequences for answers: a cited article whose
full text was not read now always owes the `evidence_full_text_not_read` limitation, and
`evidence_scope_limited` no longer says "full texts were not read".

Not removed here: the v1 candidate models and validators in `validation/answer/` and
`SubmitAnswer` (nothing reaches them through the tool now; a dead-code pass will take them), and
`TOXAGENT_RELEASE_POLICY` itself, which is a setting with four values, not a rollout flag.

**(2a) Done in this step:** `scientific_case_v1` and `scientific_skills_v1`. A decision_support
run always keeps a case and offers the skills dynamically. Deleted with them: the static skills
arm (`TOXAGENT_SCIENTIFIC_SKILLS_STATIC`, `scientific_skills_static`) and the "off" skills mode,
the study arms that existed to be the no-case and no-skills controls (`C_toxagent_current`,
`D0_toxagent_case_no_skills`, `Ds_toxagent_case_static_skills`, protocol v2's arm C), and the
`required_flags` entries that named the retired flags. Both study adapters now file the
researcher's context into the case for every ToxAgent arm. The tool-count guardrail in
`test_tool_registry.py` no longer separates default from flag-gated tools: with no flags the
whole roster ships, so each profile has a ceiling equal to its roster (decision_support 23).

**(2b) Done in this step:** `subject_binding_v1`, `subjectless_research_v1`, `activity_replay_v1`.
Every message chooses and freezes its subject at admission (`subject_ref` is always accepted, and
several candidate subjects make the run ask which one); a literature question with no molecule
runs as subjectless research instead of asking for a SMILES; activity screenings, the frozen
replay file and the three activity read tools are always present (an empty replay store when no
file is configured). Deleted: the unbound-search input schemas, the `research_subject_missing`
and `molecule_missing` answers for questions that are now subjectless research, the router's
`allow_subjectless_research`, and the tests of the three off paths. The fixed-workflow arm's
"lookup is answered without a search" test went too: that arm is deleted in step 4.

**(3) Done in this step:** the twelve flags with few call sites: `runtime_profile_selector_v2`,
`normalized_usage_v2`, `evidence_pipeline_v2`, `router_v2`, `report_orchestrator_v2`,
`trust_envelope_v1`, `decision_state_plan_tool`, `decision_loop_v1`, `skill_drafts_v1`,
`scientific_primitives_v1`, `scientific_procedures_v1`, `investigator_contract_v1`. Only
`external_worker_mode` and `fixed_workflow_v1` are left in `FLAGS`. What it means: the report
build is always the server-driven orchestrated one (the model-driven report builder is no longer
registered); a runtime host must declare both agent profiles; usage events are always
normalized; evidence the model reads is always enveloped as untrusted (provider text sits in
`untrusted`, not beside the identifiers); every decision_support run goes through the
investigator contract and its routes; the plan, decision-loop, procedure, exposure-margin and
skill-draft tools exist for every deployment. Deleted: the flag-off paths, the
`select_named_agents` option, the `report_orchestrator_v2` argument of `intent_lane` (the
architecture inventory has one `lane` per intent now), protocol v2's arm E (it became the same
deployment as D) and the retired flags' `required_flags`.

**Found while doing it, decided here.** With both `subjectless_research_v1` and
`investigator_contract_v1` on, as production had them, a literature question with no molecule
reached the contract router with no subject, which answered "undetermined" and gave the run the
read-only profile (no search tool): subjectless research could not search. The two flags were
only ever tested one at a time. The contract router now routes a no-subject run to the full
profile (`subjectless_research`): the message router already asks for a molecule whenever a
question needs one, so a run that arrives without a subject is a literature question. Also
visible now: with the contract on, the case section of the prompt is the contract's own view, which
no longer prints the data-scope sentence; the restriction is still enforced by the search tool's
denial. If either behaviour is not what the owner wants, it is a one-line change in
`application/investigation/router.py` and `harness/gateway/context.py`.

**(4) Done in this step:** the last two flags, `fixed_workflow_v1` and `external_worker_mode`,
which production had off. `FLAGS` is empty now and so is `EXCEPTIONS`; `RETIRED` holds all 24
names. Deleted: the fixed-workflow arm (`harness/gateway/fixed_workflow.py`, the
`workflow_synthesis` profile, `record_workflow`, the arm-B JSON, its e2e tests and the two user
stories that only it covered), `toxagent.worker`, the worker branch of the container entrypoint
and `devops/compose/external-workers.yaml`. The API process always executes runs
(`topology.external_worker_mode` stays in the effective-product document as `false`).
Protocol v2 is left with arms A (template) and D (investigator); the two end-to-end study tests
that needed a second agent arm (`test_protocol_v2_four_arms.py`,
`test_protocol_v2_packet_and_score.py`) are gone, and the fairness checks are tested with a
clone of D. Rewrite an end-to-end study test when the next benchmark has two real arms.

**Not deleted, said plainly.** `RunScheduler` still carries the external-worker design (claims,
leases, queues, `serve`, `SlotLeaser`, the `WorkerSettings` fields only that mode reads, the
`toxagent_worker_handoffs_total` metric) and `tests/integration/test_external_workers.py`,
`test_run_lease_ownership.py` and `test_worker_quotas_and_drain.py` still test it as library
behaviour. Nothing starts it. Removing it means editing the scheduler's concurrency core and the
run-job tables, which I did not do under a deadline-free reset; it is the first item of the
dead-code pass, together with the v1 candidate models in `validation/answer/`, the model-driven
report builder (`report_build` profile and `REPORT_BUILD_TOOLS`), the `flag_gated_tools`
machinery (`FLAG_GATED_TOOLS` is empty), and the retired-flag overrides in `RuntimeSettings`.

## The dead-code pass (2026-12-21)

Done at the owner's request ("dọn sạch mã chết trước, và những thứ dư thừa"), right after the
flag reset. Each item was found by reading who references it (outside the tests), not by a
coverage guess, and deleted with its tests; the old tree is the tag
`legacy/pre-flag-reset-2026-12-21`.

**Deleted**

* The external-worker design inside `RunScheduler`: the claim loop (`serve`), the queue filter,
  `max_in_flight`, the concurrency caps (`SlotLeaser`, `application/runs/concurrency.py`,
  `SqlConcurrencySlotStore`, `RunJobStore.defer`), `parse_queues`/`ALL_QUEUES`, the worker-only
  `WorkerSettings` fields (role, queues, poll interval, caps, metrics port: only `drain_grace_s`
  and `max_run_attempts` remain), the `toxagent_concurrency_refusals_total` metric, and the
  integration tests of that mode. What the in-process scheduler needs stays: leases, adoption of an
  abandoned run, fencing, the drain handoff and bounded recovery; the last two are tested
  in-process in `test_run_lease_ownership.py` now.
* `toxagent/superseded/` (the ADR 0011 agent kernel, 620 lines), its store
  (`SqlInvestigationStore`, `DurableInvestigationRepository`), its domain model
  (`domain/investigation.py`) and their tests.
* The model-driven report builder's path through the gateway: the BUILD_REPORT branches of
  `execute`, the prompt builder, `_has_answer` and the commit path; the old stage walk of
  `_ensure_report_build`; `_commit_report_and_complete`, `_report_failure_detail`;
  `compose_report_profile` and the capability-matrix section that measured it.
* The model-driven report builder's surface: the seven report-draft tools
  (`get_report_context`, `check_report_draft`, `save_report_draft`, `check_saved_report_draft`,
  `patch_saved_report_draft`, `submit_report_draft`, `submit_saved_report_draft`), the draft
  checkpoint mixin and the `check`/`execute` path of `SubmitReportDraft` (only the figure and
  rendering helpers the orchestrator borrows remain), the orphaned `validation/report/validator/`
  package, the builder manual under `agent_profiles/report_build/` (AGENTS.md, five skills, two
  references; `profile.json` stays for the agent's step cap and `wording-and-safety-policy.md`
  stays because the synthesis prompt shares it), and the catalog directory that loaded those
  skills. The `report_build` tool profile is now the seven reads the orchestrated build makes on
  the server's behalf.
* Helpers nothing references, with their tests where they had one: `arm_diff`, `_suite_hash`,
  `ToolTimeout`, `contains_prompt_injection`, `from_decision_support`, `from_report_synthesis`,
  `from_relevance`, `prefix_of`, `object_count`, `list_for_proposition`, `latest_for_session`,
  `get_for_public_answer`, `held_by`, `rollout_matrix`, `with_default`, `AttributionTokenScore`.
* In the frontend: an unused component (`card.tsx`), one API wrapper and three exports nothing
  reads, four unused type aliases.

**Kept on purpose, and why**

* A handful of control helpers only their own tests call (the three activity `*_observation`
  wrappers, `contains_phrase`, `opens_hypotheses`, `query_signature`, `equivalent_to`,
  `comparable_with`, `rank_atoms_by_absolute_total`, `report_usage`, `runtime_environment`,
  `credential_fingerprint`, the profile-cache helpers, `forget_secrets`, `select_for_promotion`,
  the text-access `after_*` helpers): deleting them means deleting what their tests pin.
* `GroundedAnswerCandidate` and the validators in `validation/answer/` are not v1 leftovers: the
  v2 draft is resolved into that model before validation. Only the v1 *tool input* was removed
  (step 1).

### The four owner calls, decided (2026-12-21)

The owner answered "delete all four" to the items the pass above left open. Same method: read who
references each thing outside the tests, move what is still used, delete the rest with its tests.
The tree before it is `main` at `71acd6f`; the tag `legacy/pre-flag-reset-2026-12-21` has the
older code.

* **Tables.** Migration `0031_drop_unused_kernel_tables` drops `cases`, `case_revisions`,
  `investigation_plans`, `investigation_steps`, `kernel_transitions` and `concurrency_slots`, and
  `persistence/schema.py` no longer declares them (nor lists three of them as immutable). It
  destroys the rows a deployment stored there. `downgrade` recreates the empty tables only so that
  `0004`'s and `0015`'s own downgrades, which drop them unconditionally, keep running. Applying it
  is the deploy step: take `./bin/toxagent backup --public` first
  ([operations](../../how-to/operations.md)). `run_jobs.queue_name`, `priority` and `available_at`
  stay: the queue API still reads them.
* **Three operations scripts.** `devops/agent-runtime/opencode_memory_watchdog.sh` (a loop that
  restarted OpenCode during TAB-Suite lanes; it exited unless `tab_lane.sh` was running),
  `devops/agent-runtime/run_opencode_docker_bridge.sh` (served OpenCode straight on the Docker
  bridge address; `bin/toxagent` drives `opencode_local_runtime.sh` instead, which keeps OpenCode on
  loopback behind `opencode_docker_bridge.py`) and `devops/cloud/cloudbuild.tox-agent.yaml` (a
  Cloud Build target `deploy.yml` does not use). Nothing referenced the first two or the third. The
  `devops/cloud/**` rule in `handoff_allowlist.json` went with the directory.
* **The model-driven report draft.** `validation/report/draft_wire.py` and
  `report/draft_compiler.py` are gone. The earlier note said no product code called them; that was
  wrong for one function: `dispatch.py` called `evidence_links` to write `report_evidence_links`.
  It now lives in `report/synthesis_artifact.py` next to `to_artifact`. The five tests that pinned
  the draft compiler's numbering rule (reading order, one number per source, unresolvable and
  rejected records) described a rule no live path implements; the orchestrated build numbers
  references in the bundle's order. In their place `test_report_dispatch_units.py` pins what the
  live path does: a cited source is frozen into the artifact with its metadata, a reference with no
  record to fill it says `unknown` instead of inventing a provider, and `evidence_links` records
  each source once. The wire-model test for "every stable section id" is covered by
  `test_report_synthesis_v3.py`, where the compiler owns the sections.
* **Predictor modules nothing wired.** `scientific/uncertainty.py` (split-conformal fit and
  prediction set), `scientific/embedding_domain.py`, `scientific/similarity_domain.py`,
  `scientific/calibration.py` (the calibrators and `load_calibration_artifact`; the other five
  names in it had no importer outside the one test either, so the module went whole),
  `RawPrediction` (an empty Protocol) and `ProviderBatchResult.validate_count`. The API payload
  still carries `uncertainty: null` and `applicability.similarity_domain: null` unchanged: those
  are contract fields, and nothing was ever behind them. Reintroducing any of this means writing it
  against an admitted artifact, which `docs/reference/artifacts/` says does not exist yet.
