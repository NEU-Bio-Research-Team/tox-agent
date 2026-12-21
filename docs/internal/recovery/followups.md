# Follow-up work from the owner decisions

Each section is one PR stacked on [decisions.md](decisions.md). A decision there is
not an implemented change; this file says what each follow-up actually did, what it
ran, and what it left. Written as the work lands, 2026-12-17.

## H1: the live runtime matrix is its own manual job (PR "Phase 8")

**Before.** `runtime-contracts` ran the deterministic tests *and* the credentialed
OpenCode matrix on the weekly schedule. Without the credential the schedule failed
(honest), but a manual dispatch without it wrote `not_evaluated` and **exited 0**, so
a green manual run could be read as a live pass.

**After.**

* `runtime-contracts` is renamed "(deterministic tests only)", runs the three
  deterministic test files, holds no live credential, and writes a step summary saying
  the live matrix was not evaluated. It is expected to be green on the schedule.
* `live-runtime-matrix` is a new job, `workflow_dispatch` with the boolean input
  `live_matrix` (default false) and no schedule. It runs
  `devops/ops/live_matrix_gate.py preflight` first: a missing flag, base URL or token,
  or a runtime that does not answer HTTP, writes `status.json` as `not_evaluated` and
  **fails the job on every event**. After the evaluation `finalize` records `passed` or
  `failed` from the runner's exit code and never relabels a `not_evaluated` run. The
  token is read from the environment and not printed or written.
* Deterministic and live results are separate jobs with separate artifacts
  (`eval-live`), so a green weekly run cannot be read as a live pass.

**Tests.** `devops/tests/test_live_matrix_gate.py` (14): each missing credential, a
blank one, the flag not `1`, an unreachable runtime, a ready run, `finalize` for 0 and
non-0 and for a `not_evaluated` record, no token in output, and the workflow's shape
(the live job's condition has no `schedule` and requires the input, the weekly job has
no `TOXAGENT_LIVE` and no `evals.runner`, preflight precedes the runner, no
`continue-on-error` or `exit 0` in the live job). A mutation that put `schedule` back
in the live job's condition failed the test. The devops CI lane now installs `pyyaml`
so the workflow tests cannot skip.

**Not done / needs the owner.** No live run was made: no private runner or job-local
runtime and credentials exist, so dispatching the job today fails with `not_evaluated`,
which is the intended result. Whether the three secrets stay as repository secrets is
the owner's call.

## H3: `strict-reviewed-v2`, where a partly supported claim blocks (PR "Phase 9")

**Before.** `partially_supported` did not block under any policy (`1ea0dbf`, for
latency). The set lived in one constant, `BLOCKING_VERDICTS`, shared by the legacy gate
and `strict-reviewed-v1`; widening it would have changed the study arms' protocol
silently. `evals/reviewer_agreement.py` meanwhile counted `partially_supported` as
blocking whatever was deployed, so it measured a rule no deployment used.

**After.**

* A new policy `strict-reviewed-v2` (`TOXAGENT_RELEASE_POLICY`). Its table of
  dispositions is v1's; the difference is the verdict rule: `not_supported` **and**
  `partially_supported` block, get the one bounded repair (correct, narrow or remove),
  and a claim still blocked after it is withheld as `partial_facts`/`blocked`; neither
  the original nor the repaired candidate is served. The blocking set is hashed into
  the policy's identity (`rules.blocking_verdicts`), so a recorded result names it.
* v1 is untouched: `BLOCKING_VERDICTS` is still `{not_supported}` and the v1 and
  hard-only policy hashes are pinned to the values recorded before v2 existed
  (`5b4bd98a…`, `42aa27ec…`). The study arms still require `strict-reviewed-v1`.
* The gate reads the blocking set from the declared policy
  (`blocking_verdicts_for`); a verdict outside the reviewer's vocabulary counts as *no
  verdict* (so it cannot pass as a verdict that did not block). It could not occur
  today, since the tool restricts the vocabulary.
* `declared_policy()` refuses v2, as it refuses v1, without the reviewer and the v2
  draft. The review-time reserve counts v2 as a reviewed run.
* `evals/reviewer_agreement.py` takes `--policy` (default `TOXAGENT_RELEASE_POLICY`,
  and an error if neither is set) and reports which policy and blocking set it
  measured. `agreement()` defaults to v2, the set it used to count.

**Tests.** `tests/unit/test_release_policy_v2.py` (14) and
`tests/e2e/test_strict_release_v2.py` (8, through the HTTP API on the scripted
runtime): `not_supported`, `partially_supported` narrowed by the repair (published),
`partially_supported` unresolved after the repair (withheld, nothing served), a repair
that submits nothing, `cannot_judge`, a reviewer that fails or submits nothing, a fully
supported answer (no repair), and the same `partially_supported` verdict **published
under v1**. Replacing v2's set with v1's fails 7 of them.

**Not done.** The measurement the decision asks for (loss of required information,
latency, false accepts and blocks) needs the SME gold of #53/#72, which does not
exist; v2 adds a repair turn and a second review (~60 s, the cost `1ea0dbf` removed)
for each partly supported claim. The latency trade has not been revisited. Under the legacy policy `release_decision` still
returns "release" with a label when the reviewer produced no usable verdict; under
v1 and v2 that same decision is overruled by the policy table (`not_completed` and
`incomplete` are `partial_facts`), which is why v2 does not publish an unreviewed
answer. Compose does not forward `TOXAGENT_RELEASE_POLICY` yet; that is the H4
follow-up.

## H4: `up --public` refuses an unsafe configuration before it starts anything (PR "Phase 10")

**Before.** `public_readiness.py` was a check to run by hand. `up --public` did not call
it, the overlay did not forward `TOXAGENT_RELEASE_POLICY`, the three flags were
`${...:-1}` defaults that a `.env` value beat (on this machine the reviewer and gate
resolved to off), and the development frontend container was published on every
interface with an nginx that proxies `/v1/` to the control plane around the gateway.

**After.**

* `devops/compose/public-local.yaml` sets the answer draft, claim reviewer and release
  gate to `"1"` and `TOXAGENT_RELEASE_POLICY` to `strict-reviewed-v2` as literals, so
  `.env` cannot weaken them; and puts the `frontend` service under the `local-ui`
  profile, so it is not started by `up --public` and is absent from the rendered
  configuration (`--profile local-ui` brings it back, outside the public stack).
* `public_readiness.py` also requires the resolved policy to be `strict-reviewed-v2`
  and the gateway service to exist; it already failed on any off or invalid flag and
  any port off loopback. It takes `--compose ARGS...` and renders with exactly the
  command it is given. Exit 0 clean, 1 findings, 2 unrenderable.
* `bin/toxagent up --public` runs it, with `"${PUBLIC_COMPOSE[@]}"`, after the
  environment is resolved (`.env` bootstrap, the OpenCode binary, the required OIDC and
  CORS keys) and before `doctor` and before `docker compose up`. Any non-zero exit
  stops the command with "nothing was started". The check moved ahead of `doctor` (the
  OIDC/CORS key loop moved with it; both are pure `.env` reads).

**Tests.** `devops/tests/test_public_up_preflight.py` (11) runs the real wrapper in a
scratch copy of the repository with `docker` replaced by a recorder: for each of
reviewer off, gate off, draft off, v1 policy, legacy policy, a port on all interfaces
and a port on a LAN address, the command exits non-zero, names the finding, records no
`up` or `build`, and prints none of the secret values in the rendered configuration; an
unrenderable configuration is a refusal; a clean one passes the preflight and the
command moves on to `doctor`; the preflight renders with the same Compose arguments
`status --public` uses; the standalone script still works. Removing the wrapper's call
fails 10 of them. `test_public_readiness.py` gains the policy, gateway and
gateway-alone cases (14 in all).

**Real configuration.** `python devops/ops/public_readiness.py` against this machine's
actual `.env` now exits 0: the three flags on, policy `strict-reviewed-v2`, only the
gateway published, on `127.0.0.1:18080` (nothing was started).

**Not done.** Nothing was started and Funnel was not touched. The decision's remaining
preconditions are open: disable Funnel while unused (the owner's machine), test the
gateway's route and identity boundaries end to end, run on a supported Python (H8),
test a rollback, and do not describe a direct `docker compose up` as guarded. A
configuration preflight is necessary, not proof that those behaviours work.

## H6: overdue flags need a recorded exception; a calendar check enforces it (PR "Phase 11")

**Before.** A unit test capped a flag's *scheduled* life at 90 days; nothing read the
calendar, so twelve flags were past `remove_by` on 2026-12-17 with every build green.

**After (option B).** The 90-day rule and every `added_on`/`remove_by` stand; no flag, date
or default changed.

* `toxagent/platform/flag_exceptions.py` holds the registry. A record has a maintainer,
  a reason, the condition that ends it, `granted_on`, `review_by`, an `expires_at` UTC
  instant and the decision it comes from. Twelve records are registered, for the
  twelve flags `decisions.md` lists, **expiring 2026-12-31 23:59 UTC**, review by
  2026-12-28, maintainer `MinhQuangQu` (the owner's answer to who should answer for
  them). The text of each is that flag's disposition in `decisions.md`, not a new claim.
* `violations(now)` fails on: a flag past its `remove_by` with no valid, unexpired
  exception; an exception that has expired (at its minute, not after); a malformed one
  (blank or placeholder maintainer, reason, condition or decision; `review_by` not before
  expiry or before the grant; a naive timestamp; longer than `MAX_EXCEPTION_DAYS` = 30
  from the grant, so a renewal is a new decision and not a later date on the same record);
  an exception for an unknown flag; two for one flag. `due_soon` warns, 14 days ahead,
  about flags with no exception.
* `scripts/flag_report.py --check [--now ISO]` prints GitHub annotations and exits 1 on
  any violation. The `flag-lifecycle` CI job runs it on every event, the weekly schedule
  included, from the source tree (no install).

**Tests.** `tests/unit/test_flag_exceptions.py` (25) and a shape test in
`devops/tests/`. Pinned at fixed instants: nothing is wrong on 2026-12-17; the six flags
due on 2026-12-23 are violations from 2026-12-24 00:00 UTC; at 2026-12-31 23:58 only
those six; at 23:59 the twelve exceptions expire and the gate is red. A mutation that let
an expired exception cover a flag fails a test.

**What this does to CI, stated plainly.**

* **From 2026-12-24 the job is red** unless the six flags due 2026-12-23
  (`claim_reviewer_v1`, `scientific_case_v1`, `scientific_primitives_v1`,
  `scientific_skills_v1`, `skill_drafts_v1`, `subjectless_research_v1`) have a
  disposition: removed, promoted, or excepted by a new decision. The decision left their
  disposition open and I did not invent exceptions for them. The job warns now.
* **From 2027-01-01 00:00 UTC the job is red** unless the twelve are renewed by a new
  decision, removed or promoted.
* The job runs on every event, and `deploy.yml` calls this workflow, so a red `flag-lifecycle`
  turns the pull-request check, the `main` push run and the deploy gate red. A check cannot stop a push,
  whether a red PR can still be merged depends on branch protection (not inspected), and
  `frontend-hosting.yml` does not depend on this workflow at all. An owner who wants the deploy path
  exempt should say so.

## H7, #60: a patch that would close a claim dependency cycle is refused (PR "Phase 12")

**Before.** `cycles()` reported a claim dependency cycle after it had been written; the
tracker (Phase 4) left #60 open because "reject the patch" was not met. The decision:
refuse a newly submitted patch that introduces a cycle, keep detecting and reporting
cycles in historical or imported data, keep the issue open until every criterion is checked.

**After.**

* `dependencies.introduced_cycles(before, after)` finds the cycles that pass through an
  edge `before` did not have (a claim citing a claim it did not cite). It is exact about
  *new* edges: a cycle already in `before` is not reported, so an old log that holds one
  still takes unrelated updates. A claim citing its own id and a loop closed through an
  earlier dangling reference are both caught.
* `operations.apply` refuses a `record_derived_claim` that introduces one
  (`InvalidCaseUpdate`, naming the path, e.g. `dc1 -> dc3 -> dc2 -> dc1`, and telling the
  model to cite what the claim was computed from). The model's batch path already applies
  operation by operation, so the refused operation is reported and the others are kept;
  nothing refused enters the append-only log.
* `replay` passes `historical=True`: a log accepted before this existed is rebuilt as it
  was, and `cycles()` still reports its cycles. `changes.py`'s revision diffs use `replay`,
  so they are unaffected.
* Unresolved references are still accepted and reported, as the issue asks only to refuse
  cycles.

**Tests.** `tests/unit/test_claim_cycle_refusal.py` (13): self-citation, a longer path
(`dc1 -> dc3 -> dc2 -> dc1`), the case left unchanged after a refusal, the message, a diamond and a
second independent justification still accepted, an idempotent repeat still a no-op, a
dangling reference accepted then a loop through it refused, a cyclic historical log still
replaying and reported, an unrelated update accepted in a cyclic case, a route that closes a
new cycle refused in a case with an old one, and `introduced_cycles` exact about which edge is
new. Disabling the refusal fails 6.

**Not done.** #60 stays open: this closes the "refuse the patch" box, not the issue; the
other boxes were checked in Phase 4 and nothing here re-checks them. The refusal was tested at
the domain operation; no new end-to-end test drives it through the model tool.

## H2: the reference metrics file is pinned and checked (PR "Phase 13")

Only the repository side of H2 is here. **Not done:** the private GCS bucket, the
GitHub OIDC trust and read-only grant, the CI storage client, and uploading the weights.
Per the decision, no bucket is assumed usable and nothing is uploaded before the
destination and permissions are confirmed; the weekly `scientific-regression` job stays
red until they exist.

**Before.** `run_benchmark.py --require-reproduction` read
`pretrained_2head_herg_tox21_metrics.json` from `MODELS_ROOT` and trusted it. The model
manifest lists the weights, not this file, so a bundle could carry a missing, edited or
corrupt copy and the check would compare against whatever it held (a malformed file was an
uncaught exception, not a reported failure).

**After.**

* `backend/predictor/evals/benchmark/manifests/reference-metrics-v1.json` pins the file's
  path, SHA-256 (`9ed6f5f5…dc050`), size and the three numbers a required comparison needs.
  The same digest and size are already recorded in `baseline-e6882b2.json`, captured with the
  model; a test asserts the two agree, so neither can drift alone.
* `inspect_reference()` measures the file against the pin and never raises: absent,
  unreadable, wrong bytes, wrong size, not JSON, a required number missing or not a number
  (a string or a boolean), or the pin itself missing or malformed, are each a named
  problem. Numbers from a file with any problem are not used.
* `reproduction_failures()` (the `--require-reproduction` gate) fails on any reference
  problem even when every compared number matches, and fails a record that never checked its
  reference. The reproduction record carries the digest and the pin.
* The golden and 12-assay benchmark gates are untouched.

**Tests.** 13 added to `tests/unit/test_run_benchmark_gate.py` (24 in the file): a matching
file is used; wrong digest, wrong size, absent, not JSON, five shapes of missing number and four
bad pins are refused; the gate fails on a reference problem and on an unchecked reference; the
pin agrees with the baseline manifest; and, where the artifact is present, the real file passes.
That last test skips where it is not provisioned, like the golden suite used to, and the
scientific job's own benchmark step is what fails loudly there. The depth of the repo-root path
in that test was wrong at first (so it skipped on this machine); fixed, and now it runs here.

**Real runs (py3.10, torch 2.6.0+cpu, rdkit 2025.9.6, this machine, 2026-12-17).**
`run_benchmark.py --require-reproduction` against the real artifact: exit 0, reference digest
matches the pin, hERG AUROC 0.83724 and Tox21 macro AUROC 0.75945 (deltas to the recorded
numbers 2e-5, 3e-5, 7e-5). The same command against a copy of the bundle whose reference file held the
**same numbers re-serialised** (different bytes): exit 1 with "sha256 d57a234f009d... is not the
pinned 9ed6f5f5208e...", "17181 bytes, not the pinned 23463" and "not compared:" for all three
metrics. The new output was written to a scratch directory; the historical report was not touched
(H9).

## H10: one RDKit, 2025.9.6, for the split, the scientific CI job and the image (PR "Phase 14")

**Before.** Three RDKits: the frozen split and golden baseline were made under 2025.09.6 (`unified-baseline-v1.json`);
the scientific CI job and the fast-pr predictor lane were pinned to 2025.9.6 in Phase 0 (an unpinned lane resolved
2026.9.2, which canonicalises two Tox21 molecules differently); and the **served image**, which installs from
`requirements.lock`, had `rdkit==2026.3.6` because `pyproject.toml` said just `rdkit`.

**After.**

* `backend/predictor/pyproject.toml` pins `rdkit==2025.9.6`; `requirements.lock` regenerated with the repository's
  own recipe (`uv pip compile`, as `make lock`): **one line changes**, `rdkit==2026.3.6` -> `rdkit==2025.9.6`.
* `devops/tests/test_predictor_runtime_pins.py` gains `test_the_four_rdkit_declarations_agree`: pyproject, lock,
  the scientific-regression constraints and the golden baseline's recorded runtime (compared after PEP 440
  normalisation, since RDKit prints `2025.09.6`). Removing the pyproject pin fails it.

**Assessment.** The GitHub advisory database lists **no advisory for `rdkit`** (queried for the pip ecosystem), and none
of the 110 open Dependabot alerts is on it. 2025.9.6 has manylinux wheels for cp310, cp311 and cp312, so it installs under
both the 3.10 baseline and the 3.12 target. It is older than 2026.3.6 (released 2026-03-02 against 2026-09-03), and no
RDKit release note was checked for fixes.

**Evidence.** The golden suite (1e-6, required) and the full 12-assay benchmark with `--require-reproduction` under
RDKit 2025.9.6 pass on Python 3.10.20 and on 3.12.3 with torch 2.6.0 (CPU), with every one of 405 compared metric values
**identical** between the two Pythons. Details, with the other torch versions, in the Phase 15 section. The committed
benchmark report was not overwritten (H9); new output went to a scratch directory.

**Not done.** The image was **not built or run on this laptop**. The CI `containers` job builds it from the new lock and
checks `import toxpred`; the parity evidence above is from environments built from the same lock, not from inside the
image. The split was not re-frozen (that would be a new scientific artifact).

## Torch 2.6.0 -> 2.13.0 and the Python 3.12 evidence (PR "Phase 15")

The decision: upgrade in a separate predictor PR, to a version compatible with the validated Python target and
addressing the reachable advisories, **without assuming 2.11 fixes all alerts**; verify artifact loading, golden parity
at 1e-6, the complete benchmark against the frozen split and reference metrics, and the other consumers; keep the
rollback hashes.

**Which version.** Of the 12 open torch advisories, the ones with a patched version are fixed in: 2.2.0, 2.6.0, 2.7.1, 2.8.0,
2.9.1, 2.10.0 (the high *untrusted checkpoint* RCE) and **2.13.0** (a low `torch.jit.script` memory-corruption advisory,
affected through 2.12.1). 2.11.0 would leave that last one open; 2.15.0 (latest) needs Python 3.11 and would break the
retained 3.10 baseline. 2.13.0 is the lowest release with every patchable advisory fixed and `requires-python >=3.10`.
Three advisories (one low quantised-module, one low tuple-handler, one medium `pad_packed_sequence`) list only
"<= 2.6.0" with no patched version; versions above 2.6.0 fall outside the stated range.

**Evidence** (CPU wheels, RDKit 2025.9.6, numpy 2.2.6, transformers 4.56.2, 4 threads; golden at 1e-6 with
`TOXPRED_REQUIRE_GOLDEN=1`; benchmark = `run_benchmark.py --require-reproduction` on the frozen split):

| Python | torch | golden | predictor unit + contract | benchmark gate | largest difference from the 3.12 / 2.6.0 run |
|---|---|---|---|---|---|
| 3.10.20 | 2.6.0 | 7/7 (Phase 0) | | PASS | 0 (all 405 values identical to the 3.12 run) |
| 3.12.3 | 2.6.0 | 7/7 | 301 | PASS | n/a |
| 3.12.3 | 2.11.0 | 7/7 | 301 | PASS | 6.96e-7 (`herg.pr_auc`) |
| 3.12.3 | 2.13.0 | 7/7 | 301 | PASS | 6.96e-7 |
| 3.10.20 | 2.13.0 | 7/7 | 301 | PASS | 6.96e-7 |

Against the **committed 2026-09-03 report**, captured under torch 2.11.0+cu130: the 2.13.0 run agrees on every one of the
392 metric values the two share (largest difference 0); the 2.6.0 run differs by up to 6.96e-7. So the move brings the
served numbers *closer* to the baseline the golden set was captured under, and every difference seen is below 1e-6.
(Latency values vary run to run and were excluded; 13 keys exist in only one of the older and newer reports, which is
structure, not a disagreement.) The reference-metrics digest check (Phase 13) passed in each benchmark run.
The first 3.12 predictor run showed 6 failures in `test_sair_phase1_etl`: the `sair` extra (pyarrow) was not installed,
which CI does install; with it, 301 pass.

**The lock.** `requirements.lock` had torch 2.6.0's transitive pins (`sympy==1.13.1`). Installing torch first and then
`pip install -r requirements.lock`, as the Dockerfile does, would have downgraded sympy under torch 2.13.0, so the lock was
regenerated (the repository's recipe): `sympy` 1.13.1 -> 1.14.0 and `setuptools==84.2.1` added; nothing else changed.

**Consumers.** The OCR service has its own environment on torch 1.13.1 (MolScribe pins `torch<2.0`) and never shares
one with the predictor, so this does not touch it, and it **cannot move to Python 3.12 either**: torch 1.13.1 has no
cp312 wheels. The control plane has no torch. `torch.load(..., weights_only=False)` in the hERG provider is unchanged: the
checkpoint is a pickle, so the control that matters for the "untrusted checkpoint" advisory is the manifest hash check on
the bundle, not the torch version.

**Rollback.** No artifact changed (weights, manifest, split hashes all as before). Revert this commit and rebuild: the
previous resolution is the lock at the parent commit; the base image digest is unchanged.

**Not done.** The image was not built or run on this laptop (CI's `containers` job builds it from the new lock and checks
the import). The GPU variant (`TORCH_VARIANT=gpu`, and the cu130 wheels the baseline used) was not tested: all evidence is
CPU. Whether 2.13.0 needs a CUDA runtime newer than the deployment has is unchecked. `transformers` and `weasyprint` are
separate parity questions. Python 3.12 as the CI and image target is **not** moved here (see the control-plane evidence
and the next section when it exists); only the predictor's evidence under 3.12 is in this PR.

## H8: Python 3.12 is the CI and image target (PR "Phase 16")

The decision: build an isolated 3.12 environment, test the control and predictor suites and dependencies, repeat the golden
and benchmark checks against the 3.10 baseline, move CI and images only after parity and integration checks, keep 3.10 only as
a controlled temporary reproduction baseline, and leave the incomplete 3.13 environment alone (it was not touched).

**Evidence, all on Python 3.12.3 in throwaway environments built from the repository's own locks** (the 3.10-compiled locks;
the new 3.12-compiled ones differ only by dropping the 3.10 backports `async-timeout`, `exceptiongroup` and `tomli`, and a
dry-run install of both locks resolves wheels on 3.12):

| Check | Result on 3.12.3 | On 3.10 |
|---|---|---|
| control unit + e2e (`tests/unit`, `tests/e2e`) | 2955 passed, 2 skipped | 2915 passed, 2 skipped, before the H6/H7 tests existed |
| control integration + e2e against PostgreSQL 16, `alembic upgrade head` from empty, `TOXAGENT_REQUIRE_POSTGRES=1` (CI's job) | 505 passed, 1 skipped (a test that needs a live OpenCode runtime) | not rerun |
| control integration on SQLite | 321 passed, 5 skipped (the PostgreSQL-marked ones) | not rerun |
| devops tests | 130 passed | 130 passed |
| predictor unit + contract | 301 passed | 301 passed |
| golden at 1e-6, required | 7/7 | 7/7 |
| full frozen-split benchmark, `--require-reproduction` | PASS; all 405 metric values identical to the 3.10 run (torch 2.6.0) | PASS |

(The predictor rows are the Phase 15 matrix: torch 2.6.0 and 2.13.0 on both Pythons, and 2.11.0 on 3.12 only.)

**What changes.**

* `unified-ci.yml` and `deploy.yml`: every job moves to 3.12 **except `ocr`**, which stays on 3.10: MolScribe pins
  `torch==1.13.1`, which has no cp312 wheel, so the OCR image cannot move. A new job `py310-baseline` (its own name, so the
  required `fast-pr` checks keep theirs) runs the unit and contract lanes of both services under 3.10, the Python every recorded
  result was made under, until the baseline is dropped; 3.10 left security support on 2026-10-01.
* The control and predictor images use `python:3.12-slim` pinned by digest
  (`sha256:5b5fe805…`, looked up 2026-12-17; the same for both). OCR keeps its own 3.10 digest.
* `Makefile`: control and predictor locks resolve for 3.12, OCR for 3.10. The two locks lose three/one backport lines and
  nothing else.
* `backend/predictor/research/environment.yml` (the local conda environment) says Python 3.12.
* Left alone on purpose: `requires-python >= 3.10` in each package (3.10 stays a supported floor while the baseline job
  exists), ruff's `target-version = "py310"` and mypy's `python_version` for the same reason, the 3.13 environment, and the
  file name `constraints/py310.txt` (it now pins the scientific runtime for both Pythons).

**Not done.** Neither image was built or run on this laptop; CI's `containers` job builds both from the new locks and
base digest and checks the import. The scientific-regression job runs on 3.12 now but is still red for want of model artifacts
(H2). Nothing deployed. Whether the production host can run a 3.12 image needs no host change (the base image carries its own
Python), but no deployment was attempted. Warnings: the 3.12 run shows 255 warnings and the 3.10 run 253; the two extra
were not analysed.

## Tracker: the three milestones are created and applied (2026-12-17)

Applied as the decision's table says, in one tracker action, after checking that the 37 issues open on GitHub were
exactly the 37 numbers in the table and that no milestone existed: **Product stable** (12 issues), **Research pilot** (13) and
**Predictor science** (9), each **undated**, with a description saying it is a prioritization map and not a delivery
commitment or evidence that an issue is done. #75, #76 and #77 have no milestone. No issue was closed, commented on or
otherwise edited, and #44's dependency on #54 across milestones is unchanged. This is reversible (clear the milestone).

**What the first CI run on 3.12 found (H8).** Four jobs failed on #102 with `ImportError: The SQLAlchemy asyncio module
requires ... 'greenlet'`. Unconstrained, `pip install -e backend/control[dev]` on Python 3.12 resolved SQLAlchemy **2.1.10**
(it needs Python 3.11 or later), which no longer installs greenlet unless asked with the `asyncio` extra; on 3.10 the same
command resolved 2.0.x, which did. Two consequences, both fixed here: the control package now declares
`sqlalchemy[asyncio]`, so a fresh install on 3.11+ works at all; and CI had been testing a dependency set that is **not the
one that ships** (the image installs `requirements.lock`, which pins SQLAlchemy 2.0.53). Every CI install of the control
package now passes `-c backend/control/requirements.lock` (and `predictor-contract` the predictor's lock as well), and a test
(`devops/tests/test_ci_installs.py`) keeps both true. My local 3.12 evidence was unaffected because it was built from the
lock. Whether SQLAlchemy 2.1 can be adopted is a separate question nobody has asked the suite yet.


## Independent review of Phases 8 to 16, and what is still open

**The review.** A second reader (`codex exec`, read-only, resolved model `gpt-6.1-terra`, reasoning effort `high`,
read from the session log) was asked to fact-check this file against the repository, review the code it describes, and list
gaps against `decisions.md`. Each finding was checked before it was used. All eight stood:

* The claim that a red `flag-lifecycle` "blocks pushes and deploys" was overstated (reworded above).
* The 2.11.0-on-3.10 run in the matrix did not exist (reworded above).
* `inspect_reference()` did not "never raise": a non-numeric pinned size raised `ValueError`. **Fixed**, with a test.
* The live-matrix job exited with the runner's code even if `finalize` failed, so a passing runner with an unwritten status
  record was green. **Fixed**: the runner's failure wins, otherwise `finalize`'s exit code does.
* A flag exception dated in the future covered an overdue flag before it was granted. **Fixed**: it is a violation and covers
  nothing until its date.
* The public preflight printed the first line of Compose's stderr, which can quote an interpolated value; my own test had the
  secret on the second line and so did not see it. **Fixed**: stderr is repeated only in the one shape that cannot hold a
  value (`required variable NAME is missing a value: <text from the Compose file>`), and the test now puts the secret on the
  first line (it leaked before the change).
* This file did not list React Router, `websocket-driver` / `@grpc/grpc-js`, or H5 as open (below).

The reviewer said it did not verify every historical run or tracker statement; it is a second reader, not a proof.

**Still open, and whose it is.**

* **React Router:** PR #99 (`7.13.0` -> `7.18.8`, base `main`, independent of this stack). Merging it can deploy the live site.
  Its CI shows the same three failures `main` has today (the Phase 0 fixes are in #85), and `frontend` and `frontend-e2e` pass.
* **`websocket-driver` (critical) and `@grpc/grpc-js`:** whether they reach the browser bundle was **not investigated**. The
  dev-only npm packages and `transformers` / `weasyprint` parity are also untouched.
* **H5:** no off-machine, encrypted copy of the cold backup exists, no checksum verified from such a copy, no restore from it.
  It needs a destination only the owner can name. Scheduled logical backups wait for the public database to run again.
* **H2 infrastructure:** the private GCS bucket, GitHub OIDC trust and read-only grant, the CI storage client and the upload.
* **H4:** Funnel is still on (not touched: it is the owner's machine); the end-to-end gateway and identity-boundary tests and
  a rollback test are not written; the live matrix of H1 has no runtime or credential.
* **H3:** the measurement of loss of required information, latency and false accepts/blocks needs the SME gold of #53/#72.
* **H6:** the six flags due on 2026-12-23 need a disposition before that date, and the twelve exceptions expire on
  2026-12-31 23:59 UTC; `flag-lifecycle` goes red on 2026-12-24 and 2027-01-01 respectively without a decision.
* **H8:** the images were not built here (CI builds them); the GPU variant of torch is untested.
* **Merging:** nothing is merged. #92 and up, in order.

## H4, the gateway's routes are tested against the real nginx (PR "Phase 18")

H4 asks for the gateway's intended routes and identity boundaries to be tested before Funnel is turned back on. This is the
route half; the identity half is not here (below).

`devops/tests/test_gateway_routes.py` (36 tests): static checks on `devops/compose/gateway/nginx.conf` (exactly the locations
`^~ /v1/`, `= /health/live`, `= /health/ready`, `= /gateway-healthz` and the catch-all `/`; three `proxy_pass`, all to the
control plane; the catch-all is a 404 without a proxy; no regex location; the overlay publishes only the gateway, on loopback);
and the **real nginx image the overlay pins** (`nginx:1.27-alpine@sha256:6564...`) in front of a stub upstream that echoes the
request target, probed with raw request lines so no client normalises the path first. Result on this machine: the API and
the two health probes reach the upstream byte-for-byte; `/gateway-healthz` is answered by the gateway; `/`, `/metrics`,
`/internal/mcp`, `/docs`, `/redoc`, `/openapi.json`, `/health`, `/health/ready/`, `/V1/...`, `/v1x/...`, `/.env` and the rest
of a list of 18 are 404 and never reach the upstream; and seven traversal forms (`/v1/../metrics`, `/v1/%2e%2e/metrics`,
`//metrics`, ...) never make the upstream see a forbidden path. One expectation was wrong: `/v1` without the slash is a
`301` to `/v1/`, not a 404; the test now says so. Adding a `/metrics` proxy location to the config fails 5 tests. The
`pinned-artifacts` CI job sets `TOXAGENT_REQUIRE_DOCKER_TESTS=1`, so a runner without Docker fails instead of skipping.

**Not done.** The identity boundary: whether the control plane in production mode refuses an unauthenticated or
static-token request on these paths was not tested here (the overlay's own comment says production refuses the static token
shim and requires an identity provider; the tests for that live with the control plane and were not re-read or extended). The
gateway sets no rate limit and no request-size limit beyond `client_max_body_size 10m`; none was asked for. A rollback test is
still unwritten.

## Before the merge: six flags, four review findings, model provisioning (PR "Phase 19", 2026-12-20)

**Six flags.** The six due 2026-12-23 have exceptions ending with the other twelve; the
decision and why are in [decisions.md](decisions.md).

**Review of the whole stack.** `codex exec` (read-only, resolved model `gpt-6.1-terra`)
reviewed `main...recovery/phase-18-gateway-routes`. Four findings, each checked against
the code before it was fixed:

* Flags would turn CI red on 2026-12-24 (above).
* The live matrix could record `passed` when every task was skipped: `exit_code` now
  fails a run that executed nothing.
* The agreement report missed false accepts of `partially_supported` under v1.
* The benchmark report's `passed` could say PASS while `--require-reproduction` failed.

**H2, what is now in place.** The bucket `gs://tox-agent-models` already existed
(private, asia-southeast1, created 2026-04-29). Added: service account
`ci-model-reader@tox-agent.iam.gserviceaccount.com` with `objectViewer` on that bucket
only, impersonable only by workflows of this repository on `refs/heads/main`, through
the existing `github-oidc` provider. `scientific-regression` authenticates as it, and
`download_model_artifacts.py --require` fails the job when nothing can be fetched.

**H2, still blocked.** The billing account of project `tox-agent` is disabled
("state absent"): object reads and writes return 403, so the weekly job stays red.
After billing is restored:

1. Upload the files the manifest lists and the bucket lacks
   (`pretrained_2head_herg_chemberta_model/base_model/{REVISION,config.json}`).
2. Set public access prevention to `enforced` on the bucket (also refused without billing).
3. Run `scientific-regression` by `workflow_dispatch` and read the result.

**H5.** The cold backup, encrypted with gpg (AES256), is in the owner's OneDrive under
`toxagent-backup/`. GCS could not be used (same billing state).

## The hosting readiness guard did not guard (2026-12-20)

After the stack was merged, a hosting run passed "The API the build points at is up" on a
502: the step piped `curl --fail` into `head`, whose exit code is the step's. Nothing was
deployed only because `firebase-tools@latest` (16) refuses Node 20. Both are fixed: the
response goes to a file, and the tool is pinned to 15. This corrects the statement in
[decisions.md](decisions.md) that a failing readiness check stops the workflow: until this
commit it did not.

## The eighteen flag exceptions were renewed (2026-12-21)

All eighteen now end **2027-01-20 23:59 UTC**, review by 2027-01-13
([decisions.md](decisions.md), "The eighteen flags renewed"). The 2026-12-31 dates above
are superseded. Six more flags fall due on 2027-01-18 and need a decision at that review.
