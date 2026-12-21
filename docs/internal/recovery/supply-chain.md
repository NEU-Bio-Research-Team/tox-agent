# Dependabot alerts: triage

2026-12-17, `main` at `0b3d3c0`. Source: `gh api repos/.../dependabot/alerts` (all
pages, state open): **110 alerts on 18 packages**: 5 critical, 55 high, 35 medium, 15
low; 80 npm and 30 pip. GitHub flagged them on every push to this repository. **No
dependency was changed.** The reasons are in section 3; the choices are the owner's.
The subsequent upgrade decisions are in [decisions.md](decisions.md). This alert
count is a snapshot, not a statement about the current number or exploitability.

"Ours" is the version locked in `frontend/package-lock.json` or pinned in a Python
manifest. "Served" means it is in something users reach; "dev" means a build or test
tool.

## 1. By what they touch

| Class | Packages (alerts) | Notes |
|---|---|---|
| **Served, fixable in the same major** | `react-router` 7.13.0 (24, high; fixed up to 7.18.5) | In the static frontend on Firebase Hosting. |
| **Served, transitive, reachability not checked** | `websocket-driver` 0.7.5 (8, **critical**, fixed 0.8.x), `@grpc/grpc-js` 1.9.16 (2, high, fixed 1.13.6) | Runtime scope in the lockfile. Whether they reach the browser bundle was not checked (they are usually pulled in by Firebase packages). |
| **Served, model-affecting** | `torch` 2.6.0 (21, **critical**; predictor and OCR), `transformers` 4.56.2 (5, high; predictor) | See section 2. |
| **PDF rendering (an optional extra)** | `weasyprint` 66.0 (4, high, fixed 68.0 and 70.0) | Pinned on purpose: "PDF bytes and layout are part of the rendering provenance". |
| **Dev and CI tooling** | `vitest` 2.1.9 and `tinypool` 1.1.1 (2 each, **critical**), `tar` 7.5.22 (19), `vite` 5.4.21 / 6.3.5 (12), `cross-spawn`, `js-yaml`, `playwright`, `source-map-js`, `esbuild`, `minimatch`, `brace-expansion`, `@vitest/mocker` | 46 of the 110. They matter where a dev server or the test runner is exposed, not for the served site. |

## 2. The two that need parity evidence, not a version bump

* **`torch` 2.6.0.** Fixed versions range from 2.7 to 2.13, and at least one alert has
  no fixed version at all. Phase 0 showed the golden suite (1e-6) and the benchmark
  hold under both torch 2.6.0 and 2.11.0, so a move to a patched torch is testable
  rather than a leap. A move to a version above 2.11.0 has no such evidence. It also
  changes a 1.8 GB image that the owner rebuilds and deploys. Whether the alerts are
  reachable depends on what the service loads: it loads its own checkpoint
  (`best_model.pt`) from a hash-verified manifest, not arbitrary uploaded models, and I
  did not audit each advisory against that.
* **`transformers` 4.56.2.** Pinned for tokenizer parity (the golden suite depends on
  it). Every fixed version is 5.x and some advisories have none. A 4.x to 5.x move
  changes a major version of the thing that tokenizes the input, with no parity
  evidence at all.

## 3. Why nothing was changed here

* **Anything under `frontend/**` deploys to production on merge.** The Firebase
  hosting workflow runs on a push to `main` that touches `frontend/**`. A lockfile bump
  in this recovery PR would redeploy the live site as a side effect of merging it.
  That should be a deliberate decision with its own PR, not a rider.
* **The model packages are exactly what the freeze says not to change** without
  checking artifact compatibility (section 2).
* **`weasyprint` changes PDF bytes**, which this project treats as provenance.
* Dev-only npm updates are the safe set, but they live in the same `package-lock.json`
  as the served dependencies, so the first point applies.

## 4. A suggested order, for the owner

1. `react-router` to the latest 7.x, in its own frontend PR (it is served and in the
   same major), with `npm test`, `npm run build` and the frontend e2e run; merging it
   deploys.
2. The dev-only npm packages in a second frontend PR, or the same one.
3. `torch`: run the golden suite and the benchmark under the target version, as Phase 0
   did for 2.11.0, before any change to the Dockerfile.
4. `transformers` 5.x and `weasyprint` only with their own parity checks.
5. Let Dependabot propose these as PRs rather than doing them by hand, if it is
   configured to (the repository has no `dependabot.yml`; nothing was added).

## 5. Update, 2026-12-21: the npm side

Done in one frontend PR at the owner's request ("handle the criticals"). `npm audit` went
from 28 advisories (5 critical, 12 high, 11 moderate) to 4 (high), and Dependabot's open
npm alerts with it.

* **`websocket-driver` (critical) and `@grpc/grpc-js`: not in the served site.** The app
  imports only `firebase/app` and `firebase/auth` (dynamically). `websocket-driver` comes
  from `@firebase/database` through `faye-websocket`, and `@grpc/grpc-js` from
  `@firebase/firestore`; neither package is imported. The production bundle contains no
  `faye-websocket`, `websocket-driver` or `@grpc/grpc-js` (only the string
  `@firebase/firestore`, in `firebase/app`'s package-name registry). `websocket-driver` is
  nevertheless in the lockfile at a patched version now (`npm audit fix`, same semver
  range). The remaining 4 advisories are `@firebase/firestore`, `@firebase/firestore-compat`,
  `@grpc/grpc-js` and `firebase`; clearing them needs `firebase` 13, a major change to the
  sign-in library of a live site, for code that is not shipped. Left open on purpose.
* **Dev tooling, exact pins moved:** `vite` 6.3.5 to 6.4.6, `vitest` 2.1.9 to 5.1.2 (this
  drops `tinypool` 1.x and `esbuild`; vitest 5 needs Node 22, so the three `node-version`
  entries in the workflows moved from 20 to 22), `@playwright/test` 1.52.0 to 1.66.1,
  `typescript-eslint` 8.44.1 to 8.76.0, and `tailwindcss` / `@tailwindcss/vite` 4.1.12 to
  4.3.5 (the only way to drop `tar`: `@tailwindcss/oxide` 4.3.5 no longer depends on it).
  `vitest.config.ts` uses `maxWorkers: 2` because Vitest 4 removed `poolOptions`.
* **Checked locally:** typecheck, lint, 304 unit tests, build and bundle budget. The built
  CSS has the same 807 class selectors before and after the Tailwind bump; declarations
  differ only in how zero and one spacing units are written.
* **Not checked locally:** the Playwright e2e run (laptop memory); CI does it.
* **Not done here:** the `ubuntu-24.04` pin of `frontend-e2e` is kept; whether Playwright
  1.66 installs on ubuntu-latest was not tested.

## 6. Update, 2026-12-21: the OCR service's torch (1.13.1 to 2.13.0)

After section 5 the one critical alert left was `torch` in `backend/ocr` (the other 13 torch
alerts there are high, moderate and low; the last one needs 2.13.0, which the predictor
already runs). The service was on torch 1.13.1 because MolScribe 1.1.1 declares
`torch>=1.11,<2.0`. That is a declaration, not a measured limit, so it was tested.

**What was run** ([evidence](evidence/ocr-torch-parity-2026-12-21.json), script
[ocr_torch_parity.py](evidence/ocr_torch_parity.py)): the same 24 structures, drawn by RDKit at
400x400 from fixed SMILES, through the real `swin_base_char_aux_1m.pth` checkpoint (SHA-256
`6f0df56f...a1d`, recorded in the JSON), once under the lock with torch 1.13.1 and once with
torch 2.13.0 (CPU, Python 3.10, one run each, same machine).

| | torch 1.13.1 | torch 2.13.0 |
|---|---|---|
| Structures read back equal to the truth | 20 of 24 | 20 of 24 (the same four) |
| Predicted SMILES identical between the two | 23 of 24 | |
| Largest confidence difference | | 0.054 (a morphine drawing both versions get wrong); the next largest is 0.020 (methotrexate), the rest 0.016 or less |

The one differing SMILES is haloperidol, wrong in both (a `[Cf]` for a chlorine); 2.13.0 writes
one aromatic atom as `[c]`.

**The checkpoint loads on torch 2.13 without a patch.** MolScribe calls
`torch.load(path, map_location=cpu)`; since torch 2.6 the default is `weights_only=True`, and the
checkpoint loads under it. So the loading path that the critical advisory is about is also the
safe one on 2.13, and the SHA-256 check in `molscribe_predictor.py` stays a second guard.

**What it does not show.**

* 24 clean computer-drawn structures are not scans, handwriting or low-resolution pages. The
  claim is "no difference on these", not "same accuracy in the field".
* Nothing in the code reads the OCR confidence against a threshold (searched `backend/control/src`
  and `backend/ocr/src`), so a 0.05 shift changes a displayed number, not a decision. A new gate
  on it would need re-measuring.
* CPU only. The GPU variants were not run; `TORCH_VARIANT` must be one that torch 2.13.0
  publishes (the old comment's CUDA 11.7 is not).
* The OCR image was **not built here**: no CI job builds it (`containers` builds the predictor and
  control images only). The install path was run with plain `pip` in a fresh Python 3.10 venv,
  which is what the Dockerfile and the `ocr` CI job now do; the `docker build` is the owner's to
  run before rolling out.
* `pip` will report molscribe's `torch<2.0` as a conflict with the installed torch. That is the
  declared range, and why every install of the lock here is `--no-deps`.

**Changes in the PR:** `pyproject.toml` pins torch 2.13.0; `overrides.txt` feeds uv's
`--override` in `make lock` (torch and torchvision 0.28.0); the lock gains `mpmath` and `sympy`
and moves torchvision; the Dockerfile installs torch 2.13.0 then the lock with `--no-deps`; the
`ocr` CI job installs the same way instead of resolving `pyproject.toml`.

**Rollback:** keep the current OCR image under its tag until the new one has served traffic; the
change in the repository reverts with the PR.
