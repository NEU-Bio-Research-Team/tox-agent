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
