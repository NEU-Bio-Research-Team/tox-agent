# ADR 0019 — SMILESGNN v2 models are served beside ChemBERTa; ChemBERTa stays the default

**Status:** accepted · **Date:** 2026-12-31

## Context

On 2026-12-30 the owner delivered a complete set of models for all three endpoints
(`smilesgnn-delivery-2026-12-30`: weights, the fitted random forests and graph memories, the
calibration and operating points, a golden file, and a leaderboard on the frozen test sets). The
delivery's own `SERVING.md` recommends a default per endpoint: `C8 + GP2` for hERG, `RF + TRcnn`
for Tox21, `P1d_joint_comp_aug` for ClinTox.

Three facts shaped what was done with it.

1. **ClinTox had no served model.** The v1 checkpoint is blocked on a tokenizer nobody can
   identify (`clintox-smilesgnn-v1`). The delivery's ClinTox models are the first that can be
   served.
2. **A hybrid cannot explain itself.** The predictor's explanation is a per-token attribution of the
   ChemBERTa logit. Random forests, graph memories and the SMILESGNN networks have none, and
   `AttributionService` resolves the *default* model of an endpoint when a request names none (I11:
   an explanation must be of the model that made the prediction). Making a hybrid the default for
   hERG or Tox21 would make every unpinned explanation request fail, and "explain the ChemBERTa model
   instead" would be a statement about a different model than the one that produced the number.
3. **The numbers are descriptive.** The delivery says so itself: the frozen test sets were used many
   times, some configurations were chosen after seeing cross-validation, ClinTox's figure is a
   five-fold CV with 59 positives from one run, and the exported weights were retrained on all the
   training data (one seed can differ by 0.003 to 0.008 AUROC from the scored run).

## Decision

Ten SMILESGNN v2 models are served beside the ChemBERTa release. A request can name any of them; a
request that names none gets the same model it always did, except for ClinTox.

| Endpoint | Served models | Default |
|---|---|---|
| hERG | `smilesgnn-v2-herg-c8-gp2`, `-rf-c8`, `-c8`, `-rf` | `herg-tox21-chemberta-v1` (unchanged) |
| Tox21 | `smilesgnn-v2-tox21-rf-trcnn`, `-trcnn`, `-rf` | `herg-tox21-chemberta-v1` (unchanged) |
| ClinTox | `smilesgnn-v2-clintox-p1d-comp-aug`, `-p1d-std`, `-rf` | `smilesgnn-v2-clintox-p1d-comp-aug` |

Reference figures, from the delivery's leaderboard, in each model's manifest `notes`: hERG test
AUROC 0.889 (`C8 + GP2`), 0.890 (`RF + C8`), 0.884 (`RF`), 0.873 (`C8`) against 0.837 for ChemBERTa;
Tox21 macro AUROC 0.788 (`RF + TRcnn`), 0.780 (`RF`), 0.774 (`TRcnn`) against 0.759; ClinTox CV AUROC
0.780, 0.750, 0.710. On hERG and Tox21 the top models are statistically tied with several others.

- **The default does not move for hERG and Tox21.** Every stored analysis and every benchmark to date
  was made by ChemBERTa; its explainer is the only one the product has; and the better figures are
  not an independent confirmation. Switching is one line in a manifest (`default_for`), and the cost
  of doing it is named in the next section.
- **Variants the delivery lists but this release does not serve:** `KD8` and `KD8 + GP2` (calibration
  was fitted on the validation split only, not by cross-validation), `GP2` and `GP2_ICM` (ranking
  scores, not probabilities), and the ClinTox `GP2`. They are one `VARIANTS` entry and one manifest
  entry away.
- **What a model returns is the delivery's Platt-calibrated probability**, judged against the
  delivery's Youden threshold, both from `decision/<endpoint>.json`. This is what its own service
  returns, and what its golden file holds. The ChemBERTa release returns an uncalibrated
  probability and a threshold on that scale; the two are not interchangeable and the response says
  which model made each number. ClinTox's threshold is 0.03 and unstable across folds (Youden J
  0.34 ± 0.13): the models rank better than they label.
- **Each endpoint is judged by its own model's operating point.** The predictor used to take both the
  hERG and the Tox21 threshold from whichever dual-head provider it found first. A model that serves
  one endpoint made that wrong; `ToxicityPredictor` now takes each from the model that answers that
  endpoint, or, for an endpoint the request did not ask about, from the deployment's default for it.
- **A model with no explainer says so.** The predictor reports `supports_attribution` per model, and
  asking one for an explanation is a 409 `attribution_not_supported` (not an outage, not a 503).
  The control plane maps it to `explanation_not_supported`, and an endpoint is "explainable" when a
  loaded model that serves it can be.
- **Serving.** The delivery's inference modules (nine files and the vocabulary) are vendored
  unmodified in `scientific/smilesgnn_runtime/`, with their hashes in `VENDORED.json`, checked
  against the delivery's manifest. Weights and the fitted forests live in the model store
  (`.data/models/smilesgnn_v2`, hash-pinned by the manifest like every other artifact). Weights load
  on the first request that needs them and are shared between variants. Measured in the CPU image
  (torch 2.13): the imports alone peak at 412 MB, and all ten variants loaded peak at 1,207 MB, so
  loading everything adds about 0.8 GB to the service; the default ClinTox network alone adds about
  0.1 GB, and the hERG and Tox21 variants roughly 0.2 to 0.4 GB each. `required: false` on every one, so a missing artifact removes
  these models and nothing else.
- **Dependencies are an extra** (`smilesgnn`: scikit-learn 1.7.2, scipy, joblib, pandas 2.x,
  torch-geometric 2.7.0), which the image's lock includes and CI does not need: the tests that need
  the weights are skipped where they are absent. scikit-learn is pinned because the forests are pickles.

## If the owner makes a hybrid the default

Put `default_for: [herg]` on `smilesgnn-v2-herg-c8-gp2` and remove it from the ChemBERTa release
(and the same for Tox21). Then: an explanation request that names no model fails with 409 until the
caller names a ChemBERTa model; the UI's explanation panel already pins the model of the analysis, so
for an analysis made by a hybrid it will show that error, now in plain words; and every new analysis
differs from every stored one in model, threshold and calibration.

## Verified

The provider reproduces the delivery's `golden.json` for all ten served variants (probabilities to
2e-3, labels exactly), and its own service on 120 canonical molecules to 1.3e-7. The lock pins the
delivery's own versions of scikit-learn, scipy, joblib, pandas and torch-geometric.
