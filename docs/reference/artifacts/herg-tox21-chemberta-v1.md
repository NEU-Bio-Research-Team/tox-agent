# Artifact card — herg-tox21-chemberta-v1

- Capabilities: hERG blockade and twelve independent Tox21 assay activities.
- Weights: `models/pretrained_2head_herg_chemberta_model/best_model.pt`, SHA-256
  `c851e81541f8975f66589879ba9bd35c3068c3fbd57417bb7939214183f62690`.
- Reference metrics: `models/pretrained_2head_herg_chemberta_model/pretrained_2head_herg_tox21_metrics.json`
  (the test metrics the training run reported) travels in the bundle but is not one of the
  manifest's weight files, so its SHA-256 (`9ed6f5f5208ed7f5aff80e5108b0f6471b745bee6432ba805abb56a9f5dbc050`,
  23463 bytes) is pinned separately in
  `backend/predictor/evals/benchmark/manifests/reference-metrics-v1.json`, and
  `run_benchmark.py` checks it before recomputing against it. Its numbers are never used if it
  does not match the pin, is not valid JSON, or lacks a required number.
- Tokenizer: vendored and hash-pinned in `backend/predictor/registry/predictor-manifest.yaml`.
- Backbone configuration: vendored; serving performs no model download.
- Policy: hERG and per-assay thresholds are artifact-owned policy-v1 values.
- Calibration: none. No calibration artifact is admitted and the code has no
  calibrator; served must not describe raw probabilities as calibrated.
- Applicability: `element_rules_v1` is a chemical support guard, not proof of
  distributional membership. There is no ECFP or embedding applicability domain
  in the code; the unwired prototypes were deleted on 2026-12-21.
- Uncertainty: none. There is no conformal method in the code and no admitted
  artifact; the payload's `uncertainty` field is `null`.
- Attribution: logit-targeted signed gradient × input and integrated gradients
  are available under the XAI interface; neither establishes causality.
- Unsupported: clinical safety decisions, incidence estimates, dose-specific
  risk, aggregate toxicity scores and ClinTox substitution.

The benchmark report and immutable split are under
`backend/predictor/evals/benchmark/results/` and
`backend/predictor/evals/benchmark/manifests/eval-split-v1.json`.
