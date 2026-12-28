# SMILESGNN v7, its rescue on internal CV, and the master discrimination ranking (2026-12-29)

Status: **exploratory**. Nothing here confirms a claim and nothing here changes a served model.
The numbers were read from the saved tables and checked against them (section 7); they were not
reproduced on this machine, and no model was retrained for this document.

## 1. Provenance

| | |
|---|---|
| Produced by | a Codex session on the training server (`mlserver`, working directory `/home/mluser/BRT-FDA/MinhQuang/smilesgnn`), session `01a2bd23-15f7-7ae0-ad96-8adcf68efcdc`, 2026-12-28 23:52 to 2026-12-29 01:51 KST |
| Handed over as | `smilesgnn-codex-handoff-2026-12-29.zip`, 46,259,536 bytes, SHA-256 `38546c8a15ba70be435875ee3089b504a42a2c3e6c853078ae58a8482829fc11`; its 420 files were checked against the package's own `MANIFEST.sha256` (0 not OK) |
| Code and small tables in Git | `backend/predictor/research/studies/smilesgnn-v6/`, `smilesgnn-v7/`, `master-discrimination-2026-12-29/`, and the package's `README.original.md` and `MANIFEST.sha256` under `smilesgnn-handoff-2026-12-29/` |
| Everything else | in the research store, outside Git: `~/.local/share/tox-agent/handoffs/2026-12-29/extracted/smilesgnn-codex-handoff-2026-12-29/` (the 180 fine-tuned checkpoints and the ZINC arrays were never in the package; see section 6). `studies/smilesgnn-handoff-2026-12-29/left_out_of_git.json` lists every file kept out of Git, with its size, SHA-256 and store path |
| Code state | the work ran on the server, not on a commit of this repository. The code is the copy in `studies/smilesgnn-v6` and `smilesgnn-v7`; `rescue_cv_2026-12-29/codex_tmp_scripts/` are verbatim copies of scripts that only existed under `/tmp` on the server, **not re-run elsewhere**, and may need their paths changed |

## 2. What was run

1. **v7 summary.** After the `joint` and `p1` runs (180 models) the session summarised v7 using validation and CV inside the train split only: v7 did not beat the random forest (RF) and did not beat v6.
2. **Rescue on internal CV** (`smilesgnn-v7/runs/rescue_cv_2026-12-29/`): P1b and P1d fine-tuned for 16 epochs (the grid's fine-tuning is a fixed 8), a BCE balanced for the positive class on Tox21, per-task readout heads, a shared pooling query, blends with the RF, and a repeat on a second scaffold partition of the same train set.
3. **Master discrimination table** (`master-discrimination-2026-12-29/`): metrics collected from logs and saved predictions of v3 to v7 and of the served checkpoints (ChemBERTa, PubChem, MolFormer), AUROC and AP and a rank inside each cohort. The script builds the table; it trains nothing. `build_summary.json`: 779 master rows, 10 cohorts, 3,879 runs, 235 local checkpoints and 27 recorded only in the registry, 0 failed checks.

## 3. Results on the train-split scaffold CV (exploratory)

hERG is 5 folds and Tox21 is 3 folds, 3 seeds, inside the train split. **No frozen test and no external hERG set was used.** Source: `smilesgnn-v7/runs/rescue_cv_2026-12-29/cv_mean.csv`.

| Model | hERG AUROC | Tox21 AUROC |
|---|---:|---:|
| RF | 0.8395 | 0.7821 |
| v7 P1d (the 180-model grid) | 0.8296 | 0.7611 |
| v7 P1b (the grid, fixed 8 epochs) | 0.8338 | 0.7767 |
| v7 P1b, rescued: 16 epochs (hERG) / balanced BCE (Tox21) | 0.8396 | 0.7865 |
| RF + rescued P1b, 50/50 | 0.8531 | 0.8057 |

Paired differences over the same folds (`paired_scaffold.csv`; the intervals are the package's own bootstrap, 4,000 resamples):

| Comparison | Delta AUROC | 95% interval | Folds won |
|---|---:|---|---|
| hERG: P1b 16 epochs vs RF | +0.0001 | -0.0092 to +0.0103 | 3 of 5 |
| hERG: RF + P1b 16 epochs vs RF | +0.0136 | +0.0076 to +0.0202 | 5 of 5 |
| hERG: P1d (grid) vs RF | -0.0100 | -0.0202 to +0.0005 | 1 of 5 |
| Tox21: P1b balanced vs RF | +0.0044 | -0.0176 to +0.0378 | 1 of 3 |
| Tox21: RF + P1b balanced vs RF | +0.0236 | +0.0055 to +0.0473 | 3 of 3 |

What this supports: the rescued neural model alone **ties** the RF; the gain is in the blend with it. What it does not: that the blend beats the RF on data it was not tuned on (section 5).

### Second scaffold partition, same train set (`context_cv/followup/repartition_cv/comparison_across_partitions.csv`)

| | hERG AUROC | Tox21 AUROC |
|---|---:|---:|
| RF | 0.8375 | 0.7455 |
| P1b (16 epochs / balanced) | 0.8370 | 0.7658 |
| P1d (tuned) | 0.8382 | no row |
| P1b + P1d, 6 models | **0.8437** | no row |
| Task readout, atoms (per-task heads) | no row | **0.7707** |
| Task readout, CNN | no row | 0.7688 |
| Shared pooling query | no row | 0.7691 |

"No row": the table has none; it does not say the run was not made.

The P1 variants (`smilesgnn-v7/README.md`): `P1a` GIN with atom features, no sequence; `P1b` adds an MLP that reads each atom symbol and learns several spellings; `P1c` GIN with a context CNN on the canonical string; `P1d` GIN with the context CNN and several spellings (the main candidate); `P1s` the CNN alone.

### Names that mean different things in different tables

`P1d` is 0.8296 in `cv_mean.csv` (the grid) and 0.8419 in `comparison_across_partitions.csv` (the **tuned** P1d). `P1b` is 0.8338 in the grid and 0.8396 in the second table (the 16-epoch P1b). The package's README quotes "P1d versus RF on hERG, +0.0024" as an example of an interval containing 0: that is **P1d tuned vs RF** (`context_cv/paired_scaffold.csv`, +0.0024, interval -0.0072 to +0.0124); the grid P1d versus RF is the -0.0100 above, whose interval also contains 0 but only just.

## 4. The master ranking: the leader of each cohort, by AUROC

A rank means something only **inside** its cohort. Do not compare ranks, or scores, between a CV cohort, a frozen test, an external set and ClinTox.

| Cohort | Split | Leader | AUROC | Models ranked | Data behind it |
|---|---|---|---:|---:|---|
| hERG frozen test | test | v5 `S_b1` | 0.8951 | 139 | prediction archive |
| hERG frozen validation | validation | v6 Aug | 0.8690 | 128 | prediction archive |
| hERG external (ChEMBL37, 2021+ matched holdout) | external | v4f `S_bn1` | 0.6996 | 44 | prediction archive |
| hERG train-scaffold CV, original partition | CV | v7 RF + P1b 16 epochs | 0.8531 | 38 | metric tables |
| hERG train-scaffold CV, second partition | CV | v7 P1b + P1d (tuned, 6 models) | 0.8437 | 4 | saved fold predictions |
| Tox21 frozen test | test | v5 improved base + level 2 | 0.7954 | 139 | prediction archive |
| Tox21 frozen validation | validation | v5 `S_b1` | 0.8280 | 126 | prediction archive |
| Tox21 train-scaffold CV, original partition | CV | v7 RF + P1b balanced | 0.8057 | 44 | metric tables |
| Tox21 train-scaffold CV, second partition | CV | v7 task readout (atoms) | 0.7707 | 5 | saved fold predictions |
| ClinTox CTS5 pooled test | test | v5 CTS5 RF on MACCS | 0.8070 | 112 | metrics only |

Where the served models sit in the same table (`master_discrimination.csv`):

| Cohort | Served model | AUROC (95% CI) | Rank |
|---|---|---|---|
| hERG frozen test (n = 2,690) | `ChemBERTa-v1` | 0.8372 (0.8215 to 0.8524) | 114 of 139 |
| Tox21 frozen test (n = 783) | `ChemBERTa-v1` | 0.7594 (0.7279 to 0.7888) | 40 of 139 |

These agree with the held-out numbers on the registry card (hERG 0.837, Tox21 macro 0.760).

The ClinTox score of 0.9993 on the original split is a format diagnostic (labels confounded with how molecules are written, see `docs/research/smilesgnn-v2-experiments-2026-12-27.md`) and is outside the CTS5 ranking.

## 5. How far the numbers can be trusted

- **The rescue configurations were chosen and scored on the same CV folds.** 16 epochs, the balanced BCE and the per-task heads were picked because they scored well there, so their scores are optimistic. The second partition shares the train set, so it is a repeat on the same molecules and not independent data.
- **No frozen test and no external hERG set exists for the rescued v7.** A conclusion needs that confirmation first.
- **The `comparisons` experiment has not been run** (five other pre-training modes and a randomly initialised control). The benefit cannot be attributed to the shared pre-training. One small control exists: P1b initialised from the `joint` checkpoint beats P1b initialised at random by 0.027 AUROC on hERG (5 of 5 folds). It does not replace `comparisons`.
- **The frozen-test leaders were chosen among 139 models on the same test.** `S_b1` at 0.8951 is a selected maximum on data that earlier versions also consulted; treat it as exploratory until a configuration locked in advance is confirmed on untouched data.
- **v7 and v6 differ** in the ZINC filter and in training details, so their comparison is not exact.

## 6. What this does not change

No file under `backend/predictor/registry/`, `backend/predictor/src/` or `.data/models/` was touched. The served hERG and Tox21 model stays `herg-tox21-chemberta-v1`. Replacing it would need, at least: a configuration fixed before it is scored; confirmation on data no earlier version consulted; a complete release (weights, tokenizer, calibration, thresholds and manifest together); and an explainer measured with that model, because a prediction and its explanation must come from one model.

Not in the package, and where they come from: `smilesgnn-v7/data/*.npz` (about 1.2 GB; rebuild with `./run.sh check` in `smilesgnn-v7/`), `smilesgnn-v7/runs/full/downstream/*.pt` (180 checkpoints, 1.2 GB; re-run `run.sh p1` or `run.sh joint`), `v3-cases-run/` and `explainer-run/` (the master table reads them), and the server's raw rollout. `smilesgnn-v7/run.sh` calls the Python of `../v3-cases-run/smilesgnn-v3-cases/.venv`.

## 7. Checked after the merge

`backend/predictor/tests/unit/test_smilesgnn_handoff_numbers.py` reads the committed tables and fails if a headline figure quoted in sections 3 and 4 (the CV means, the paired differences, the second-partition scores, the cohort leaders and the served models' rows) differs from them at four decimals, or if this document stops quoting it.
