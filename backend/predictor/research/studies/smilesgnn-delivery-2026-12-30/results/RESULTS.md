# v8 final results (p2 screening, p3 confirmation, 2026-12-30)

Internal scaffold CV on train rows only (hERG 9,411; Tox21 6,258). Not test or external numbers. Mean AUROC, 3 seeds for networks, 1 for RF.

## Locked confirmations on p3 (LOCK.md)
| Id | Contrast | p2 | p3 | Verdict |
|---|---|---|---|---|
| L1 hERG E2 | dist_C_ens - dist_C_hard | +0.0069 | +0.0078, 5/5 folds, 3/3 seeds, CI [+0.0028, +0.0126] | supported |
| L2 Tox21 E3 | ft_joint_half_TRcnn - ft_joint_TRcnn | +0.0094 (seed-1 pretrain: +0.0145) | +0.0134, 3/3, 3/3, CI [-0.0018, +0.0279] | not supported (CI includes 0) |
| L3 Tox21 E3 | ft_joint_comp_TRcnn - ft_joint_TRcnn | +0.0098 (seed-1 pretrain: +0.0001) | +0.0187, 3/3, 3/3, CI [+0.0087, +0.0304] | passes the p3 rule, fails the seed-1 robustness check |

## Best SMILESGNN configurations (AUROC, same CV as RF)
| Dataset | Config | p2 | p3 | RF p2 / p3 |
|---|---|---|---|---|
| hERG | network only: dist_C_ens (P1d, distilled from RF + atom-net) | 0.8454 | 0.8472 | 0.8375 / 0.8365 |
| hERG | network only: ft_joint_half_P1d | 0.8401 | 0.8398 | |
| hERG | RF + dist_C_ens (averaged) | 0.8527 | 0.8533 | |
| Tox21 | network only: ft_joint_comp_TRcnn | 0.7774 | 0.7862 | 0.7455 / 0.7633 |
| Tox21 | network only: ft_joint_half_TRcnn | 0.7770 | 0.7809 | |
| Tox21 | RF + ft_joint_comp_TRcnn | 0.7858 | 0.7971 | |
Plain v7 recipe for reference: ft_joint_P1d 0.8373 / 0.8354, ft_joint_TRcnn 0.7676 / 0.7675. Rescue session orig_C p2: hERG 0.8382, Tox21 0.7688.
Ensembles with RF were chosen after seeing p2 and are exploratory. A network alone does not beat RF on hERG (ft_joint_half_P1d - RF = +0.0025 to +0.0033, CI includes 0).

## Caveats
- Single pretraining seed per mode for the main tables; seed 1 exists for joint, joint_half, joint_comp (arms ft_<mode>P1_<model>).
- Single-branch reconstruction loss is ~0, so mask-overlap gains are not evidence of cross-modal learning.
- Code change: s8pre.py now loads `joint` for pre_seed > 0 from runs/pre (trained by exp_pretrain) instead of v7's folder; seed 0 is unchanged. MANIFEST.sha256 no longer matches s8pre.py.
- p1, p2, p3 contain the same molecules. Nothing here compares with the frozen test or the older checkpoints; those numbers use a different protocol.

## Frozen-test descriptive evaluation (2026-12-30, final_test.py, one shot, owner-approved)
Networks retrained on all train rows (seeds 0-2 averaged); full table with intervals in runs/final/FINAL_TEST.md.
| | hERG test | Tox21 macro test |
|---|---|---|
| RF (same as checkpoint-eval) | 0.884 | 0.780 |
| ChemBERTa-v1 / MolFormer-full | 0.837 / 0.857 | 0.759 / 0.736 |
| v3 best SMILESGNN (Z1_sg_d01) / original | 0.813 / 0.762 | 0.744 / 0.711 |
| v8 v7-joint control (dist_C_hard / ft_joint_TRcnn) | 0.873 | 0.774 |
| v8 dist_C_ens (hERG) | 0.870 | |
| v8 ft_joint_half (P1d / TRcnn) | 0.868 | 0.769 |
| v8 ft_joint_comp_TRcnn | | 0.769 |
| RF + v7-joint control | 0.890 | 0.788 |
The p2/p3 gains of dist_C_ens, joint_half and joint_comp over the v7-joint control did NOT reappear on the frozen test
(all within noise or slightly below). The v7-joint recipe itself is the best SMILESGNN; no network alone beats RF.

## KD8 + GP2 / C8 + GP2 on the frozen hERG test (2026-12-30, final_test_gp2.py, one shot) and v9 G3
hERG test AUROC: GP2 alone 0.888, C8 + GP2 0.889, KD8 + GP2 0.886, RF 0.884, RF + C8 0.890, C8 0.873, KD8 0.870 (table with CIs in runs/final/FINAL_TEST_GP2.md).
v9 G3 (p2 CV): M+E - M = +0.0007 hERG, +0.0017 Tox21; M+E+C - M+E = +0.0022 / -0.0043. All inside noise.

## Tox21 GP2 and ClinTox on the frozen splits (2026-12-30, one shot each; runs/final/FINAL_TEST_GP2_TOX21.md, FINAL_TEST_CLINTOX.md)
Tox21 macro AUROC test: GP2 (independent tasks) 0.761, RF 0.780, TRcnn 0.774, TRcnn + GP2 0.780 (rank mean); GP2 adds +0.006 to +0.009 to the networks, CIs include 0.
ClinTox paper split (148 test, 10 positives), models retrained on clintox_paper_train: raw->raw AUROC 0.82-0.94 (P1b_joint 0.939, RF 0.891, P1d_joint 0.868, GP2 0.851),
but 0.62-0.67 after standardising test strings (raw->std) and 0.64-0.72 when also trained on standardised strings. Every family collapses: the split's labels are confounded with string format.

## Tox21 multi-task follow-up (2026-12-30; exp_prior.py, gp2_icm.py, final_test_gp2_icm.py)
Output prior (TRcnn, rho 10/100, 3 seeds, p2 CV): Omega vs I -0.0026 / -0.0006, Omega vs permuted -0.0005 / -0.0016, all CIs include 0 -> null.
GP2 ICM vs independent tasks (same kernel, weights, mask), CV: +0.0069 (p2) / +0.0054 (p3), 3/3 folds; but mixing with comp does not beat comp alone in CV (-0.0064 / -0.0096 rank mix).
Frozen test: GP2-ST 0.768, GP2-ICM 0.771 (diff +0.003, CI includes 0), comp 0.769, comp + GP2-ICM 0.784 (+0.016 over comp, CI [+0.004, +0.028]) vs RF 0.780. Test and CV disagree on the mix.

## Rankings (2026-12-30): runs/final/RANKINGS.md and ranking_{herg,tox21,clintox_paper,clintox_toxpred}.csv (rank_models.py)
Also: coregionalised output layer inside TRcnn (exp_prior.py --icm-head, p2): Omega vs permuted Omega -0.0013, vs ft_joint_TRcnn +0.0013, CIs include 0 -> null.
ClinTox Tox_pred split: indices in its split json refer to a 1459-molecule deduplicated canonical list (not the 1478-row file); 6 GIN checkpoints re-scored here reproduce its recorded AUROCs exactly,
and fall to 0.54-0.67 on standardised strings.

## ClinTox 5-fold CV and final leaderboard (2026-12-30; exp_clintox_cv.py, make_leaderboard.py -> runs/final/LEADERBOARD.md, FINAL_CLINTOX_CV.md)
cts5 strings are already standardised (341/341 unchanged by standardise; the paper-split test strings: 0/148), so cts5 CV (59 positives) is the format-clean ClinTox benchmark.
Mean AUROC: P1d_joint_comp + augmentation 0.780, RF + GP2 0.758, RF 0.750, GP2 0.747, P1d_joint 0.710. Augmentation helps joint_comp/joint_half, not joint.

## Production checkpoints on ClinTox (2026-12-30; clintox_production_embed.py, clintox_production_eval.py -> runs/final/FINAL_CLINTOX_PRODUCTION.md, clintox_production_scores.csv)
No production model has a ClinTox head. Zero-shot (mean of the 12 Tox21 probabilities) and frozen-embedding probes (logistic regression, C=0.1) on the five versions.
Probes: paper raw 0.96-0.996 (PubChem 0.996: frozen embeddings read the string format), paper standardised <= 0.70, Tox_pred raw <= 0.913, Tox_pred standardised ens3 0.863, cts5 CV <= 0.728.
Zero-shot: 0.50-0.58 on the paper split, 0.77 (ens3) on Tox_pred raw, 0.66 on cts5. On cts5 every production probe is at or below RF (0.750), RF + GP2 (0.758) and joint_comp + augmentation (0.780).
