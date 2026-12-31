# LOCK: configurations frozen before any p3 result exists (2026-12-30)

Authorised by the project owner on 2026-12-30 ("lam tiep nhung thu can lam de chot ket qua"). Selected on p2 by the PROTOCOL.md candidate rule.
Run once each with PART=p3, seeds 0 1 2, TMAX=fixed32 (E1 null), same recipes as p2. No parameter below may change after seeing p3.

| Id | Candidate | p2 evidence | p3 run | Primary contrast on p3 | Supported if (PROTOCOL rule, p3 only) |
|---|---|---|---|---|---|
| L1 | E2, hERG, model C (P1d), lambda 0.5, `ens` soft labels | +0.0069, 4/5 folds, 3/3 seeds, CI above 0 | `PART=p3 bash run.sh distill` | `dist_C_ens - dist_C_hard` (hERG) | >= +0.005, >= 4/5 folds, every seed positive, bootstrap CI excludes 0 |
| L2 | E3, Tox21, TRcnn, init `joint_half` (pretrain seed 0) | +0.0094 over `joint`, 3/3 folds, 3/3 seeds | `PART=p3 bash run.sh masking` (inits random joint joint_half joint_comp graph sequence independent) | `ft_joint_half_TRcnn - ft_joint_TRcnn` | >= +0.005, >= 2/3 folds, every seed positive, CI excludes 0 |
| L3 | E3, Tox21, TRcnn, init `joint_comp` (pretrain seed 0) | +0.0098 over `joint`, 3/3 folds, 3/3 seeds | same run as L2 | `ft_joint_comp_TRcnn - ft_joint_TRcnn` | same as L2 |

Not locked (did not meet the rule on p2): E2 on Tox21 (+0.0037), E3 on hERG, E1 (null).
Secondary, reported but not part of the claim: TRatoms and the A-arm contrasts, `RF+student` ensembles.

Robustness check, run on p2 before reading p3 and fixed here: pretraining seed 1 for `joint`, `joint_half`, `joint_comp`
(`exp_pretrain.py --seed 1`, `exp_finetune.py --pre-seed 1 --inits joint joint_half joint_comp`, PART=p2). L2 and L3 are only called
robust if the seed-1 contrast on Tox21 TRcnn is also positive. Known caveat: single-branch reconstruction loss is near zero
(env_graph_only, env_seq_only < 0.002), so an overlap gain is not evidence of cross-modal learning.
