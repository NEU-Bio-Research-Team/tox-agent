# SMILESGNN v8: the experiments proposed after the v7 rescue review

Training and evaluation code for the RTX 3090, built from the Perplexity review of 2026-12-29 (task `df825eaf`,
"SMILESGNN v7: verification and proposed experiments") after checking it against the v6/v7 code and the saved
predictions. **Nothing here has been run on real training at scale.** It was tested on a laptop: 17 unit tests on CPU,
a tiny end-to-end smoke run of every driver, and one real fit per dataset on a 6 GB RTX 3050 for timing.

## Install

Unzip **in the workspace root**, so `smilesgnn-v8/` sits next to `smilesgnn-v6/`, `smilesgnn-v7/` and
`v3-cases-run/` (on the server: `/home/mluser/BRT-FDA/MinhQuang/smilesgnn/`). v8 imports v6 and v7 and edits neither:
the v7 `joint` checkpoint is only valid while their code is unchanged, and `check` enforces that.

```bash
cd /home/mluser/BRT-FDA/MinhQuang/smilesgnn
unzip smilesgnn-v8-2026-12-29.zip
cd smilesgnn-v8 && sha256sum -c MANIFEST.sha256
bash run.sh check        # unit tests, preflight, reproduces the reviewed p2 numbers; trains nothing
bash run.sh smoke        # tiny end-to-end run of every driver, results are meaningless
```

`run.sh` uses `../v3-cases-run/smilesgnn-v3-cases/.venv/bin/python` like v7's `run.sh` (override with `PY=`). Python must
be 3.11 or newer (v7 uses `hashlib.file_digest`). If `check` fails, read the `[FAIL]` line; do not start a training stage.

## What each stage answers

| Stage | Experiment | Question | Arms (file stem in `runs/<part>/pred/`) |
|---|---|---|---|
| `schedule` | E1 | The recipes train 8 or 16 epochs under `CosineAnnealingLR(T_max=32)`, so the rate never finishes decaying. How much of the 8 to 16 epoch gain (+0.0108 on hERG P1d) is the longer decay rather than the extra epochs? | `sched_<model>_e<E>_T<T>`, E in 8/16/32, T = 32 or E |
| `distill` | E2 | Can one SMILESGNN keep part of the RF + neural ensemble gain without calling the RF at inference? Cross-fitted teachers (RF, atom-only net), soft labels only from teachers that never saw the row. | `dist_{A,C}_{hard,rf,ens}`, `RF` |
| `pretrain` then `masking` | E3 | Does hiding different atoms in the graph and SMILES branches (overlap 0.5 or 0) beat v7's identical masks? Also completes v7's missing `comparisons` with the rescue recipes (random, graph, sequence, independent vs joint). | `ft_<init>_<model>`, init in random, graph, sequence, independent, joint, joint_half, joint_comp |
| `analyze` | - | Tables, paired scaffold-bootstrap intervals, per-seed deltas | `runs/<part>/report/*.md` |

Models: hERG `P1b` (A, atom-only control) and `P1d` (C, context); Tox21 `TRatoms` (A) and `TRcnn` (C), the rescue
session's task-readout heads, copied verbatim. hERG uses plain BCE and 16 epochs, Tox21 the balanced loss and 8 epochs, as in the rescue.

Order that makes sense: `check`, `smoke`, then `schedule` (cheap, and it decides whether later stages use `TMAX=epochs`),
`distill`, `pretrain`, `masking`, `analyze`, `pack`. The 3090 can hold two of these at once if you want them in parallel.
Every stage resumes: run the same command again after an interruption (finished fits are skipped, writes are atomic). Fine-tuning predictions
store the sha256 of the pretraining checkpoint they started from, and resuming against a different checkpoint stops instead of skipping.

```bash
bash run.sh schedule                 # E1 on partition p2
bash run.sh distill                  # E2 with the rescue schedule (arms dist_*)
bash run.sh pretrain && bash run.sh masking
bash run.sh analyze                  # reads the arms made without TMAX=epochs
bash run.sh pack                     # zip in ../smilesgnn-v8-results-p2-<time>.zip
# If E1 favours the full cosine decay, repeat E2/E3 with TMAX=epochs (arms get the suffix _Tep) and read them with
#   TMAX=epochs bash run.sh distill ; TMAX=epochs bash run.sh masking ; TMAX=epochs bash run.sh analyze
# Use the same PART and TMAX for a stage and for the analyze that reads it.
```

Rough cost, from one real fit on a RTX 3050 laptop (hERG P1d 16 epochs 53 s, Tox21 TRcnn 8 epochs 15 s; the 3090 should be
faster, by how much is unmeasured): E1 about 285 fits, E2 about 250 fits plus 25+15 forest fits, E3 about 340 fits plus
5 pretraining runs, plus 2 optional ablations (v7's joint run took 8 minutes). Expect a few hours in total on the 3090, not days.

## Partitions and the confirmation step

`PART=p2` (default) is the second scaffold assignment the rescue session used; the rescue recipes were already chosen
on p1 and checked on p2. `PART=p3` is a third assignment frozen in `inputs/` and meant for **one** confirmation run of a
configuration you wrote down after screening on p2. All three partitions contain the same molecules, so p3 is a repeated look,
not independent data. The frozen hERG test, the external hERG set and the Tox21 test were already used for ranking
in v3 to v7 and are not touched here. See `PROTOCOL.md` for the primary contrasts and the rules written down before any result exists.

## What was and was not adopted from the review

Checked against the code and recomputed from saved predictions before building (`report.py reproduce` redoes it, including
both bootstrap intervals): hERG RF 0.8375 and RF + C 0.8517, Tox21 RF 0.7455 and RF + C 0.7815, Tox21 Brier 0.0779 to 0.0573 with the
pos_weight odds correction, `T_max=32` against 8 and 16 epochs, identical masks in `network.py`, `run.sh comparisons` running P1d only
with the 8-epoch plain recipe. All matched.

Built: E1 (item P1), E2 (P2), E3 (P3 plus the missing comparisons), and the analysis tooling (P0 ensembles and the Tox21
calibration are analysis only: spec syntax `RF+orig_C`, `fix:orig_C`). Not built: descriptor-guided pretraining (v6 already pretrained on
ECFP, atom-pair and 214 descriptors, so it needs a design that changes one factor, which is an owner decision) and abstention
(no training needed; evaluate on retained fractions after one of these succeeds).

## Known limits, in plain terms

- Retraining noise is large next to the effects being sought: on hERG fold 0, three seeds of the same P1d recipe spread over 0.805 to 0.821. The
  bootstrap interval resamples fixed predictions and does not contain that noise. `report.py` therefore also prints the contrast
  per seed (`seed_deltas`, `seeds_pos`). For E1 consider `SEEDS="0 1 2 3 4"`.
- E3 uses one pretraining seed per mode (as v7 did). A mask-overlap effect of a few thousandths is not separable from pretraining-seed noise;
  repeat the winner with `exp_pretrain.py --seed 1 --modes <mode> --resume` and `exp_finetune.py --pre-seed 1 --inits <mode>` (arms are then named `ft_<mode>P1_<model>`) before believing it.
- With masks that differ between branches, the fused reconstruction head can copy a target from the branch that sees it.
  The report prints the reconstruction loss split by region (`env_both`, `env_graph_only`, `env_seq_only`); read it before trusting an overlap result.
- Tox21 inner folds are uneven because a few scaffold groups are huge (one inner fold holds about 44% of the rows), so some
  teachers see only 56% of the outer-train rows.
- All numbers are internal scaffold CV on the train molecules. Nothing here is a test or external result.

## Files

`run.sh` launcher. `check.py` preflight. `test_v8.py` unit tests (recipe equals the rescue `pilot.fit` bit for bit; at overlap 1 the masking class equals v7's loss; the
bootstrap equals sklearn AUROC with unit weights). `exp_schedule.py`, `exp_distill.py`, `exp_pretrain.py`, `exp_finetune.py` the
drivers. `report.py` the analysis (runs without v6/v7, from `inputs/analysis_meta.npz`). `s8*.py` shared modules. `inputs/` frozen
partitions, the rescue session's p2 predictions (RF, atoms, CNN), the hashes of the v6/v7 files this was built against, and the reviewed reference numbers.
`make_expected.py` and `make_meta.py` regenerate the last two at build time. Results land in `runs/<partition>/{pred,teachers,report}` and `runs/pre/`.
