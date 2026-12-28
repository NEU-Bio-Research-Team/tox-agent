# SMILESGNN v3 experiment bundle (for the RTX 3090 machine)

Self-contained: frozen splits (CSV), the four legacy modules it needs (`vendor/`), the Hu pretrained GIN checkpoint, the
case registry, runners, baselines, analysis and staged scripts. No TDC, DeepChem or access to the original repository is
needed. Written 2026-12-27 from the laptop study; read in this order: `CASES.md` (what is tested and why), `PROTOCOL.md`
(how results must be judged), this file (how to run), `evidence/` (what has been measured so far).

## 1. Setup
```bash
python -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124     # pick the wheel that matches the 3090's CUDA
pip install torch_geometric rdkit scikit-learn pandas numpy transformers
bash scripts/00_smoke.sh          # ~5 min: split row counts, 8 cases for 1 epoch, dead-parameter check
```
`DEAD=[...]` in the smoke output means a parameter received no gradient; stop and report it (that check is what exposed
v1's degenerate fusion). Tested versions are in `requirements.txt`.

## 2. Stages (each script writes `results/<stage>.jsonl`, probabilities to `results/preds/`, logs to `results/logs/`)
| # | Script | Cases | Needs | Laptop (RTX 3050) cost, 3 seeds |
|---|---|---|---|---|
| 0 | `00_smoke.sh` | check | | 5 min |
| 1 | `01_baselines.sh` | RF, ExtraTrees, LR, Tanimoto-SVM, 5-NN, tuned RF and SVM, train-only and train+val | CPU cores (`NJOBS`) | 1 to 2 h CPU |
| 2 | `02_diagnostics.sh` | Z: encoder dropout, schedule + EMA | | about 2 h |
| 3 | `03_cases_AFD.sh` | A count-aware graph, F fingerprint+descriptor bank, D auxiliary/anchor | | about 3 h |
| 4 | `04_pretrained_exploratory.sh` | B released Hu GIN, E frozen embedding head, H ChemBERTa view. **overlap-unknown** | internet (HF) | about 3 h |
| 5 | `05_clean_pretraining.sh` | G ECFP-distilled pretraining on a decontaminated corpus, then fine-tune | internet (ZINC250k, 22 MB) | pretrain: 20 epochs of ~200k molecules, hours; fine-tune about 1 h |
| 6 | `06_joint.sh` | J joint training + PCGrad + guarded single-dataset control | | about 3 h |
| 7 | `07_blends.sh` | C offline blends | stages 3, 4 results | minutes |
| 8 | `08_final.sh` | locked candidates, fresh seeds 10-14, optional external set | decision from validation | depends |

The cost column is **extrapolated from the laptop** (hERG run: `e` 20 s, `s` 40 s, `g` 100 s, `base` 135 s; Tox21 similar;
one CTS5 fold run 3 to 20 s). Nothing was measured on a 3090; expect a large part of it to be CPU-bound (graph collation), so
running two or three stages as separate processes in parallel is reasonable if the host has the RAM (each process holds one
dataset's tensors: about 1 to 3 GB for hERG, more with the bank view and the joint runs). Sequential is the default.

Typical single run:
```bash
python run.py --stage z_herg --datasets herg --cases e,base,Z1_s_d01 --seeds 0,1,2
python run.py --stage a_cts5_f0 --datasets clintox --clintox_fold 0 --cases e,A_n,A_m --seeds 0,1,2
python run.py --stage j_f0 --datasets herg,tox21,clintox --clintox_fold 0 --cases e,J_e_pcgrad --seeds 0,1,2
python -m sgnn3.analyze single z_herg z_tox21 --ref e          # mean ± sd over seeds, paired difference to e
python -m sgnn3.analyze cts5 z_cts5 --ref e                    # pooled out-of-fold AUROC, per-fold mean, paired bootstrap
```
List every case: `python -c "from sgnn3.cases import CASES; print(*CASES, sep=chr(10))"`.

## 3. What each result line contains
`results/<stage>.jsonl`: config, seed, test score per dataset (hERG AUROC, Tox21 macro AUROC over 12 tasks, ClinTox AUROC),
validation scores, best epoch, parameter count, `dead` (list of parameters without gradient on the first batch; must be
empty), `curve` (training loss and validation score per epoch: needed for the under-training diagnosis), guard counts.
`results/preds/<stage>/<case>_s<seed>.npz` has validation and test probabilities for blending and bootstrap.

## 4. Things that will bite
* CTS5 test folds hold 9 to 14 positives: use the pooled number, never a single fold.
* Gaps to the forest must use the train-only forest (stage 1) when comparing with a model trained on train only.
* `--ext_csv` removes external molecules whose standardised parent appears anywhere in train/val/test; check the log line.
* The released Hu weights and ChemBERTa have unaudited pretraining corpora (stage 4): label results `overlap-unknown`.
* Descriptor and bank features are computed once per molecule on the CPU (the first run of a bank case is slow).
* If a case name is missing (`G_*` before stage 5, `H_*` before `embed_ext`), the runner stops with a clear file-not-found.

## 5. Sending results back
Zip `results/*.jsonl`, `results/baselines.json`, `results/logs/`, `ckpt/*.report.json` (not the `.npz` unless asked) and the
output of `pip freeze`. Please also note the GPU, driver, and wall-clock per stage.

## 6. Layout
```
CASES.md PROTOCOL.md README.md requirements.txt run.py
sgnn3/   core.py (data, features, model, training)  cases.py  baselines.py  analyze.py  blend.py
         shrink_clintox.py  embed_ext.py  pretrain_ecfp.py
vendor/  graph_data.py featurization.py smiles_tokenizer.py graph_models_hybrid.py pretrained_gnn.py  (copied from the repository)
data/    splits/*.csv (frozen splits)   pretrained_gnns/supervised_masking.pth (Hu et al.)
scripts/ 00_smoke.sh ... 08_final.sh lib.sh        evidence/ laptop study and the independent review
```
