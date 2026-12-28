# The 2026-12-29 handoff: what is here and what is not

Provenance, results and their status are in
[`docs/results/smilesgnn-v7-rescue-and-master-ranking-2026-12-29.md`](../../../../../docs/results/smilesgnn-v7-rescue-and-master-ranking-2026-12-29.md).
This note says only how the files are laid out.

| Here | What it is |
|---|---|
| `README.original.md` | the package's own README, unedited. Its "unpack at the workspace root" instruction describes the server's layout, not this repository's |
| `MANIFEST.sha256` | SHA-256 of all 420 files of the package, including the ones kept out of Git. `sha256sum -c` it from the package's root in the research store |
| `left_out_of_git.json` | every file kept out of Git: `path` (inside the package or the working tree), `bytes`, `sha256`, `why_not_in_git`, and `store_path` (where the file is). Checked by `backend/predictor/tests/unit/test_smilesgnn_handoff_numbers.py` |

The code and small tables are the sibling directories `../smilesgnn-v6/`, `../smilesgnn-v7/` and `../master-discrimination-2026-12-29/`.

What Git keeps: `.py`, `.sh`, `.md`, `.json`, `.csv`, `.log`, `.svg` up to 1 MB. What stays in the research store: per-fold and per-run predictions (`.npz`, `.npy`), the pre-training checkpoint (`last.pt`), the ZINC corpus (`.smi`), the ranking workbook (`.xlsx`, a rendering of the CSV tables), one table over 1 MB (`checkpoint_runs.csv`), the small JSON files under `smilesgnn-v7/data/` (the repository ignores `data/`), and the conversation transcript.

## Limits you will meet

- `master-discrimination-2026-12-29/build_data.py` finds its sources by `ROOT = parent directory` (`smilesgnn-v6`, `smilesgnn-v7`, `v3-cases-run`, `checkpoint-eval-2026-12-28`, `checkpoint-inventory-run`, `explainer-run`). Those layouts exist on the training server and in the research store, not in Git, so **the master table cannot be rebuilt from a Git checkout alone**.
- `smilesgnn-v7/run.sh` calls the Python of `../v3-cases-run/smilesgnn-v3-cases/.venv`, which is not in Git either.
- `smilesgnn-v7/runs/rescue_cv_2026-12-29/codex_tmp_scripts/` are verbatim copies of scripts that lived under `/tmp` on the server. They were not run again on another machine and may need their `/tmp/...` and `.venv` paths changed.
