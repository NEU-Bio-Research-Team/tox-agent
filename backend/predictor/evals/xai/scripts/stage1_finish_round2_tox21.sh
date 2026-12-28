#!/usr/bin/env bash
# Stage 1: finish the Tox21 half of round 2, which a shutdown interrupted at 45 of 200 molecules.
# One process, and NOT --stable-draws: the 135 rows already in the file were made in the old mode and the
# file must stay in one mode. The run skips finished (molecule, task) pairs. About 12 minutes on the laptop.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"; start_log stage1
cd "$PRED"
OUT="$RES/dev-round2-tox21.rows.jsonl"
$NICE python "$ES" run --endpoint tox21 --tasks NR-AR,SR-MMP,NR-AhR --split-csv "$SPL/tox21_val.csv" --n 200 \
  --methods gxi,eg64,occ_mask,random,eg128,eg256,eg_perm64,occ_avg,occ_eg,occ_egperm \
  --threads "$((JOBS * THREADS))" --out "$OUT"
python "$ES" summarise --rows "$OUT"
