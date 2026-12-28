#!/usr/bin/env bash
# Stage 5: confirmation of ONE frozen method on test molecules that were in no earlier sample.
#   stage5_confirm.sh METHOD
# The confirmation set is touched once per frozen method: this script refuses to run if the output exists.
# hERG: 1000 of the 1467 untouched molecules (the same size as the earlier confirmation; the rest is a reserve for a
# second candidate: rebuild the pool afterwards with make_confirm_pool.py). Tox21: all twelve tasks on all 256.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
METHOD=${1:?usage: stage5_confirm.sh METHOD}
start_log "confirm-$METHOD"
cd "$PRED"
OUT_H="$RES/confirm-$METHOD-herg.rows.jsonl"; OUT_T="$RES/confirm-$METHOD-tox21.rows.jsonl"
for f in "$OUT_H" "$OUT_T"; do
  [ -e "$f" ] && { echo "REFUSING: $f exists. The confirmation set is used once per frozen method." >&2; exit 1; }
done
METHODS="gxi,$METHOD,ig128,occ_mask,random"
EXTRA=(--stable-draws --second-d); [ -n "${MODEL_ID:-}" ] && EXTRA+=(--model-id "$MODEL_ID")
NH=$(( $(wc -l < "$RES/confirm-pool-herg.csv") - 1 )); NT=$(( $(wc -l < "$RES/confirm-pool-tox21.csv") - 1 ))
# CONFIRM_N_HERG / CONFIRM_N_TOX exist only to test this script on a scratch copy. Never set them for a real confirmation.
[ "$NH" -gt 1000 ] && NH=1000
NH=${CONFIRM_N_HERG:-$NH}; NT=${CONFIRM_N_TOX:-$NT}
run_sharded herg "$RES/confirm-pool-herg.csv" "$NH" "$OUT_H" "$METHODS" "${EXTRA[@]}"
run_sharded tox21 "$RES/confirm-pool-tox21.csv" "$NT" "$OUT_T" "$METHODS" --tasks "$TOX21_ALL" "${EXTRA[@]}"
