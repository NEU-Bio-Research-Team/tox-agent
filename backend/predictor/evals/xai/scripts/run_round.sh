#!/usr/bin/env bash
# One development round on the validation molecules, both endpoints, sharded.
#   run_round.sh NAME METHODS [extra args for `run`]
# Writes $RES/NAME-herg.rows.jsonl and $RES/NAME-tox21.rows.jsonl and prints the summaries.
# Always uses --stable-draws --second-d (the random-token draws then depend only on the molecule, and D_mask is added).
# Env: N_HERG (250) N_TOX (200) TASKS (NR-AR,SR-MMP,NR-AhR; use "$TOX21_ALL" for all twelve) MODEL_ID (default model)
# Same molecules as rounds 1 and 2 only with the default N_HERG and N_TOX (a larger hERG sample is a different draw).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
NAME=$1; METHODS=$2; shift 2
start_log "$NAME"
cd "$PRED"
EXTRA=(--stable-draws --second-d "$@")
[ -n "${MODEL_ID:-}" ] && EXTRA+=(--model-id "$MODEL_ID")
echo "round $NAME: methods $METHODS"
run_sharded herg "$SPL/herg_val.csv" "${N_HERG:-250}" "$RES/$NAME-herg.rows.jsonl" "$METHODS" "${EXTRA[@]}"
run_sharded tox21 "$SPL/tox21_val.csv" "${N_TOX:-200}" "$RES/$NAME-tox21.rows.jsonl" "$METHODS" --tasks "$TOX21_DEV" "${EXTRA[@]}"
