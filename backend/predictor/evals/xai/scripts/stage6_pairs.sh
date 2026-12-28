#!/usr/bin/env bash
# Stage 6: matched molecular pairs with opposite labels (the chemistry check), for the FROZEN method only.
# Using it to pick between candidates would turn it into development data.
#   stage6_pairs.sh METHOD
# hERG: stratum "heldout" (neither molecule in training). Tox21: almost no held-out pairs exist, so the stratum
# is "any" (trained molecules), which must be said wherever the numbers are quoted.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
METHOD=${1:?usage: stage6_pairs.sh METHOD}
start_log "pairs-$METHOD"
cd "$PRED"
METHODS="gxi,ig128,$METHOD,random"
EXTRA=(); [ -n "${MODEL_ID:-}" ] && EXTRA+=(--model-id "$MODEL_ID")
$NICE python "$ES" pairs --endpoint herg --splits-dir "$SPL" --stratum heldout --n-pairs "${N_PAIRS:-300}" --methods "$METHODS" \
  --threads "$((JOBS * THREADS))" "${EXTRA[@]}" --out "$RES/pairs-$METHOD-herg.jsonl"
python "$ES" pairs-summarise --rows "$RES/pairs-$METHOD-herg.jsonl"
for TASK in NR-AR SR-MMP NR-AhR; do
  $NICE python "$ES" pairs --endpoint tox21 --task "$TASK" --splits-dir "$SPL" --stratum any --n-pairs "${N_PAIRS:-300}" \
    --methods "$METHODS" --threads "$((JOBS * THREADS))" "${EXTRA[@]}" --out "$RES/pairs-$METHOD-tox21-$TASK.jsonl"
  python "$ES" pairs-summarise --rows "$RES/pairs-$METHOD-tox21-$TASK.jsonl"
done
