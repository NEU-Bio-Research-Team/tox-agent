#!/usr/bin/env bash
# Stage 4: the sanity gate. Re-initialise the head (and, in the second scope, the whole network) and check the
# attribution stops agreeing with the real model's behaviour. Development-level: validation molecules.
#   stage4_sanity.sh [METHODS]     default: the round-3 leaders and references
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"; start_log stage4
cd "$PRED"
METHODS=${1:-gxi,ig128,eg256,occ_mask,occ_avg,occ_span,occ_all,occ_ig,occ_eg256,kshap512}
EXTRA=(); [ -n "${MODEL_ID:-}" ] && EXTRA+=(--model-id "$MODEL_ID")
TAG=${SANITY_TAG:-dev}
$NICE python "$ES" sanity --endpoint herg --split-csv "$SPL/herg_val.csv" --n "${SANITY_N:-100}" --methods "$METHODS" \
  --scopes head,all --threads "$((JOBS * THREADS))" "${EXTRA[@]}" --out "$RES/sanity-$TAG-herg.jsonl"
python "$ES" sanity-summarise --rows "$RES/sanity-$TAG-herg.jsonl"
$NICE python "$ES" sanity --endpoint tox21 --tasks SR-MMP --split-csv "$SPL/tox21_val.csv" --n "${SANITY_N:-100}" --methods "$METHODS" \
  --scopes head,all --threads "$((JOBS * THREADS))" "${EXTRA[@]}" --out "$RES/sanity-$TAG-tox21.jsonl"
python "$ES" sanity-summarise --rows "$RES/sanity-$TAG-tox21.jsonl"
