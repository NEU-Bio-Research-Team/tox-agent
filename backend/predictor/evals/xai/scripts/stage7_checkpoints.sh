#!/usr/bin/env bash
# Stage 7: the other two registered checkpoints get the frozen method, a development run and the sanity gate.
# Nothing is carried over from the first checkpoint by assumption. A checkpoint where the method is no better than
# gxi, or fails the gate, is skipped (the owner's instruction: "whichever is missing, skip it").
#   stage7_checkpoints.sh METHOD
set -euo pipefail
HERE="$(dirname "${BASH_SOURCE[0]}")"
METHOD=${1:?usage: stage7_checkpoints.sh METHOD}
for M in herg-tox21-chemberta-quick-v1 herg-tox21-pubchem-v1; do
  MODEL_ID="$M" "$HERE/run_round.sh" "ckpt-$M" "gxi,$METHOD,ig128,occ_mask,random"
  MODEL_ID="$M" SANITY_TAG="ckpt-$M" "$HERE/stage4_sanity.sh" "gxi,ig128,$METHOD,occ_mask"
done
