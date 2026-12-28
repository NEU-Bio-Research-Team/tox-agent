#!/usr/bin/env bash
# Read round 2 against round 1, molecule by molecule, with the circular columns blanked out.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"; start_log stage1b
cd "$PRED"
for T in herg tox21:NR-AR tox21:SR-MMP tox21:NR-AhR; do
  EP=${T%%:*}; F1="$RES/dev-round1-$EP.rows.jsonl"; F2="$RES/dev-round2-$EP.rows.jsonl"
  python "$XAI/read_rounds.py" --target "$T" --rows "$F1" "$F2" \
    --pairs eg64:ig32 eg128:ig32 eg256:ig32 eg_perm64:ig32 eg256:eg64 occ_avg:occ_mask occ_eg:occ_mask occ_eg:occ_avg occ_egperm:occ_eg
done
