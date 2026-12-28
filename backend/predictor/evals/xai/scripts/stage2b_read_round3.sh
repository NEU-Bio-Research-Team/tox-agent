#!/usr/bin/env bash
# Read round 3. Everything is in one stable-draws file per endpoint, so D is paired inside it.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"; start_log stage2b
cd "$PRED"
for T in herg tox21:NR-AR tox21:SR-MMP tox21:NR-AhR; do
  EP=${T%%:*}; F="$RES/dev-round3-$EP.rows.jsonl"
  python "$XAI/read_rounds.py" --target "$T" --rows "$F" \
    --pairs eg256:ig128 eg512:ig128 eg_perm256:ig128 eg512:eg256 occ_avg:occ_mask occ_span:occ_avg occ_all:occ_avg \
            occ_ig:occ_avg occ_eg256:occ_avg occ_eg256:occ_ig kshap1024:kshap512 kshap512:occ_mask occ_span2:occ_mask
done
