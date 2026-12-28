#!/usr/bin/env bash
# Stage 2: round 3. Every candidate of every scenario in RUNBOOK.md section 5, in one run, so no choice has to be
# made before it starts. The list is fixed (registered 2026-12-28) and must not be edited once the run has started.
# About 70 to 80 minutes on the laptop; much less with JOBS=8 on a larger machine.
set -euo pipefail
HERE="$(dirname "${BASH_SOURCE[0]}")"
UNION=gxi,ig128,occ_mask,occ_attn,random,occ_avg,occ_span2,occ_span3,occ_span,occ_all,occ_ig,eg256,eg512,eg_perm256,occ_eg256,kshap512,kshap1024
exec "$HERE/run_round.sh" dev-round3 "$UNION"
