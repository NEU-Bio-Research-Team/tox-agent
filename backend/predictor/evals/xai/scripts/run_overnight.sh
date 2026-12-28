#!/usr/bin/env bash
# The unattended chain: stage 1 (finish round 2), read it, stage 2 (round 3, every candidate), read it, stage 4 (sanity).
# It stops there. Choosing and freezing a method is a reading step (RUNBOOK.md section 6), not an automatic one.
#   nohup scripts/run_overnight.sh > overnight.out 2>&1 &
set -euo pipefail
HERE="$(dirname "${BASH_SOURCE[0]}")"
"$HERE/stage0_check.sh"
"$HERE/stage1_finish_round2_tox21.sh"
"$HERE/stage1b_read_round2.sh"
"$HERE/stage2_round3_union.sh"
"$HERE/stage2b_read_round3.sh"
"$HERE/stage4_sanity.sh"
echo "OVERNIGHT CHAIN DONE: now read RUNBOOK.md section 6"
