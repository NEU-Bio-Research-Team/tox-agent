#!/usr/bin/env bash
# Cases A (count-aware graph), F (fingerprint + descriptor bank), D (auxiliary losses / view dropout / anchored gate).
. "$(dirname "$0")/lib.sh"
run_three afd "e,A_n,A_m,A_ne,A_me,F_b,F_be,F_bne,D_sge_aux,D_sge_anchor,D_ne_anchor"
summarize afd e
