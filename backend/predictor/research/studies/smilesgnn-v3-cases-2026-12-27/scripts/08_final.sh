#!/usr/bin/env bash
# Locked candidates on FRESH seeds 10-14. Fill CASES with the cases chosen from validation scores in advance.
# Optionally add an untouched external hERG set:  export EXT_HERG="--ext_csv /path/external_herg.csv --ext_col 0"   (csv columns: smiles,y)
. "$(dirname "$0")/lib.sh"
CASES=${CASES:-e,A_n,F_be}     # <- edit
run_three final "$CASES" 10,11,12,13,14
summarize final e
