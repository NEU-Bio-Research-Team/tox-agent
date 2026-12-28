#!/usr/bin/env bash
# Case C: late blends of independently trained cases. Edit the pairs after looking at validation results.
. "$(dirname "$0")/lib.sh"
blend() { python -m sgnn3.blend --stage "$1" --folds "$2" --a "$3" --b "$4" --dataset "$5" --seeds 0,1,2 2>&1 | grep -v "$QUIET"; }
blend afd_herg  ""        e A_n  herg
blend afd_tox21 ""        e A_n  tox21
blend 'afd_cts5_f{f}' 0,1,2,3,4 e A_n clintox
