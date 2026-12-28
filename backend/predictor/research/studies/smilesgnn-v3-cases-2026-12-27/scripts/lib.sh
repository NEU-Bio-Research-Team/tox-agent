#!/usr/bin/env bash
# Shared helper. Source it:  . "$(dirname "$0")/lib.sh"
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p results/logs
SEEDS_DEFAULT=0,1,2
QUIET='Warning\|warn'

# run_three <prefix> <comma separated cases> [seeds]   (EXT_HERG='--ext_csv f.csv --ext_col 0' adds an external hERG check)
#   hERG -> stage <prefix>_herg, Tox21 -> <prefix>_tox21, ClinTox CTS5 -> <prefix>_cts5_f0 .. f4
run_three() {
  local prefix=$1 cases=$2 seeds=${3:-$SEEDS_DEFAULT}
  python run.py --stage ${prefix}_herg  --datasets herg  --cases "$cases" --seeds "$seeds" ${EXT_HERG:-} 2>&1 | grep -v "$QUIET" | tee -a results/logs/${prefix}.log
  python run.py --stage ${prefix}_tox21 --datasets tox21 --cases "$cases" --seeds "$seeds" 2>&1 | grep -v "$QUIET" | tee -a results/logs/${prefix}.log
  for f in 0 1 2 3 4; do
    python run.py --stage ${prefix}_cts5_f$f --datasets clintox --clintox_fold $f --cases "$cases" --seeds "$seeds" 2>&1 | grep -v "$QUIET" | tee -a results/logs/${prefix}.log
  done
}

# summarize <prefix> [reference case]
summarize() {
  local prefix=$1 ref=${2:-e}
  python -m sgnn3.analyze single ${prefix}_herg ${prefix}_tox21 --ref $ref
  python -m sgnn3.analyze cts5 ${prefix}_cts5 --ref $ref
}
