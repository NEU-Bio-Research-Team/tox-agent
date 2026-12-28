#!/usr/bin/env bash
# Fair non-neural yardsticks on the same splits: train-only and train+val, plus validation-tuned forest and Tanimoto-SVM.
. "$(dirname "$0")/lib.sh"
python -m sgnn3.baselines --datasets herg,tox21,cts5 --n_jobs ${NJOBS:-8} --tune 1 2>&1 | grep -v "$QUIET" | tee results/logs/baselines.log
