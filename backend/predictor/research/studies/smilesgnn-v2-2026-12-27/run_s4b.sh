#!/usr/bin/env bash
# S4 (folds 1-4): joint training with `e` and `sge_aug` only. The slow v1-like `base` joint run exists for fold 0 only.
cd "$(dirname "$0")"
F='Warning\|warn\|it/s\|Found local\|Loading\|^Done\|load_tox21'
for f in 1 2 3 4; do
  nice -n 10 python3 run.py --stage s4_joint_f$f --datasets herg,tox21,clintox --clintox_fold $f \
    --configs e,sge_aug --seeds 0,1,2 2>&1 | grep --line-buffered -v "$F"
done
echo S4_DONE
