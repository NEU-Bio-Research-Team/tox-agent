#!/usr/bin/env bash
# S4c: control for S4. Single-dataset runs whose training rows are filtered exactly like the joint runs (fold 0),
# to separate "lost training molecules" from "task interference" when joint hERG/Tox21 scores drop.
cd "$(dirname "$0")"
until grep -q S6_DONE results/logs/s6.log; do sleep 30; done
F='Warning\|warn\|it/s\|Found local\|Loading\|^Done\|load_tox21'
for ds in herg tox21; do
  nice -n 10 python3 run.py --stage s4c_${ds}_guarded_f0 --datasets $ds --clintox_fold 0 --guard_against herg,tox21,clintox \
    --configs e,sge_aug --seeds 0,1,2 2>&1 | grep --line-buffered -v "$F"
done
echo S4C_DONE
