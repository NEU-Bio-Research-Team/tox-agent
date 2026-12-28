#!/usr/bin/env bash
# S4: joint training on hERG + Tox21 + ClinTox-CTS5 (leakage guard on), one process per ClinTox fold.
# Waits for S1-S3 (screen.log ALL_DONE) so only one training process runs at a time (4.9 GB RAM laptop).
cd "$(dirname "$0")"
until grep -q ALL_DONE results/logs/screen.log; do sleep 30; done
F='Warning\|warn\|it/s\|Found local\|Loading\|^Done\|load_tox21'
for f in 0 1 2 3 4; do
  nice -n 10 python3 run.py --stage s4_joint_f$f --datasets herg,tox21,clintox --clintox_fold $f \
    --configs e,sge_aug,base --seeds 0,1,2 2>&1 | grep --line-buffered -v "$F"
done
echo S4_DONE
