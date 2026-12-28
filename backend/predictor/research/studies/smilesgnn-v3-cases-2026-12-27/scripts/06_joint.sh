#!/usr/bin/env bash
# Case J: joint training with PCGrad, and the control that separates "fewer training molecules" from "task interference".
. "$(dirname "$0")/lib.sh"
for f in 0 1 2 3 4; do
  python run.py --stage j_f$f --datasets herg,tox21,clintox --clintox_fold $f --cases e,J_e_pcgrad,J_pe_pcgrad --seeds 0,1,2 2>&1 | grep -v "$QUIET" | tee -a results/logs/joint.log
done
python run.py --stage jc_herg  --datasets herg  --clintox_fold 0 --guard_against herg,tox21,clintox --cases e --seeds 0,1,2 2>&1 | grep -v "$QUIET" | tee -a results/logs/joint.log
python run.py --stage jc_tox21 --datasets tox21 --clintox_fold 0 --guard_against herg,tox21,clintox --cases e --seeds 0,1,2 2>&1 | grep -v "$QUIET" | tee -a results/logs/joint.log
python -m sgnn3.analyze joint j_f --ref e
python -m sgnn3.analyze cts5 j_f --ref e
python -m sgnn3.analyze single jc_herg jc_tox21
