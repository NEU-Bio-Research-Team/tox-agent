#!/usr/bin/env bash
# S6 (exploratory H6): pretrained GIN view. Waits for S4 so that only one training process runs at a time.
cd "$(dirname "$0")"
until grep -q S4_DONE results/logs/s4.log; do sleep 30; done
F='Warning\|warn\|it/s\|Found local\|Loading\|^Done\|load_tox21'
C=p,pe,spe,pe_rand
nice -n 10 python3 run_p.py --stage s6_herg --datasets herg --configs $C --seeds 0,1,2 2>&1 | grep --line-buffered -v "$F"
nice -n 10 python3 run_p.py --stage s6_tox21 --datasets tox21 --configs $C --seeds 0,1,2 2>&1 | grep --line-buffered -v "$F"
for f in 0 1 2 3 4; do
  nice -n 10 python3 run_p.py --stage s6_cts5_f$f --datasets clintox --clintox_fold $f --configs $C --seeds 0,1,2 2>&1 | grep --line-buffered -v "$F"
done
echo S6_DONE
