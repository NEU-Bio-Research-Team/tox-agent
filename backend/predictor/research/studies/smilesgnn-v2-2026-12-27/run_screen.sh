#!/usr/bin/env bash
# Sequential screening: S1 (ClinTox CTS5), S2 (hERG), S3 (Tox21). One process at a time, niced (4.9 GB RAM laptop).
cd "$(dirname "$0")"
F='Warning\|warn\|it/s\|Found local\|Loading\|^Done\|load_tox21'
for f in 0 1 2 3 4; do
  nice -n 10 python3 run.py --stage s1_cts5_f$f --datasets clintox --clintox_fold $f \
    --configs base,s,g,e,sge,sge_aug,sge_aug_posw --seeds 0,1,2 2>&1 | grep -v "$F"
done
nice -n 10 python3 run.py --stage s2_herg --datasets herg --configs base,s,g,e,aug,sge,sge_aug,sge_aug_xattn --seeds 0,1,2 2>&1 | grep -v "$F"
nice -n 10 python3 run.py --stage s3_tox21 --datasets tox21 --configs base,s,g,e,aug,sge,sge_aug,sge_aug_xattn,sge_aug_posw --seeds 0,1,2 2>&1 | grep -v "$F"
echo ALL_DONE
