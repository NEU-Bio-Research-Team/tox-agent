#!/usr/bin/env bash
# Launch from the workspace root. G1 and G2 of the v9 plan, partition p2, 3 seeds. Resumable: rerun the same command.
cd /home/mluser/BRT-FDA/MinhQuang/smilesgnn
PY=v3-cases-run/smilesgnn-v3-cases/.venv/bin/python
D=smilesgnn-v9-study
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
case "$1" in
  g1) "$PY" -u $D/pilot.py --part p2 --arms B L M --run ;;
  g2) "$PY" -u $D/pilot.py --part p2 --arms M M+A M+F M+C --run ;;
  g3) "$PY" -u $D/pilot.py --part p2 --arms M M+E M+E+C M+E+A --run ;;
esac 2>&1 | tee -a $D/logs/$1-p2.log
echo "FINISHED $1 $(date)" | tee -a $D/logs/$1-p2.log
