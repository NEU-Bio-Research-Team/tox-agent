#!/usr/bin/env bash
# Default action verifies the inputs only. Training requires a named action.
set -euo pipefail
cd -- "$(dirname -- "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
PY=../v3-cases-run/smilesgnn-v3-cases/.venv/bin/python
root="${RUN_ROOT:-runs}"
cases=(P1a P1b P1c P1d P1s)
init_data() {
    "$PY" -u corpus.py
    "$PY" -u features.py
    "$PY" -m unittest -v test_ready
}
fine() {
    "$PY" -u finetune.py --root "$root" --resume "$@"
}
pre() {
    "$PY" -u pretrain.py --root "$root" --resume "$@"
}
case "${1:-check}" in
    check) init_data ;;
    smoke)
        init_data
        pre --smoke --modes joint graph sequence independent no_distance no_consistency
        fine --smoke --init joint --cases "${cases[@]}"
        fine --smoke --init joint --cv
        fine --smoke --init hu --cases "${cases[@]}"
        for mode in graph sequence independent no_distance no_consistency random; do
            fine --smoke --init "$mode"
        done
        "$PY" summary.py --root "$root" --smoke
        ;;
    p1)
        fine --init hu --cases "${cases[@]}"
        "$PY" summary.py --root "$root"
        ;;
    pretrain) pre --modes joint ;;
    joint)
        pre --modes joint
        fine --init joint --cases "${cases[@]}"
        fine --init joint --cases "${cases[@]}" --cv
        "$PY" summary.py --root "$root"
        ;;
    comparisons)
        pre --modes graph sequence independent no_distance no_consistency
        for mode in random graph sequence independent no_distance no_consistency; do
            fine --init "$mode" --cases P1d
            fine --init "$mode" --cases P1d --cv
        done
        "$PY" summary.py --root "$root"
        ;;
    *) echo 'Use check, smoke, p1, pretrain, joint or comparisons.' >&2; exit 2 ;;
esac
