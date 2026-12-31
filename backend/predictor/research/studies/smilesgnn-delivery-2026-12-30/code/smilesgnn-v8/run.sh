#!/usr/bin/env bash
# SMILESGNN v8 launcher. Run from anywhere; it changes into its own directory.
# Nothing trains unless you name a training stage. Every stage resumes: call it again after an interruption.
#
#   bash run.sh check          unit tests + preflight (no training)                     ~5 min
#   bash run.sh smoke          tiny end-to-end run of every driver into runs_smoke/     ~10 min on a GPU
#   bash run.sh schedule       E1  epochs x cosine length
#   bash run.sh distill        E2  cross-fitted distillation
#   bash run.sh pretrain       E3a pretrain the comparison and mask-overlap modes
#   bash run.sh masking        E3b fine-tune every init with the rescue recipes
#   bash run.sh analyze        tables and paired bootstrap intervals for whatever has finished
#   bash run.sh pack           zip predictions + reports to bring back
#
# Environment: PART=p2|p3|p1 (default p2)  SEEDS="0 1 2"  TMAX=fixed32|epochs  RUN_ROOT=runs  PY=<python>
set -euo pipefail
cd -- "$(dirname -- "$0")"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}" PYTHONDONTWRITEBYTECODE=1
PY="${PY:-../v3-cases-run/smilesgnn-v3-cases/.venv/bin/python}"
PART="${PART:-p2}"
SEEDS="${SEEDS:-0 1 2}"
TMAX="${TMAX:-fixed32}"
ROOT="${RUN_ROOT:-runs}"
PRE="$ROOT/pre"
common=(--partition "$PART" --seeds $SEEDS --tmax "$TMAX" --root "$ROOT")
mkdir -p "$ROOT/logs"
log() { tee -a "$ROOT/logs/$1-$PART.log"; }

case "${1:-check}" in
    check)
        # CPU, one thread: the equivalence tests need bit-reproducible runs.
        CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PY" -m unittest -v test_v8
        "$PY" check.py
        "$PY" report.py reproduce --boot 0
        ;;
    smoke)
        "$PY" -u exp_pretrain.py --smoke --resume --root "$PRE" --modes joint joint_same joint_half joint_comp graph sequence independent no_distance no_consistency
        "$PY" -u exp_finetune.py --smoke "${common[@]}" --pre-root "$PRE" --inits random joint joint_half joint_comp graph sequence independent
        "$PY" -u exp_schedule.py --smoke "${common[@]}"
        "$PY" -u exp_distill.py --smoke "${common[@]}"
        for c in schedule distill masking; do
            "$PY" report.py "$c" --root "${ROOT}_smoke" --partition "$PART" --pre-root "$PRE" --boot 100 --n-folds 1
        done
        ;;
    schedule)
        "$PY" -u exp_schedule.py "${common[@]}" 2>&1 | log schedule
        ;;
    distill)
        "$PY" -u exp_distill.py "${common[@]}" 2>&1 | log distill
        ;;
    pretrain)
        # v7's own pretraining loop, copied; the existing joint checkpoint is reused, not retrained.
        "$PY" -u exp_pretrain.py --root "$PRE" --resume --modes joint_half joint_comp graph sequence independent 2>&1 | log pretrain
        ;;
    pretrain-ablations)
        "$PY" -u exp_pretrain.py --root "$PRE" --resume --modes no_distance no_consistency 2>&1 | log pretrain
        ;;
    masking)
        "$PY" -u exp_finetune.py "${common[@]}" --pre-root "$PRE" 2>&1 | log masking
        ;;
    analyze)
        flag=(); if [ "$TMAX" = epochs ]; then flag=(--tmax-suffix); fi
        for c in schedule distill masking; do
            "$PY" report.py "$c" --root "$ROOT" --partition "$PART" --pre-root "$PRE" ${flag[@]+"${flag[@]}"} 2>&1 | log analyze
        done
        ;;
    pack)
        stamp="$(date +%Y%m%d-%H%M)"
        out="../smilesgnn-v8-results-${PART}-${stamp}.zip"
        files=$(find "$ROOT" -path "$ROOT/pre" -prune -o -type f \( -name '*.npz' -o -name '*.md' -o -name '*.csv' -o -name '*.log' \) -print)
        files="$files $(find "$PRE" -name history.json 2>/dev/null || true)"
        if [ "${PACK_CKPT:-0}" = 1 ]; then files="$files $(find "$PRE" -name last.pt 2>/dev/null || true)"; fi
        sha256sum $files > "$ROOT/MANIFEST.sha256"
        zip -q -9 "$out" $files "$ROOT/MANIFEST.sha256"
        echo "wrote $out ($(du -h "$out" | cut -f1))"
        ;;
    *) echo 'Use check, smoke, schedule, distill, pretrain, pretrain-ablations, masking, analyze or pack.' >&2; exit 2 ;;
esac
