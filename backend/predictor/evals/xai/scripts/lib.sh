#!/usr/bin/env bash
# Source this file from a stage script. It sets the paths and the run_sharded helper.
#
#   JOBS     parallel shards (each process needs about 2 GB of RAM)       default 4
#   THREADS  torch threads per shard (JOBS x THREADS <= number of cores)  default 2
#   NICE     e.g. NICE="nice -n 10" to leave the machine usable           default empty
#
# The harness is CPU only (it refuses a GPU provider). Use many cores, not the GPU.

XAI="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"     # .../backend/predictor/evals/xai
export PRED="$(cd "$XAI/../.." && pwd)"                    # .../backend/predictor
export ROOT="$(cd "$PRED/../.." && pwd)"                   # the folder that holds backend/ and .data/
export MODELS_ROOT="${MODELS_ROOT:-$ROOT/.data/models}"
export PYTHONPATH="$PRED/src${PYTHONPATH:+:$PYTHONPATH}"
export TOXPRED_DEVICE=cpu
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # nothing is downloaded: weights, tokenizer and config are in the package
export SPL="$PRED/research/studies/smilesgnn-v3-cases-2026-12-27/data/splits"
export RES="$XAI/token-results"
export LOGS="$ROOT/logs"
mkdir -p "$LOGS" "$RES"
JOBS="${JOBS:-4}"; THREADS="${THREADS:-2}"; NICE="${NICE:-}"
ES="$XAI/explainer_search.py"
TOX21_ALL="NR-AR,NR-AR-LBD,NR-AhR,NR-Aromatase,NR-ER,NR-ER-LBD,NR-PPAR-gamma,SR-ARE,SR-ATAD5,SR-HSE,SR-MMP,SR-p53"
TOX21_DEV="${TASKS:-NR-AR,SR-MMP,NR-AhR}"

# Write everything this script prints to a log as well.
start_log() { exec > >(tee -a "$LOGS/$1-$(date +%Y%m%d-%H%M%S).log") 2>&1; echo "== $1 $(date) JOBS=$JOBS THREADS=$THREADS =="; }

# run_sharded ENDPOINT SPLIT_CSV N OUT METHODS [extra args for `run`...]
#   Runs JOBS shards in parallel, merges them into OUT (a *.rows.jsonl file) and prints the summary.
#   Safe to re-run: finished (molecule, target) pairs are skipped, so a crash or a Ctrl-C resumes.
run_sharded() {
  local endpoint=$1 split=$2 n=$3 out=$4 methods=$5; shift 5
  local base="${out%.rows.jsonl}" pids=() k fail=0
  for ((k = 0; k < JOBS; k++)); do
    $NICE python "$ES" run --endpoint "$endpoint" --split-csv "$split" --n "$n" --methods "$methods" \
      --threads "$THREADS" --shard "$k/$JOBS" --out "$base.part$k.rows.jsonl" "$@" &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
  if [ "$fail" != 0 ]; then echo "a shard failed; fix the cause and re-run the same command to resume" >&2; return 1; fi
  python "$ES" merge --in "$base".part*.rows.jsonl --out "$out"
  python "$ES" summarise --rows "$out"
}
