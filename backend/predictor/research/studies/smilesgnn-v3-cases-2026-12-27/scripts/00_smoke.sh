#!/usr/bin/env bash
# 5-minute check that the environment, splits, vendored code and GPU work; no results are kept.
. "$(dirname "$0")/lib.sh"
python - <<'PY'
import json, pandas as pd
want = json.load(open("data/splits/_row_counts.json"))
bad = {k: (len(pd.read_csv(f"data/splits/{k}.csv")), v) for k, v in want.items() if len(pd.read_csv(f"data/splits/{k}.csv")) != v}
assert not bad, f"split files changed: {bad}"
print("split row counts OK:", len(want), "files")
PY
python run.py --stage smoke --datasets clintox --clintox_fold 0 \
  --cases e,base,A_n,A_m,B_p,B_r,D_sge_anchor,F_b --seeds 0 --max_epochs 1 2>&1 | grep -v "$QUIET"
echo "(any DEAD=[...] above means a parameter received no gradient: fix before running anything else)"
rm -rf results/smoke.jsonl results/preds/smoke
