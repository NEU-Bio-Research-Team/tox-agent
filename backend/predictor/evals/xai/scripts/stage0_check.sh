#!/usr/bin/env bash
# Stage 0: is this machine set up, and does it reproduce the numbers stored on the laptop? (about 5 minutes)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"; start_log stage0
cd "$PRED"
echo "cores: $(nproc)   RAM: $(free -g | awk '/Mem/{print $2" GB"}')   suggested: JOBS=$(( $(nproc) / 2 )) THREADS=2"
python - <<'PY'
import importlib
need = ["torch", "transformers", "tokenizers", "numpy", "pandas", "scipy", "rdkit", "yaml", "safetensors"]
bad = []
for m in need:
    try:
        mod = importlib.import_module(m)
        print(f"  {m:14s} {getattr(mod, '__version__', '?')}")
    except Exception as exc:
        bad.append(m); print(f"  {m:14s} MISSING ({exc})")
raise SystemExit(1 if bad else 0)
PY
$NICE python -m pytest tests/unit/test_xai_token_faithfulness.py tests/unit/test_xai_token_coverage.py \
  tests/unit/test_xai_explainer_search.py tests/unit/test_xai_explainer_search_scenarios.py \
  tests/unit/test_xai_matched_pairs.py -q
$NICE python "$ES" selfcheck --threads "$THREADS"
echo "STAGE 0 OK"
