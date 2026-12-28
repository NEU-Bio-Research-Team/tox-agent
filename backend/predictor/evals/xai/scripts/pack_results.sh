#!/usr/bin/env bash
# Pack everything this machine produced (results and logs) into one zip to bring back. Prints its SHA-256.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
cd "$ROOT"
OUT="$ROOT/explainer-results-$(hostname -s)-$(date +%Y%m%d-%H%M).zip"
zip -qr "$OUT" backend/predictor/evals/xai/token-results logs
sha256sum "$OUT"; ls -l "$OUT"
