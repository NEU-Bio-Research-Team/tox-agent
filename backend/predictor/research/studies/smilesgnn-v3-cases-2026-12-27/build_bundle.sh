#!/usr/bin/env bash
# Build the zip for the 3090 machine from this folder. Usage: bash build_bundle.sh [output.zip]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../../../.." && pwd)"
OUT="${1:-$HOME/smilesgnn-v3-cases-2026-12-27.zip}"
STAGE="$(mktemp -d)/smilesgnn-v3-cases"
mkdir -p "$STAGE"
cp -r "$HERE"/{README.md,CASES.md,PROTOCOL.md,requirements.txt,run.py,sgnn3,vendor,scripts,data} "$STAGE"/
find "$STAGE" -name __pycache__ -prune -exec rm -rf {} +
mkdir -p "$STAGE/data/pretrained_gnns" "$STAGE/evidence/v2_results" "$STAGE/results" "$STAGE/ckpt" "$STAGE/embeddings"
cp "$REPO/data/pretrained_gnns/supervised_masking.pth" "$STAGE/data/pretrained_gnns/"
cp "$REPO/docs/research/smilesgnn-v2-experiments-2026-12-27.md" "$STAGE/evidence/experiments-log-v2.md"
cp "$REPO/docs/research/smilesgnn-study-2026-12-27.md" "$STAGE/evidence/smilesgnn-study.md"
cp "$HERE/evidence/codex-review.md" "$STAGE/evidence/codex-review.md"
V2="$REPO/backend/predictor/research/studies/smilesgnn-v2-2026-12-27/results"
cp "$V2"/s[1-6]*.jsonl "$V2"/*.txt "$STAGE/evidence/v2_results/" 2>/dev/null || true
touch "$STAGE/results/.keep" "$STAGE/ckpt/.keep" "$STAGE/embeddings/.keep"
if grep -rIl "/home/minhquang" "$STAGE" --include='*.py' --include='*.sh' --include='*.md' --include='*.txt' | grep -v '/evidence/' ; then
  echo "absolute paths found in code or docs (listed above); fix before shipping" >&2; exit 1
fi
rm -f "$OUT"; (cd "$(dirname "$STAGE")" && zip -qr "$OUT" smilesgnn-v3-cases)
ls -la "$OUT"; unzip -l "$OUT" | tail -1
