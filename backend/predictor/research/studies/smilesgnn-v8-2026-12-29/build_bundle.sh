#!/usr/bin/env bash
# Build the v8 bundle zip. Usage: bash build_bundle.sh [out.zip]
# Regenerates inputs/expected_hashes.json and inputs/analysis_meta.npz from the workspace given by SMILESGNN_WS
# (a directory holding smilesgnn-v6, smilesgnn-v7 and v3-cases-run), then zips smilesgnn-v8/ with a sha256 manifest.
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd)"
out="${1:-$HOME/smilesgnn-v8-2026-12-29.zip}"
PY="${PY:-python3}"
cd "$here/smilesgnn-v8"
"$PY" make_expected.py > /dev/null
"$PY" make_meta.py > /dev/null
rm -f MANIFEST.sha256
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
mkdir "$stage/smilesgnn-v8"
tar --exclude='runs*' --exclude='__pycache__' --exclude='*.pyc' --exclude='MANIFEST.sha256' -cf - . | tar -xf - -C "$stage/smilesgnn-v8"
(cd "$stage/smilesgnn-v8" && find . -type f ! -name MANIFEST.sha256 | sort | xargs sha256sum > MANIFEST.sha256)
rm -f "$out"
(cd "$stage" && zip -q -r -9 "$out" smilesgnn-v8)
echo "wrote $out ($(du -h "$out" | cut -f1), $(unzip -Z1 "$out" | wc -l) entries)"
