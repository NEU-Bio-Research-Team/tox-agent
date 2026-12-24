"""Run the served predictor on every molecule of the frozen untouched hERG test split.

    python -m evals.ladder.predict_heldout

Writes heldout_predictions.jsonl under .data/benchmarks/ladder-2026-12-24/study1/.
Resumable: molecules already in the file are skipped.
"""
from __future__ import annotations

import asyncio
import json
import sys

from toxagent.platform.config import PredictorSettings
from toxagent.predictor.client import PredictorClient

from .harness import REPO, append, out_dir, predictor_url, read_jsonl

MANIFEST = REPO / "backend" / "predictor" / "evals" / "benchmark" / "manifests" / "eval-split-v1.json"
BATCH = 64


async def main() -> int:
    test = json.loads(MANIFEST.read_text())["datasets"]["herg"]["test"]
    path = out_dir("study1") / "heldout_predictions.jsonl"
    done = {r["smiles"] for r in read_jsonl(path)}
    todo = [m for m in test if m["canonical_smiles"] not in done]
    client = PredictorClient(PredictorSettings(base_url=predictor_url(), read_timeout_s=300.0,
                                               max_batch_size=BATCH))
    try:
        for start in range(0, len(todo), BATCH):
            chunk = todo[start:start + BATCH]
            result = await client.predict_batch([m["canonical_smiles"] for m in chunk], ("herg",))
            for molecule, item in zip(chunk, result.results):
                raw = item.raw
                herg = (raw.get("predictions") or {}).get("herg") or {}
                append(path, {
                    "smiles": molecule["canonical_smiles"], "dataset_label": molecule["label"],
                    "predicted_label": herg.get("label"),
                    "probability_blocker": herg.get("probability_blocker"),
                    "threshold": herg.get("threshold"),
                    "applicability": (raw.get("applicability") or {}).get("status"),
                })
            print(f"{min(start + BATCH, len(todo))}/{len(todo)}", flush=True)
    finally:
        await client.aclose()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
