"""Study 3 extension: the full SciFact dev split, three light judges, paired bootstrap intervals.

    python -m evals.ladder.scifact_full score

Reads the three runs under ``<round>/study3/full-dev-oracle-{qwen4,sonnet,luna}`` (``evals.external.scifact.run``,
label ``external-native``) and, for comparison with the judges recorded on 2026-09-25, scores the same 50 claims the
earlier study used. Intervals are a bootstrap over claims (claims resampled with their abstracts); a paired difference
uses the same resample for both judges. Nothing here ranks models: see docs/research/ladder-benchmark-protocol.md.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

from evals.external.scifact import data as data_module
from evals.external.scifact.metrics import compute_metrics

from .harness import REPO, out_dir

BASE_RUN = REPO / "backend" / "control" / "evals" / "external" / "scifact" / "runs"
ROUND1 = REPO / ".data" / "benchmarks" / "ladder-2026-12-24" / "study3" / "dev50-oracle-qwen4-standalone"
RECORDED = {"opus (recorded 2026-09-25)": BASE_RUN / "dev50-oracle-anthropic-opus-20260925",
            "codex (recorded 2026-09-25)": BASE_RUN / "dev50-oracle-openai-codex-20260925"}
NEW = ("qwen4", "sonnet", "luna")
METRICS = ("abstract_label_only", "abstract_rationalized", "sentence_selection")
RESAMPLES = 2000
SEED = 20261225


def predictions(run: Path) -> dict[int, dict[int, dict[str, Any]]]:
    out: dict[int, dict[int, dict[str, Any]]] = {}
    for line in (run / "predictions.jsonl").read_text().splitlines():
        row = json.loads(line)
        out[int(row["id"])] = {int(d): {"label": v["label"], "sentences": v.get("sentences", [])}
                               for d, v in (row.get("evidence") or {}).items()}
    return out


def score(preds: dict, gold: dict, ids: list[int]) -> dict[str, Any]:
    result = compute_metrics({i: preds.get(i, {}) for i in ids}, {i: gold[i] for i in ids})
    return {m: {k: round(v, 4) for k, v in result[m].items()} for m in METRICS}


def f1_of(preds: dict, gold: dict, ids: list[int], metric: str) -> float:
    return compute_metrics({n: preds.get(i, {}) for n, i in enumerate(ids)},
                           {n: gold[i] for n, i in enumerate(ids)})[metric]["f1"]


def bootstrap(runs: dict[str, dict], gold: dict, ids: list[int], metric: str) -> dict[str, Any]:
    """Per-judge interval and every paired difference, from the same resamples of claims."""
    rng = random.Random(SEED)
    names = list(runs)
    draws: dict[str, list[float]] = {n: [] for n in names}
    for _ in range(RESAMPLES):
        sample = [rng.choice(ids) for _ in ids]
        # claims drawn twice must stay two claims: re-key them
        remapped_gold = {k: gold[i] for k, i in enumerate(sample)}
        for n in names:
            remapped = {k: runs[n].get(i, {}) for k, i in enumerate(sample)}
            draws[n].append(compute_metrics(remapped, remapped_gold)[metric]["f1"])

    def interval(values: list[float]) -> list[float]:
        ordered = sorted(values)
        return [round(ordered[int(0.025 * len(ordered))], 3), round(ordered[int(0.975 * len(ordered)) - 1], 3)]

    out: dict[str, Any] = {"judges": {}, "paired": {}}
    for n in names:
        out["judges"][n] = {"f1": round(f1_of(runs[n], gold, ids, metric), 3), "ci95": interval(draws[n])}
    for a in names:
        for b in names:
            if a < b:
                diff = [x - y for x, y in zip(draws[a], draws[b])]
                out["paired"][f"{a} - {b}"] = {"point": round(out["judges"][a]["f1"] - out["judges"][b]["f1"], 3),
                                               "ci95": interval(diff)}
    return out


def manifest_facts(run: Path) -> dict[str, Any]:
    m = json.loads((run / "manifest.json").read_text())
    j = m["judgments"]
    cost = 0.0
    for line in (run / "judgments.jsonl").read_text().splitlines():
        rec = json.loads(line)
        cost += float((rec.get("usage") or {}).get("cost_usd") or 0)
    return {"label": m["result_label"], "claims": m["benchmark"]["claims_run"], "judgments": j["total"],
            "failed_calls": j["errors"], "unparsed_outputs": j["parse_errors"],
            "resumed": j.get("resumed_from_earlier_attempt", 0), "models_answered": j.get("models_answered"),
            "cli_reported_cost_usd": round(cost, 3) or None}


PRODUCT_RUN = "dev-first50-product-qwen4-relations-oraclecorpus"


def product_arm() -> dict[str, Any]:
    """The product (qwen4 inside ToxAgent, only the judges' abstracts served) against the stand-alone qwen4 on the same
    50 claims. Label ``published-data-transfer``: this table is never merged with the judges' ``external-native`` one."""
    from evals.external.scifact import product as product_module

    data_dir = data_module.ensure_release(data_module.DEFAULT_CACHE)
    gold = data_module.gold_of(data_module.load_claims(data_dir, "dev"))
    root = out_dir("study3")
    run = root / PRODUCT_RUN
    manifest = json.loads((run / "manifest.json").read_text())
    ids = manifest["benchmark"]["claim_ids"]
    arms = {"product (qwen4 inside ToxAgent, judges' abstracts served)": predictions(run),
            "qwen4 stand-alone (this extension's full run)": predictions(root / "full-dev-oracle-qwen4")}
    out: dict[str, Any] = {"label": manifest["result_label"], "claims": len(ids), "turns": manifest["turns"], "arms": {}}
    for name, preds in arms.items():
        scored = product_module.abstract_label_only({i: preds.get(i, {}) for i in ids}, {i: gold[i] for i in ids})
        out["arms"][name] = {**scored["abstract_label_only"], "counts": scored["counts"]["abstract"]}
    names = list(arms)
    rng = random.Random(SEED)
    draws: dict[str, list[float]] = {n: [] for n in names}
    for _ in range(RESAMPLES):
        sample = [rng.choice(ids) for _ in ids]
        g = {k: gold[i] for k, i in enumerate(sample)}
        for n in names:
            draws[n].append(compute_metrics({k: arms[n].get(i, {}) for k, i in enumerate(sample)}, g)["abstract_label_only"]["f1"])

    def interval(values: list[float]) -> list[float]:
        ordered = sorted(values)
        return [round(ordered[int(0.025 * len(ordered))], 3), round(ordered[int(0.975 * len(ordered)) - 1], 3)]

    for n in names:
        out["arms"][n]["f1_ci95"] = interval(draws[n])
    diff = [a - b for a, b in zip(draws[names[0]], draws[names[1]])]
    out["paired_product_minus_standalone"] = {"point": round(out["arms"][names[0]]["f1"] - out["arms"][names[1]]["f1"], 3),
                                              "ci95": interval(diff)}
    # Where the loss is: gold (claim, abstract) pairs the product stated a stance on, and was right about
    pairs = [(c, d, v["label"]) for c in ids for d, v in gold[c].items()]
    stated = [(c, d, lab) for c, d, lab in pairs if d in arms[names[0]].get(c, {})]
    right = [(c, d) for c, d, lab in stated if arms[names[0]][c][d]["label"] == lab]
    extra = sum(1 for c in ids for d in arms[names[0]].get(c, {}) if d not in gold[c])
    out["where_the_product_loses"] = {"gold_pairs": len(pairs), "stance_stated": len(stated), "stance_right": len(right),
                                      "stances_on_abstracts_the_benchmark_does_not_list": extra}
    (root / "scorecard-product-oracle-corpus.json").write_text(json.dumps(out, indent=1))
    return out


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "product":
        print(json.dumps(product_arm(), indent=1))
        return 0
    data_dir = data_module.ensure_release(data_module.DEFAULT_CACHE)
    dev = data_module.load_claims(data_dir, "dev")
    gold = data_module.gold_of(dev)
    all_ids = sorted(gold)
    subset_ids = json.loads((ROUND1 / "manifest.json").read_text())["benchmark"]["claim_ids"]
    root = out_dir("study3")
    runs = {n: predictions(root / f"full-dev-oracle-{n}") for n in NEW if (root / f"full-dev-oracle-{n}" / "manifest.json").exists()}
    card: dict[str, Any] = {"split": "dev", "claims_full": len(all_ids), "claims_subset": len(subset_ids),
                            "resamples": RESAMPLES, "runs": {}, "full": {}, "subset": {}}
    for n in runs:
        card["runs"][n] = manifest_facts(root / f"full-dev-oracle-{n}")
        card["full"][n] = score(runs[n], gold, all_ids)
    subset_runs = {**{n: p for n, p in runs.items()}, "qwen4 (round 1 run)": predictions(ROUND1),
                   **{k: predictions(v) for k, v in RECORDED.items()}}
    for n, p in subset_runs.items():
        card["subset"][n] = score(p, gold, subset_ids)
    for metric in METRICS:
        card.setdefault("bootstrap_full", {})[metric] = bootstrap(runs, gold, all_ids, metric) if len(runs) > 1 else {}
        card.setdefault("bootstrap_subset", {})[metric] = bootstrap(subset_runs, gold, subset_ids, metric)
    (root / "scorecard-full-dev.json").write_text(json.dumps(card, indent=1))
    print(json.dumps({"full_label_only": {n: card["full"][n]["abstract_label_only"] for n in runs},
                      "full_bootstrap_label_only": card["bootstrap_full"]["abstract_label_only"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
