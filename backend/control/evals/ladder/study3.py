"""Study 3: the product on SciFact, beside stand-alone judges on the same claims.

    python -m evals.ladder.study3 product --first 25     # the product, corpus served by its own provider
    python -m evals.ladder.study3 compare --first 25     # every arm scored on the same claims

The stand-alone judges are ``evals.external.scifact.run`` (model as verifier, oracle retrieval,
label ``external-native-subset``). The product arm is ``product.py`` (the product answering the
claim as a question over the pinned corpus, label ``published-data-transfer``). The two are
printed side by side here *only* because they are scored on identical claim ids with the same
abstract-label function, and each row keeps its label.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

from evals.external.scifact import data as data_module
from evals.external.scifact import product as product_module
from .harness import REPO, TOKEN, configure, out_dir, predictor_url

PORT = 8011
BASE_RUN = Path(__file__).resolve().parents[1] / "external" / "scifact" / "runs"
#: Round 1's 50-claim run fixes the claim ids every later arm uses, whatever LADDER_ROUND names.
QWEN_RUN = REPO / ".data" / "benchmarks" / "ladder-2026-12-24" / "study3" / "dev50-oracle-qwen4-standalone"
OPUS_RUN = BASE_RUN / "dev50-oracle-anthropic-opus-20260925"
CODEX_RUN = BASE_RUN / "dev50-oracle-openai-codex-20260925"


def product(first: int, variant: str, oracle_corpus: bool = False) -> int:
    """The product on SciFact. ``oracle_corpus`` serves only the abstracts the stand-alone judges are handed."""
    directory = out_dir("study3")
    tag = "-oraclecorpus" if oracle_corpus else ""
    port = PORT + 1 if oracle_corpus else PORT
    corpus = directory / ("scifact-corpus-oracle%d.jsonl" % first if oracle_corpus else "scifact-corpus.jsonl")
    selection = ["--oracle-corpus", "--claims-from", str(QWEN_RUN / "manifest.json"), "--first", str(first)] \
        if oracle_corpus else []
    written = subprocess.run(
        [sys.executable, "-m", "evals.external.scifact.product", "--write-corpus", str(corpus), *selection],
        capture_output=True, text=True, check=True).stdout
    sha = json.loads(written)["sha256"]
    db = directory / ("product-oracle.db" if oracle_corpus else "product.db")
    configure(db, runtime="in_process", independent=True)
    env = {**os.environ, "TOXAGENT_RESEARCH_PROVIDER": "corpus", "TOXAGENT_RESEARCH_CORPUS_PATH": str(corpus),
           "TOXAGENT_RESEARCH_CORPUS_SHA256": sha, "TOXAGENT_PREDICTOR_URL": predictor_url()}
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "evals.ladder.serve:create", "--factory", "--port", str(port),
         "--log-level", "warning"], env=env,
        stdout=open(directory / ("product-oracle-server.log" if oracle_corpus else "product-server.log"), "w"),
        stderr=subprocess.STDOUT)
    try:
        for _ in range(60):
            try:
                if httpx.get(f"http://127.0.0.1:{port}/health/ready", timeout=3).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(2)
        else:
            raise SystemExit("the benchmark deployment did not become ready")
        run_id = "dev-first%d-product-qwen4-%s%s" % (first, variant, tag)
        done = subprocess.run(
            [sys.executable, "-m", "evals.external.scifact.product", "--base-url", f"http://127.0.0.1:{port}",
             "--token", TOKEN, "--split", "dev", "--claims-from", str(QWEN_RUN / "manifest.json"),
             "--first", str(first), "--question-variant", variant, "--run-id", run_id, "--out-root", str(directory),
             "--compare-with", "dev50-oracle-qwen4-standalone", "--run-timeout", "900",
             *(["--oracle-corpus"] if oracle_corpus else [])],
            env=env)
        return done.returncode
    finally:
        server.terminate()
        server.wait(timeout=30)


def _predictions(path: Path) -> dict[int, dict[int, dict]]:
    out: dict[int, dict[int, dict]] = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        out[int(row["id"])] = {int(d): {"label": v["label"], "sentences": v.get("sentences", [])}
                               for d, v in (row.get("evidence") or {}).items()}
    return out


def compare(first: int, variant: str = "relations") -> dict:
    data_dir = data_module.ensure_release(data_module.DEFAULT_CACHE)
    claims_by_id = {c.id: c for c in data_module.load_claims(data_dir, "dev")}
    ids = json.loads((QWEN_RUN / "manifest.json").read_text())["benchmark"]["claim_ids"][:first]
    claims = [claims_by_id[i] for i in ids]
    gold = data_module.gold_of(claims)
    rows = {}
    for name, run, label in (("qwen4 stand-alone judge", QWEN_RUN, "external-native-subset"),
                             ("claude-opus stand-alone judge (recorded 2026-09-25)", OPUS_RUN, "external-native-subset"),
                             ("codex stand-alone judge (recorded 2026-09-25)", CODEX_RUN, "external-native-subset")):
        predictions = _predictions(run / "predictions.jsonl")
        subset = {i: predictions.get(i, {}) for i in ids}
        rows[name] = {"label": label, **product_module.abstract_label_only(subset, gold)["abstract_label_only"],
                      "counts": product_module.abstract_label_only(subset, gold)["counts"]["abstract"]}
    product_dir = out_dir("study3") / ("dev-first%d-product-qwen4-%s" % (first, variant))
    if (product_dir / "predictions.jsonl").exists():
        predictions = _predictions(product_dir / "predictions.jsonl")
        scored = product_module.abstract_label_only({i: predictions.get(i, {}) for i in ids}, gold)
        manifest = json.loads((product_dir / "manifest.json").read_text())
        rows[f"ToxAgent product, qwen4 backbone, pinned corpus, question variant {variant}"] = {
            "label": "published-data-transfer", **scored["abstract_label_only"],
            "counts": scored["counts"]["abstract"], "turns": manifest["turns"]}
    (out_dir("study3") / f"comparison-first{first}.json").write_text(json.dumps(rows, indent=1))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("product", "compare", "diagnose"))
    parser.add_argument("--first", type=int, default=25)
    parser.add_argument("--variant", choices=("plain", "relations"), default="relations")
    parser.add_argument("--oracle-corpus", action="store_true",
                        help="the product reads only the abstracts the stand-alone judges are handed")
    args = parser.parse_args()
    if args.command == "product":
        return product(args.first, args.variant, args.oracle_corpus)
    if args.command == "diagnose":
        print(json.dumps(diagnose(args.first, args.variant), indent=1))
        return 0
    print(json.dumps(compare(args.first, args.variant), indent=1))
    return 0



def diagnose(first: int, variant: str = "relations") -> dict:
    """Where the product arm loses: retrieving the gold abstracts, or judging them once read.

    The stand-alone judges are handed the gold abstracts (oracle retrieval); the product finds its
    own. Its F1 therefore mixes two things, and this separates them. It reads the product's own
    stores, so it is a diagnostic of the recorded run, not a second measurement."""
    import sqlite3

    directory = out_dir("study3")
    run = directory / ("dev-first%d-product-qwen4-%s" % (first, variant))
    turns = [json.loads(line) for line in (run / "turns.jsonl").read_text().splitlines()]
    data_dir = data_module.ensure_release(data_module.DEFAULT_CACHE)
    claims = {c.id: c for c in data_module.load_claims(data_dir, "dev")}
    gold = data_module.gold_of([claims[t["claim_id"]] for t in turns])
    db = sqlite3.connect(f"file:{directory / 'product.db'}?mode=ro", uri=True)
    gold_pairs = read_pairs = labelled = correct = relevant_claims_with_a_read = 0
    for turn in turns:
        g = gold[turn["claim_id"]]
        served = {int(r[0]) for r in db.execute(
            "select provider_record_id from evidence_records where session_id=? and provider='corpus'",
            (turn["session_id"],))}
        stances = {int(k): v["label"] for k, v in (turn.get("predictions") or {}).items()}
        gold_pairs += len(g)
        read = [d for d in g if d in served]
        read_pairs += len(read)
        relevant_claims_with_a_read += bool(read)
        for d in read:
            if d in stances:
                labelled += 1
                correct += stances[d] == g[d]["label"]
    out = {"claims": len(turns), "gold_pairs": gold_pairs,
           "gold_pairs_the_product_retrieved": read_pairs,
           "retrieval_recall": read_pairs / gold_pairs if gold_pairs else None,
           "gold_pairs_retrieved_and_given_a_stance": labelled,
           "label_correct_of_those": correct,
           "label_accuracy_given_retrieved_and_stated": correct / labelled if labelled else None}
    (directory / f"diagnosis-first{first}-{variant}.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    sys.exit(main())
