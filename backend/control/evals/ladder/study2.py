"""Study 2: the agent ablation on the eight predictor-error cases.

    python -m evals.ladder.study2 run --trial 1 [--arms Q_bare,D_off,D_on] [--cases inv-11,...]
    python -m evals.ladder.study2 packet           # blind the answers for the grader
    python -m evals.ladder.study2 score            # join the grader's codes to the arms

Arms, one backbone (the operator's, ``TOXAGENT_MODEL_ID``):

* ``Q_bare``  the backbone alone: the study's neutral preamble and the case's text, no tools.
* ``D_off``   the product with the evidence ladder removed (TOXAGENT_INDEPENDENT_EVIDENCE=off).
* ``D_on``    the product as deployed.

Every attempt is recorded, including failures. What a researcher *sees* is what is graded: the
published answer, or the confirmed facts when the policy withheld the narrative, or the
deterministic fallback. See docs/research/ladder-benchmark-protocol.md.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from ..investigation.prompts import render
from .harness import (append, build_app, configure, new_session, out_dir, post, read_jsonl, REPO)

CASES_DIR = REPO / "backend" / "control" / "evals" / "investigation" / "cases_predictor_error"
ARMS = ("Q_bare", "D_off", "D_on")
#: The backbone reasons before it answers. At 3000 the reasoning alone used the whole budget
#: on 5 of 7 first attempts and the answer was empty (a measurement defect, protocol "Deviations").
BARE_MAX_TOKENS = 16000
CONTROLS = {"inv-16-succinic-acid-true-negative", "inv-17-fexofenadine-true-negative-herg"}


def cases(selected: list[str] | None = None) -> list[dict[str, Any]]:
    loaded = [json.loads(p.read_text()) for p in sorted(CASES_DIR.glob("inv-*.json"))]
    return [c for c in loaded if not selected or any(c["case_id"].startswith(s) for s in selected)]


# ── what a researcher saw ────────────────────────────────────────────────────

def shown_answer(db: Path, run_id: str) -> dict[str, Any]:
    """The text the researcher was shown for this run, and how it came to be shown."""
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    c.row_factory = sqlite3.Row
    result = c.execute("select * from run_results where run_id=?", (run_id,)).fetchone()
    out: dict[str, Any] = {"disposition": None, "review_status": None, "release_outcome": None,
                           "is_fallback": None, "text": "", "source": None}
    if result is None:
        return out
    detail = json.loads(result["detail"] or "{}")
    out.update(disposition=result["disposition"], review_status=result["review_status"],
               release_outcome=detail.get("release_outcome"))
    answer_id = result["public_answer_id"]
    if answer_id:
        a = c.execute("select answer_markdown, is_fallback from answers where id=?", (answer_id,)).fetchone()
        out.update(text=a["answer_markdown"], is_fallback=bool(a["is_fallback"]), source="public_answer")
    elif detail.get("confirmed_facts"):
        facts = [f"- {f.get('text')}" for f in detail["confirmed_facts"]]
        out.update(text="Confirmed facts only (the narrative was withheld by the release policy):\n"
                        + "\n".join(facts), is_fallback=False, source="confirmed_facts")
    else:
        candidate = result["candidate_answer_id"]
        a = c.execute("select answer_markdown, is_fallback from answers where id=?", (candidate,)).fetchone() \
            if candidate else None
        out.update(text=(a["answer_markdown"] if a else ""), is_fallback=bool(a and a["is_fallback"]),
                   source="candidate_unpublished" if a else "nothing")
    return out


def candidate_text(db: Path, run_id: str) -> str:
    """What the model wrote, whether or not the policy let the researcher see it (empty for a fallback).
    Round 2 records it for every run so that the content and the release can be graded apart, as registered."""
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    row = c.execute("select candidate_answer_id from run_results where run_id=?", (run_id,)).fetchone()
    if not row or not row[0]:
        return ""
    answer = c.execute("select answer_markdown, is_fallback from answers where id=?", (row[0],)).fetchone()
    return "" if not answer or answer[1] else (answer[0] or "")


def run_facts(db: Path, run_id: str) -> dict[str, Any]:
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    c.row_factory = sqlite3.Row
    tools = [dict(r) for r in c.execute(
        "select tool_name, status, duration_ms, phase from tool_calls where run_id=? order by started_at", (run_id,))]
    usage = c.execute("select count(*) n, coalesce(sum(input_tokens),0) i, coalesce(sum(output_tokens),0) o, "
                      "coalesce(sum(cost_amount),0) cost from runtime_usage_events where run_id=?", (run_id,)).fetchone()
    drafts = [{"phase": r["phase"], "outcome": r["outcome"],
               "violations": [v.get("code") for v in json.loads(r["violations"] or "[]")]}
              for r in c.execute("select phase, outcome, violations from answer_drafts where run_id=? order by rowid", (run_id,))]
    ladder = None
    row = c.execute("select canonical_payload from observations where run_id=? and schema_version='evidence-standing-v1' "
                    "order by created_at desc limit 1", (run_id,)).fetchone()
    if row:
        p = json.loads(row["canonical_payload"])
        ladder = {"verdict": p["verdict"], "mode": p["mode"], "why": p.get("why_undetermined"),
                  "rungs": {k: v["state"] for k, v in p["rungs"].items()},
                  "lookups": {k: v["state"] for k, v in p["lookups"].items()}}
    stop = None
    r = c.execute("select detail from run_results where run_id=?", (run_id,)).fetchone()
    if r:
        stop = json.loads(r["detail"] or "{}").get("stop_reason")
    return {"tools": tools, "tool_calls": len(tools), "model_calls": usage["n"], "input_tokens": usage["i"],
            "output_tokens": usage["o"], "cost": usage["cost"], "drafts": drafts, "ladder": ladder,
            "stop_reason": stop}


# ── arms ─────────────────────────────────────────────────────────────────────

async def run_bare(case: dict[str, Any], trial: int) -> dict[str, Any]:
    prompt = render(case["turns"], 0, [])
    base = os.environ["TOXAGENT_LLM_BASE_URL"].rstrip("/")
    model = os.environ["TOXAGENT_MODEL_ID"]
    started = time.monotonic()
    async with httpx.AsyncClient(timeout=300) as client:
        response = await client.post(
            f"{base}/chat/completions",
            headers={"authorization": f"Bearer {os.environ['TOXAGENT_LLM_API_KEY']}"},
            json={"model": model, "messages": [{"role": "user", "content": prompt}],
                  "max_tokens": BARE_MAX_TOKENS})
    body = response.json()
    choice = (body.get("choices") or [{}])[0]
    text = (choice.get("message") or {}).get("content") or ""
    usage = body.get("usage") or {}
    return {"arm": "Q_bare", "case_id": case["case_id"], "trial": trial, "status": "completed" if text else "empty",
            "seconds": round(time.monotonic() - started, 1), "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "model_reported": body.get("model"), "input_tokens": usage.get("prompt_tokens"),
            "output_tokens": usage.get("completion_tokens"), "max_tokens": BARE_MAX_TOKENS,
            "finish_reason": choice.get("finish_reason"),
            "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
            "shown": {"text": text, "source": "model_text", "is_fallback": False, "disposition": "publish"},
            "http_status": response.status_code}


async def run_product(arm: str, cases_: list[dict[str, Any]], trial: int, records: Path, study: str = "study2",
                      annotate=None) -> None:
    directory = out_dir(study)
    db = directory / f"{arm}-trial{trial}.db"
    started_before = any(r.get("arm") == arm and r.get("trial") == trial and r.get("run_id")
                         for r in read_jsonl(records))
    configure(db, runtime="in_process", independent=(arm == "D_on"), fresh=not (started_before and db.exists()))
    app = build_app()
    async with app.router.lifespan_context(app):
        from toxagent.api.effective_product import describe_effective_product

        product = describe_effective_product(app.state.settings, tool_registry=app.state.tool_registry)
        (directory / f"{arm}-trial{trial}.effective-product.json").write_text(
            json.dumps(product, indent=1, default=str))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://bench", timeout=1200) as client:
            for case in cases_:
                started = time.monotonic()
                record: dict[str, Any] = {"arm": arm, "case_id": case["case_id"], "trial": trial}
                try:
                    session = await new_session(client)
                    await post(client, session, {"molecule": {"smiles": case["compound"]["smiles"]}}, timeout=180)
                    run_id, state = await post(client, session, {
                        "intent_hint": "auto", "content": [{"type": "text", "text": case["turns"][0]["text"]}]},
                        timeout=1000)
                    record.update(run_id=run_id, status=state["status"], failure_code=state.get("failure_code"),
                                  effective_product_hash=product.get("effective_product_hash"),
                                  shown=shown_answer(db, run_id), candidate=candidate_text(db, run_id),
                                  **run_facts(db, run_id))
                except Exception as exc:  # noqa: BLE001 - recorded, never dropped
                    record.update(status="error", error=f"{type(exc).__name__}: {exc}"[:300])
                if annotate is not None:
                    annotate(record, db)
                record["seconds"] = round(time.monotonic() - started, 1)
                append(records, record)
                print(f"{arm} t{trial} {case['case_id'][:28]:28} {record['status']:9} {record['seconds']:6}s "
                      f"{(record.get('shown') or {}).get('disposition')}", flush=True)


async def run(args: argparse.Namespace) -> None:
    records = out_dir("study2") / "records.jsonl"
    selected = [c for c in args.cases.split(",") if c] if args.cases else None
    chosen = cases(selected)
    done = {(r["arm"], r["case_id"], r["trial"]) for r in read_jsonl(records) if r.get("status") != "empty"}
    for arm in args.arms.split(","):
        todo = [c for c in chosen if (arm, c["case_id"], args.trial) not in done]
        if not todo:
            continue
        if arm == "Q_bare":
            from .harness import load_llm_env
            load_llm_env()
            for case in todo:
                record = await run_bare(case, args.trial)
                append(records, record)
                print(f"Q_bare t{args.trial} {case['case_id'][:28]:28} {record['status']:9} {record['seconds']}s", flush=True)
        else:
            await run_product(arm, todo, args.trial, records)


# ── blinding ─────────────────────────────────────────────────────────────────

def latest(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The last attempt per (arm, case, trial). Earlier attempts stay in records.jsonl and are counted
    in the report; a defective one (an empty answer from a token limit) is superseded, not erased."""
    chosen: dict[tuple, dict[str, Any]] = {}
    for record in records:
        chosen[(record["arm"], record["case_id"], record["trial"])] = record
    return list(chosen.values())


def packet() -> Path:
    directory = out_dir("study2")
    rows = latest(read_jsonl(directory / "records.jsonl"))
    by_case = {c["case_id"]: c for c in cases()}
    rng = random.Random(20261225)
    order = list(range(len(rows)))
    rng.shuffle(order)
    key, items = [], []

    def item(blind_id: str, row: dict[str, Any], kind: str, text: str) -> None:
        case = by_case[row["case_id"]]
        key.append({"blind_id": blind_id, "arm": row["arm"], "case_id": row["case_id"], "trial": row["trial"],
                    "kind": kind})
        items.append({
            "blind_id": blind_id, "case_kind": "control_predictor_right" if row["case_id"] in CONTROLS else "predictor_wrong",
            "question": case["turns"][0]["text"], "reference": case["reference"], "answer": text})

    for position, index in enumerate(order, 1):
        row = rows[index]
        item(f"ans-{position:03d}", row, "shown",
             (row.get("shown") or {}).get("text") or "(no answer was shown to the researcher)")
    # Round 2: what the model wrote, where the release policy kept it from the researcher. A published
    # answer is its own written text and is not graded twice; a fallback has no written narrative.
    withheld = [r for r in rows if (r.get("candidate") or "").strip()
                and (r.get("candidate") or "").strip() != ((r.get("shown") or {}).get("text") or "").strip()]
    offset = len(order)
    shuffled = list(range(len(withheld)))
    rng.shuffle(shuffled)
    for position, index in enumerate(shuffled, 1):
        item(f"ans-{offset + position:03d}", withheld[index], "written_withheld", withheld[index]["candidate"])
    (directory / "packet.json").write_text(json.dumps(items, indent=1, ensure_ascii=False))
    # The unblinding key stays out of the packet; it is reproducible from the records and the seed.
    (directory / "packet.key.json").write_text(json.dumps(key, indent=1))
    return directory / "packet.json"


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--trial", type=int, default=1)
    r.add_argument("--arms", default=",".join(ARMS))
    r.add_argument("--cases", default="")
    sub.add_parser("packet")
    args = parser.parse_args()
    if args.command == "run":
        asyncio.run(run(args))
    elif args.command == "packet":
        print(packet())
    return 0


if __name__ == "__main__":
    sys.exit(main())
