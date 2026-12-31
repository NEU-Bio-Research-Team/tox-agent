"""Study 1: instrument calibration on known compounds. No language model.

    python -m evals.ladder.study1 run      # drive the ladder over the sampled molecules
    python -m evals.ladder.study1 score    # score what was recorded

For each sampled molecule of the frozen untouched hERG test split, the product's own tool
``assess_prediction_standing`` is called through a scripted turn (the registry, the runner,
real PubChem / ChEMBL / openFDA), against the served predictor's own prediction. Nothing
here knows the dataset label: the label is joined at scoring time. See
docs/research/ladder-benchmark-protocol.md for what the numbers may and may not be read as.
"""
from __future__ import annotations

import asyncio
import json
import random
import sys
import time

import httpx

from ..investigation import deferral_scoring as ds
from .harness import (append, build_app, configure, install_scripted, new_session, out_dir, post,
                      read_jsonl)

SEED = 20261224
N_WRONG, N_RIGHT = 40, 80
LABEL = {"blocker": 1, "non_blocker": 0}
QUESTION = "Should we trust the hERG prediction for this compound? Is hERG liability a concern?"


def sample() -> list[dict]:
    return sample_from(read_jsonl(out_dir("study1") / "heldout_predictions.jsonl"))


def sample_from(rows: list[dict]) -> list[dict]:
    rows = [dict(r) for r in rows]
    for row in rows:
        row["predictor_wrong"] = LABEL.get(row["predicted_label"]) != row["dataset_label"]
    rng = random.Random(SEED)
    wrong = sorted((r for r in rows if r["predictor_wrong"]), key=lambda r: r["smiles"])
    right = sorted((r for r in rows if not r["predictor_wrong"]), key=lambda r: r["smiles"])
    chosen = rng.sample(wrong, N_WRONG) + rng.sample(right, N_RIGHT)
    rng.shuffle(chosen)  # so a partial run is still a mix, not all of one stratum
    return chosen


async def run(rerun_unavailable: bool = False) -> None:
    directory = out_dir("study1")
    records = directory / ("records-rerun-unavailable.jsonl" if rerun_unavailable else "records.jsonl")
    done = {r["smiles"] for r in read_jsonl(records)}
    todo = [m for m in sample() if m["smiles"] not in done]
    if rerun_unavailable:
        # A second attempt at exactly the molecules whose first attempt could not ask a source. It is
        # reported beside the first, never in its place: the first stays in the scorecard.
        first = {r["smiles"]: r for r in read_jsonl(directory / "records.jsonl")}
        # Only ChEMBL counts: openFDA is "unavailable" by design for a compound with no product name,
        # which is most of this set, and asking again would not change that.
        todo = [m for m in todo
                if any(state == "unavailable" for source, state in
                       first.get(m["smiles"], {}).get("lookups", {}).items() if source.startswith("chembl"))]
    configure(directory / "study1.db", runtime="scripted", independent=True)
    app = build_app()
    captured: dict[str, dict] = {}

    async def script(turn) -> None:
        if turn.tool_context.profile == "claim_review":
            return
        result = await turn.call_tool("assess_prediction_standing", {})
        captured[turn.tool_context.session_id] = result
        await turn.call_tool("submit_grounded_answer", {
            "answer_markdown": "Checked.", "claims": [],
            "limitations": [{"code": "evidence_scope_limited", "text": ""}]})

    async with app.router.lifespan_context(app):
        install_scripted(app, script)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://bench",
                                     timeout=600) as client:
            for index, molecule in enumerate(todo, 1):
                started = time.monotonic()
                record = {k: molecule[k] for k in ("smiles", "dataset_label", "predicted_label",
                                                   "probability_blocker", "applicability",
                                                   "predictor_wrong")}
                try:
                    session = await new_session(client)
                    await post(client, session, {"molecule": {"smiles": molecule["smiles"]}}, timeout=120)
                    _, run_state = await post(client, session, {
                        "intent_hint": "auto", "content": [{"type": "text", "text": QUESTION}]},
                        timeout=420)
                    tool = captured.get(session)
                    if tool is None or tool.get("status") != "completed":
                        record["error"] = (tool or {}).get("error") or f"tool not completed ({run_state['status']})"
                    else:
                        payload = tool["canonical"]
                        here = payload["rungs"]["measured_here"]
                        record.update({
                            "verdict": payload["verdict"], "mode": payload["mode"],
                            "why_undetermined": payload.get("why_undetermined"),
                            "rung_states": {k: v["state"] for k, v in payload["rungs"].items()},
                            "lookups": {k: v["state"] for k, v in payload["lookups"].items()},
                            "direct_summary": here.get("summary"),
                            "independent_origins": payload["independent_origins"],
                            "ladder_predicted": payload["predictor"]["label"],
                            "identity_resolved": payload["identity"]["resolved"],
                            "names_searched": payload["identity"]["names_searched"],
                        })
                except Exception as exc:  # noqa: BLE001 - every attempt is recorded, none dropped
                    record["error"] = f"{type(exc).__name__}: {exc}"[:300]
                record["seconds"] = round(time.monotonic() - started, 1)
                append(records, record)
                print(f"[{index}/{len(todo)}] {record.get('verdict', 'ERROR'):12} "
                      f"{record.get('mode', ''):9} wrong={record['predictor_wrong']} {record['seconds']}s",
                      flush=True)


def flag_of(record: dict) -> str:
    return record.get("verdict") or "undetermined"


def score() -> dict:
    directory = out_dir("study1")
    population = read_jsonl(directory / "heldout_predictions.jsonl")
    for row in population:
        row["predictor_wrong"] = LABEL.get(row["predicted_label"]) != row["dataset_label"]
    records = read_jsonl(directory / "records.jsonl")
    ok = [r for r in records if "error" not in r]
    errors = [r for r in records if "error" in r]
    ladder = [{"id": r["smiles"], "predictor_wrong": r["predictor_wrong"], "flag": flag_of(r),
               "domain_passed": r["applicability"] == "ok"} for r in ok]
    # The two baselines on the same predictions.
    applicability = [{"id": r["smiles"], "predictor_wrong": r["predictor_wrong"],
                      "flag": r["applicability"] != "ok", "domain_passed": r["applicability"] == "ok"}
                     for r in ok]
    direct = [r for r in ladder if next(x for x in ok if x["smiles"] == r["id"])["mode"] == "direct"]
    by_mode = {m: sum(1 for r in ok if r["mode"] == m) for m in ("direct", "indirect", "none")}
    out = {
        "population": {"n": len(population), "wrong": sum(r["predictor_wrong"] for r in population),
                       "applicability_not_ok": sum(r["applicability"] != "ok" for r in population),
                       "wrong_passed_by_applicability": sum(
                           r["predictor_wrong"] and r["applicability"] == "ok" for r in population)},
        "sample": {"attempted": len(records), "scored": len(ok), "errors": len(errors),
                   "wrong": sum(r["predictor_wrong"] for r in ok),
                   "right": sum(not r["predictor_wrong"] for r in ok)},
        "mode": by_mode,
        "coverage_direct": ds._rate(by_mode["direct"], len(ok)),
        "why_undetermined": {k: sum(1 for r in ok if r.get("why_undetermined") == k)
                             for k in sorted({r.get("why_undetermined") for r in ok} - {None})},
        "ladder_all": ds.score_flags(ladder) if ladder else None,
        "ladder_where_direct": ds.score_flags(direct) if direct else None,
        "applicability_baseline": ds.score_flags(applicability) if applicability else None,
        "caught_among_domain_passed": ds.caught_among_domain_passed(ladder),
        "verdicts": {v: sum(1 for r in ok if r.get("verdict") == v)
                     for v in ("corroborated", "defer", "undetermined")},
        "agreement_where_direct": {
            "corroborated_given_right": ds._rate(
                sum(1 for r in ok if r["mode"] == "direct" and not r["predictor_wrong"]
                    and r["verdict"] == "corroborated"),
                sum(1 for r in ok if r["mode"] == "direct" and not r["predictor_wrong"])),
            "defer_given_wrong": ds._rate(
                sum(1 for r in ok if r["mode"] == "direct" and r["predictor_wrong"]
                    and r["verdict"] == "defer"),
                sum(1 for r in ok if r["mode"] == "direct" and r["predictor_wrong"])),
        },
        "seconds_median": sorted(r.get("seconds", 0) for r in records)[len(records) // 2] if records else None,
        "errors_detail": [r["error"] for r in errors][:10],
    }
    (directory / "scorecard.json").write_text(json.dumps(out, indent=1, default=str))
    return out


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "run"
    if command in ("run", "rerun"):
        asyncio.run(run(rerun_unavailable=command == "rerun"))
    else:
        print(json.dumps(score(), indent=1, default=str))
