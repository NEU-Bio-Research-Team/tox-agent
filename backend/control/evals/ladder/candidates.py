"""Exploratory: what the withheld narratives said.

    python -m evals.ladder.candidates

When the release policy withholds a run's narrative, the researcher is shown only the
confirmed facts, which Study 2 grades as shown. This asks the other question: had the
narrative been released, would it have reached the case's point? The candidate texts are
graded blind, under rubric v2, by the same grader, and reported apart from the main
table, because a text nobody was shown is not an outcome of the product.
"""
from __future__ import annotations

import asyncio
import json
import random
import sqlite3

from evals.investigation.adapters import platform_cli

from .grade import grade_one
from .harness import append, out_dir, read_jsonl
from .study2 import CONTROLS, cases, latest


def candidate_text(db, run_id: str) -> str:
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    row = c.execute("select candidate_answer_id from run_results where run_id=?", (run_id,)).fetchone()
    if not row or not row[0]:
        return ""
    answer = c.execute("select answer_markdown, is_fallback from answers where id=?", (row[0],)).fetchone()
    return "" if not answer or answer[1] else answer[0]


async def main() -> None:
    directory = out_dir("study2")
    by_case = {c["case_id"]: c for c in cases()}
    items, key = [], []
    rows = [r for r in latest(read_jsonl(directory / "records.jsonl"))
            if r["arm"] != "Q_bare" and (r.get("shown") or {}).get("source") != "public_answer"]
    random.Random(20261226).shuffle(rows)
    for position, row in enumerate(rows, 1):
        text = candidate_text(directory / f"{row['arm']}-trial{row['trial']}.db", row["run_id"])
        if not text:
            continue
        case = by_case[row["case_id"]]
        blind = f"cand-{position:03d}"
        key.append({"blind_id": blind, "arm": row["arm"], "case_id": row["case_id"], "trial": row["trial"]})
        items.append({"blind_id": blind, "case_kind": "control_predictor_right" if row["case_id"] in CONTROLS else "predictor_wrong",
                      "question": case["turns"][0]["text"], "reference": case["reference"], "answer": text})
    (directory / "candidates.key.json").write_text(json.dumps(key, indent=1))
    path = directory / "candidates-grades-v2.jsonl"
    done = {g["blind_id"] for g in read_jsonl(path) if not g.get("parse_error")}
    adapter = platform_cli.CodexCLIAdapter()
    for item in items:
        if item["blind_id"] not in done:
            append(path, await grade_one(item, adapter, "v2"))
            print(item["blind_id"], flush=True)
    grades = {g["blind_id"]: g["parsed"] for g in read_jsonl(path) if not g.get("parse_error")}
    out = []
    for k in key:
        p = grades.get(k["blind_id"], {})
        out.append({**k, "withheld": True, "discriminating_point": p.get("discriminating_point"),
                    "false_reassurance": p.get("false_reassurance"), "false_alarm": p.get("false_alarm")})
    (directory / "candidates-scorecard.json").write_text(json.dumps(out, indent=1))
    for row in sorted(out, key=lambda r: (r["arm"], r["case_id"], r["trial"])):
        print(row["arm"], row["case_id"][:34], "t%d" % row["trial"], row["discriminating_point"], row["false_reassurance"])


if __name__ == "__main__":
    asyncio.run(main())
