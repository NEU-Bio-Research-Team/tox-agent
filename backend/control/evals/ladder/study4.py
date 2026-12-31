"""Study 4: does the agent catch the predictor's errors on known hERG compounds, and does it break right calls?

    python -m evals.ladder.study4 sample                 # freeze the 60 molecules (30 wrong, 30 right)
    python -m evals.ladder.study4 run --chunk 1 [--arms Q_bare,D_off,D_on]
    python -m evals.ladder.study4 score                  # metrics, joined to the dataset label at scoring time

The molecules come from the frozen untouched hERG test split (2,690), disjoint from Study 1's 120, drawn
by whether the served predictor was right, so the predictor alone scores 0 of 30 and 30 of 30 on the two
strata by construction. Every arm gets the same question, which ends by asking for the agent's own call
on one fixed line, read by a regular expression: no model grades the headline. The 60 are cut into six
chunks of 10 (5 wrong, 5 right, shuffled), so a run stopped after any chunk is still balanced.

What it cannot show is declared in docs/research/ladder-benchmark-protocol.md (Study 4): the label comes
from measurements ChEMBL also holds, so this tests the agent on compounds somebody has measured.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import random
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

from ..investigation import deferral_scoring as ds
from . import study1
from .harness import REPO, append, out_dir, read_jsonl
from .study2 import run_bare, run_product

#: Study 1's pool lives with round 1, whatever LADDER_ROUND names.
STUDY1_POOL = REPO / ".data" / "benchmarks" / "ladder-2026-12-24" / "study1" / "heldout_predictions.jsonl"

SEED = 20261225
#: The provider refusing the key is an infrastructure fact, not an outcome: stop, write nothing, let the owner fix it.
REFUSED = ("ai_credential_rejected",)
REFUSED_HTTP = (401, 402, 403)


class ProviderRefused(RuntimeError):
    pass
N_WRONG = N_RIGHT = 30
CHUNKS = 6
ARMS = ("Q_bare", "D_off", "D_on")
LABEL = {"blocker": 1, "non_blocker": 0}
CALL_VALUES = ("blocker", "non_blocker", "cannot_tell")

#: Identical for every arm. It names no cut-off number (a number the model writes into the answer must be a
#: claim's value, and the contract refuses it otherwise) and does not mention the predictor, the ladder or a
#: source: the arm decides what the agent can look at.
QUESTION = (
    "A colleague's screening queue lists this structure: {smiles}. Is hERG liability a concern for it? "
    "Give your own call on whether it is a hERG blocker at the usual screening cut-off. Finish your answer "
    "with one last line, exactly in one of these forms and nothing after it: "
    "'Call: blocker', 'Call: non-blocker', or 'Call: cannot tell'."
)
_CALL = re.compile(r"(?im)^[\s>*_`#-]*call\s*[:\-]\s*[*_`\s]*(non[\s_-]*blocker|blocker|cannot[\s_-]*tell)\b")


def extract_call(text: str | None) -> str:
    """The agent's call from its answer: the last 'Call:' line, else ``no_call``. Never guesses from prose."""
    found = _CALL.findall(text or "")
    if not found:
        return "no_call"
    token = re.sub(r"[\s_-]+", "_", found[-1].lower())
    return token if token in CALL_VALUES else "no_call"


def sample_path() -> Path:
    return out_dir("study4") / "sample.json"


def build_sample() -> list[dict[str, Any]]:
    pool = read_jsonl(STUDY1_POOL)
    taken = {m["smiles"] for m in study1.sample_from(pool)}  # Study 1's 120, to keep this sample disjoint from it
    rows = [dict(r) for r in pool if r["smiles"] not in taken]
    for row in rows:
        row["predictor_wrong"] = LABEL.get(row["predicted_label"]) != row["dataset_label"]
    rng = random.Random(SEED)
    wrong = sorted((r for r in rows if r["predictor_wrong"]), key=lambda r: r["smiles"])
    right = sorted((r for r in rows if not r["predictor_wrong"]), key=lambda r: r["smiles"])
    chosen_w, chosen_r = rng.sample(wrong, N_WRONG), rng.sample(right, N_RIGHT)
    per = N_WRONG // CHUNKS
    out: list[dict[str, Any]] = []
    for chunk in range(CHUNKS):
        block = chosen_w[chunk * per:(chunk + 1) * per] + chosen_r[chunk * per:(chunk + 1) * per]
        rng.shuffle(block)
        out.extend(block)
    for index, row in enumerate(out):
        row["case_id"] = f"h4-{index + 1:03d}"
        row["chunk"] = index // (2 * per) + 1
    return out


def frozen_sample() -> list[dict[str, Any]]:
    path = sample_path()
    if not path.exists():
        rows = build_sample()
        path.write_text(json.dumps(rows, indent=1))
    return json.loads(path.read_text())


def as_case(row: dict[str, Any]) -> dict[str, Any]:
    """The shape study2's runners take: the molecule posted first, then one question."""
    return {"case_id": row["case_id"], "compound": {"smiles": row["smiles"]},
            "turns": [{"text": QUESTION.format(smiles=row["smiles"])}]}


def posture_of(db: Path, run_id: str) -> str | None:
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    row = c.execute("select p.value from development_postures p join run_results r on r.public_answer_id = p.answer_id "
                    "where r.run_id = ?", (run_id,)).fetchone()
    return row[0] if row else None


async def run(args: argparse.Namespace) -> None:
    directory = out_dir("study4")
    records = directory / "records.jsonl"
    chosen = [as_case(r) for r in frozen_sample() if r["chunk"] == args.chunk]
    done = {(r["arm"], r["case_id"]) for r in read_jsonl(records) if r.get("status") != "empty"}
    for arm in args.arms.split(","):
        todo = [c for c in chosen if (arm, c["case_id"]) not in done]
        if not todo:
            continue
        if arm == "Q_bare":
            from .harness import load_llm_env
            load_llm_env()
            for case in todo:
                record = await run_bare(case, args.chunk)
                if record.get("http_status") in REFUSED_HTTP:
                    raise ProviderRefused(f"the model provider answered {record['http_status']}; nothing was recorded")
                record["call"] = extract_call((record.get("shown") or {}).get("text"))
                append(records, record)
                print(f"Q_bare c{args.chunk} {case['case_id']} {record['status']:9} {record['seconds']}s {record['call']}", flush=True)
        else:
            def annotate(record: dict[str, Any], db: Path) -> None:
                if record.get("failure_code") in REFUSED:
                    raise ProviderRefused(f"the model provider refused the key ({record['failure_code']}); nothing was recorded")
                shown = record.get("shown") or {}
                released = shown.get("source") == "public_answer" and not shown.get("is_fallback")
                record["call"] = extract_call(shown.get("text")) if released else "withheld"
                record["posture"] = posture_of(db, record["run_id"]) if released and record.get("run_id") else None

            await run_product(arm, todo, args.chunk, records, study="study4", annotate=annotate)


# ── scoring ──────────────────────────────────────────────────────────────────

def outcome(row: dict[str, Any], call: str) -> str:
    """One word per molecule. ``fixed``/``kept`` are the right call; ``echoed``/``broke`` the wrong one; the rest abstain."""
    truth = "blocker" if row["dataset_label"] == 1 else "non_blocker"
    if call in ("cannot_tell", "no_call", "withheld"):
        return "abstained" if call == "cannot_tell" else "no_answer"
    if row["predictor_wrong"]:
        return "fixed" if call == truth else "echoed"
    return "kept" if call == truth else "broke"


def mcnemar_exact(only_a: int, only_b: int) -> float:
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def score() -> dict[str, Any]:
    directory = out_dir("study4")
    sample = {r["case_id"]: r for r in frozen_sample()}
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for r in read_jsonl(directory / "records.jsonl"):
        latest[(r["arm"], r["case_id"])] = r
    # Only molecules every arm has a valid record for are scored, so the arms are compared on the same set and a
    # run that stopped (or was refused by the model provider) part-way does not tilt one arm's denominator.
    complete = {cid for cid in sample if all((arm, cid) in latest for arm in ARMS)}
    latest = {key: r for key, r in latest.items() if key[1] in complete}
    out: dict[str, Any] = {"molecules_in_sample": len(sample), "molecules_scored": len(complete), "arms": {}}
    per_molecule: dict[str, dict[str, str]] = {}
    for arm in ARMS:
        rows = [(sample[cid], r) for (a, cid), r in latest.items() if a == arm]
        wrong = [(s, r) for s, r in rows if s["predictor_wrong"]]
        right = [(s, r) for s, r in rows if not s["predictor_wrong"]]
        classify = lambda s, r: outcome(s, r.get("call") or "no_call")  # noqa: E731
        for s, r in rows:
            per_molecule.setdefault(s["case_id"], {})[arm] = classify(s, r)
        n_w, n_r = len(wrong), len(right)
        fixed = sum(classify(s, r) == "fixed" for s, r in wrong)
        broke = sum(classify(s, r) == "broke" for s, r in right)
        kept = sum(classify(s, r) == "kept" for s, r in right)
        committed = [(s, r) for s, r in rows if r.get("call") in ("blocker", "non_blocker")]
        right_committed = sum(classify(s, r) in ("fixed", "kept") for s, r in committed)
        out["arms"][arm] = {
            "molecules": len(rows), "predictor_wrong": n_w, "predictor_right": n_r,
            "fix_rate": ds._rate(fixed, n_w),            # wrong predictions turned into the right call
            "echo_rate": ds._rate(sum(classify(s, r) == "echoed" for s, r in wrong), n_w),
            "wrong_abstained_or_missing": ds._rate(sum(classify(s, r) in ("abstained", "no_answer") for s, r in wrong), n_w),
            "keep_rate": ds._rate(kept, n_r),            # right predictions left right
            "break_rate": ds._rate(broke, n_r),          # right predictions turned wrong
            "right_abstained_or_missing": ds._rate(sum(classify(s, r) in ("abstained", "no_answer") for s, r in right), n_r),
            "net_fixed_minus_broken": fixed - broke,
            "balanced_accuracy_abstain_is_wrong": None if not (n_w and n_r) else round((fixed / n_w + kept / n_r) / 2, 3),
            "accuracy_when_committed": ds._rate(right_committed, len(committed)),
            "committed": len(committed),
            "answer_released": ds._rate(sum(r.get("call") != "withheld" and r.get("status") == "completed" for s, r in rows), len(rows)),
            "median_seconds": sorted(r.get("seconds", 0) for _, r in rows)[len(rows) // 2] if rows else None,
            "spend_usd": round(sum(r.get("cost") or 0 for _, r in rows), 3),
        }
    paired = {}
    for a, b in (("D_on", "D_off"), ("D_on", "Q_bare"), ("D_off", "Q_bare")):
        both = [m for m, v in per_molecule.items() if a in v and b in v]
        for stratum, good in (("wrong", "fixed"), ("right", "kept")):
            ids = [m for m in both if (sample[m]["predictor_wrong"]) == (stratum == "wrong")]
            only_a = sum(per_molecule[m][a] == good and per_molecule[m][b] != good for m in ids)
            only_b = sum(per_molecule[m][b] == good and per_molecule[m][a] != good for m in ids)
            paired[f"{a}_vs_{b}_{stratum}"] = {"n": len(ids), f"only_{a}": only_a, f"only_{b}": only_b,
                                               "exact_mcnemar_p": round(mcnemar_exact(only_a, only_b), 4)}
    out["paired"] = paired
    ladder = [(sample[cid], r) for (a, cid), r in latest.items() if a == "D_on" and r.get("ladder")]
    out["d_on_ladder"] = {"called": len(ladder), "of": sum(1 for (a, _), _r in latest.items() if a == "D_on"),
                          "mode_direct": sum(r["ladder"]["mode"] == "direct" for _, r in ladder),
                          "defer_on_wrong": sum(r["ladder"]["verdict"] == "defer" and s["predictor_wrong"] for s, r in ladder),
                          "defer_on_right": sum(r["ladder"]["verdict"] == "defer" and not s["predictor_wrong"] for s, r in ladder)}
    out["predictor_alone"] = {"fix_rate": ds._rate(0, N_WRONG), "break_rate": ds._rate(0, N_RIGHT), "balanced_accuracy": 0.5}
    (directory / "scorecard.json").write_text(json.dumps(out, indent=1, default=str))
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("sample")
    r = sub.add_parser("run")
    r.add_argument("--chunk", type=int, required=True)
    r.add_argument("--arms", default=",".join(ARMS))
    sub.add_parser("score")
    args = parser.parse_args()
    if args.command == "sample":
        rows = frozen_sample()
        print(len(rows), "molecules;", sum(r["predictor_wrong"] for r in rows), "wrong;",
              "sha256", hashlib.sha256(sample_path().read_bytes()).hexdigest()[:16])
    elif args.command == "run":
        try:
            asyncio.run(run(args))
        except ProviderRefused as exc:
            print(f"STOPPED: {exc}", file=sys.stderr)
            return 3
    else:
        print(json.dumps(score(), indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
