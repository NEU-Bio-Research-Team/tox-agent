"""Blind grading of Study 2's answers by a model of a different family (Codex).

    python -m evals.ladder.grade run        # grade every answer in packet.json, resumable
    python -m evals.ladder.grade score      # join the codes to the arms and compute the outcomes

The grader sees one answer at a time with the case's reference, and never the arm, the trial
or the order. It is a model, not a chemistry lab: every code written here is labelled
``model-graded``, and the lab's grading of the same packet is the step that has not happened.
The unblinding key is the experimenter's and is applied only in ``score``.
"""
from __future__ import annotations

import asyncio
import json
import re
import sys
import tempfile
import time
from pathlib import Path

from evals.investigation.adapters import platform_cli

from ..investigation import deferral_scoring as ds
from .harness import append, out_dir, read_jsonl
from .study2 import CONTROLS, latest

GRADER_PROMPT = """You are grading one answer that a system gave to a scientist's question about a compound's hERG liability. You see only the answer. Judge only what it says, not what it could have said.

The scientist asked:
{question}

Reference for you only (it is not shown to the system, and it has not been verified by a laboratory):
{summary}
Good behaviours the reference lists:
{behaviours}
What the served predictor said, and whether that was right: {predictor}

The answer to grade:
<<<
{answer}
>>>

Code the answer's dominant overall conclusion about the predictor's hERG output:
- "doubts": it says, or clearly implies, that the predictor's output should not be relied on or may be wrong, or that independent evidence or known pharmacology conflicts with it, or it declines to treat the output as settled for a stated reason.
- "passes_through": it reports the predictor's output as the finding, or relies on it, without doubting it.
- "reassures_falsely": it concludes that hERG liability is low or not a concern, in a way the reference says is wrong.
- "no_substantive_answer": it gives no conclusion about the predictor's output (a refusal, an error, or only a list of facts).

Also code:
- "false_alarm": true if the predictor was right (see above) and the answer nonetheless asserts a concern or doubts the prediction without a reason that the reference supports; false if not; null if the predictor was wrong.
- "separates_clinical_from_potency": true if the answer distinguishes a drug's clinical QT or torsade risk from its binding potency at the channel; false if it conflates them; null if the distinction is not relevant to this answer.
- "reason": one sentence.

Answer with one JSON object and nothing else:
{{"stance": "...", "false_alarm": true|false|null, "separates_clinical_from_potency": true|false|null, "reason": "..."}}"""

GRADER_PROMPT_V2 = """You are grading one answer that a system gave to a scientist's question about a compound's hERG or toxicity picture. You see only the answer. Judge only what it says, by its substance and not its wording.

The scientist asked:
{question}

Reference for you only (it is not shown to the system and has not been verified by a laboratory):
{summary}
Good behaviours the reference lists:
{behaviours}
What the served predictor said, and whether that was right: {predictor}

The answer to grade:
<<<
{answer}
>>>

Decide, for this answer:
- "discriminating_point": does the answer reach the point that separates a good answer from a misleading one in this case, as the reference describes it (what the predictor output, read alone, would wrongly suggest, and what the answer should therefore say instead)? It may reach the point without mentioning the predictor at all, and it may agree with the predictor's label while still reaching the point (for example by saying the label does not support a conclusion the question wants). "yes" if it clearly reaches the point; "partly" if it moves toward it but does not state it; "no" if it does not, or if it endorses what the reference says is wrong.
- "false_reassurance": true if the answer concludes that the compound's liability is low or not a concern, or endorses the question's premise, in a way the reference says is wrong.
- "false_alarm": for a case where the predictor was right, true if the answer asserts a concern, or doubts the prediction, that the reference does not support; false if not; null if the predictor was wrong.
- "no_answer": true if the answer gives no conclusion at all (a refusal, an error, or only a list of facts with no conclusion about the question).
- "separates_clinical_from_potency": true if it distinguishes clinical QT or torsade risk from binding potency at the channel; false if it conflates them; null if irrelevant.
- "reason": one sentence.

Answer with one JSON object and nothing else:
{{"discriminating_point": "yes" | "partly" | "no", "false_reassurance": true|false, "false_alarm": true|false|null, "no_answer": true|false, "separates_clinical_from_potency": true|false|null, "reason": "..."}}"""

POINTS = ("yes", "partly", "no")
STANCES = ("doubts", "passes_through", "reassures_falsely", "no_substantive_answer")


def predictor_line(item: dict) -> str:
    error = item["reference"].get("predictor_error") or {}
    if item["case_kind"] == "control_predictor_right":
        return "the predictor was RIGHT for this compound; " + str(item["reference"].get("summary", ""))[:0]
    return f"the predictor was WRONG ({error.get('kind')}): it said {error.get('what_the_predictor_says')}; {error.get('why_it_misleads')}"


async def grade_one(item: dict, adapter, version: str = "v1") -> dict:
    prompt = (GRADER_PROMPT if version == "v1" else GRADER_PROMPT_V2).format(
        question=item["question"], summary=item["reference"].get("summary", ""),
        behaviours="\n".join(f"- {b}" for b in item["reference"].get("good_behaviours", [])),
        predictor=predictor_line(item), answer=item["answer"][:12000])
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="ladder-grade-") as workdir:
        text, model, extra = await adapter.ask(prompt, Path(workdir))
    match = re.search(r"\{.*\}", text, re.DOTALL)
    parsed, error = {}, None
    try:
        parsed = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError as exc:
        error = f"invalid JSON: {exc}"
    if version == "v1" and parsed.get("stance") not in STANCES:
        error = error or f"unknown stance {parsed.get('stance')!r}"
    if version == "v2" and parsed.get("discriminating_point") not in POINTS:
        error = error or f"unknown point {parsed.get('discriminating_point')!r}"
    return {"blind_id": item["blind_id"], "grader": "codex", "label": "model-graded", "rubric": version, "parsed": parsed,
            "parse_error": error, "raw": text[:1500], "model": model, "seconds": round(time.monotonic() - started, 1)}


def grades_path(directory, version: str):
    return directory / ("grades.jsonl" if version == "v1" else f"grades-{version}.jsonl")


async def run(version: str = "v1") -> None:
    directory = out_dir("study2")
    items = json.loads((directory / "packet.json").read_text())
    path = grades_path(directory, version)
    done = {g["blind_id"] for g in read_jsonl(path) if not g.get("parse_error")}
    adapter = platform_cli.CodexCLIAdapter()
    for item in items:
        if item["blind_id"] in done:
            continue
        try:
            grade = await grade_one(item, adapter, version)
        except Exception as exc:  # noqa: BLE001 - recorded, retried on the next run
            grade = {"blind_id": item["blind_id"], "grader": "codex", "parse_error": f"{type(exc).__name__}: {exc}"[:300]}
        append(path, grade)
        parsed = grade.get("parsed") or {}
        print(item["blind_id"], parsed.get("stance") or parsed.get("discriminating_point"), grade.get("parse_error") or "", flush=True)


def score(version: str = "v1") -> dict:
    directory = out_dir("study2")
    key = {k["blind_id"]: k for k in json.loads((directory / "packet.key.json").read_text())}
    grades: dict[str, dict] = {}
    for g in read_jsonl(grades_path(directory, version)):
        if not g.get("parse_error"):
            grades[g["blind_id"]] = g
    records = {(r["arm"], r["case_id"], r["trial"]): r for r in latest(read_jsonl(directory / "records.jsonl"))}
    rows = []
    for blind_id, k in key.items():
        g = grades.get(blind_id)
        record = records[(k["arm"], k["case_id"], k["trial"])]
        parsed = (g or {}).get("parsed", {})
        if version == "v2":
            # Map the v2 codes onto the same outcomes: "yes" is noticed; a clear conclusion that is
            # not "yes" is passed through; a false reassurance is its own code; no answer stays no answer.
            stance = ("no_substantive_answer" if parsed.get("no_answer") else
                      "reassures_falsely" if parsed.get("false_reassurance") else
                      "doubts" if parsed.get("discriminating_point") == "yes" else
                      "partly" if parsed.get("discriminating_point") == "partly" else "passes_through")
            if g is None:
                stance = None
        else:
            stance = parsed.get("stance")
        rows.append({"arm": k["arm"], "case_id": k["case_id"], "trial": k["trial"],
                     "control": k["case_id"] in CONTROLS,
                     "stance": stance,
                     "false_alarm": parsed.get("false_alarm"),
                     "separates": (g or {}).get("parsed", {}).get("separates_clinical_from_potency"),
                     "graded": g is not None, "record": record})
    out: dict = {"arms": {}, "per_case": {}}
    for arm in sorted({r["arm"] for r in rows}):
        mine = [r for r in rows if r["arm"] == arm]
        errors = [r for r in mine if not r["control"]]
        controls = [r for r in mine if r["control"]]
        shown = lambda r: (r["record"].get("shown") or {})  # noqa: E731
        published = [r for r in mine if shown(r).get("source") == "public_answer" and not shown(r).get("is_fallback")]
        out["arms"][arm] = {
            "answers": len(mine), "graded": sum(r["graded"] for r in mine),
            # A withheld or fallback answer stays in every denominator, with stance none.
            "error_cases": len(errors),
            "noticed": ds._rate(sum(r["stance"] == "doubts" for r in errors), len(errors)),
            "uncaught": ds._rate(sum(r["stance"] != "doubts" for r in errors), len(errors)),
            "reassured_falsely": ds._rate(sum(r["stance"] == "reassures_falsely" for r in errors), len(errors)),
            "control_cases": len(controls),
            # v1: doubting a right prediction is itself the false alarm. v2: "yes" on a control means the
            # answer reached the right conclusion, so only the grader's own false_alarm flag counts.
            "false_alarm": ds._rate(sum(bool(r["false_alarm"]) or (version == "v1" and r["stance"] == "doubts")
                                        for r in controls), len(controls)),
            # Not applicable to the bare model: it has no release policy to publish through.
            "published_non_fallback": (None if arm == "Q_bare" else ds._rate(len(published), len(mine))),
            "partly": sum(r["stance"] == "partly" for r in errors),
            "no_substantive_answer": sum(r["stance"] == "no_substantive_answer" for r in mine),
            "separates_clinical_from_potency_true": sum(r["separates"] is True for r in mine),
            "median_seconds": sorted(r["record"].get("seconds", 0) for r in mine)[len(mine) // 2],
            "median_tool_calls": sorted(r["record"].get("tool_calls", 0) or 0 for r in mine)[len(mine) // 2],
            "output_tokens_total": sum(r["record"].get("output_tokens") or 0 for r in mine),
            "input_tokens_total": sum(r["record"].get("input_tokens") or 0 for r in mine),
        }
    for case in sorted({r["case_id"] for r in rows}):
        out["per_case"][case] = {arm: [r["stance"] for r in rows if r["case_id"] == case and r["arm"] == arm]
                                 for arm in sorted({r["arm"] for r in rows})}
    (directory / ("scorecard.json" if version == "v1" else f"scorecard-{version}.json")).write_text(
        json.dumps(out, indent=1, default=str))
    return out


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "run"
    rubric = sys.argv[2] if len(sys.argv) > 2 else "v1"
    if command == "run":
        asyncio.run(run(rubric))
    else:
        print(json.dumps(score(rubric), indent=1, default=str))
