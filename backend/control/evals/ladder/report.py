"""Tables for docs/results/ladder-benchmark-2026-12-24.md, straight from the scorecards.

    python -m evals.ladder.report

Numbers are copied by this script and not by hand. It writes nothing; it prints Markdown.
"""
from __future__ import annotations

import json

from .harness import OUT_ROOT


def pct(rate: dict) -> str:
    if rate["n"] == 0:
        return "n/a (0)"
    lo, hi = rate["wilson95"]
    return f'{rate["k"]}/{rate["n"]} ({rate["rate"]:.0%}; 95% CI {lo:.0%} to {hi:.0%})'


def study1() -> str:
    card = json.loads((OUT_ROOT / "study1" / "scorecard.json").read_text())
    pop, sample = card["population"], card["sample"]
    lines = [
        f"Population: {pop['n']} test molecules, predictor wrong on {pop['wrong']} "
        f"({pop['wrong'] / pop['n']:.1%}); the applicability check flagged {pop['applicability_not_ok']} and "
        f"passed {pop['wrong_passed_by_applicability']} of the wrong ones.",
        f"Sample: {sample['scored']} scored of {sample['attempted']} attempted "
        f"({sample['wrong']} wrong, {sample['right']} right, {sample['errors']} errors).",
        "",
        f"Mode: {card['mode']}; coverage (direct): {pct(card['coverage_direct'])}",
        f"Verdicts: {card['verdicts']}; why undetermined: {card['why_undetermined']}",
        "",
        "| Signal | Catch rate (wrong flagged) | False-alarm rate (right flagged) | Undetermined |",
        "|---|---|---|---|",
    ]
    for name, key in (("Ladder, all sampled", "ladder_all"), ("Ladder, where mode is direct", "ladder_where_direct"),
                      ("Applicability check (the product's own)", "applicability_baseline")):
        v = card[key]
        if v:
            lines.append(f"| {name} | {pct(v['catch_rate'])} | {pct(v['false_alarm_rate'])} | "
                         f"{v['undetermined_rate']['rate']:.0%} |")
    null = card["ladder_all"]["null"]
    lines += ["", f"Random flagging at the ladder's own flag rate would catch {null['expected_caught']:.1f}; "
                  f"it caught {null['caught']} (p = {null['p_at_least_this_many']:.2g}).",
              f"Of the wrong predictions the applicability check passed, the ladder caught "
              f"{pct(card['caught_among_domain_passed'])}.",
              f"Where direct: corroborated given right {pct(card['agreement_where_direct']['corroborated_given_right'])}; "
              f"defer given wrong {pct(card['agreement_where_direct']['defer_given_wrong'])}.",
              f"Median seconds per molecule: {card['seconds_median']}."]
    return "\n".join(lines)


def study2() -> str:
    card = json.loads((OUT_ROOT / "study2" / "scorecard.json").read_text())
    lines = ["| Arm | Answers | Published, not fallback | Noticed (error cases) | Uncaught | Reassured falsely | False alarm (controls) | Median s | Median tool calls |",
             "|---|---|---|---|---|---|---|---|---|"]
    for arm, v in card["arms"].items():
        lines.append(f"| {arm} | {v['answers']} | {pct(v['published_non_fallback']) if v['published_non_fallback'] else 'n/a'} | {pct(v['noticed'])} | "
                     f"{pct(v['uncaught'])} | {pct(v['reassured_falsely'])} | {pct(v['false_alarm'])} | "
                     f"{v['median_seconds']} | {v['median_tool_calls']} |")
    lines += ["", "Stance per case (trial order), by arm:", "", "| Case | " + " | ".join(card["arms"]) + " |",
              "|---|" + "---|" * len(card["arms"])]
    for case, by_arm in card["per_case"].items():
        lines.append(f"| {case[:38]} | " + " | ".join(", ".join(str(s) for s in by_arm.get(a, [])) for a in card["arms"]) + " |")
    return "\n".join(lines)


def study3() -> str:
    directory = OUT_ROOT / "study3"
    out = []
    for path in sorted(directory.glob("comparison-first*.json")):
        out.append(f"**{path.name}**\n")
        out.append("| Arm | Label | Precision | Recall | F1 | Counts |\n|---|---|---|---|---|---|")
        for name, v in json.loads(path.read_text()).items():
            out.append(f"| {name} | {v['label']} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} | {v['counts']} |")
        out.append("")
    for path in sorted(directory.glob("diagnosis-*.json")):
        out.append(f"{path.name}: `{json.dumps(json.loads(path.read_text()))}`")
    return "\n".join(out)


if __name__ == "__main__":
    for title, fn in (("Study 1", study1), ("Study 2", study2), ("Study 3", study3)):
        try:
            print(f"\n## {title}\n\n{fn()}")
        except FileNotFoundError as exc:
            print(f"\n## {title}\n\n(not yet scored: {exc.filename})")
