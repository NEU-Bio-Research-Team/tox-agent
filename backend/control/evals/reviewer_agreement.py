"""False accept and false block of the release gate's checkers, per claim type (#72, §9.2).

"The LLM review step is not an independent expert because its prompt or model
changed. It is a checker whose false accept and false block must be measured
against human gold." This measures both checkers the gate now has — code and
the reviewer — against gold labels a scientific owner writes.

Inputs:

* verdicts: what the gate recorded, one row per claim —
  ``{"claim_id", "verdict", "checked_by": "code"|"reviewer", "claim_type"}``
  (``decision_state.claim_review.rounds[].verdicts`` of a run);
* gold: ``{claim_id: "supported" | "not_supported"}``, from a human who saw
  the claim and its sources. ``partially_supported`` gold counts as
  not_supported: a claim that overstates its scope should be blocked.

A **false accept** is a ``supported`` verdict on a claim gold says is not; a
**false block** is a verdict the *policy* blocks on, on a claim gold says is
supported. Which verdicts block is the declared release policy's rule, read from the
same table the gate uses (``strict-reviewed-v1`` blocks ``not_supported`` only;
``strict-reviewed-v2`` also ``partially_supported``), and the result names the policy
and the set, so the rates are of the policy that was deployed and not of a
hard-coded one. ``cannot_judge`` is counted apart: it neither accepts nor blocks.

    python -m evals.reviewer_agreement verdicts.json gold.json --policy strict-reviewed-v2

``--policy`` defaults to ``TOXAGENT_RELEASE_POLICY`` when that is set; with neither it
is an error, rather than a guess.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

from toxagent.application.investigation.release_gate import blocking_verdicts_for
from toxagent.platform.config import RELEASE_POLICIES

#: The policy measured when a caller does not say: the public one, whose blocking set
#: is what this module counted before it named a policy.
DEFAULT_POLICY = "strict-reviewed-v2"


def agreement(verdicts: Iterable[Mapping[str, Any]], gold: Mapping[str, str],
              *, policy: str = DEFAULT_POLICY) -> dict[str, Any]:
    if policy not in RELEASE_POLICIES:
        raise ValueError(f"policy {policy!r} is not one of {RELEASE_POLICIES}")
    blocking = blocking_verdicts_for(policy)
    cells: dict[tuple[str, str], dict[str, int]] = defaultdict(
        lambda: {"n": 0, "false_accept": 0, "false_block": 0, "cannot_judge": 0,
                 "gold_supported": 0, "gold_not_supported": 0}
    )
    unlabelled = 0
    for row in verdicts:
        label = gold.get(row["claim_id"])
        if label is None:
            unlabelled += 1
            continue
        truth = "supported" if label == "supported" else "not_supported"
        for key in ((row.get("checked_by", "reviewer"), row.get("claim_type", "unknown")),
                    (row.get("checked_by", "reviewer"), "all")):
            cell = cells[key]
            cell["n"] += 1
            cell[f"gold_{truth}"] += 1
            verdict = row.get("verdict")
            if verdict == "cannot_judge":
                cell["cannot_judge"] += 1
            elif verdict in blocking:
                if truth == "supported":
                    cell["false_block"] += 1
            elif verdict in ("supported", "partially_supported") and truth == "not_supported":
                # Whatever the policy lets through is accepted: under v1 that includes
                # partially_supported.
                cell["false_accept"] += 1
    table = []
    for (checker, claim_type), cell in sorted(cells.items()):
        table.append({
            "checker": checker, "claim_type": claim_type, **cell,
            # Rates over the gold class each error can occur in.
            "false_accept_rate": (cell["false_accept"] / cell["gold_not_supported"]
                                  if cell["gold_not_supported"] else None),
            "false_block_rate": (cell["false_block"] / cell["gold_supported"]
                                 if cell["gold_supported"] else None),
        })
    return {"policy": policy, "blocking_verdicts": sorted(blocking),
            "table": table, "unlabelled": unlabelled,
            "note": "rates are over gold labels from a human; without gold there is no measurement"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("verdicts", type=Path)
    parser.add_argument("gold", type=Path)
    parser.add_argument("--policy", choices=RELEASE_POLICIES,
                        default=os.environ.get("TOXAGENT_RELEASE_POLICY") or None,
                        help="the release policy whose blocking verdicts define a false block")
    args = parser.parse_args(argv)
    if args.policy is None:
        parser.error("--policy is required when TOXAGENT_RELEASE_POLICY is not set")
    print(json.dumps(agreement(json.loads(args.verdicts.read_text()),
                               json.loads(args.gold.read_text()), policy=args.policy), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
