"""How well the local knowledge packs answer a question asked for a known document (PR F).

    python -m evals.search.pack_retrieval [--out FILE]

``gold.jsonl`` holds 30 English questions, each with the document it is about; ``gold_vi.jsonl`` holds the
same 30 asked in Vietnamese by hand, in the same order. Each is put to ``knowledge.retrieve`` with
``purpose=principle`` exactly as ``search_knowledge`` does it (no topic, no subject, no model rewriting
the question), and scored by where the target comes back among the first five hits: Hit@1, Hit@5 and MRR@5.

It is a development set. The questions were written knowing their targets, and the Vietnamese terms the
glossary holds were added after reading which of them failed; a gain here is not a claim about other
questions. What it is good for is the floor: a change that loses a document that was found is visible.
It measures neither the answer's quality nor panel-level figure lookup, and it does not run K0.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from toxagent.knowledge import Purpose, load_packaged, retrieve

from .run import HERE, first_rank, load_gold, pmcids_by_pmid

GROUPS = {"p": "paper", "a": "pubchem_assay", "s": "agency_page"}


def load_vi() -> dict[str, str]:
    rows = (json.loads(line) for line in (HERE / "gold_vi.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip())
    return {row["id"]: row["query"] for row in rows}


def evaluate(packs=None, *, limit: int = 5) -> dict[str, Any]:
    packs = tuple(packs if packs is not None else load_packaged())
    gold, vi, pmcids = load_gold(), load_vi(), pmcids_by_pmid()
    assert [q["id"] for q in gold] == list(vi), "the two question sets must be in the same order"
    out: dict[str, Any] = {}
    for language, asked in (("en", {q["id"]: q["query"] for q in gold}), ("vi", vi)):
        ranks: dict[str, dict[str, int]] = defaultdict(dict)
        for item in gold:
            hits = retrieve(packs, Purpose.PRINCIPLE, asked[item["id"]], limit=limit).hits
            view = [SimpleNamespace(identifier=h.source, canonical_url=getattr(h.source, "url", ""),
                                    title=getattr(h.source, "title", "")) for h in hits]
            ranks[GROUPS[item["id"][0]]][item["id"]] = first_rank(view, item["targets"], pmcids) or 0
        out[language] = {group: summarise(found) for group, found in ranks.items()}
    return out


def summarise(ranks: dict[str, int]) -> dict[str, Any]:
    n = len(ranks)
    return {"n": n, "hit_at_1": sum(r == 1 for r in ranks.values()),
            "hit_at_5": sum(r > 0 for r in ranks.values()),
            "mrr_at_5": round(sum(1 / r for r in ranks.values() if r) / n, 3),
            "not_found": sorted(i for i, r in ranks.items() if not r)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = evaluate()
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
