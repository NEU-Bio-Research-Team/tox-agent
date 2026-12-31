"""Build the reference-compounds table the answer figures set a molecule beside.

    python scripts/build_reference_compounds.py            # writes the JSON, prints a summary
    python scripts/build_reference_compounds.py --check    # reads it back and re-checks identities

Each compound's hERG IC50 values come from ChEMBL through the same provider and the same
comparability rule the evidence ladder uses for the analysed molecule (`_record`), so a reference
value and a measured value of the user's molecule mean the same thing: an exact IC50 on human hERG
in a comparable assay. A bound (`>`, `<`) is not a point and is left out. Values are taken once per
document (the median within a document), then the median over documents is the one number shown.

Identity is checked, not assumed: the InChIKey is computed from the SMILES written below and ChEMBL
must answer with the expected preferred name, or the script stops. A wrong structure cannot enter
the table silently.

The table is committed. It is data about the world, reviewed in a diff and the same on every start,
never fetched while a reader waits for an answer.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path
from types import SimpleNamespace

from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toxagent.domain import standing as st  # noqa: E402
from toxagent.domain.evidence_relation import Comparability  # noqa: E402
from toxagent.platform.config import IndependentEvidenceSettings  # noqa: E402
from toxagent.research.providers.chembl import ChemblProvider  # noqa: E402
from toxagent.application.investigation.standing_assessment import _record  # noqa: E402

OUT = ROOT / "src" / "toxagent" / "report" / "reference" / "herg_ic50_v1.json"

#: Chosen to span the range a reader needs to place a molecule against: nanomolar blockers a
#: regulator withdrew drugs for, through to drugs whose block is weak. (name as ChEMBL prefers it, SMILES)
COMPOUNDS: tuple[tuple[str, str], ...] = (
    ("DOFETILIDE", "CS(=O)(=O)Nc1ccc(CCN(C)CCOc2ccc(NS(C)(=O)=O)cc2)cc1"),
    ("ASTEMIZOLE", "COc1ccc(CCN2CCC(Nc3nc4ccccc4n3Cc3ccc(F)cc3)CC2)cc1"),
    ("TERFENADINE", "CC(C)(C)c1ccc(cc1)C(O)CCCN1CCC(CC1)C(O)(c1ccccc1)c1ccccc1"),
    ("CISAPRIDE", "COC1CN(CCCOc2ccc(F)cc2)CCC1NC(=O)c1cc(Cl)c(N)cc1OC"),
    ("HALOPERIDOL", "OC1(CCN(CCCC(=O)c2ccc(F)cc2)CC1)c1ccc(Cl)cc1"),
    ("CHLORPROMAZINE", "CN(C)CCCN1c2ccccc2Sc2ccc(Cl)cc21"),
    ("AMITRIPTYLINE", "CN(C)CCC=C1c2ccccc2CCc2ccccc12"),
    ("FLUOXETINE", "CNCCC(Oc1ccc(C(F)(F)F)cc1)c1ccccc1"),
    ("VERAPAMIL", "COc1ccc(CCN(C)CCCC(C#N)(C(C)C)c2ccc(OC)c(OC)c2)cc1OC"),
    ("CAFFEINE", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
)
#: A name whose identity ChEMBL confirms but that has no comparable exact IC50 is skipped, and
#: said so: the table holds only what the ladder's own rule would count (sotalol is one: its four
#: ChEMBL rows are an AC50, a Potency and two entries with no number).


def inchikey(smiles: str) -> str:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise SystemExit(f"cannot parse {smiles}")
    return Chem.MolToInchiKey(molecule)


async def one(provider: ChemblProvider, name: str, smiles: str) -> dict | None:
    key = inchikey(smiles)
    molecule = await provider.molecule_by_inchikey(key)
    if molecule is None:
        # a racemate drawn without stereo can differ from ChEMBL's key in the second block only
        raise SystemExit(f"{name}: ChEMBL has no molecule with InChIKey {key}")
    if (molecule.pref_name or "").upper() != name:
        raise SystemExit(f"{name}: ChEMBL names InChIKey {key} {molecule.pref_name!r}")
    found = await provider.herg_activities(
        parent_ids=[molecule.parent_id], same_parent=molecule.parent_id,
        names={molecule.parent_id: molecule.pref_name})
    per_document: dict[str, list[float]] = defaultdict(list)
    for hit in found.hits:
        record = _record(SimpleNamespace(id=hit.provider_record_id, normalized_facts=hit.normalized_facts))
        if record is None or not record.same_molecule or record.comparability is not Comparability.COMPARABLE:
            continue
        nm = st._nanomolar(record.constraint)
        if nm is not None and nm > 0:
            per_document[record.origin].append(nm)
    documents = {doc: statistics.median(values) for doc, values in per_document.items()}
    if not documents:
        print(f"{name:14s} skipped: no comparable exact IC50 among {found.total} ChEMBL rows", flush=True)
        return None
    values = sorted(documents.values())
    return {
        "name": name.title(), "chembl_id": molecule.chembl_id, "inchikey": key,
        "median_nM": round(statistics.median(values), 3), "min_nM": round(values[0], 3),
        "max_nM": round(values[-1], 3), "documents": len(values),
        "values": sum(len(v) for v in per_document.values()),
        "rows_read": len(found.hits) + len(found.excluded), "rows_total": found.total,
    }


async def release(provider: ChemblProvider) -> str:
    body = await provider._json("/status.json")
    return str((body or {}).get("chembl_db_version") or "unknown")


async def build() -> dict:
    provider = ChemblProvider(IndependentEvidenceSettings())
    entries = []
    for name, smiles in COMPOUNDS:
        entry = await one(provider, name, smiles)
        if entry is None:
            continue
        entries.append(entry)
        print(f"{name:14s} median {entries[-1]['median_nM']:>12} nM  "
              f"({entries[-1]['documents']} documents, {entries[-1]['values']} values, "
              f"rows read {entries[-1]['rows_read']} of {entries[-1]['rows_total']})", flush=True)
    entries.sort(key=lambda e: e["median_nM"])
    return {
        "schema_version": "reference-compounds-v1",
        "endpoint": "herg",
        "readout": "IC50",
        "unit": "nM",
        "source": "ChEMBL",
        "chembl_release": await release(provider),
        "built_on": date.today().isoformat(),
        "rule": ("Exact IC50 values on human hERG that the evidence ladder's own comparability rule "
                 "accepts, one value per document (the median inside it); the number shown is the "
                 "median over documents. A bound is not a value and is left out. Different assays "
                 "disagree by orders of magnitude, so the range is part of the data."),
        "compounds": entries,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="re-check the committed file instead of writing")
    args = parser.parse_args()
    if args.check:
        data = json.loads(OUT.read_text())
        expected = {name for name, _ in COMPOUNDS}
        got = {c["name"].upper() for c in data["compounds"]}
        assert got <= expected and len(got) >= 6, (expected ^ got)
        assert [c["median_nM"] for c in data["compounds"]] == sorted(c["median_nM"] for c in data["compounds"])
        print("reference table is consistent with the script's compound list")
        return 0
    data = asyncio.run(build())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)} (ChEMBL {data['chembl_release']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
