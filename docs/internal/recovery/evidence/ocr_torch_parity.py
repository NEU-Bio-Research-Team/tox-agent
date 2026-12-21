"""OCR parity probe: the same rendered structures through MolScribe, one torch version per run.

usage: python -I parity.py CHECKPOINT OUT.json [--weights-only-default]

The images are drawn by RDKit from fixed SMILES (no randomness), so two runs under two
torch versions see identical pixels. Output: per structure the predicted SMILES, its RDKit
canonical form, whether that equals the canonical truth, and the model's confidence.
"""
import json
import sys
import time

import numpy as np
import torch
from PIL import Image
from rdkit import Chem
from rdkit.Chem import Draw

TRUTH = {
    "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "paracetamol": "CC(=O)Nc1ccc(O)cc1",
    "nicotine": "CN1CCCC1c1cccnc1",
    "bisphenol_a": "CC(C)(c1ccc(O)cc1)c1ccc(O)cc1",
    "ddt": "ClC(Cl)(Cl)C(c1ccc(Cl)cc1)c1ccc(Cl)cc1",
    "atrazine": "CCNc1nc(Cl)nc(NC(C)C)n1",
    "thalidomide": "O=C1CCC(N2C(=O)c3ccccc3C2=O)C(=O)N1",
    "warfarin": "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O",
    "diazepam": "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21",
    "morphine": "CN1CCC23c4c5ccc(O)c4OC2C(O)C=CC3C1C5",
    "testosterone": "CC12CCC3C(CCC4=CC(=O)CCC34C)C1CCC2O",
    "penicillin_g": "CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O",
    "chloramphenicol": "OCC(NC(=O)C(Cl)Cl)C(O)c1ccc(cc1)[N+](=O)[O-]",
    "methotrexate": "CN(Cc1cnc2nc(N)nc(N)c2n1)c1ccc(cc1)C(=O)NC(CCC(=O)O)C(=O)O",
    "tamoxifen": "CCC(=C(c1ccccc1)c1ccc(OCCN(C)C)cc1)c1ccccc1",
    "benzo_a_pyrene": "c1ccc2c(c1)cc1ccc3cccc4ccc2c1c34",
    "acrylamide": "C=CC(N)=O",
    "styrene": "C=Cc1ccccc1",
    "sulfamethoxazole": "Cc1cc(NS(=O)(=O)c2ccc(N)cc2)no1",
    "haloperidol": "OC1(CCN(CCCC(=O)c2ccc(F)cc2)CC1)c1ccc(Cl)cc1",
    "terfenadine": "CC(C)(C)c1ccc(cc1)C(O)CCCN1CCC(CC1)C(O)(c1ccccc1)c1ccccc1",
    "dioxin_tcdd": "Clc1cc2Oc3cc(Cl)c(Cl)cc3Oc2cc1Cl",
}


def canon(smiles):
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    return Chem.MolToSmiles(mol) if mol is not None else None


def main():
    checkpoint, out = sys.argv[1], sys.argv[2]
    from molscribe import MolScribe

    t0 = time.time()
    model = MolScribe(checkpoint, device=torch.device("cpu"))
    load_s = time.time() - t0
    rows = []
    for name, smiles in TRUTH.items():
        img = Draw.MolToImage(Chem.MolFromSmiles(smiles), size=(400, 400)).convert("RGB")
        pred = model.predict_image(np.asarray(img, dtype=np.uint8), return_confidence=True) or {}
        got = str(pred.get("smiles") or "").strip()
        rows.append({
            "name": name,
            "truth": canon(smiles),
            "pred": got,
            "pred_canon": canon(got),
            "match_truth": canon(got) == canon(smiles),
            "confidence": float(pred.get("confidence", float("nan"))),
        })
    json.dump({"torch": torch.__version__, "load_seconds": round(load_s, 1), "rows": rows},
              open(out, "w"), indent=1)
    ok = sum(r["match_truth"] for r in rows)
    print(f"torch {torch.__version__}: {ok}/{len(rows)} match the truth; load {load_s:.0f}s")


if __name__ == "__main__":
    main()
