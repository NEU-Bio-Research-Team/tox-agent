"""Case H helper: embed every molecule of the frozen splits with a pretrained chemical language model (frozen).

    python -m sgnn3.embed_ext --model DeepChem/ChemBERTa-77M-MTR --name chemberta
    python -m sgnn3.embed_ext --model ibm/MoLFormer-XL-both-10pct --name molformer --trust_remote_code 1

Writes embeddings/<name>.npz with `smiles` and `X` (float16, mean-pooled last hidden state). The pretraining corpora
of these models are public compounds that very probably contain Tox21 / hERG / ClinTox molecules: results using
them are `overlap-unknown` (exploratory), never leakage-free.
"""
import argparse, glob, os, sys
import numpy as np, pandas as pd, torch

HERE = os.path.dirname(os.path.abspath(__file__)); BUNDLE = os.path.dirname(HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="DeepChem/ChemBERTa-77M-MTR")
    ap.add_argument("--name", default="chemberta")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--glob", default="*.csv", help="which split files to embed (default all)")
    ap.add_argument("--limit", type=int, default=0, help="debug: embed only the first N molecules")
    ap.add_argument("--trust_remote_code", type=int, default=0)
    a = ap.parse_args()
    from transformers import AutoModel, AutoTokenizer
    smiles = sorted({s for f in glob.glob(f"{BUNDLE}/data/splits/{a.glob}") for s in pd.read_csv(f).smiles})
    if a.limit:
        smiles = smiles[: a.limit]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=bool(a.trust_remote_code))
    model = AutoModel.from_pretrained(a.model, trust_remote_code=bool(a.trust_remote_code)).to(dev).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(smiles), a.bs):
            enc = tok(smiles[i:i + a.bs], padding=True, truncation=True, max_length=256, return_tensors="pt").to(dev)
            h = model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            out.append(((h * m).sum(1) / m.sum(1).clamp(min=1)).cpu().numpy().astype(np.float16))
            if (i // a.bs) % 20 == 0:
                print(f"{i}/{len(smiles)}", flush=True)
    X = np.concatenate(out)
    os.makedirs(f"{BUNDLE}/embeddings", exist_ok=True)
    np.savez_compressed(f"{BUNDLE}/embeddings/{a.name}.npz", smiles=np.array(smiles, dtype=object), X=X)
    print(f"saved embeddings/{a.name}.npz: {X.shape}, finite={np.isfinite(X.astype(np.float32)).all()}")


if __name__ == "__main__":
    main()
