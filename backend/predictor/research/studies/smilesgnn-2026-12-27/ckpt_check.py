import sys, warnings, json, hashlib, pickle; warnings.filterwarnings("ignore")
import numpy as np, torch, yaml
sys.path.insert(0, "/home/minhquang/tox-agent/backend/predictor")
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, accuracy_score
from torch_geometric.loader import DataLoader
from research.legacy_backend.graph_data import smiles_to_pyg_data, get_feature_dims
from research.legacy_backend.smiles_tokenizer import create_tokenizer_from_smiles
from research.legacy_backend.graph_models_hybrid import create_hybrid_model
base = "/home/minhquang/tox-agent/data/clintox-featurized/RawFeaturizer/ScaffoldSplitter/BalancingTransformer"
def load(split):
    d = f"{base}/{split}_dir"; ids = np.load(f"{d}/shard-0-ids.npy", allow_pickle=True)
    import glob, os
    ys = [f for f in glob.glob(f"{d}/shard-0-*.npy")]
    y = np.load(f"{d}/shard-0-y.npy", allow_pickle=True) if os.path.exists(f"{d}/shard-0-y.npy") else None
    return list(ids), y, sorted(os.path.basename(f) for f in ys)
tr, ytr, f1 = load("train"); va, yva, _ = load("valid"); te, yte, _ = load("test")
print("cached DeepChem split sizes", len(tr), len(va), len(te), "| files", f1)
import pandas as pd
df = pd.read_csv("/home/minhquang/tox-agent/data/clintox.csv.gz").set_index("smiles")
lab = lambda L: [int(df.loc[s, "CT_TOX"]) for s in L]
ytr_, yte_ = lab(tr), lab(te)
print("train positives", sum(ytr_), "test positives", sum(yte_))
cfg = yaml.safe_load(open("/home/minhquang/tox-agent/backend/predictor/configs/smilesgnn_config.yaml"))["model"]
tok = create_tokenizer_from_smiles(tr, vocab_size=int(cfg["smiles_vocab_size"]), max_length=128, min_freq=1)
print("rebuilt vocab size", len(tok.token_to_id), "| sha256 of the ordered vocabulary:", hashlib.sha256(json.dumps(list(tok.token_to_id.items())).encode()).hexdigest()[:16])
nf, ef = get_feature_dims()
model = create_hybrid_model(nf, ef, hidden_dim=cfg["hidden_dim"], num_graph_layers=cfg["num_graph_layers"], graph_model=cfg["graph_model"],
    num_heads=cfg["num_heads"], dropout=cfg["dropout"], use_residual=cfg["use_residual"], use_jk=cfg["use_jk"], jk_mode=cfg["jk_mode"],
    graph_pooling=cfg["graph_pooling"], smiles_vocab_size=len(tok.token_to_id), smiles_d_model=cfg["smiles_d_model"],
    smiles_num_layers=cfg["smiles_num_layers"], fusion_method=cfg["fusion_method"])
ck = torch.load("/home/minhquang/tox-agent/.data/models/smilesgnn_model/best_model.pt", map_location="cpu")
sd = ck["model_state_dict"] if "model_state_dict" in ck else ck
print("checkpoint token embedding", tuple(sd["smiles_encoder.token_embedding.weight"].shape))
print(model.load_state_dict(sd, strict=True)); model.eval()
def build(L, Y):
    out = []
    for s, y in zip(L, Y):
        d = smiles_to_pyg_data(s, label=float(y))
        if d is None: continue
        ids, mk = tok.encode(s); d.tok = torch.tensor(ids).unsqueeze(0); d.msk = torch.tensor(mk).unsqueeze(0); out.append(d)
    return out
te_d = build(te, yte_)
P, Y = [], []
with torch.no_grad():
    for b in DataLoader(te_d, batch_size=64):
        P.append(torch.sigmoid(model(b, b.tok, b.msk).squeeze(-1))); Y.append(b.y.view(-1))
p = torch.cat(P).numpy(); y = torch.cat(Y).numpy()
print(f"rebuilt-tokenizer evaluation of the blocked checkpoint on the cached DeepChem test split (n={len(y)}, pos={int(y.sum())}):")
print(f"  AUROC {roc_auc_score(y,p):.4f}  AUPRC {average_precision_score(y,p):.4f}  acc {accuracy_score(y,p>0.5):.4f}  F1 {f1_score(y,p>0.5):.4f}  (thr 0.5)")
print("recorded in smilesgnn_model_metrics.txt: AUROC 0.9993  AUPRC 0.9909  acc 0.9865  F1 0.9091")
