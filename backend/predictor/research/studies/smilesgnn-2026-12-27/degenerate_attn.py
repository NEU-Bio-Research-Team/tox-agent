import sys, torch, torch.nn as nn
sys.path.insert(0, "/home/minhquang/tox-agent/backend/predictor/research")
torch.manual_seed(0)
# 1. The fusion module exactly as built in SMILESGraphHybridPredictor (d=96, 4 heads), query/key/value each a single vector per molecule
d = 96
mha = nn.MultiheadAttention(embed_dim=d, num_heads=4, dropout=0.0, batch_first=True).eval()
B = 8
q = torch.randn(B, 1, d)          # smiles_repr.unsqueeze(1)
g = torch.randn(B, 1, d)          # graph_repr_proj.unsqueeze(1), used as key AND value
out, w = mha(q, g, g, need_weights=True, average_attn_weights=False)
print("attention weights shape", tuple(w.shape), "| min", float(w.min()), "max", float(w.max()))
print("all weights exactly 1:", bool(torch.allclose(w, torch.ones_like(w))))
# 2. The output does not depend on the query at all
q2 = torch.randn(B, 1, d)
out2, _ = mha(q2, g, g)
print("max |output(q) - output(q')| with a different query:", float((out - out2).abs().max()))
# 3. It is an affine map of the graph vector: out_proj(W_v g + b_v)
Wq, Wk, Wv = mha.in_proj_weight.chunk(3); bq, bk, bv = mha.in_proj_bias.chunk(3)
manual = mha.out_proj(g.squeeze(1) @ Wv.T + bv)
print("max |attention output - out_proj(W_v g + b_v)|:", float((out.squeeze(1) - manual).abs().max()))
# 4. Rank of that map (how much of the graph vector can pass)
M = mha.out_proj.weight @ Wv
print("rank of the effective linear map:", int(torch.linalg.matrix_rank(M)), "of", d)

# 5. Same check on a trained checkpoint's fusion block (the research SMILESGNN multitask model)
ck = torch.load("/home/minhquang/tox-agent/.data/models/smilesgnn_multitask_model/best_model.pt", map_location="cpu")
sd = ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck
keys = [k for k in sd if k.startswith("fusion.") or k.startswith("graph_proj")]
print("fusion keys in trained checkpoint:", keys)
