import torch, torch.nn as nn, warnings; warnings.filterwarnings("ignore")
torch.manual_seed(0); d = 96
mha = nn.MultiheadAttention(d, 4, batch_first=True)
q = torch.randn(16, 1, d); g = torch.randn(16, 1, d)
out, _ = mha(q, g, g); out.pow(2).sum().backward()
Gw = mha.in_proj_weight.grad; Gb = mha.in_proj_bias.grad
print("grad |W_q|", float(Gw[:d].abs().max()), "| grad |W_k|", float(Gw[d:2*d].abs().max()), "| grad |W_v|", float(Gw[2*d:].abs().max()))
print("grad |b_q|", float(Gb[:d].abs().max()), "| grad |b_k|", float(Gb[d:2*d].abs().max()), "| grad |b_v|", float(Gb[2*d:].abs().max()))
dead = 2 * d * d + 2 * d; print("dead parameters per fusion block:", dead, "| share of the 414,337 total: %.1f%%" % (100 * dead / 414337))
