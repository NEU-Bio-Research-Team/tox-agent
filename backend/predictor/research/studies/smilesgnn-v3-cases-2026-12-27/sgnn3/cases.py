"""Named configurations. Each case is documented (theory, hypothesis, falsifier) in CASES.md."""
from .core import Cfg

CASES = {}


def add(**kw):
    c = Cfg(**kw)
    assert c.name not in CASES, c.name
    CASES[c.name] = c


# ---- references (same architecture family as the v2 study on the laptop)
add(name="e", views="e")                       # ECFP4-count MLP: the anchor every case is compared with
add(name="base", views="sg")                   # v1-like: sequence + GATv2 graph, concat
add(name="s", views="s"); add(name="g", views="g")
add(name="sge", views="sge"); add(name="sge_aug", views="sge", aug=True, tta=4)

# ---- Z: is the weak from-scratch encoder under-trained? (Codex review, question 1)
for v in ("s", "g", "sg"):
    add(name=f"Z1_{v}_d01", views=v, enc_dropout=0.1)                              # encoder dropout 0.4 -> 0.1
    add(name=f"Z2_{v}_sched", views=v, sched="cos", ema=0.99, epochs=40)           # cosine schedule + weight averaging

# ---- A: count-aware graph encoder (sum aggregation + sum readout) vs the same net with mean readout
add(name="A_n", views="n"); add(name="A_m", views="m")
add(name="A_ne", views="ne"); add(name="A_me", views="me")

# ---- B: pretrained graph (Hu et al. GIN) + fingerprint, with random-init and frozen controls
add(name="B_p", views="p"); add(name="B_pe", views="pe")
add(name="B_r", views="r"); add(name="B_re", views="re")
add(name="B_pe_lr01", views="pe", bb_mult=0.1); add(name="B_pe_frozen", views="pe", bb_mult=0.0)

# ---- D: multi-view with per-view auxiliary losses, view dropout, and an ECFP-anchored gated residual
add(name="D_sge_aux", views="sge", aux=0.25, view_drop=0.3)
add(name="D_sge_anchor", views="sge", fusion="anchor", aux=0.25, view_drop=0.3)
add(name="D_ne_anchor", views="ne", fusion="anchor", view_drop=0.3)
add(name="D_pe_anchor", views="pe", fusion="anchor", view_drop=0.3)

# ---- F: stronger anchor: multi-fingerprint + RDKit descriptors
add(name="F_b", views="b"); add(name="F_be", views="be"); add(name="F_bne", views="bne", fusion="anchor", view_drop=0.3)

# ---- G: graph encoder pretrained to predict ECFP counts on a decontaminated corpus (needs pretrain_ecfp.py first)
add(name="G_q", views="q", pt_path="ckpt/hu_ecfp.pt"); add(name="G_qe", views="qe", pt_path="ckpt/hu_ecfp.pt")
add(name="G_qe_anchor", views="qe", fusion="anchor", view_drop=0.3, pt_path="ckpt/hu_ecfp.pt")

# ---- H: frozen external language-model embedding as a view (needs embed_ext.py first); overlap-unknown, exploratory
add(name="H_c", views="c"); add(name="H_ce", views="ce"); add(name="H_cne", views="cne", fusion="anchor", view_drop=0.3)

# ---- J: remedies for negative transfer in joint training (run with --datasets herg,tox21,clintox)
add(name="J_e_pcgrad", views="e", joint_mode="pcgrad")
add(name="J_pe_pcgrad", views="pe", joint_mode="pcgrad")
