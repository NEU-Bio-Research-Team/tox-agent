"""Verify v7/v8 interfaces on small train batches. No training or performance claims."""
import os
import sys
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
import torch
import numpy as np

WS = Path(__file__).resolve().parent.parent
sys.path.extend([str(WS / "smilesgnn-v9-study"), str(WS / "smilesgnn-v8")])
from frozen_probe import encoder, Pool, vocabulary
from finetune import transfer
from network import Predictor
from v10_memory import GraphMemory, output_prior
from mechanism import task_cov
from s8models import ContextTaskReadout


def graphs(batch):
    return zip(*(batch[k].numpy() for k in ("nodes", "edges", "n")))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not disable integrity checks with -O")
    torch.manual_seed(42)
    src = encoder()
    pool = Pool("herg_train")
    model = Predictor(len(vocabulary()), 1, "P1d")
    transfer(model, src, "joint")
    model.eval()
    batch = pool.batch(torch.arange(120))
    mem = GraphMemory.fit(graphs(batch), batch["y"].numpy().ravel())
    ev = pool.batch(torch.arange(120, 132))
    with torch.inference_mode():
        a = mem.score_batch(ev, [model])
        b = mem.score_batch(pool.batch(torch.tensor([120])), [model])
        p = model(ev, torch.zeros(12, dtype=torch.long)).sigmoid().numpy().ravel()
        c = mem.combine(graphs(ev), p)
    np.testing.assert_allclose(a, c, atol=1e-7)
    np.testing.assert_allclose(a[:1], b, atol=2e-6)
    print("v7 joint strict transfer; P1d eval interface, canonical batch vs singleton: OK.")
    tox = ContextTaskReadout(len(vocabulary()), 12, "P1b")
    transfer(tox, src, "joint")
    with np.load(WS / "smilesgnn-v8/inputs/analysis_meta.npz") as z:
        omega = task_cov(z["tox21_y"][z["tox21_p2"] != 0])
    loss = output_prior(tox.readout.weight, omega) + output_prior(tox.head[-1].weight, omega)
    loss.backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all()
               for t in [tox.readout.weight, tox.head[-1].weight])
    print("Tox21 ContextTaskReadout, train-only Omega and gradients: OK. No optimizer or metrics.")
