"""Token-level faithfulness of the served attributions, measured on enough molecules to mean something.

Why this exists. `benchmark.py` judges an attribution by deleting atoms, which is
valid for only about 28% of atoms (none aromatic) and, with 34 molecules, can
only see a win rate of 0.71 or more. This script instead perturbs *tokens* of
the string the model actually reads, so every token can be tested, and it uses
hundreds of molecules drawn from the frozen test split.

What it measures, per molecule and per target (the hERG logit, or one Tox21
task logit):

* agreement (Spearman) between an attribution and the logit change caused by
  occluding each token alone, two ways: replace the token by ``<mask>``, or
  drop it from attention. Computed on signed values, and on magnitudes (the API
  reports ``importance`` = magnitude, so that is what a user sees);
* comprehensiveness: the logit drop when the k highest-attribution tokens are
  removed, minus the drop when k random tokens are removed (k = 1, 3, 5);
* for Integrated Gradients, the completeness error: the attributions should sum
  to f(x) - f(baseline); a large gap means too few steps.

What it does NOT show: that an attribution matches chemistry. Agreement with
occlusion is agreement with another perturbation of the *same model*, not with
a structural alert or a binding mode. Treat it as necessary, not sufficient.

Methods compared: ``grad_x_input`` and ``integrated_gradients`` exactly as the
provider serves them (zero-embedding baseline), ``ig_pad`` (baseline = the
``<pad>`` embedding on real tokens only; special tokens stay), and a random
attribution as the floor.

Usage (from backend/predictor; MODELS_ROOT as for the service)::

    PYTHONPATH=src python evals/xai/token_faithfulness.py run \\
        --endpoint herg --n 500 --out evals/xai/token-results/token-faithfulness-herg.rows.jsonl
    PYTHONPATH=src python evals/xai/token_faithfulness.py run \\
        --endpoint tox21 --tasks NR-AR,SR-MMP,NR-AhR --n 300 \\
        --out evals/xai/token-results/token-faithfulness-tox21.rows.jsonl
    python evals/xai/token_faithfulness.py summarise \\
        --rows evals/xai/token-results/token-faithfulness-herg.rows.jsonl

``run`` appends one JSON line per (molecule, target) and skips pairs already
present, so an interrupted run resumes instead of restarting.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
PREDICTOR_ROOT = HERE.parents[1]
MANIFEST = PREDICTOR_ROOT / "evals" / "benchmark" / "manifests" / "eval-split-v1.json"
GOLDEN_PANEL = PREDICTOR_ROOT / "evals" / "benchmark" / "fixtures" / "golden_panel.json"

# The exploratory diagnostic that chose Integrated Gradients (2026-12-27) used
# these. They are excluded here so that the confirmation is on molecules that
# did not take part in choosing the method.
EXPLORATORY_SEED = 20261227
EXPLORATORY_N = 150
DEFAULT_SAMPLE_SEED = 20261228
KS = (1, 3, 5)
METHODS = ("grad_x_input", "integrated_gradients", "ig_pad", "random")
N_RANDOM_DRAWS = 5
MIN_TOKENS = 6


# ---------------------------------------------------------------------------
# Pure helpers (no torch, no model): these are what the unit tests pin.
# ---------------------------------------------------------------------------


def _ranks(x: np.ndarray) -> np.ndarray:
    """Average ranks, ties share the mean rank (what Spearman needs)."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    sorted_x = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    """Spearman rank correlation; NaN when it is undefined (n < 4 or a constant input)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) != len(b):
        raise ValueError("spearman needs equal-length inputs")
    if len(a) < 4 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    ra, rb = _ranks(a), _ranks(b)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = math.sqrt(float((ra * ra).sum() * (rb * rb).sum()))
    return float((ra * rb).sum() / denom) if denom else float("nan")


def bootstrap_mean(
    values: Iterable[float], *, n_boot: int = 5000, seed: int = 1
) -> dict[str, float]:
    """Mean and 95% percentile interval over molecules; NaN entries are dropped and counted."""
    raw = np.asarray(list(values), dtype=float)
    x = raw[~np.isnan(raw)]
    out = {"n": int(len(x)), "n_nan": int(len(raw) - len(x))}
    if len(x) == 0:
        return {**out, "mean": float("nan"), "lo": float("nan"), "hi": float("nan")}
    rng = np.random.RandomState(seed)
    means = x[rng.randint(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return {
        **out,
        "mean": float(x.mean()),
        "lo": float(np.percentile(means, 2.5)),
        "hi": float(np.percentile(means, 97.5)),
    }


def paired_bootstrap_diff(
    a: Sequence[float], b: Sequence[float], *, n_boot: int = 5000, seed: int = 1
) -> dict[str, float]:
    """Mean of (a - b) over molecules, resampling molecules jointly; pairs with a NaN are dropped."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) != len(b):
        raise ValueError("paired comparison needs one value per molecule on both sides")
    keep = ~(np.isnan(a) | np.isnan(b))
    return bootstrap_mean((a - b)[keep], n_boot=n_boot, seed=seed)


def draw_sample(
    pool: Sequence[str], *, n: int, seed: int, exclude: Iterable[str] = ()
) -> list[str]:
    """Deterministic sample: sort for a stable base order, drop exclusions, then draw n."""
    banned = set(exclude)
    candidates = sorted(s for s in set(pool) if s not in banned)
    if n > len(candidates):
        raise ValueError(
            f"asked for {n} molecules but only {len(candidates)} remain after exclusions"
        )
    return random.Random(seed).sample(candidates, n)


def exploratory_sample(test_smiles: Sequence[str], panel_smiles: Sequence[str]) -> list[str]:
    """Rebuild the molecules the 2026-12-27 diagnostic used (panel + 150 from the hERG test split).

    Reproduces that script's logic exactly, including its choice to leave the
    pool in manifest order, because the point is to exclude the same molecules.
    """
    panel_set = set(panel_smiles)
    pool = [s for s in test_smiles if s not in panel_set and "." not in s]
    return list(panel_smiles) + random.Random(EXPLORATORY_SEED).sample(pool, EXPLORATORY_N)


def is_atom_token(smiles: str, start: int) -> bool:
    """A token starts an atom if it begins with a letter or a bracket."""
    ch = smiles[start]
    return ch.isalpha() or ch == "["


def top_k(attribution: Sequence[float], k: int) -> list[int]:
    """Indices of the k largest signed attributions (ties broken by position)."""
    a = np.asarray(attribution, dtype=float)
    return [int(i) for i in np.argsort(-a, kind="stable")[:k]]


def completeness_gap(attribution_sum: float, f_x: float, f_baseline: float) -> float:
    """|sum(attr) - (f(x) - f(baseline))| relative to |f(x) - f(baseline)|; NaN if the denominator is ~0."""
    target = f_x - f_baseline
    if abs(target) < 1e-9:
        return float("nan")
    return abs(attribution_sum - target) / abs(target)


def summarise_rows(rows: Sequence[dict[str, Any]], *, n_boot: int = 5000) -> dict[str, Any]:
    """Aggregate per-molecule rows into the numbers the report quotes, per target."""
    by_target: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_target.setdefault(r["target"], []).append(r)
    out: dict[str, Any] = {}
    metric_names = (
        "rho_mask_all",
        "rho_attn_all",
        "rho_mask_atoms",
        "rho_attn_atoms",
        "rho_mask_mag_all",
        "rho_attn_mag_all",
    )
    for target, rs in sorted(by_target.items()):
        block: dict[str, Any] = {"molecules": len(rs)}
        for method in METHODS:
            m: dict[str, Any] = {}
            for name in metric_names:
                m[name] = bootstrap_mean([r["methods"][method][name] for r in rs], n_boot=n_boot)
            for k in KS:
                for pert in ("mask", "attn"):
                    diffs = [
                        r["methods"][method]["topk"][str(k)][pert]
                        - r["random_effect"][str(k)][pert]
                        for r in rs
                    ]
                    m[f"topk{k}_minus_random_{pert}"] = bootstrap_mean(diffs, n_boot=n_boot)
                    m[f"topk{k}_win_rate_{pert}"] = float(np.mean([d > 0 for d in diffs]))
            block[method] = m
        paired: dict[str, Any] = {}
        for method in ("integrated_gradients", "ig_pad"):
            for name in metric_names:
                paired[f"{method}_minus_grad_x_input|{name}"] = paired_bootstrap_diff(
                    [r["methods"][method][name] for r in rs],
                    [r["methods"]["grad_x_input"][name] for r in rs],
                    n_boot=n_boot,
                )
        block["paired"] = paired
        block["ig_completeness_gap"] = {
            kind: bootstrap_mean([r["ig_completeness_gap"][kind] for r in rs], n_boot=n_boot)
            for kind in ("integrated_gradients", "ig_pad")
        }
        out[target] = block
    return out


# ---------------------------------------------------------------------------
# Model-dependent part
# ---------------------------------------------------------------------------


def _target_label(head: str, task: str | None) -> str:
    return head if head == "herg" else f"tox21:{task}"


def _load_sample(endpoint: str, n: int, seed: int) -> tuple[list[str], dict[str, Any]]:
    manifest = json.loads(MANIFEST.read_text())
    panel = [e["canonical_smiles"] for e in json.loads(GOLDEN_PANEL.read_text())["valid"]]
    herg_test = [e["canonical_smiles"] for e in manifest["datasets"]["herg"]["test"]]
    test = [e["canonical_smiles"] for e in manifest["datasets"][endpoint]["test"]]
    # Same exclusions for both endpoints: nothing that chose the method, no panel molecule.
    banned = set(exploratory_sample(herg_test, panel)) | set(panel)
    pool = [s for s in test if "." not in s]
    sample = draw_sample(pool, n=n, seed=seed, exclude=banned)
    meta = {
        "manifest_content_sha256": manifest.get("content_sha256"),
        "split_test_size": len(test),
        "pool_without_salts": len(set(pool)),
        "excluded_exploratory_and_panel": len(banned),
        "sample_seed": seed,
        "n": n,
    }
    return sample, meta


class _Probe:
    """Wraps the served provider; reads its private model/tokenizer as the earlier diagnostic did."""

    def __init__(self, device: str = "cpu", model_id: str | None = None) -> None:
        import torch
        from toxpred.scientific.bootstrap import build_registry

        self.torch = torch
        registry = build_registry(device=device)
        self.prov = registry.resolve(capability="herg", model_id=model_id)
        self.model = self.prov._model
        self.tok = self.prov._tokenizer
        self.dev = self.prov._device
        if str(self.dev) != "cpu":
            raise SystemExit(f"this harness builds CPU tensors; the provider is on {self.dev}")
        self.model.eval()
        # Only gradients with respect to the input embeddings are used here;
        # skipping the weight gradients makes every backward pass cheaper and
        # changes none of the attributions. Scoped to this process.
        for prm in self.model.parameters():
            prm.requires_grad_(False)
        self.emb = self.model.backbone.get_input_embeddings()
        self.pad_id = self.tok.pad_token_id
        self.mask_id = self.tok.mask_token_id

    # -- model pieces --------------------------------------------------------
    def cls(self, embeds, attention):
        out = self.model.backbone(inputs_embeds=embeds, attention_mask=attention)
        return out.last_hidden_state[:, 0, :]

    def logit(self, cls, head: str, task_index: int | None):
        if head == "herg":
            return self.model.herg_head(cls).reshape(cls.shape[0], -1)[:, 0]
        return self.model.tox21_head(cls).reshape(cls.shape[0], -1)[:, task_index]

    def forward_logits(self, ids, attention, head: str, task_index: int | None):
        with self.torch.no_grad():
            return self.logit(self.cls(self.emb(ids), attention), head, task_index).cpu().numpy()

    # -- gradient attributions ----------------------------------------------
    def ig_batched(self, E, A, base, head: str, task_index: int | None, steps: int = 32):
        """Same estimator as the provider's loop, with the alphas in one batch.

        mean_alpha grad f(base + alpha (E - base)) * (E - base), alphas =
        linspace(0, 1, steps). Checked against the provider on the first few
        molecules of every run (see ``_verify_ig_matches_served``).
        """
        torch = self.torch
        alphas = torch.linspace(0.0, 1.0, steps).view(-1, 1, 1)
        inter = (base + alphas * (E - base)).detach().requires_grad_(True)
        self.model.zero_grad(set_to_none=True)
        self.logit(self.cls(inter, A.repeat(steps, 1)), head, task_index).sum().backward()
        grad_mean = inter.grad.mean(0, keepdim=True)
        return ((E - base) * grad_mean).sum(-1)[0].detach()


def _verify_ig_matches_served(
    probe: _Probe, smiles: str, head: str, task: str | None, task_index: int | None, steps: int = 32
) -> float:
    """Largest relative difference between the batched IG used here and the served IG."""
    torch = probe.torch
    enc = probe.tok(
        [smiles],
        padding=True,
        truncation=True,
        max_length=probe.prov._max_length,
        return_tensors="pt",
    )
    ids, A = enc["input_ids"], enc["attention_mask"]
    E = probe.emb(ids).detach()
    mine = probe.ig_batched(E, A, torch.zeros_like(E), head, task_index, steps=steps).numpy()
    served = probe.prov.token_attribution(
        smiles, head=head, task_index=task_index, method="integrated_gradients", ig_steps=steps
    )
    theirs = np.array([t["signed_contribution"] for t in served["tokens"]])
    scale = max(1e-6, float(np.abs(theirs).max()))
    return float(np.abs(mine[: len(theirs)] - theirs).max() / scale)


def _evaluate_molecule(
    probe: _Probe,
    smiles: str,
    mol_index: int,
    targets: list[tuple[str, str | None, int | None]],
    seed: int,
    ig_steps: int = 32,
) -> list[dict[str, Any]]:
    torch = probe.torch
    enc = probe.tok(
        [smiles],
        padding=True,
        truncation=True,
        max_length=probe.prov._max_length,
        return_tensors="pt",
        return_offsets_mapping=True,
    )
    ids, A = enc["input_ids"], enc["attention_mask"]
    offs = enc["offset_mapping"][0].tolist()
    real = [i for i, (s, e) in enumerate(offs) if e > s and A[0, i] == 1]
    if len(real) < MIN_TOKENS:
        return []
    n = len(real)
    is_atom = np.array([is_atom_token(smiles, offs[i][0]) for i in real])
    rs = np.random.RandomState(seed + mol_index)

    # Everything target-independent goes through the backbone once: the
    # single-token occlusions and the random-k removals. Heads are applied after.
    variants_ids, variants_att, tags = [], [], []
    base_ids, base_att = ids[0], A[0]
    variants_ids.append(base_ids.clone())
    variants_att.append(base_att.clone())
    tags.append(("f0",))
    for r, i in enumerate(real):
        a = base_att.clone()
        a[i] = 0
        variants_ids.append(base_ids.clone())
        variants_att.append(a)
        tags.append(("occ_attn", r))
        x = base_ids.clone()
        x[i] = probe.mask_id
        variants_ids.append(x)
        variants_att.append(base_att.clone())
        tags.append(("occ_mask", r))
    random_sets = {
        k: [rs.choice(n, k, replace=False).tolist() for _ in range(N_RANDOM_DRAWS)] for k in KS
    }
    for k in KS:
        for d, idx in enumerate(random_sets[k]):
            a = base_att.clone()
            x = base_ids.clone()
            for j in idx:
                a[real[j]] = 0
            variants_ids.append(base_ids.clone())
            variants_att.append(a)
            tags.append(("rand_attn", k, d))
            for j in idx:
                x[real[j]] = probe.mask_id
            variants_ids.append(x)
            variants_att.append(base_att.clone())
            tags.append(("rand_mask", k, d))
    V_ids = torch.stack(variants_ids)
    V_att = torch.stack(variants_att)
    with torch.no_grad():
        shared_cls = probe.cls(probe.emb(V_ids), V_att)

    E = probe.emb(ids).detach()
    pad_row = probe.emb(torch.tensor([[probe.pad_id]]))[0, 0].detach()
    base_zero = torch.zeros_like(E)
    base_pad = E.clone()
    base_pad[:, real] = pad_row

    rows = []
    for head, task, task_index in targets:
        with torch.no_grad():
            logits = probe.logit(shared_cls, head, task_index).cpu().numpy()
        f0 = float(logits[0])
        d_attn = np.zeros(n)
        d_mask = np.zeros(n)
        rand_eff = {str(k): {"attn": 0.0, "mask": 0.0} for k in KS}
        for t, val in zip(tags, logits):
            if t[0] == "occ_attn":
                d_attn[t[1]] = f0 - val
            elif t[0] == "occ_mask":
                d_mask[t[1]] = f0 - val
            elif t[0] == "rand_attn":
                rand_eff[str(t[1])]["attn"] += float(f0 - val) / N_RANDOM_DRAWS
            elif t[0] == "rand_mask":
                rand_eff[str(t[1])]["mask"] += float(f0 - val) / N_RANDOM_DRAWS

        # served gradient x input (the provider's own code path)
        served_gxi = probe.prov.token_attribution(
            smiles, head=head, task_index=task_index, method="grad_x_input"
        )
        by_pos = {t["position"]: t["signed_contribution"] for t in served_gxi["tokens"]}
        attrs = {"grad_x_input": np.array([by_pos[i] for i in real])}
        ig0_full = probe.ig_batched(E, A, base_zero, head, task_index, steps=ig_steps).numpy()
        attrs["integrated_gradients"] = ig0_full[real]
        igp_full = probe.ig_batched(E, A, base_pad, head, task_index, steps=ig_steps).numpy()
        attrs["ig_pad"] = igp_full[real]
        attrs["random"] = rs.randn(n)

        # completeness: do the attributions sum to f(x) - f(baseline)?
        with torch.no_grad():
            f_zero = float(probe.logit(probe.cls(base_zero, A), head, task_index)[0])
            f_pad = float(probe.logit(probe.cls(base_pad, A), head, task_index)[0])
        gap = {
            "integrated_gradients": completeness_gap(float(ig0_full.sum()), f0, f_zero),
            "ig_pad": completeness_gap(float(igp_full.sum()), f0, f_pad),
        }

        # top-k removals for every method, one batch
        kv_ids, kv_att, ktags = [], [], []
        for method in METHODS:
            for k in KS:
                top = top_k(attrs[method], k)
                a = base_att.clone()
                x = base_ids.clone()
                for j in top:
                    a[real[j]] = 0
                kv_ids.append(base_ids.clone())
                kv_att.append(a)
                ktags.append((method, k, "attn"))
                for j in top:
                    x[real[j]] = probe.mask_id
                kv_ids.append(x)
                kv_att.append(base_att.clone())
                ktags.append((method, k, "mask"))
        with torch.no_grad():
            k_logits = (
                probe.logit(
                    probe.cls(probe.emb(torch.stack(kv_ids)), torch.stack(kv_att)), head, task_index
                )
                .cpu()
                .numpy()
            )
        topk_eff: dict[str, dict[str, dict[str, float]]] = {
            m: {str(k): {} for k in KS} for m in METHODS
        }
        for (method, k, pert), val in zip(ktags, k_logits):
            topk_eff[method][str(k)][pert] = float(f0 - val)

        methods_out = {}
        for method in METHODS:
            a = attrs[method]
            methods_out[method] = {
                "rho_mask_all": spearman(a, d_mask),
                "rho_attn_all": spearman(a, d_attn),
                "rho_mask_atoms": spearman(a[is_atom], d_mask[is_atom]),
                "rho_attn_atoms": spearman(a[is_atom], d_attn[is_atom]),
                "rho_mask_mag_all": spearman(np.abs(a), np.abs(d_mask)),
                "rho_attn_mag_all": spearman(np.abs(a), np.abs(d_attn)),
                "topk": topk_eff[method],
            }
        rows.append(
            {
                "smiles": smiles,
                "target": _target_label(head, task),
                "n_tok": n,
                "n_atom_tok": int(is_atom.sum()),
                "f0": f0,
                "methods": methods_out,
                "random_effect": rand_eff,
                "ig_completeness_gap": gap,
            }
        )
    return rows


def _read_done(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    done = set()
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            done.add((r["smiles"], r["target"]))
    return done


def cmd_run(args: argparse.Namespace) -> int:
    os.environ.setdefault("TOXPRED_DEVICE", "cpu")
    import torch

    torch.set_num_threads(args.threads)
    from toxpred.domain.endpoints import TOX21_TASK_INDEX

    if args.endpoint == "herg":
        targets = [("herg", None, None)]
    else:
        tasks = [t for t in args.tasks.split(",") if t]
        unknown = [t for t in tasks if t not in TOX21_TASK_INDEX]
        if unknown:
            raise SystemExit(f"unknown tox21 task(s): {unknown}")
        targets = [("tox21", t, TOX21_TASK_INDEX[t]) for t in tasks]

    sample, meta = _load_sample(args.endpoint, args.n, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta_path = out.with_suffix(".meta.json")
    probe = _Probe()
    meta.update(
        {
            "endpoint": args.endpoint,
            "targets": [_target_label(h, t) for h, t, _ in targets],
            "model_id": probe.prov.model_id,
            "torch": torch.__version__,
            "threads": args.threads,
            "ig_steps": args.ig_steps,
        }
    )
    done = _read_done(out)
    print(
        f"sample {len(sample)} molecules x {len(targets)} target(s); already done: {len(done)}",
        flush=True,
    )

    t0 = time.time()
    verify_gap = []
    kept = 0
    with out.open("a") as fh:
        for mi, smi in enumerate(sample):
            todo = [t for t in targets if (smi, _target_label(t[0], t[1])) not in done]
            if not todo:
                continue
            if len(verify_gap) < args.verify:
                verify_gap.append(
                    _verify_ig_matches_served(
                        probe, smi, todo[0][0], todo[0][1], todo[0][2], steps=args.ig_steps
                    )
                )
                if verify_gap[-1] > 1e-3:
                    raise SystemExit(
                        f"batched IG differs from the served IG by {verify_gap[-1]:.2e} "
                        "(relative to the largest score); the comparison would be invalid"
                    )
            for row in _evaluate_molecule(probe, smi, mi, todo, args.seed, ig_steps=args.ig_steps):
                fh.write(json.dumps(row) + "\n")
                kept += 1
            fh.flush()
            if (mi + 1) % 10 == 0:
                print(
                    f"  {mi + 1}/{len(sample)} molecules, {kept} rows, {time.time() - t0:.0f}s",
                    flush=True,
                )
    meta.update(
        {
            "ig_vs_served_max_relative_difference": max(verify_gap) if verify_gap else None,
            "rows_written_this_invocation": kept,
            "seconds_this_invocation": round(time.time() - t0),
        }
    )
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"done: {kept} new rows in {time.time() - t0:.0f}s -> {out}", flush=True)
    return 0


def cmd_ceiling(args: argparse.Namespace) -> int:
    """How well do the two occlusion signals agree with each other?

    An attribution cannot be expected to agree with a reference more than the
    references agree among themselves. This is a rough reference point, not a
    bound: it uses two perturbations of the same model.
    """
    os.environ.setdefault("TOXPRED_DEVICE", "cpu")
    import torch

    torch.set_num_threads(args.threads)

    sample, _ = _load_sample("herg", args.pool, args.seed)
    probe = _Probe()
    out: dict[str, list[float]] = {"signed_all": [], "signed_atoms": [], "magnitude_all": []}
    for smi in sample[: args.n]:
        enc = probe.tok(
            [smi],
            padding=True,
            truncation=True,
            max_length=probe.prov._max_length,
            return_tensors="pt",
            return_offsets_mapping=True,
        )
        ids, att = enc["input_ids"], enc["attention_mask"]
        offs = enc["offset_mapping"][0].tolist()
        real = [i for i, (s, e) in enumerate(offs) if e > s and att[0, i] == 1]
        if len(real) < MIN_TOKENS:
            continue
        is_atom = np.array([is_atom_token(smi, offs[i][0]) for i in real])
        f0 = probe.forward_logits(ids, att, "herg", None)[0]
        attn_variants, mask_variants = [], []
        for i in real:
            a = att.clone()
            a[0, i] = 0
            attn_variants.append(a)
            x = ids.clone()
            x[0, i] = probe.mask_id
            mask_variants.append(x)
        d_attn = f0 - probe.forward_logits(
            ids.repeat(len(real), 1), probe.torch.cat(attn_variants), "herg", None
        )
        d_mask = f0 - probe.forward_logits(
            probe.torch.cat(mask_variants), att.repeat(len(real), 1), "herg", None
        )
        out["signed_all"].append(spearman(d_mask, d_attn))
        out["signed_atoms"].append(spearman(d_mask[is_atom], d_attn[is_atom]))
        out["magnitude_all"].append(spearman(np.abs(d_mask), np.abs(d_attn)))
    for name, values in out.items():
        x = np.array(values, dtype=float)
        x = x[~np.isnan(x)]
        print(
            f"mask vs attention-drop occlusion, {name}: mean {x.mean():+.2f} median {np.median(x):+.2f} "
            f"5%-95% {np.percentile(x, 5):+.2f} to {np.percentile(x, 95):+.2f} (n={len(x)})"
        )
    return 0


def _fmt(m: dict[str, float]) -> str:
    return f"{m['mean']:+.3f} [{m['lo']:+.3f},{m['hi']:+.3f}] (n={m['n']})"


def cmd_summarise(args: argparse.Namespace) -> int:
    rows = [json.loads(line) for line in Path(args.rows).read_text().splitlines() if line.strip()]
    if not rows:
        raise SystemExit("no rows to summarise")
    summary = summarise_rows(rows, n_boot=args.boot)
    Path(args.rows).with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    for target, block in summary.items():
        print(f"\n=== {target}: {block['molecules']} molecules ===")
        for name in ("rho_mask_all", "rho_attn_all", "rho_mask_atoms", "rho_mask_mag_all"):
            print(f"-- Spearman vs occlusion, {name}")
            for method in METHODS:
                print(f"   {method:22s} {_fmt(block[method][name])}")
        print("-- paired difference from grad_x_input (molecules resampled jointly)")
        for key, val in block["paired"].items():
            if key.endswith(("rho_mask_all", "rho_attn_all", "rho_mask_mag_all")):
                print(f"   {key:58s} {_fmt(val)}")
        for k in KS:
            print(f"-- top-{k} removal minus random-{k} removal (mask), mean logit drop; win rate")
            for method in METHODS:
                print(
                    f"   {method:22s} {_fmt(block[method][f'topk{k}_minus_random_mask'])}"
                    f"  wins {block[method][f'topk{k}_win_rate_mask']:.2f}"
                )
        print("-- IG completeness gap (relative; smaller is better)")
        for kind, val in block["ig_completeness_gap"].items():
            print(f"   {kind:22s} {_fmt(val)}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="attribute and perturb, appending rows")
    r.add_argument("--endpoint", choices=("herg", "tox21"), required=True)
    r.add_argument("--tasks", default="NR-AR,SR-MMP,NR-AhR", help="tox21 tasks, comma separated")
    r.add_argument("--n", type=int, default=500)
    r.add_argument("--seed", type=int, default=DEFAULT_SAMPLE_SEED)
    r.add_argument("--threads", type=int, default=4)
    r.add_argument(
        "--ig-steps",
        type=int,
        default=32,
        help="Riemann steps for Integrated Gradients (served default 32)",
    )
    r.add_argument(
        "--verify",
        type=int,
        default=3,
        help="molecules on which batched IG is checked against the served IG",
    )
    r.add_argument("--out", required=True)
    r.set_defaults(fn=cmd_run)
    s = sub.add_parser("summarise", help="aggregate a rows file")
    s.add_argument("--rows", required=True)
    s.add_argument("--boot", type=int, default=5000)
    s.set_defaults(fn=cmd_summarise)
    c = sub.add_parser(
        "ceiling", help="agreement between the two occlusion signals (a reference point)"
    )
    c.add_argument("--n", type=int, default=400)
    c.add_argument(
        "--pool", type=int, default=1000, help="size of the sample drawn before taking the first n"
    )
    c.add_argument("--seed", type=int, default=DEFAULT_SAMPLE_SEED)
    c.add_argument("--threads", type=int, default=4)
    c.set_defaults(fn=cmd_ceiling)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
