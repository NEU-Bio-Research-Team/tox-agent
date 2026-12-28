"""Compare candidate token attributions on development molecules, with a measure no candidate games.

The question this answers: which way of attributing a ChemBERTa logit to the tokens of a
SMILES string best tells the model's evidence from its counter-evidence? See
``docs/plans/explainer-agents-loop-2026-12-28.md`` for the rules this module is run under.

Headline measure ``D``. Rank the real tokens by an attribution. Remove the k most positive
and, separately, the k most negative, by substituting random SMILES tokens (several draws,
the same draws for every method). Let ``delta`` be the drop in the logit. A good attribution
makes removing the top tokens lower the logit and removing the bottom tokens raise it, so
``D = mean over k of (delta_top(k) - delta_bottom(k))``. A random attribution scores 0 by
symmetry. Substituting random tokens is NOT independent of every candidate: the Expected
Gradients variants that draw baselines from the same token pool (``eg64``, ``eg128``,
``eg256``) integrate from exactly this perturbation, so D can reward them for resembling
their own measuring stick (corrected 2026-12-28; see the loop plan log). Occlusion and
KernelSHAP replace by ``<mask>`` and occlusion also drops attention, so D is independent of
them. Read an Expected Gradients margin over Integrated Gradients together with the
agreement columns below, which do not use random-token substitution.

Also reported, never deciding: Spearman against mask occlusion and against attention-drop
occlusion, and seconds per attribution.

Candidates: ``gxi`` (gradient x input, as served), ``ig32`` / ``ig128`` (Integrated Gradients,
zero baseline), ``eg64`` (expected gradients: baselines made of random tokens), ``sg_gxi``
(SmoothGrad of gradient x input), ``occ_mask`` / ``occ_attn`` (single-token occlusion),
``kshap_mask`` (KernelSHAP with ``<mask>`` replacement) and ``random`` (the floor).

Usage (from backend/predictor)::

    PYTHONPATH=src MODELS_ROOT=<weights> python evals/xai/explainer_search.py run \\
        --endpoint herg --split-csv <herg_val.csv> --n 200 --out evals/xai/token-results/dev-round1-herg.rows.jsonl
    python evals/xai/explainer_search.py summarise --rows evals/xai/token-results/dev-round1-herg.rows.jsonl
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_KS = (1, 2, 3, 5, 8)
N_SUBSTITUTION_DRAWS = 3
KSHAP_PAIRS = 128
HARNESS_VERSION = "2026-12-28b"
#: Fixed names. Parametric families are also accepted (see ``is_known_method``): ``eg<N>`` and
#: ``eg_perm<N>`` (N samples), ``ig<N>`` (N steps, 8 to 256), ``kshap<N>`` (N coalitions, even),
#: ``occ_span<W>`` (window occlusion, W tokens, 2 to 6).
ALL_METHODS = (
    "gxi",
    "ig32",
    "ig128",
    "eg64",
    "sg_gxi",
    "occ_mask",
    "occ_attn",
    "kshap_mask",
    "random",
    "eg128",
    "eg256",
    "eg_perm64",
    "occ_avg",
    "occ_eg",
    "occ_egperm",
    "occ_span2",
    "occ_span3",
    "occ_span",
    "occ_all",
    "occ_ig",
    "occ_eg256",
)
#: Blends are the mean of z-scored parts; the parts are computed even when only the blend is asked for.
BLENDS = {
    "occ_avg": ("occ_mask", "occ_attn"),
    "occ_eg": ("occ_mask", "occ_attn", "eg64"),
    "occ_egperm": ("occ_mask", "occ_attn", "eg_perm64"),
    # added 2026-12-28 for the scenarios in the runbook
    "occ_span": ("occ_mask", "occ_attn", "occ_span2"),
    "occ_all": ("occ_mask", "occ_attn", "occ_span2", "occ_span3"),
    "occ_ig": ("occ_mask", "occ_attn", "ig128"),
    "occ_eg256": ("occ_mask", "occ_attn", "eg256"),
}
REFERENCE = "gxi"


def _load_tf():
    """The faithfulness harness, loaded by path the way the unit tests load it."""
    name = "token_faithfulness"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, HERE / "token_faithfulness.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Pure helpers (no model): pinned by the unit tests
# ---------------------------------------------------------------------------


def d_score(delta_top: Mapping[int, float], delta_bottom: Mapping[int, float]) -> float:
    """Mean over k of (drop when the top-k are removed - drop when the bottom-k are removed)."""
    if set(delta_top) != set(delta_bottom) or not delta_top:
        raise ValueError("top and bottom removals need the same, non-empty set of k")
    return float(np.mean([delta_top[k] - delta_bottom[k] for k in sorted(delta_top)]))


_PARAMETRIC = (
    (re.compile(r"eg_perm(\d+)"), "eg_perm"),
    (re.compile(r"eg(\d+)"), "eg"),
    (re.compile(r"ig(\d+)"), "ig"),
    (re.compile(r"kshap(\d+)"), "kshap"),
)
_SPAN = re.compile(r"occ_span(\d+)")


def parse_parametric(name: str) -> tuple[str, int] | None:
    """('eg', 256) for 'eg256'; None when the name is not one of the parametric gradient or KernelSHAP families."""
    for pattern, family in _PARAMETRIC:
        m = pattern.fullmatch(name)
        if m:
            return family, int(m.group(1))
    return None


def window_size(name: str) -> int | None:
    m = _SPAN.fullmatch(name)
    return int(m.group(1)) if m else None


def is_known_method(name: str) -> bool:
    if name in ALL_METHODS:
        return True
    w = window_size(name)
    if w is not None:
        return 2 <= w <= 6
    parsed = parse_parametric(name)
    if parsed is None:
        return False
    family, n = parsed
    return {
        "eg": 1 <= n <= 8192,
        "eg_perm": 1 <= n <= 8192,
        "ig": 8 <= n <= 256,
        "kshap": 16 <= n <= 16384 and n % 2 == 0,
    }[family]


def span_scores(effects: Sequence[float], n: int, w: int) -> np.ndarray:
    """Per-token score from window occlusion.

    ``effects[s]`` is the logit drop when tokens s .. s+w-1 are masked together. Token j is covered
    by the windows that start between j-w+1 and j; its score is the mean effect of those windows.
    """
    eff = np.asarray(effects, dtype=float)
    if w < 1 or n < w or len(eff) != n - w + 1:
        raise ValueError("need n - w + 1 window effects for n tokens and window w")
    out = np.zeros(n)
    for j in range(n):
        lo, hi = max(0, j - w + 1), min(j, n - w)
        out[j] = eff[lo : hi + 1].mean()
    return out


def method_rng(seed: int, mol_index: int, tag: str) -> np.random.RandomState:
    """A random stream that depends only on (seed, molecule, tag), never on which other methods run."""
    return np.random.RandomState((seed + 1000003 * mol_index + zlib.crc32(tag.encode())) % (2**32))


def merge_rows(row_lists: Sequence[Sequence[Mapping[str, Any]]]) -> list[Mapping[str, Any]]:
    """Concatenate shards, keeping the first row for each (smiles, target)."""
    seen, out = set(), []
    for rows in row_lists:
        for r in rows:
            key = (r["smiles"], r["target"])
            if key not in seen:
                seen.add(key)
                out.append(r)
    return out


def usable_ks(n_tokens: int, ks: Sequence[int] = DEFAULT_KS) -> list[int]:
    """The k that leave the top and bottom sets disjoint (k <= n // 2)."""
    return [k for k in ks if k <= n_tokens // 2]


def top_and_bottom(attribution: Sequence[float], k: int) -> tuple[list[int], list[int]]:
    """Indices of the k most positive and the k most negative values (stable on ties)."""
    a = np.asarray(attribution, dtype=float)
    order = np.argsort(-a, kind="stable")
    return [int(i) for i in order[:k]], [int(i) for i in order[::-1][:k]]


def shapley_kernel_coalitions(n: int, n_pairs: int, rng: np.random.RandomState) -> np.ndarray:
    """Coalitions for KernelSHAP, drawn from the Shapley kernel, each with its complement.

    A coalition size s in 1..n-1 is drawn with probability proportional to
    1 / (s (n - s)), the Shapley kernel summed over the subsets of that size, then a subset of
    that size is drawn uniformly. Because the draw already follows the kernel, the regression
    that uses these rows needs no further weights. Returns an array of shape (2 n_pairs, n).
    """
    if n < 2:
        raise ValueError("need at least two players")
    sizes = np.arange(1, n)
    prob = 1.0 / (sizes * (n - sizes))
    prob /= prob.sum()
    rows = []
    for _ in range(n_pairs):
        s = int(rng.choice(sizes, p=prob))
        member = np.zeros(n, dtype=bool)
        member[rng.choice(n, s, replace=False)] = True
        rows.append(member)
        rows.append(~member)
    return np.array(rows)


def kernel_shap_solve(
    coalitions: np.ndarray, values: np.ndarray, f_full: float, f_empty: float, ridge: float = 1e-9
) -> np.ndarray:
    """Attributions phi with sum(phi) = f_full - f_empty that best fit f(S) - f_empty = sum_{i in S} phi_i."""
    X = coalitions.astype(float)
    y = np.asarray(values, dtype=float) - f_empty
    total = f_full - f_empty
    n = X.shape[1]
    if n == 1:
        return np.array([total])
    y_reduced = y - X[:, -1] * total
    X_reduced = X[:, :-1] - X[:, -1:]
    gram = X_reduced.T @ X_reduced + ridge * np.eye(n - 1)
    phi = np.linalg.solve(gram, X_reduced.T @ y_reduced)
    return np.append(phi, total - phi.sum())


def zscore(a: Sequence[float]) -> np.ndarray:
    """Centre and scale to unit sd; a constant vector becomes zeros rather than NaN."""
    x = np.asarray(a, dtype=float)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)


def blend(parts: Sequence[Sequence[float]]) -> np.ndarray:
    """Mean of the z-scored parts: each contributes on the same scale whatever its units."""
    if not parts:
        raise ValueError("nothing to blend")
    return np.mean([zscore(p) for p in parts], axis=0)


def summarise_dev(
    rows: Sequence[Mapping[str, Any]], *, reference: str = REFERENCE, n_boot: int = 5000
) -> dict[str, Any]:
    """Per target and method: D, agreement and cost, with paired differences from the reference."""
    tf = _load_tf()
    by_target: dict[str, list[Mapping[str, Any]]] = {}
    for r in rows:
        by_target.setdefault(r["target"], []).append(r)
    out: dict[str, Any] = {}
    for target, rs in sorted(by_target.items()):
        methods = sorted({m for r in rs for m in r["methods"]})
        block: dict[str, Any] = {"molecules": len(rs), "methods": {}}
        for m in methods:
            have = [r for r in rs if m in r["methods"]]
            entry = {
                "D": tf.bootstrap_mean([r["methods"][m]["D"] for r in have], n_boot=n_boot),
                "rho_mask": tf.bootstrap_mean(
                    [r["methods"][m]["rho_mask"] for r in have], n_boot=n_boot
                ),
                "rho_attn": tf.bootstrap_mean(
                    [r["methods"][m]["rho_attn"] for r in have], n_boot=n_boot
                ),
                "median_seconds": float(np.median([r["seconds"][m] for r in have])),
            }
            if reference in methods and m != reference and len(have) == len(rs):
                entry["D_minus_reference"] = tf.paired_bootstrap_diff(
                    [r["methods"][m]["D"] for r in rs],
                    [r["methods"][reference]["D"] for r in rs],
                    n_boot=n_boot,
                )
            if all("D_mask" in r["methods"][m] for r in have):
                entry["D_mask"] = tf.bootstrap_mean(
                    [r["methods"][m]["D_mask"] for r in have], n_boot=n_boot
                )
                if (
                    reference in methods
                    and m != reference
                    and len(have) == len(rs)
                    and all("D_mask" in r["methods"][reference] for r in rs)
                ):
                    entry["D_mask_minus_reference"] = tf.paired_bootstrap_diff(
                        [r["methods"][m]["D_mask"] for r in rs],
                        [r["methods"][reference]["D_mask"] for r in rs],
                        n_boot=n_boot,
                    )
            block["methods"][m] = entry
        out[target] = block
    return out


# ---------------------------------------------------------------------------
# Model-dependent part
# ---------------------------------------------------------------------------


def _grad_wrt(probe, inter, attention, head, task_index):
    probe.model.zero_grad(set_to_none=True)
    probe.logit(probe.cls(inter, attention), head, task_index).sum().backward()
    return inter.grad


def attr_gxi(probe, E, A, head, ti, **_):
    x = E.clone().requires_grad_(True)
    return (_grad_wrt(probe, x, A, head, ti) * E).sum(-1)[0].detach().numpy()


def attr_ig(probe, E, A, head, ti, steps, **_):
    return probe.ig_batched(E, A, probe.torch.zeros_like(E), head, ti, steps=steps).numpy()


EG_CHUNK = 128


def _eg_core(probe, E, A, head, ti, base, alpha, chunk: int = EG_CHUNK):
    """Mean over the samples of (E - base) * grad at base + alpha (E - base), in chunks to bound memory."""
    samples = base.shape[0]
    total = None
    for i in range(0, samples, chunk):
        b, a = base[i : i + chunk], alpha[i : i + chunk]
        inter = (b + a * (E - b)).detach().requires_grad_(True)
        grad = _grad_wrt(probe, inter, A.repeat(b.shape[0], 1), head, ti)
        part = ((E - b) * grad).sum(-1).sum(0).detach()
        total = part if total is None else total + part
    return (total / samples).numpy()


def attr_eg(probe, E, A, head, ti, real, substitute_ids, rng, samples=64, **_):
    """Expected gradients: baselines are the input with its real tokens swapped for random tokens."""
    torch = probe.torch
    base = E.repeat(samples, 1, 1).clone()
    draws = rng.choice(substitute_ids, size=(samples, len(real)))
    base[:, real, :] = probe.emb(torch.as_tensor(draws)).detach()
    alpha = torch.as_tensor(rng.uniform(size=(samples, 1, 1)), dtype=E.dtype)
    return _eg_core(probe, E, A, head, ti, base, alpha)


def attr_eg_perm(probe, E, A, head, ti, real, rng, ids, samples=64, **_):
    """Expected gradients whose baselines are the molecule's own tokens in random order.

    No outside token list is needed and every baseline has the same composition as the input.
    """
    torch = probe.torch
    own = ids[0, real].numpy()
    base = E.repeat(samples, 1, 1).clone()
    draws = np.stack([rng.permutation(own) for _ in range(samples)])
    base[:, real, :] = probe.emb(torch.as_tensor(draws)).detach()
    alpha = torch.as_tensor(rng.uniform(size=(samples, 1, 1)), dtype=E.dtype)
    return _eg_core(probe, E, A, head, ti, base, alpha)


def resolve_gradient(name: str):
    """(function, kwargs) for a parametric gradient method, or None."""
    parsed = parse_parametric(name)
    if parsed is None:
        return None
    family, n = parsed
    return {
        "eg": (attr_eg, {"samples": n}),
        "eg_perm": (attr_eg_perm, {"samples": n}),
        "ig": (attr_ig, {"steps": n}),
    }.get(family)


def attr_sg_gxi(probe, E, A, head, ti, real, rng, samples=32, noise=0.15, **_):
    """SmoothGrad: average the gradient over noisy copies of the embeddings, then multiply by the input."""
    torch = probe.torch
    sigma = noise * float(E[0, real].std())
    eps = torch.as_tensor(rng.normal(size=(samples,) + tuple(E.shape[1:])), dtype=E.dtype) * sigma
    noisy = (E + eps).detach().requires_grad_(True)
    grad = _grad_wrt(probe, noisy, A.repeat(samples, 1), head, ti).mean(0, keepdim=True)
    return (grad * E).sum(-1)[0].detach().numpy()


def _target_logits(probe, cls, targets):
    return {label: probe.logit(cls, head, ti).detach().numpy() for label, head, ti in targets}


def _chunked_cls(probe, ids, att, chunk=192):
    torch = probe.torch
    out = []
    with torch.no_grad():
        for i in range(0, ids.shape[0], chunk):
            out.append(probe.cls(probe.emb(ids[i : i + chunk]), att[i : i + chunk]))
    return torch.cat(out)


def compute_attributions(
    probe,
    smiles: str,
    mol_index: int,
    targets: list[tuple[str, str, int | None]],
    methods: Sequence[str],
    substitute_ids: np.ndarray,
    seed: int,
    *,
    stable_draws: bool = False,
) -> dict[str, Any] | None:
    """Token attributions for one molecule: every target, every requested method.

    Returns None for a molecule with too few tokens. Otherwise a dict with the tokenisation
    (``ids``, ``A``, ``real``), the substitution ``draws`` shared by every method, and per target
    the attributions, their seconds, the occlusion effects and the logit of the unperturbed input.

    With ``stable_draws`` the substitution draws and every stochastic method use a random stream
    that depends only on (seed, molecule, method, target), so the same molecule gets the same draws
    whatever other methods are requested. Without it the single shared stream of the 2026-12-28
    rounds 1 and 2 is reproduced exactly (those draws changed when the method list changed).
    """
    tf = _load_tf()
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
    n = len(real)
    if n < tf.MIN_TOKENS:
        return None
    rng = np.random.RandomState(seed + mol_index)
    wanted = list(methods)
    needed = set(wanted)
    for b in wanted:
        needed.update(BLENDS.get(b, ()))
    methods = sorted(needed)
    E = probe.emb(ids).detach()
    base_ids = ids[0]

    # target-independent forward passes: occlusion first, timed on its own
    t0 = time.perf_counter()
    rows_ids, rows_att = [base_ids.clone()], [A[0].clone()]
    for i in real:
        a = A[0].clone()
        a[i] = 0
        rows_ids.append(base_ids.clone())
        rows_att.append(a)
    for i in real:
        x = base_ids.clone()
        x[i] = probe.mask_id
        rows_ids.append(x)
        rows_att.append(A[0].clone())
    occ_cls = _chunked_cls(probe, torch.stack(rows_ids), torch.stack(rows_att))
    occ_logits = _target_logits(probe, occ_cls, targets)
    occ_seconds = time.perf_counter() - t0

    # further batches, each timed on its own: KernelSHAP coalitions and window occlusion
    extra: dict[str, dict[str, Any]] = {}
    for name in methods:
        if name == "kshap_mask":
            n_coal = 2 * KSHAP_PAIRS
        else:
            parsed = parse_parametric(name)
            n_coal = parsed[1] if parsed and parsed[0] == "kshap" else None
        w = window_size(name)
        if n_coal is None and w is None:
            continue
        t0 = time.perf_counter()
        rows_ids, rows_att, coalitions = [], [], None
        if n_coal is not None:
            krng = method_rng(seed, mol_index, name) if stable_draws else rng
            coalitions = shapley_kernel_coalitions(n, n_coal // 2, krng)
            for member in coalitions:
                x = base_ids.clone()
                for j, keep in enumerate(member):
                    if not keep:
                        x[real[j]] = probe.mask_id
                rows_ids.append(x)
                rows_att.append(A[0].clone())
            x = base_ids.clone()
            for j in real:
                x[j] = probe.mask_id
            rows_ids.append(x)
            rows_att.append(A[0].clone())
        else:
            for s in range(n - w + 1):
                x = base_ids.clone()
                for j in real[s : s + w]:
                    x[j] = probe.mask_id
                rows_ids.append(x)
                rows_att.append(A[0].clone())
        cls_x = _chunked_cls(probe, torch.stack(rows_ids), torch.stack(rows_att))
        extra[name] = {
            "coalitions": coalitions,
            "window": w,
            "logits": _target_logits(probe, cls_x, targets),
            "seconds": time.perf_counter() - t0,
        }

    # the substitution draws every method is scored with
    draw_rng = method_rng(seed, mol_index, "draws") if stable_draws else rng
    draws = draw_rng.choice(substitute_ids, size=(N_SUBSTITUTION_DRAWS, n))

    legacy = (
        ("gxi", attr_gxi, {}),
        ("ig32", attr_ig, {"steps": 32}),
        ("ig128", attr_ig, {"steps": 128}),
        ("eg64", attr_eg, {"samples": 64}),
        ("eg128", attr_eg, {"samples": 128}),
        ("eg256", attr_eg, {"samples": 256}),
        ("eg_perm64", attr_eg_perm, {"samples": 64}),
        ("sg_gxi", attr_sg_gxi, {}),
    )
    listed = {name for name, _, _ in legacy}
    gradient_jobs = [job for job in legacy if job[0] in methods]
    for name in methods:
        if name not in listed:
            resolved = resolve_gradient(name)
            if resolved is not None:
                gradient_jobs.append((name, resolved[0], resolved[1]))

    per_target: dict[str, dict[str, Any]] = {}
    for label, head, ti in targets:
        lg = occ_logits[label]
        f0 = float(lg[0])
        d_attn = f0 - lg[1 : 1 + n]
        d_mask = f0 - lg[1 + n : 1 + 2 * n]
        attrs, secs = {}, {}
        occ_share = occ_seconds / len(targets)
        if "occ_attn" in methods:
            attrs["occ_attn"], secs["occ_attn"] = d_attn, occ_share
        if "occ_mask" in methods:
            attrs["occ_mask"], secs["occ_mask"] = d_mask, occ_share
        for name, e in extra.items():
            share = e["seconds"] / len(targets)
            vals = e["logits"][label]
            t1 = time.perf_counter()
            if e["coalitions"] is not None:
                attrs[name] = kernel_shap_solve(
                    e["coalitions"], vals[: len(e["coalitions"])], f0, float(vals[-1])
                )
            else:
                attrs[name] = span_scores(f0 - vals, n, e["window"])
            secs[name] = share + (time.perf_counter() - t1)
        for name, fn, kw in gradient_jobs:
            mrng = method_rng(seed, mol_index, f"{name}|{label}") if stable_draws else rng
            t1 = time.perf_counter()
            full = fn(
                probe,
                E,
                A,
                head,
                ti,
                real=real,
                substitute_ids=substitute_ids,
                rng=mrng,
                ids=ids,
                **kw,
            )
            attrs[name] = full[real]
            secs[name] = time.perf_counter() - t1
        for name, parts in BLENDS.items():
            if name in methods:
                attrs[name] = blend([attrs[q] for q in parts])
                secs[name] = sum(secs[q] for q in parts)
        attrs = {k: v for k, v in attrs.items() if k in set(wanted)}
        secs = {k: v for k, v in secs.items() if k in set(wanted)}
        if "random" in wanted:
            rrng = method_rng(seed, mol_index, f"random|{label}") if stable_draws else rng
            attrs["random"], secs["random"] = rrng.randn(n), 0.0
        per_target[label] = {
            "head": head,
            "task_index": ti,
            "attrs": attrs,
            "secs": secs,
            "d_mask": d_mask,
            "d_attn": d_attn,
            "f0": f0,
        }
    return {"ids": ids, "A": A, "real": real, "n": n, "draws": draws, "targets": per_target}


def evaluate_molecule(
    probe,
    smiles: str,
    mol_index: int,
    targets: list[tuple[str, str, int | None]],
    methods: Sequence[str],
    substitute_ids: np.ndarray,
    seed: int,
    *,
    second_d: bool = False,
    stable_draws: bool = False,
) -> list[dict[str, Any]]:
    """One molecule, every target, every method, scored with D. ``targets`` are (label, head, task_index).

    ``second_d`` adds ``D_mask``: the same top-minus-bottom removal, but replacing the tokens by
    ``<mask>`` instead of random tokens. It needs no random draws and is independent of the
    Expected Gradients variants whose baselines are random tokens (not of mask occlusion or KernelSHAP).
    """
    tf = _load_tf()
    torch = probe.torch
    got = compute_attributions(
        probe, smiles, mol_index, targets, methods, substitute_ids, seed, stable_draws=stable_draws
    )
    if got is None:
        return []
    ids, A, real, n, draws = got["ids"], got["A"], got["real"], got["n"], got["draws"]
    base_ids = ids[0]
    ks = usable_ks(n)
    out = []
    for label, t in got["targets"].items():
        head, ti, attrs, secs = t["head"], t["task_index"], t["attrs"], t["secs"]
        d_mask, d_attn, f0 = t["d_mask"], t["d_attn"], t["f0"]

        # score every method with the same substitution draws, in one batch
        variants, tags = [], []
        for name, a in attrs.items():
            for k in ks:
                top, bottom = top_and_bottom(a, k)
                for arm, chosen in (("top", top), ("bottom", bottom)):
                    for d in range(N_SUBSTITUTION_DRAWS):
                        x = base_ids.clone()
                        for j in chosen:
                            x[real[j]] = int(draws[d, j])
                        variants.append(x)
                        tags.append((name, k, arm))
        V = torch.stack(variants)
        cls = _chunked_cls(probe, V, A.repeat(V.shape[0], 1))
        v_logits = probe.logit(cls, head, ti).detach().numpy()
        acc: dict[tuple[str, int, str], list[float]] = {}
        for tag, val in zip(tags, v_logits):
            acc.setdefault(tag, []).append(f0 - float(val))
        macc: dict[tuple[str, int, str], float] = {}
        if second_d:
            mvars, mtags = [], []
            for name, a in attrs.items():
                for k in ks:
                    top, bottom = top_and_bottom(a, k)
                    for arm, chosen in (("top", top), ("bottom", bottom)):
                        x = base_ids.clone()
                        for j in chosen:
                            x[real[j]] = probe.mask_id
                        mvars.append(x)
                        mtags.append((name, k, arm))
            MV = torch.stack(mvars)
            mcls = _chunked_cls(probe, MV, A.repeat(MV.shape[0], 1))
            m_logits = probe.logit(mcls, head, ti).detach().numpy()
            macc = {tag: f0 - float(val) for tag, val in zip(mtags, m_logits)}
        methods_out = {}
        for name, a in attrs.items():
            top = {k: float(np.mean(acc[(name, k, "top")])) for k in ks}
            bottom = {k: float(np.mean(acc[(name, k, "bottom")])) for k in ks}
            methods_out[name] = {
                "D": d_score(top, bottom),
                "top": {str(k): v for k, v in top.items()},
                "bottom": {str(k): v for k, v in bottom.items()},
                "rho_mask": tf.spearman(a, d_mask),
                "rho_attn": tf.spearman(a, d_attn),
            }
            if second_d:
                methods_out[name]["D_mask"] = d_score(
                    {k: macc[(name, k, "top")] for k in ks},
                    {k: macc[(name, k, "bottom")] for k in ks},
                )
        out.append(
            {
                "smiles": smiles,
                "target": label,
                "n_tok": n,
                "f0": f0,
                "ks": ks,
                "methods": methods_out,
                "seconds": secs,
            }
        )
    return out


# ---------------------------------------------------------------------------
# Sanity gate: does the attribution read the model?
# ---------------------------------------------------------------------------


def randomized_probe(probe, scope: str, seed: int):
    """A copy of the probe whose weights are re-initialised: ``head`` (the two output heads),
    ``top`` (heads and the last encoder layer) or ``all`` (every weight, embeddings included)."""
    import copy
    import re

    if scope not in {"head", "top", "all"}:
        raise ValueError(f"unknown scope {scope!r}")
    torch = probe.torch
    model = copy.deepcopy(probe.model)
    layers = [
        int(m.group(1))
        for n, _ in model.named_parameters()
        if (m := re.search(r"encoder\.layer\.(\d+)\.", n))
    ]
    last = max(layers) if layers else None
    gen = torch.Generator().manual_seed(seed)

    def selected(name: str) -> bool:
        if scope == "all":
            return True
        in_head = name.startswith(("herg_head", "tox21_head"))
        return in_head or (scope == "top" and last is not None and f"encoder.layer.{last}." in name)

    with torch.no_grad():
        for name, prm in model.named_parameters():
            if not selected(name):
                continue
            if "LayerNorm" in name or "layer_norm" in name:
                prm.fill_(1.0 if name.endswith("weight") else 0.0)
            elif prm.dim() > 1:
                prm.copy_(torch.randn(prm.shape, generator=gen) * 0.02)
            else:
                prm.zero_()
    model.eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    clone = copy.copy(probe)
    clone.model = model
    clone.emb = model.backbone.get_input_embeddings()
    return clone


def summarise_sanity(rows: Sequence[Mapping[str, Any]], *, n_boot: int = 3000) -> dict[str, Any]:
    """Mean Spearman between the trained model's attribution and the re-initialised model's, per scope and method.

    ``null`` is the same quantity between two independent re-initialisations: what unrelated models give.
    """
    tf = _load_tf()
    out: dict[str, Any] = {}
    keys = sorted({(r["target"], r["scope"], m) for r in rows for m in r["rho_trained"]})
    for target, scope, method in keys:
        mine = [
            r
            for r in rows
            if r["target"] == target and r["scope"] == scope and method in r["rho_trained"]
        ]
        out.setdefault(target, {}).setdefault(scope, {})[method] = {
            "trained_vs_random": tf.bootstrap_mean(
                [r["rho_trained"][method] for r in mine], n_boot=n_boot
            ),
            "random_vs_random": tf.bootstrap_mean(
                [r["rho_null"][method] for r in mine], n_boot=n_boot
            ),
        }
    return out


def cmd_sanity(args: argparse.Namespace) -> int:
    os.environ.setdefault("TOXPRED_DEVICE", "cpu")
    tf = _load_tf()
    import torch

    torch.set_num_threads(args.threads)
    from toxpred.domain.endpoints import TOX21_TASK_INDEX

    targets = (
        [("herg", "herg", None)]
        if args.endpoint == "herg"
        else [(f"tox21:{t}", "tox21", TOX21_TASK_INDEX[t]) for t in args.tasks.split(",") if t]
    )
    methods = [m for m in args.methods.split(",") if m]
    scopes = [x for x in args.scopes.split(",") if x]
    sample = tf.draw_sample(load_split_smiles(args.split_csv), n=args.n, seed=args.seed)
    probe = tf._Probe(model_id=args.model_id)
    token_ids = set()
    for smi in sample:
        enc = probe.tok([smi], return_offsets_mapping=True)
        token_ids.update(
            int(t) for t, (a, b) in zip(enc["input_ids"][0], enc["offset_mapping"][0]) if b > a
        )
    substitute_ids = np.array(sorted(token_ids))
    variants = {
        sc: (randomized_probe(probe, sc, 1), randomized_probe(probe, sc, 2)) for sc in scopes
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with out.open("w") as fh:
        for mi, smi in enumerate(sample):
            base = compute_attributions(probe, smi, mi, targets, methods, substitute_ids, args.seed)
            if base is None:
                continue
            for sc, (r1, r2) in variants.items():
                one = compute_attributions(r1, smi, mi, targets, methods, substitute_ids, args.seed)
                two = compute_attributions(r2, smi, mi, targets, methods, substitute_ids, args.seed)
                for label in base["targets"]:
                    a0, a1, a2 = (x["targets"][label]["attrs"] for x in (base, one, two))
                    fh.write(
                        json.dumps(
                            {
                                "smiles": smi,
                                "target": label,
                                "scope": sc,
                                "rho_trained": {m: tf.spearman(a0[m], a1[m]) for m in methods},
                                "rho_null": {m: tf.spearman(a1[m], a2[m]) for m in methods},
                            }
                        )
                        + "\n"
                    )
            fh.flush()
            if (mi + 1) % 10 == 0:
                print(f"  {mi + 1}/{len(sample)} molecules, {time.time() - t0:.0f}s", flush=True)
    print(f"done in {time.time() - t0:.0f}s -> {out}", flush=True)
    return 0


def cmd_sanity_summarise(args: argparse.Namespace) -> int:
    rows = [json.loads(line) for line in Path(args.rows).read_text().splitlines() if line.strip()]
    summary = summarise_sanity(rows)
    Path(args.rows).with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    for target, scopes in summary.items():
        for scope, methods in scopes.items():
            print(f"\n=== {target}, weights re-initialised: {scope} ===")
            print(f"{'method':12s} {'trained vs random':>20s} {'random vs random':>20s}")
            for name, e in methods.items():
                print(
                    f"{name:12s} {e['trained_vs_random']['mean']:+20.3f} {e['random_vs_random']['mean']:+20.3f}"
                )
    return 0


# ---------------------------------------------------------------------------
# Chemistry check: matched pairs with opposite labels
# ---------------------------------------------------------------------------


def _load_matched_pairs():
    name = "matched_pairs"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, HERE / "matched_pairs.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _per_pair(chosen: Sequence[Mapping[str, Any]], method: str, key: str) -> list[float]:
    """The mean of the two members of each pair for one method, NaN when both are NaN."""
    values = []
    for r in chosen:
        active, inactive = (
            r["methods"][method][f"{key}_active"],
            r["methods"][method][f"{key}_inactive"],
        )
        values.append(
            float("nan")
            if np.isnan(active) and np.isnan(inactive)
            else np.nanmean([active, inactive])
        )
    return values


def summarise_pairs(rows: Sequence[Mapping[str, Any]], *, n_boot: int = 5000) -> dict[str, Any]:
    """Per method: the localisation z and AUC averaged over the two members of each pair, then over pairs.

    Reported for all pairs and for the pairs in which the model ranked the active member above the inactive one.
    """
    tf = _load_tf()
    out: dict[str, Any] = {}
    for subset, keep in (
        ("all", lambda r: True),
        ("model_ordered_right", lambda r: r["ordered_right"]),
    ):
        chosen = [r for r in rows if keep(r)]
        block: dict[str, Any] = {"pairs": len(chosen)}
        for method in sorted({m for r in chosen for m in r["methods"]}):
            block[method] = {
                "z": tf.bootstrap_mean(_per_pair(chosen, method, "z"), n_boot=n_boot),
                "auc": tf.bootstrap_mean(_per_pair(chosen, method, "auc"), n_boot=n_boot),
            }
        out[subset] = block
    return out


def cmd_pairs(args: argparse.Namespace) -> int:
    os.environ.setdefault("TOXPRED_DEVICE", "cpu")
    tf = _load_tf()
    mp = _load_matched_pairs()
    import pandas as pd
    import torch
    from rdkit import Chem
    from toxpred.domain.endpoints import TOX21_TASK_INDEX
    from toxpred.scientific.featurization.token_structure_align import align_tokens_to_structure

    torch.set_num_threads(args.threads)

    name = "herg" if args.endpoint == "herg" else "tox21"
    label_col = "y" if args.endpoint == "herg" else args.task
    frames = []
    for sp in ("train", "val", "test"):
        d = pd.read_csv(Path(args.splits_dir) / f"{name}_{sp}.csv")[["smiles", label_col]]
        d["split"] = sp
        frames.append(d)
    data = pd.concat(frames, ignore_index=True)
    data["can"] = [
        Chem.MolToSmiles(m) if (m := Chem.MolFromSmiles(s)) is not None else None
        for s in data["smiles"]
    ]
    data = data.dropna(subset=["can"])
    data = data[~data["can"].str.contains(r"\.", regex=True)].drop_duplicates("can")
    labels = dict(zip(data["can"], data[label_col]))
    split_of = dict(zip(data["can"], data["split"]))
    pairs = mp.mine_pairs(data["can"].tolist())
    kept = mp.opposite_label_pairs(pairs, labels)
    if args.stratum == "heldout":
        kept = [k for k in kept if split_of[k[1]] != "train" and split_of[k[2]] != "train"]
    rng = np.random.RandomState(args.seed)
    order = rng.permutation(len(kept))
    used, chosen = set(), []
    for i in order:  # each molecule at most once, so pairs are independent
        pair, active, inactive = kept[i]
        if active in used or inactive in used:
            continue
        used.update((active, inactive))
        chosen.append(kept[i])
        if len(chosen) == args.n_pairs:
            break
    print(
        f"{len(pairs)} matched pairs, {len(kept)} with opposite labels in stratum {args.stratum!r}, "
        f"{len(chosen)} sampled",
        flush=True,
    )

    target = (
        ("herg", "herg", None)
        if args.endpoint == "herg"
        else (f"tox21:{args.task}", "tox21", TOX21_TASK_INDEX[args.task])
    )
    methods = [m for m in args.methods.split(",") if m]
    probe = tf._Probe(model_id=args.model_id)
    ids_seen = set()
    for _, a, b in chosen:
        for smi in (a, b):
            enc = probe.tok([smi], return_offsets_mapping=True)
            ids_seen.update(
                int(t) for t, (x, y) in zip(enc["input_ids"][0], enc["offset_mapping"][0]) if y > x
            )
    substitute_ids = np.array(sorted(ids_seen))

    def member(smi, mol_index, variable, context, sign):
        got = compute_attributions(
            probe, smi, mol_index, [target], methods, substitute_ids, args.seed
        )
        if got is None:
            return None
        enc = probe.tok([smi], return_offsets_mapping=True)
        offs = [tuple(o) for o in enc["offset_mapping"][0]]
        real_offs = [offs[i] for i in got["real"]]
        al = align_tokens_to_structure(smi, real_offs)
        t = got["targets"][target[0]]
        res = {"f0": t["f0"]}
        for m, vec in t["attrs"].items():
            scores = mp.atom_scores(
                len(al.atoms.atom_spans), al.atoms.token_atoms, al.token_bonds, vec
            )
            res[m] = mp.localisation(scores, variable, context, sign)
        return res

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0, written = time.time(), 0
    with out.open("w") as fh:
        for pi, (pair, active, inactive) in enumerate(chosen):
            sides = {
                pair.first: (pair.first_variable, pair.first_context),
                pair.second: (pair.second_variable, pair.second_context),
            }
            ra = member(active, 2 * pi, *sides[active], +1)
            ri = member(inactive, 2 * pi + 1, *sides[inactive], -1)
            if ra is None or ri is None:
                continue
            fh.write(
                json.dumps(
                    {
                        "active": active,
                        "inactive": inactive,
                        "target": target[0],
                        "ordered_right": ra["f0"] > ri["f0"],
                        "variable_active": len(sides[active][0]),
                        "variable_inactive": len(sides[inactive][0]),
                        "methods": {
                            m: {
                                "z_active": ra[m]["z"],
                                "auc_active": ra[m]["auc"],
                                "z_inactive": ri[m]["z"],
                                "auc_inactive": ri[m]["auc"],
                            }
                            for m in methods
                        },
                    }
                )
                + "\n"
            )
            written += 1
            if written % 25 == 0:
                print(f"  {written} pairs, {time.time() - t0:.0f}s", flush=True)
    print(f"done: {written} pairs in {time.time() - t0:.0f}s -> {out}", flush=True)
    return 0


def cmd_pairs_summarise(args: argparse.Namespace) -> int:
    rows = [json.loads(line) for line in Path(args.rows).read_text().splitlines() if line.strip()]
    summary = summarise_pairs(rows)
    Path(args.rows).with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    f = lambda m: f"{m['mean']:+.3f} ({m['lo']:+.3f} to {m['hi']:+.3f})"  # noqa: E731
    for subset, block in summary.items():
        print(
            f"\n=== {subset}: {block['pairs']} pairs (z: 0 = no localisation; AUC: 0.5 = chance) ==="
        )
        for m, e in block.items():
            if m != "pairs":
                print(f"{m:12s} z {f(e['z']):30s} AUC {f(e['auc'])}")
    return 0


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def load_split_smiles(path: str) -> list[str]:
    """Canonical SMILES of a split CSV (column ``smiles``), single components only, duplicates dropped."""
    import pandas as pd
    from rdkit import Chem

    seen, out = set(), []
    for smi in pd.read_csv(path)["smiles"]:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        can = Chem.MolToSmiles(mol)
        if "." in can or can in seen:
            continue
        seen.add(can)
        out.append(can)
    return out


def cmd_run(args: argparse.Namespace) -> int:
    os.environ.setdefault("TOXPRED_DEVICE", "cpu")
    tf = _load_tf()
    import torch

    torch.set_num_threads(args.threads)
    from toxpred.domain.endpoints import TOX21_TASK_INDEX

    if args.endpoint == "herg":
        targets = [("herg", "herg", None)]
    else:
        tasks = [t for t in args.tasks.split(",") if t]
        targets = [(f"tox21:{t}", "tox21", TOX21_TASK_INDEX[t]) for t in tasks]
    methods = [m for m in args.methods.split(",") if m]
    unknown = [m for m in methods if not is_known_method(m)]
    if unknown:
        raise SystemExit(f"unknown method(s): {unknown}")

    shard_k, shard_n = (int(x) for x in args.shard.split("/"))
    if not (shard_n >= 1 and 0 <= shard_k < shard_n):
        raise SystemExit("--shard must be K/N with 0 <= K < N")
    pool = load_split_smiles(args.split_csv)
    sample = tf.draw_sample(pool, n=args.n, seed=args.seed)
    probe = tf._Probe(model_id=args.model_id)
    token_ids = set()
    for smi in sample:
        enc = probe.tok([smi], return_offsets_mapping=True)
        token_ids.update(
            int(t) for t, (s, e) in zip(enc["input_ids"][0], enc["offset_mapping"][0]) if e > s
        )
    substitute_ids = np.array(sorted(token_ids))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = tf._read_done(out)
    t0, kept = time.time(), 0
    with out.open("a") as fh:
        for mi, smi in enumerate(sample):
            if mi % shard_n != shard_k:
                continue
            todo = [t for t in targets if (smi, t[0]) not in done]
            if not todo:
                continue
            for row in evaluate_molecule(
                probe,
                smi,
                mi,
                todo,
                methods,
                substitute_ids,
                args.seed,
                second_d=args.second_d,
                stable_draws=args.stable_draws,
            ):
                fh.write(json.dumps(row) + "\n")
                kept += 1
            fh.flush()
            if (mi + 1) % 10 == 0:
                print(
                    f"  {mi + 1}/{len(sample)} molecules, {kept} rows, {time.time() - t0:.0f}s",
                    flush=True,
                )
    meta = {
        "endpoint": args.endpoint,
        "model_id": probe.prov.model_id,
        "split_csv": args.split_csv,
        "n": args.n,
        "seed": args.seed,
        "methods": methods,
        "targets": [t[0] for t in targets],
        "pool_size": len(pool),
        "substitute_token_ids": len(substitute_ids),
        "substitution_draws": N_SUBSTITUTION_DRAWS,
        "kshap_pairs": KSHAP_PAIRS,
        "harness_version": HARNESS_VERSION,
        "stable_draws": args.stable_draws,
        "second_d": args.second_d,
        "shard": args.shard,
        "seconds": round(time.time() - t0),
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    print(f"done: {kept} rows in {time.time() - t0:.0f}s -> {out}", flush=True)
    return 0


def cmd_ceiling(args: argparse.Namespace) -> int:
    """Per-target agreement between the two occlusion signals: the reference the Spearman values are read against."""
    os.environ.setdefault("TOXPRED_DEVICE", "cpu")
    tf = _load_tf()
    import torch

    torch.set_num_threads(args.threads)
    from toxpred.domain.endpoints import TOX21_TASK_INDEX, TOX21_TASKS

    if args.endpoint == "herg":
        targets = [("herg", "herg", None)]
    else:
        targets = [(f"tox21:{t}", "tox21", TOX21_TASK_INDEX[t]) for t in TOX21_TASKS]
    sample = tf.draw_sample(load_split_smiles(args.split_csv), n=args.n, seed=args.seed)
    probe = tf._Probe(model_id=args.model_id)
    acc: dict[str, dict[str, list[float]]] = {
        t[0]: {"signed": [], "atoms": [], "magnitude": []} for t in targets
    }
    for smi in sample:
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
        real = [i for i, (s0, e0) in enumerate(offs) if e0 > s0 and att[0, i] == 1]
        if len(real) < tf.MIN_TOKENS:
            continue
        is_atom = np.array([tf.is_atom_token(smi, offs[i][0]) for i in real])
        rows_ids, rows_att = [ids[0].clone()], [att[0].clone()]
        for i in real:
            a = att[0].clone()
            a[i] = 0
            rows_ids.append(ids[0].clone())
            rows_att.append(a)
        for i in real:
            x = ids[0].clone()
            x[i] = probe.mask_id
            rows_ids.append(x)
            rows_att.append(att[0].clone())
        n = len(real)
        cls = _chunked_cls(probe, torch.stack(rows_ids), torch.stack(rows_att))
        for label, head, ti in targets:
            lg = probe.logit(cls, head, ti).detach().numpy()
            d_attn, d_mask = lg[0] - lg[1 : 1 + n], lg[0] - lg[1 + n : 1 + 2 * n]
            acc[label]["signed"].append(tf.spearman(d_mask, d_attn))
            acc[label]["atoms"].append(tf.spearman(d_mask[is_atom], d_attn[is_atom]))
            acc[label]["magnitude"].append(tf.spearman(np.abs(d_mask), np.abs(d_attn)))
    result = {}
    for label, d in acc.items():
        result[label] = {}
        for kind, values in d.items():
            x = np.array(values, dtype=float)
            x = x[~np.isnan(x)]
            result[label][kind] = {
                "mean": float(x.mean()),
                "median": float(np.median(x)),
                "p5": float(np.percentile(x, 5)),
                "p95": float(np.percentile(x, 95)),
                "n": int(len(x)),
            }
        r = result[label]["signed"]
        print(
            f"{label:16s} signed ceiling mean {r['mean']:+.2f} median {r['median']:+.2f} "
            f"[{r['p5']:+.2f}, {r['p95']:+.2f}] | atoms {result[label]['atoms']['mean']:+.2f} | "
            f"magnitude {result[label]['magnitude']['mean']:+.2f} (n={r['n']})",
            flush=True,
        )
    meta = {
        "model_id": probe.prov.model_id,
        "split_csv": args.split_csv,
        "n": args.n,
        "seed": args.seed,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"meta": meta, "ceiling": result}, indent=2))
    return 0


def cmd_summarise(args: argparse.Namespace) -> int:
    rows = [json.loads(line) for line in Path(args.rows).read_text().splitlines() if line.strip()]
    summary = summarise_dev(rows, n_boot=args.boot)
    Path(args.rows).with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    f = lambda m: f"{m['mean']:+.3f} ({m['lo']:+.3f} to {m['hi']:+.3f})"  # noqa: E731
    for target, block in summary.items():
        print(f"\n=== {target}: {block['molecules']} molecules ===")
        has_mask = any("D_mask" in e for e in block["methods"].values())
        head = f"{'method':12s} {'D (95%)':34s} {'D - gxi (paired)':34s} {'rho mask':>9s} {'rho attn':>9s} {'sec':>7s}"
        print(head + (f" {'D_mask (95%)':34s} {'D_mask - gxi (paired)':34s}" if has_mask else ""))
        for name, e in sorted(block["methods"].items(), key=lambda kv: -kv[1]["D"]["mean"]):
            diff = f(e["D_minus_reference"]) if "D_minus_reference" in e else ""
            line = (
                f"{name:12s} {f(e['D']):34s} {diff:34s} {e['rho_mask']['mean']:+9.3f} {e['rho_attn']['mean']:+9.3f} "
                f"{e['median_seconds']:7.3f}"
            )
            if has_mask:
                dm = f(e["D_mask"]) if "D_mask" in e else ""
                dmd = f(e["D_mask_minus_reference"]) if "D_mask_minus_reference" in e else ""
                line += f" {dm:34s} {dmd:34s}"
            print(line)
    return 0


def cmd_merge(args: argparse.Namespace) -> int:
    row_lists = []
    for path in args.inputs:
        row_lists.append(
            [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        )
    merged = merge_rows(row_lists)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in merged))
    metas = []
    for path in args.inputs:
        try:
            metas.append(json.loads(Path(path).with_suffix(".meta.json").read_text()))
        except (OSError, ValueError):
            metas = []
            break
    if metas:
        meta = dict(metas[0])
        meta.update(
            {
                "shard": "merged",
                "stable_draws": all(m.get("stable_draws") for m in metas),
                "second_d": all(m.get("second_d") for m in metas),
                "merged_from": len(metas),
                "rows": len(merged),
            }
        )
        out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    print(
        f"merged {sum(len(x) for x in row_lists)} rows from {len(row_lists)} files -> {len(merged)} unique rows in {out}"
    )
    return 0


SELFCHECK_SMILES = (
    "COc1ccc2[nH]cc(CCNC(C)=O)c2c1",
    "CN1CCC[C@H]1c1cccnc1",
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
)
SELFCHECK_METHODS = ("gxi", "ig32", "occ_mask", "occ_attn", "occ_span2")


def selfcheck_vectors(probe) -> dict[str, list[float]]:
    """Deterministic attributions on three fixed molecules, for comparing two machines."""
    from toxpred.domain.endpoints import TOX21_TASK_INDEX

    targets = [("herg", "herg", None), ("tox21:NR-AR", "tox21", TOX21_TASK_INDEX["NR-AR"])]
    out: dict[str, list[float]] = {}
    for mi, smi in enumerate(SELFCHECK_SMILES):
        got = compute_attributions(
            probe, smi, mi, targets, SELFCHECK_METHODS, np.array([4, 5, 6]), 1, stable_draws=True
        )
        if got is None:
            raise SystemExit(f"selfcheck molecule has too few tokens: {smi}")
        for label, tgt in got["targets"].items():
            out[f"{smi}|{label}|f0"] = [float(tgt["f0"])]
            for m, a in tgt["attrs"].items():
                out[f"{smi}|{label}|{m}"] = [float(x) for x in a]
    return out


def cmd_selfcheck(args: argparse.Namespace) -> int:
    os.environ.setdefault("TOXPRED_DEVICE", "cpu")
    tf = _load_tf()
    import torch

    torch.set_num_threads(args.threads)
    versions = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "harness": HARNESS_VERSION,
    }
    for mod in ("transformers", "rdkit", "pandas"):
        try:
            versions[mod] = importlib.import_module(mod).__version__
        except Exception as exc:  # noqa: BLE001 - report, do not fail the check on a version string
            versions[mod] = f"missing ({exc})"
    probe = tf._Probe(model_id=args.model_id)
    got = selfcheck_vectors(probe)
    print(
        json.dumps(
            {"model_id": probe.prov.model_id, "versions": versions, "threads": args.threads},
            indent=2,
        )
    )
    if args.write:
        Path(args.write).write_text(
            json.dumps(
                {"model_id": probe.prov.model_id, "versions": versions, "vectors": got}, indent=1
            )
        )
        print(f"wrote {len(got)} vectors -> {args.write}")
        return 0
    expected = json.loads(Path(args.expected).read_text())
    if expected.get("model_id") != probe.prov.model_id:
        print(f"MODEL MISMATCH: expected {expected.get('model_id')}, loaded {probe.prov.model_id}")
        return 1
    bad = 0
    for key, want in expected["vectors"].items():
        have = got.get(key)
        scale = max(1.0, max(abs(x) for x in want))
        tol = 2e-3 * scale
        if (
            have is None
            or len(have) != len(want)
            or max(abs(a - b) for a, b in zip(have, want)) > tol
        ):
            bad += 1
            print(f"DIFFERS: {key}")
    print(
        f"selfcheck: {len(expected['vectors']) - bad} of {len(expected['vectors'])} vectors match"
    )
    return 1 if bad else 0


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--endpoint", choices=("herg", "tox21"), required=True)
    r.add_argument("--tasks", default="NR-AR,SR-MMP,NR-AhR")
    r.add_argument(
        "--split-csv", required=True, help="a validation split CSV with a `smiles` column"
    )
    r.add_argument("--n", type=int, default=200)
    r.add_argument("--seed", type=int, default=20261229)
    r.add_argument("--methods", default=",".join(ALL_METHODS))
    r.add_argument("--model-id", default=None)
    r.add_argument("--threads", type=int, default=4)
    r.add_argument(
        "--stable-draws",
        action="store_true",
        help="draws depend only on (seed, molecule, method); use for every run after 2026-12-28 round 2",
    )
    r.add_argument(
        "--second-d",
        action="store_true",
        help="also score D_mask: removal by <mask> instead of random tokens",
    )
    r.add_argument(
        "--shard",
        default="0/1",
        help="K/N: process the molecules with index %% N == K (write one file per shard)",
    )
    r.add_argument("--out", required=True)
    r.set_defaults(fn=cmd_run)
    c = sub.add_parser(
        "ceiling", help="per-target agreement between mask and attention-drop occlusion"
    )
    c.add_argument("--endpoint", choices=("herg", "tox21"), required=True)
    c.add_argument("--split-csv", required=True)
    c.add_argument("--n", type=int, default=300)
    c.add_argument("--seed", type=int, default=20261229)
    c.add_argument("--model-id", default=None)
    c.add_argument("--threads", type=int, default=2)
    c.add_argument("--out", required=True)
    c.set_defaults(fn=cmd_ceiling)
    mg = sub.add_parser(
        "merge", help="concatenate shard files, keeping one row per (smiles, target)"
    )
    mg.add_argument("--in", dest="inputs", nargs="+", required=True)
    mg.add_argument("--out", required=True)
    mg.set_defaults(fn=cmd_merge)
    sc = sub.add_parser(
        "selfcheck", help="compare deterministic attributions on three molecules with a stored file"
    )
    sc.add_argument("--expected", default=str(HERE / "selfcheck_expected.json"))
    sc.add_argument(
        "--write", default=None, help="write the vectors to this file instead of comparing"
    )
    sc.add_argument("--model-id", default=None)
    sc.add_argument("--threads", type=int, default=2)
    sc.set_defaults(fn=cmd_selfcheck)
    s = sub.add_parser("summarise")
    s.add_argument("--rows", required=True)
    s.add_argument("--boot", type=int, default=5000)
    s.set_defaults(fn=cmd_summarise)
    z = sub.add_parser(
        "sanity", help="re-initialise weights and compare attributions with the trained model's"
    )
    z.add_argument("--endpoint", choices=("herg", "tox21"), required=True)
    z.add_argument("--tasks", default="SR-MMP")
    z.add_argument("--split-csv", required=True)
    z.add_argument("--n", type=int, default=100)
    z.add_argument("--seed", type=int, default=20261230)
    z.add_argument("--methods", default="gxi,ig32,eg64,eg_perm64,occ_mask,occ_avg,occ_eg")
    z.add_argument("--scopes", default="head,all")
    z.add_argument("--model-id", default=None)
    z.add_argument("--threads", type=int, default=4)
    z.add_argument("--out", required=True)
    z.set_defaults(fn=cmd_sanity)
    pr = sub.add_parser(
        "pairs", help="localisation on matched molecular pairs with opposite labels"
    )
    pr.add_argument("--endpoint", choices=("herg", "tox21"), required=True)
    pr.add_argument("--task", default="SR-MMP")
    pr.add_argument("--splits-dir", required=True)
    pr.add_argument(
        "--stratum",
        choices=("heldout", "any"),
        default="heldout",
        help="heldout: neither molecule in the training split; any: no restriction",
    )
    pr.add_argument("--n-pairs", type=int, default=300)
    pr.add_argument("--seed", type=int, default=20261231)
    pr.add_argument("--methods", default="gxi,ig32,eg64,occ_avg,random")
    pr.add_argument("--model-id", default=None)
    pr.add_argument("--threads", type=int, default=4)
    pr.add_argument("--out", required=True)
    pr.set_defaults(fn=cmd_pairs)
    ps = sub.add_parser("pairs-summarise")
    ps.add_argument("--rows", required=True)
    ps.set_defaults(fn=cmd_pairs_summarise)
    zs = sub.add_parser("sanity-summarise")
    zs.add_argument("--rows", required=True)
    zs.set_defaults(fn=cmd_sanity_summarise)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
