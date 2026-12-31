"""SMILESGNN v2 releases: hERG, Tox21 and ClinTox models from the 2026-12-30 delivery.

Each served model is one *variant* of one endpoint: a SMILESGNN network ensemble (three seeds),
a random forest, a graph-memory regressor (GP2), or the mean of two of them. The arithmetic is
that of the delivery's ``hybrid_models.py`` and ``serve/smilesgnn_service.py``, reproduced here
so that only the parts a variant needs are loaded, and a test holds the two to the same numbers
(the delivery's own ``golden.json`` and a larger comparison against its service).

What a variant returns is the delivery's calibrated probability: its raw score through the Platt
fit recorded in ``decision/<endpoint>.json`` (fitted on out-of-fold scores), judged against the
Youden threshold recorded beside it. The threshold is therefore on the Platt scale, not on the raw
score. ``artifact_herg_threshold`` and ``artifact_tox21_thresholds`` expose those thresholds to the
policy; ClinTox's is declared in the manifest and checked against the decision file at load.

Loading is lazy: ``load()`` checks the decision file and the variant, and the weights are read on
the first request, once, shared by every variant that uses them. A deployment with little memory
pays for the models it is asked about, not for all ten.

The runtime modules are the delivery's own, vendored unmodified in ``smilesgnn_runtime/``.
"""
from __future__ import annotations

import json
import math
import os
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from ...domain.endpoints import TOX21_TASKS
from ..artifacts import ArtifactError, ArtifactSpec
from ..registry import ModelHealth
from .contracts import ClinToxRawOutput, HergRawOutput, Tox21RawOutput

RUNTIME = Path(__file__).resolve().parents[1] / "smilesgnn_runtime"
SEEDS = (0, 1, 2)
#: Set to ``1`` to read every weight at start-up instead of at the first request.
WARM_ENV = "TOXPRED_SMILESGNN_WARM"


@dataclass(frozen=True)
class Variant:
    endpoint: str
    #: The name in the delivery's ``decision/<endpoint>.json`` and ``serve/smilesgnn_service.py``.
    name: str
    #: Network ensembles averaged into the score (``heads/<endpoint>/<name>_s{0,1,2}.pt``).
    nets: tuple[str, ...] = ()
    forest: bool = False
    memory: bool = False


VARIANTS: dict[str, Variant] = {
    "smilesgnn-v2-herg-c8-gp2": Variant("herg", "C8 + GP2", nets=("dist_C_hard",), memory=True),
    "smilesgnn-v2-herg-rf-c8": Variant("herg", "RF + C8", nets=("dist_C_hard",), forest=True),
    "smilesgnn-v2-herg-c8": Variant("herg", "C8", nets=("dist_C_hard",)),
    "smilesgnn-v2-herg-rf": Variant("herg", "RF", forest=True),
    "smilesgnn-v2-tox21-rf-trcnn": Variant("tox21", "RF + TRcnn", nets=("ft_joint_TRcnn",), forest=True),
    "smilesgnn-v2-tox21-trcnn": Variant("tox21", "TRcnn", nets=("ft_joint_TRcnn",)),
    "smilesgnn-v2-tox21-rf": Variant("tox21", "RF", forest=True),
    "smilesgnn-v2-clintox-p1d-comp-aug": Variant("clintox", "P1d_joint_comp_aug", nets=("P1d_joint_comp_aug",)),
    "smilesgnn-v2-clintox-p1d-std": Variant("clintox", "P1d_joint_std", nets=("P1d_joint_std",)),
    "smilesgnn-v2-clintox-rf": Variant("clintox", "RF", forest=True),
}

_runtime_lock = threading.Lock()
_runtime: Any = None


def _load_runtime() -> Any:
    """Import the vendored modules once. They import each other by flat name, so their
    directories go on ``sys.path`` (after everything else: a third-party module of the same
    name, ``model`` or ``features``, must keep winning)."""
    global _runtime
    with _runtime_lock:
        if _runtime is not None:
            return _runtime
        os.environ.setdefault("SMILESGNN_WS", str(RUNTIME))
        for directory in (
            RUNTIME / "smilesgnn-v8", RUNTIME / "smilesgnn-v7", RUNTIME / "smilesgnn-v6",
            RUNTIME / "v3-cases-run" / "smilesgnn-v3-cases" / "vendor",
            RUNTIME / "smilesgnn-v10-study",
        ):
            if str(directory) not in sys.path:
                sys.path.append(str(directory))
        import numpy as np
        import torch
        from rdkit import Chem, DataStructs, RDLogger
        from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator
        from rdkit.Chem.MolStandardize import rdMolStandardize

        import s8paths  # noqa: F401  (the delivery's own wiring; verifies nothing)
        from features import chunk
        from s8models import MODELS
        from v10_memory import encode as memory_encode
        from v10_memory import kernel as memory_kernel

        RDLogger.DisableLog("rdApp.*")

        class Runtime:
            pass

        rt = Runtime()
        rt.np, rt.torch, rt.Chem = np, torch, Chem
        rt.chunk, rt.MODELS = chunk, MODELS
        rt.memory_encode, rt.memory_kernel = memory_encode, memory_kernel
        rt.vocab = json.loads((RUNTIME / "smilesgnn-v7" / "data" / "vocab.json").read_text())
        rt.fingerprints = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        rt.normalizer = rdMolStandardize.Normalizer()
        rt.largest = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
        rt.uncharger = rdMolStandardize.Uncharger()
        rt.descriptors = Descriptors.descList
        rt.maccs, rt.to_numpy = MACCSkeys.GenMACCSKeys, DataStructs.ConvertToNumpyArray
        _runtime = rt
        return rt


def standardise(smiles: str) -> str:
    """ClinTox input: normalise, keep the largest organic fragment, neutralise, canonicalise.
    The split's labels are tied to how a molecule is written, so raw strings score nonsense."""
    rt = _load_runtime()
    mol = rt.Chem.MolFromSmiles(smiles)
    mol = rt.uncharger.uncharge(rt.largest.choose(rt.normalizer.normalize(mol)))
    rt.Chem.SanitizeMol(mol)
    return rt.Chem.MolToSmiles(mol)


def _features(smiles: Sequence[str]):
    """ECFP4 counts (2048) + MACCS (167) + 217 RDKit descriptors: the layout the forests were fitted on."""
    rt = _load_runtime()
    np = rt.np
    rows = []
    for text in smiles:
        mol = rt.Chem.MolFromSmiles(text)
        counts = rt.fingerprints.GetCountFingerprintAsNumPy(mol).astype(np.float32)
        maccs = np.zeros(167, dtype=np.float32)
        rt.to_numpy(rt.maccs(mol), maccs)
        descriptors = np.array([f(mol) for _, f in rt.descriptors], dtype=np.float64)
        descriptors[~np.isfinite(descriptors)] = np.nan
        rows.append(np.concatenate([counts, maccs, np.clip(descriptors, -1e6, 1e6).astype(np.float32)]))
    return np.stack(rows)


class _Weights:
    """The weights of one artifact root, loaded when first asked for and kept."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._lock = threading.RLock()
        self._cache: dict[Any, Any] = {}

    def _once(self, key: Any, build):
        with self._lock:
            if key not in self._cache:
                self._cache[key] = build()
            return self._cache[key]

    # -- the three kinds of component ------------------------------------------------------
    def forest(self, endpoint: str):
        import joblib
        return self._once(("rf", endpoint), lambda: joblib.load(self.root / "hybrid" / endpoint / "rf.joblib"))

    def memory(self, endpoint: str):
        import joblib
        return self._once(("gp2", endpoint), lambda: joblib.load(self.root / "hybrid" / endpoint / "gp2.joblib"))

    def net(self, endpoint: str, name: str, seed: int):
        rt = _load_runtime()

        def build():
            checkpoint = rt.torch.load(
                self.root / "heads" / endpoint / f"{name}_s{seed}.pt", map_location="cpu", weights_only=True)
            cfg = checkpoint["cfg"]
            dataset = "tox21" if cfg["dataset"] == "tox21" else "herg"
            case, builder = rt.MODELS[dataset][cfg["model"]]
            net = builder(len(rt.vocab), len(cfg["tasks"]), case)
            net.load_state_dict(checkpoint["state_dict"], strict=True)
            return net.eval()

        return self._once(("net", endpoint, name, seed), build)

    # -- scores ----------------------------------------------------------------------------
    def forest_score(self, endpoint: str, smiles: Sequence[str]):
        rt = _load_runtime()
        z = self.forest(endpoint)
        x = _features(smiles)
        x = rt.np.where(rt.np.isfinite(x), x, z["median"])
        if z["kind"] == "binary":
            return z["model"].predict_proba(x)[:, 1]
        return rt.np.column_stack([m.predict_proba(x)[:, 1] for m in z["model"]])

    def memory_score(self, endpoint: str, smiles: Sequence[str]):
        rt = _load_runtime()
        z = self.memory(endpoint)
        arrays = _encode(smiles)
        graphs = [(arrays["nodes"][i], arrays["edges"][i], arrays["n"][i]) for i in range(len(smiles))]
        _, query = rt.memory_encode(graphs, z["vocab"])
        kernel = rt.memory_kernel(query, z["reference"])
        if z["kind"] != "binary":
            raise ArtifactError(f"the graph memory of {endpoint} is not a binary one")
        return z["mean"] + kernel @ z["alpha"]

    def net_score(self, endpoint: str, name: str, smiles: Sequence[str], device: str):
        rt = _load_runtime()
        torch, np = rt.torch, rt.np
        arrays = _encode(smiles)
        target = torch.device(device)
        tensors = {k: torch.as_tensor(v, device=target) for k, v in arrays.items()}
        axes = torch.arange(tensors["nodes"].size(1), device=target)
        per_seed = []
        for seed in SEEDS:
            net = self.net(endpoint, name, seed).to(target)
            out = []
            with torch.inference_mode():
                for rows in torch.arange(len(smiles), device=target).split(128):
                    batch = {k: v.index_select(0, rows) for k, v in tensors.items()}
                    batch["valid"] = axes[None] < batch["n"][:, None]
                    out.append(net(batch, torch.zeros_like(rows)).sigmoid().cpu().numpy())
            per_seed.append(np.concatenate(out))
        return np.mean(per_seed, axis=0)


def _encode(smiles: Sequence[str]) -> dict[str, Any]:
    """SMILES strings to the padded graph/sequence arrays the networks read (256 at a time)."""
    rt = _load_runtime()
    np = rt.np
    strings = list(smiles)
    parts = [rt.chunk((strings[i:i + 256], rt.vocab)) for i in range(0, len(strings), 256)]
    out: dict[str, Any] = {}
    for key in parts[0]:
        blocks = [p[key] for p in parts]
        size = np.max([b.shape[1:] for b in blocks], axis=0).astype(int)
        array = np.full((len(strings), *size), -1 if key == "edges" else 0, blocks[0].dtype)
        start = 0
        for block in blocks:
            array[(slice(start, start + len(block)), *[slice(0, d) for d in block.shape[1:]])] = block
            start += len(block)
        out[key] = array
    return out


_weights_by_root: dict[Path, _Weights] = {}
_weights_lock = threading.Lock()


def _shared_weights(root: Path) -> _Weights:
    with _weights_lock:
        return _weights_by_root.setdefault(root, _Weights(root))


class SmilesGNNHybridProvider:
    """One variant of one endpoint, as a registry provider."""

    def __init__(self, spec: ArtifactSpec, variant: Variant, *, device: str = "cpu") -> None:
        self.model_id = spec.model_id
        self.capabilities = frozenset({variant.endpoint})
        self._spec = spec
        self._variant = variant
        self._device = device
        self._entry: dict[str, Any] = {}
        self._weights = _shared_weights(spec.root)
        self._loaded = False

    # -- registry contract -----------------------------------------------------------------
    def load(self) -> None:
        variant = self._variant
        decision = json.loads(self._spec.path(f"decision/{variant.endpoint}.json").read_text())
        models = decision.get("models", {})
        if variant.name not in models:
            raise ArtifactError(f"[{self.model_id}] decision/{variant.endpoint}.json has no entry for {variant.name!r}")
        self._entry = models[variant.name]
        if variant.endpoint == "tox21":
            absent = [t for t in TOX21_TASKS if t not in self._entry or "threshold_probability" not in self._entry[t]]
            if absent:
                raise ArtifactError(f"[{self.model_id}] decision file is missing Tox21 assays: {absent}")
        elif variant.endpoint == "clintox":
            declared = self._spec.declared_thresholds.get("clintox")
            recorded = float(self._entry["threshold_probability"])
            if declared is None or not math.isclose(declared, recorded, abs_tol=1e-9):
                raise ArtifactError(
                    f"[{self.model_id}] the manifest declares a ClinTox threshold of {declared!r}, "
                    f"the decision file records {recorded!r}; they must be the same number"
                )
        _load_runtime()
        if os.environ.get(WARM_ENV) == "1":
            self.predict(["CCO"])
        self._loaded = True

    def health(self) -> ModelHealth:
        detail = "ready" if self._loaded else "not loaded"
        return ModelHealth(self.model_id, self._loaded, self.capabilities, detail)

    # -- operating points ------------------------------------------------------------------
    @property
    def artifact_herg_threshold(self) -> float:
        if self._variant.endpoint != "herg":
            raise AttributeError("artifact_herg_threshold")
        return float(self._entry["threshold_probability"])

    @property
    def artifact_tox21_thresholds(self) -> dict[str, float]:
        if self._variant.endpoint != "tox21":
            raise AttributeError("artifact_tox21_thresholds")
        return {task: float(self._entry[task]["threshold_probability"]) for task in TOX21_TASKS}

    # -- prediction ------------------------------------------------------------------------
    def predict(self, canonical_smiles: Sequence[str]) -> list[Any]:
        if not self._entry:
            raise ArtifactError(f"[{self.model_id}] predict() before load()")
        smiles = list(canonical_smiles)
        if not smiles:
            return []
        try:
            scores = self._scores(smiles)
        except ArtifactError:
            raise
        except Exception as exc:  # noqa: BLE001 — a molecule the encoder cannot read must not look like a score
            raise ArtifactError(f"[{self.model_id}] could not score this batch: {type(exc).__name__}: {exc}") from exc
        endpoint = self._variant.endpoint
        if endpoint == "tox21":
            return [
                Tox21RawOutput(self.model_id, {
                    task: self._platt(self._entry[task], float(scores[i, j]))
                    for j, task in enumerate(TOX21_TASKS)
                })
                for i in range(len(smiles))
            ]
        probabilities = [self._platt(self._entry, float(s)) for s in scores]
        if endpoint == "herg":
            return [HergRawOutput(self.model_id, p) for p in probabilities]
        return [ClinToxRawOutput(self.model_id, p) for p in probabilities]

    @staticmethod
    def _platt(entry: dict[str, Any], score: float) -> float:
        z = entry["platt_coef"] * score + entry["platt_intercept"]
        return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))

    def _scores(self, smiles: list[str]):
        variant, weights = self._variant, self._weights
        endpoint = variant.endpoint
        inputs = [standardise(s) for s in smiles] if endpoint == "clintox" else smiles
        parts = []
        if variant.forest:
            parts.append(weights.forest_score(endpoint, inputs))
        for name in variant.nets:
            score = weights.net_score(endpoint, name, inputs, self._device)
            parts.append(score if endpoint == "tox21" else score.reshape(-1))
        if variant.memory:
            parts.append(weights.memory_score(endpoint, inputs))
        rt = _load_runtime()
        return parts[0] if len(parts) == 1 else rt.np.mean(parts, axis=0)


def factory(spec: ArtifactSpec, *, device: str = "cpu") -> SmilesGNNHybridProvider:
    try:
        variant = VARIANTS[spec.model_id]
    except KeyError:
        raise ArtifactError(
            f"[{spec.model_id}] is not a SMILESGNN v2 variant this build knows: {sorted(VARIANTS)}"
        ) from None
    return SmilesGNNHybridProvider(spec, variant, device=device)
