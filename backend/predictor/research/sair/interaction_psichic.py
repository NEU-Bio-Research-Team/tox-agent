"""Bridge to the pinned PSICHIC graph model and frozen ESM feature cache."""

from __future__ import annotations

import hashlib
import importlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import torch_geometric
from torch_geometric.loader import DataLoader

from .dataset_io import file_sha256
from .features import sequence_sha256
from .interaction_data import protein_input


UPSTREAM_COMMIT = "cc445aa28d044c6212023705208b1a7704a00622"
ESM_MODEL = "esm2_t33_650M_UR50D"
WEIGHTS_SHA256 = "ea9d0522b335a8778dea6535a65301f10208dece28cd5865482b0b1fc446168c"
CONTACTS_SHA256 = "8ffe6edbd4173dc8d45c2cd5cb27d43aad77ec26b4c768200c58ae1f96693575"
FOLLOW_BATCH = ("mol_x", "clique_x", "prot_node_aa")


def atomic_torch_save(payload, path: Path) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        staged = Path(temporary.name)
    try:
        torch.save(payload, staged)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


class Psichic:
    def __init__(self, root: Path, weights: Path, cache: Path, device: str):
        root = root.resolve()
        commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True)
        dirty = subprocess.check_output(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
            text=True,
        )
        if commit.strip() != UPSTREAM_COMMIT or dirty:
            raise ValueError(f"PSICHIC checkout must be clean at {UPSTREAM_COMMIT}")
        sys.path.insert(0, str(root))
        self.protein = importlib.import_module("utils.protein_init")
        self.ligand = importlib.import_module("utils.ligand_init")
        self.dataset = importlib.import_module("utils.dataset").ProteinMoleculeDataset
        self.net = importlib.import_module("models.net").net
        self.config = json.loads((root / "config.json").read_text())
        self.device = device
        self.weights = weights / f"{ESM_MODEL}.pt"
        contacts = weights / f"{ESM_MODEL}-contact-regression.pt"
        self.provenance = {
            "upstream_commit": UPSTREAM_COMMIT,
            "encoder": ESM_MODEL,
            "weights_sha256": file_sha256(self.weights),
            "contacts_sha256": file_sha256(contacts),
            "graph_schema": "psichic-native-650m-fp16-cache-v1",
        }
        if self.provenance["weights_sha256"] != WEIGHTS_SHA256 or (
            self.provenance["contacts_sha256"] != CONTACTS_SHA256
        ):
            raise ValueError(
                "ESM model or contact regression weights do not match the pinned files"
            )
        identity = json.dumps(self.provenance, sort_keys=True)
        self.cache = cache / hashlib.sha256(identity.encode()).hexdigest()[:24]
        self.cache.mkdir(parents=True, exist_ok=True)
        self.encoder = None
        self.converter = None

    def protein_graph(self, sequence: str) -> dict:
        path = self.cache / f"{sequence_sha256(sequence)}.pt"
        if path.is_file():
            return torch.load(path, map_location="cpu", weights_only=True)
        if self.encoder is None:
            import esm

            encoder, alphabet = esm.pretrained.load_model_and_alphabet_local(self.weights)
            self.encoder = encoder.eval().requires_grad_(False).to(self.device)
            self.converter = alphabet.get_batch_converter()
        embedding, contacts, _ = self.protein.esm_extract(
            self.encoder, self.converter, sequence, layer=33, approach="last", dim=1280
        )
        length = len(sequence)
        if (
            embedding.shape != (length, 1280)
            or contacts.shape != (length, length)
            or not torch.isfinite(embedding).all()
            or not torch.isfinite(torch.as_tensor(contacts)).all()
        ):
            raise ValueError("invalid protein embedding or contact map")
        edges, edge_weights = self.protein.contact_map(contacts)
        graph = {
            "seq": sequence,
            "seq_feat": torch.as_tensor(self.protein.seq_feature(sequence), dtype=torch.float32),
            "token_representation": embedding.half(),
            "num_nodes": length,
            "edge_index": edges,
            "edge_weight": edge_weights.float(),
        }
        atomic_torch_save(graph, path)
        return graph

    def prepare(self, rows, out: Path):
        from rdkit import rdBase

        pairs = rows.rename(
            columns={
                "standardized_smiles": "Ligand",
                "protein_sequence": "Protein",
                "pic50_median": "regression_label",
            }
        ).reset_index(drop=True)
        pairs["Protein"] = pairs["Protein"].map(protein_input)
        molecules, proteins, failures = {}, {}, {}

        def ligand_graph(smiles: str) -> dict:
            with rdBase.BlockLogs():
                return self.ligand.smiles2graph(smiles)

        for field, values, build in (
            ("Ligand", molecules, ligand_graph),
            ("Protein", proteins, self.protein_graph),
        ):
            errors = {}
            unique_keys = pairs[field].unique()
            for index, key in enumerate(unique_keys, 1):
                try:
                    values[key] = build(key)
                except (RuntimeError, ValueError, KeyError, IndexError, AssertionError) as exc:
                    if isinstance(exc, torch.cuda.OutOfMemoryError):
                        raise
                    errors[key] = str(exc) or type(exc).__name__
                if field == "Protein" and index % 100 == 0:
                    print(f"Protein cache: {index}/{len(unique_keys)}", flush=True)
            for row_id, key in zip(pairs["activity_row_id"], pairs[field]):
                if key in errors:
                    failures.setdefault(row_id, {})[field] = errors[key]
            print(f"{field}: {len(values)} graphs, {len(errors)} failures", flush=True)
        (out / f"{rows['split'].iat[0]}_graph_failures.json").write_text(
            json.dumps(failures, indent=2) + "\n"
        )
        if failures:
            raise ValueError(f"graph coverage is incomplete for {len(failures)} rows; see {out}")
        return self.dataset(pairs, molecules, proteins, cache_transform=False)

    def release_encoder(self) -> None:
        self.encoder = None
        self.converter = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def loader(self, dataset, *, batch_size: int, shuffle: bool = False, seed: int = 17):
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            generator=torch.Generator().manual_seed(seed),
            follow_batch=list(FOLLOW_BATCH),
        )

    def new_model(self, degrees):
        return self.net(
            *degrees, **self.config["params"], regression_head=True, device=self.device
        ).to(self.device)

    def environment(self) -> dict:
        import rdkit

        return {
            "python": sys.version.split()[0],
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "pyg": torch_geometric.__version__,
            "rdkit": rdkit.__version__,
        }


def training_degrees(dataset) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute PNA histograms from training pairs without collation or copies."""
    histograms = []
    for column, graphs, degree in (
        ("Ligand", dataset.mols, lambda graph: graph["bond_feature"].ne(0).sum(dim=0)),
        (
            "Protein",
            dataset.prots,
            lambda graph: torch.bincount(graph["edge_index"][1], minlength=graph["num_nodes"]),
        ),
    ):
        counts = Counter()
        for key, frequency in Counter(dataset.pairs[column]).items():
            bins = torch.bincount(degree(graphs[key]).long()).tolist()
            for index, count in enumerate(bins):
                counts[index] += count * frequency
        histograms.append(torch.tensor([counts[i] for i in range(max(counts) + 1)]))
    return histograms[0], histograms[1]


def forward(model, batch):
    prediction, _, _, spectral, orthogonal, cluster, _ = model(
        mol_x=batch.mol_x,
        mol_x_feat=batch.mol_x_feat,
        bond_x=batch.mol_edge_attr,
        atom_edge_index=batch.mol_edge_index,
        clique_x=batch.clique_x,
        clique_edge_index=batch.clique_edge_index,
        atom2clique_index=batch.atom2clique_index,
        residue_x=batch.prot_node_aa,
        residue_evo_x=batch.prot_node_evo,
        residue_edge_index=batch.prot_edge_index,
        residue_edge_weight=batch.prot_edge_weight,
        mol_batch=batch.mol_x_batch,
        prot_batch=batch.prot_node_aa_batch,
        clique_batch=batch.clique_x_batch,
    )
    return prediction.reshape(-1), spectral + orthogonal + cluster
