"""Feature extraction for sequence-only SAIR activity models.

The module keeps expensive representations keyed by stable molecular and
protein identities.  It deliberately contains no training code: the same
feature schema is shared by HGB, LightGBM and neural benchmark runners.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


AMINO_ACIDS = tuple("ACDEFGHIKLMNPQRSTVWY")
MORGAN_RADIUS = 2
MORGAN_BITS = 2048
PROTEIN_KMER_HASH_DIM = 64
FEATURE_SCHEMA_VERSION = "toxagent-sair-sequence-features-v2"

DESCRIPTOR_NAMES = (
    "mol_wt",
    "logp",
    "tpsa",
    "h_bond_donors",
    "h_bond_acceptors",
    "rotatable_bonds",
    "ring_count",
    "aromatic_ring_count",
    "fraction_csp3",
    "heavy_atom_count",
    "formal_charge",
)

PROTEIN_COMPOSITION_NAMES = (
    "protein_length_log1p",
    *(f"aa_fraction_{aa}" for aa in AMINO_ACIDS),
)

PROTEIN_SEQUENCE_NAMES = (
    *PROTEIN_COMPOSITION_NAMES,
    *(f"protein_kmer_hash_{index}" for index in range(PROTEIN_KMER_HASH_DIM)),
)


class FeatureInputError(ValueError):
    pass


def sequence_sha256(sequence: str) -> str:
    normalized = normalize_sequence(sequence)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def normalize_sequence(sequence: str) -> str:
    normalized = "".join(str(sequence).split()).upper()
    if not normalized:
        raise FeatureInputError("protein sequence is required")
    if not any(aa in AMINO_ACIDS for aa in normalized):
        raise FeatureInputError("protein sequence has no recognised amino acids")
    return normalized


def protein_composition(sequence: str) -> np.ndarray:
    normalized = normalize_sequence(sequence)
    counts = np.asarray([normalized.count(aa) for aa in AMINO_ACIDS], dtype=np.float32)
    known = float(counts.sum())
    if known == 0:
        raise FeatureInputError("protein sequence has no recognised amino acids")
    return np.concatenate(
        [np.asarray([np.log1p(len(normalized))], dtype=np.float32), counts / known]
    )


def protein_composition_many(sequences: Iterable[str]) -> np.ndarray:
    rows = [protein_composition(sequence) for sequence in sequences]
    if not rows:
        return np.empty((0, len(PROTEIN_COMPOSITION_NAMES)), dtype=np.float32)
    return np.vstack(rows)


def protein_kmer_hash(
    sequence: str,
    *,
    dimension: int = PROTEIN_KMER_HASH_DIM,
) -> np.ndarray:
    """Return a deterministic signed-hash projection of protein 2/3-mers."""
    if dimension <= 0:
        raise ValueError("k-mer hash dimension must be positive")
    normalized = normalize_sequence(sequence)
    vector = np.zeros(dimension, dtype=np.float32)
    for width in (2, 3):
        for start in range(max(0, len(normalized) - width + 1)):
            token = normalized[start : start + width]
            digest = hashlib.blake2b(
                token.encode("ascii"),
                digest_size=8,
                person=b"tox-kmer",
            ).digest()
            value = int.from_bytes(digest, "big")
            vector[value % dimension] += 1.0 if value & (1 << 63) else -1.0
    norm = float(np.linalg.norm(vector))
    return vector if norm == 0.0 else vector / norm


def protein_sequence_features(sequence: str) -> np.ndarray:
    return np.concatenate([protein_composition(sequence), protein_kmer_hash(sequence)])


def protein_sequence_features_many(sequences: Iterable[str]) -> np.ndarray:
    cache: dict[str, np.ndarray] = {}
    rows = []
    for sequence in sequences:
        normalized = normalize_sequence(sequence)
        if normalized not in cache:
            cache[normalized] = protein_sequence_features(normalized)
        rows.append(cache[normalized])
    if not rows:
        return np.empty((0, len(PROTEIN_SEQUENCE_NAMES)), dtype=np.float32)
    return np.vstack(rows)


def _morgan_generator():
    from rdkit.Chem import rdFingerprintGenerator

    return rdFingerprintGenerator.GetMorganGenerator(
        radius=MORGAN_RADIUS,
        fpSize=MORGAN_BITS,
    )


def ligand_descriptors(molecule) -> np.ndarray:
    from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors

    values = np.asarray(
        [
            Descriptors.MolWt(molecule),
            Crippen.MolLogP(molecule),
            rdMolDescriptors.CalcTPSA(molecule),
            Lipinski.NumHDonors(molecule),
            Lipinski.NumHAcceptors(molecule),
            Lipinski.NumRotatableBonds(molecule),
            Lipinski.RingCount(molecule),
            rdMolDescriptors.CalcNumAromaticRings(molecule),
            rdMolDescriptors.CalcFractionCSP3(molecule),
            molecule.GetNumHeavyAtoms(),
            sum(atom.GetFormalCharge() for atom in molecule.GetAtoms()),
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)


@dataclass(frozen=True)
class LigandFeatures:
    matrix: object
    valid: np.ndarray
    names: tuple[str, ...]


def ligand_feature_matrix(
    smiles: Sequence[str],
    *,
    include_morgan: bool,
    include_descriptors: bool,
    morgan_representation: str = "bit",
) -> LigandFeatures:
    """Return a CSR matrix and a row-aligned validity mask.

    Sparse Morgan bits avoid materialising a multi-gigabyte dense matrix for
    the full SAIR table.  Descriptor columns are appended as a small dense
    block converted to CSR.
    """
    from rdkit import Chem, RDLogger
    from scipy import sparse

    if not include_morgan and not include_descriptors:
        raise ValueError("at least one ligand feature block is required")
    if morgan_representation not in {"bit", "count"}:
        raise ValueError("morgan_representation must be 'bit' or 'count'")

    RDLogger.DisableLog("rdApp.*")
    generator = _morgan_generator() if include_morgan else None
    rows: list[int] = []
    cols: list[int] = []
    values: list[float] = []
    descriptors = np.zeros((len(smiles), len(DESCRIPTOR_NAMES)), dtype=np.float32)
    valid = np.zeros(len(smiles), dtype=bool)
    cache: dict[str, tuple[list[int], list[float], np.ndarray] | None] = {}

    for row, value in enumerate(smiles):
        key = str(value)
        if key not in cache:
            molecule = Chem.MolFromSmiles(key)
            if molecule is None:
                cache[key] = None
            else:
                if generator is None:
                    fingerprint_indices: list[int] = []
                    fingerprint_values: list[float] = []
                elif morgan_representation == "count":
                    nonzero = generator.GetCountFingerprint(molecule).GetNonzeroElements()
                    fingerprint_indices = list(nonzero)
                    fingerprint_values = [float(nonzero[index]) for index in fingerprint_indices]
                else:
                    fingerprint_indices = list(generator.GetFingerprint(molecule).GetOnBits())
                    fingerprint_values = [1.0] * len(fingerprint_indices)
                descriptor_values = (
                    ligand_descriptors(molecule)
                    if include_descriptors
                    else np.empty(0, dtype=np.float32)
                )
                cache[key] = (fingerprint_indices, fingerprint_values, descriptor_values)
        cached = cache[key]
        if cached is None:
            continue
        fingerprint_indices, fingerprint_values, descriptor_values = cached
        valid[row] = True
        if generator is not None:
            rows.extend([row] * len(fingerprint_indices))
            cols.extend(fingerprint_indices)
            values.extend(fingerprint_values)
        if include_descriptors:
            descriptors[row] = descriptor_values

    blocks = []
    names: list[str] = []
    if include_morgan:
        data = np.asarray(values, dtype=np.float32)
        blocks.append(sparse.csr_matrix((data, (rows, cols)), shape=(len(smiles), MORGAN_BITS)))
        prefix = "morgan_count" if morgan_representation == "count" else "morgan"
        names.extend(f"{prefix}_{index}" for index in range(MORGAN_BITS))
    if include_descriptors:
        blocks.append(sparse.csr_matrix(descriptors))
        names.extend(DESCRIPTOR_NAMES)
    matrix = blocks[0] if len(blocks) == 1 else sparse.hstack(blocks, format="csr")
    return LigandFeatures(matrix=matrix, valid=valid, names=tuple(names))


@dataclass(frozen=True)
class ProteinEmbeddingCache:
    sequence_hashes: np.ndarray
    embeddings: np.ndarray
    metadata: dict[str, object]

    def __post_init__(self) -> None:
        if self.embeddings.ndim != 2:
            raise ValueError("protein embeddings must be a 2D matrix")
        if len(self.sequence_hashes) != len(self.embeddings):
            raise ValueError("sequence hash and embedding counts differ")
        if len(set(map(str, self.sequence_hashes))) != len(self.sequence_hashes):
            raise ValueError("protein embedding cache has duplicate sequence hashes")

    @property
    def dimension(self) -> int:
        return int(self.embeddings.shape[1])

    def lookup(self, sequences: Sequence[str]) -> np.ndarray:
        index = {str(key): row for row, key in enumerate(self.sequence_hashes)}
        missing: list[str] = []
        rows: list[int] = []
        for sequence in sequences:
            digest = sequence_sha256(sequence)
            if digest not in index:
                missing.append(digest)
            else:
                rows.append(index[digest])
        if missing:
            preview = ", ".join(missing[:3])
            raise FeatureInputError(
                f"protein embedding cache misses {len(missing)} sequences: {preview}"
            )
        return self.embeddings[np.asarray(rows)].astype(np.float32, copy=False)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            sequence_hashes=self.sequence_hashes.astype("U64"),
            embeddings=self.embeddings.astype(np.float32),
            metadata_json=np.asarray(json.dumps(self.metadata, sort_keys=True)),
        )

    @classmethod
    def load(cls, path: Path) -> "ProteinEmbeddingCache":
        with np.load(path, allow_pickle=False) as payload:
            metadata = json.loads(str(payload["metadata_json"].item()))
            return cls(
                sequence_hashes=payload["sequence_hashes"].copy(),
                embeddings=payload["embeddings"].copy(),
                metadata=metadata,
            )


def combine_feature_blocks(*blocks: object):
    from scipy import sparse

    converted = []
    for block in blocks:
        if block is None:
            continue
        converted.append(block if sparse.issparse(block) else sparse.csr_matrix(block))
    if not converted:
        raise ValueError("no feature blocks supplied")
    return converted[0] if len(converted) == 1 else sparse.hstack(converted, format="csr")
