"""Applicability-domain indices for sequence-only activity prediction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class DomainResult:
    status: str
    score: float
    method: str
    reason: str


class ProteinEmbeddingDomain:
    def __init__(
        self,
        train_embeddings: np.ndarray,
        *,
        in_domain_similarity: float = 0.8,
        limited_similarity: float = 0.6,
    ) -> None:
        values = np.asarray(train_embeddings, dtype=np.float32)
        if values.ndim != 2 or not len(values):
            raise ValueError("train_embeddings must be a non-empty 2D matrix")
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        self.train = values / np.maximum(norms, 1e-12)
        self.in_domain_similarity = in_domain_similarity
        self.limited_similarity = limited_similarity

    def evaluate(self, embedding: np.ndarray) -> DomainResult:
        value = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
        if value.shape[1] != self.train.shape[1]:
            raise ValueError("protein embedding dimension mismatch")
        value /= max(float(np.linalg.norm(value)), 1e-12)
        similarity = float(np.max(value @ self.train.T))
        if similarity >= self.in_domain_similarity:
            status = "in_domain"
        elif similarity >= self.limited_similarity:
            status = "limited"
        else:
            status = "out_of_domain"
        return DomainResult(
            status=status,
            score=similarity,
            method="max_cosine_to_training_protein_embedding",
            reason=f"nearest training protein cosine similarity={similarity:.4f}",
        )


class LigandTanimotoDomain:
    """Exact ECFP4 nearest-neighbour domain check for online inference."""

    def __init__(
        self,
        train_smiles: Sequence[str],
        *,
        in_domain_similarity: float = 0.7,
        limited_similarity: float = 0.4,
    ) -> None:
        from rdkit import Chem
        from rdkit.Chem import rdFingerprintGenerator

        self.generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        self.train = []
        for smiles in dict.fromkeys(map(str, train_smiles)):
            molecule = Chem.MolFromSmiles(smiles)
            if molecule is not None:
                self.train.append(self.generator.GetFingerprint(molecule))
        if not self.train:
            raise ValueError("no valid training ligands for applicability index")
        self.in_domain_similarity = in_domain_similarity
        self.limited_similarity = limited_similarity

    def evaluate(self, smiles: str) -> DomainResult:
        from rdkit import Chem, DataStructs

        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            return DomainResult(
                status="out_of_domain",
                score=0.0,
                method="max_ecfp4_tanimoto_to_training_ligand",
                reason="invalid ligand SMILES",
            )
        fingerprint = self.generator.GetFingerprint(molecule)
        similarity = float(max(DataStructs.BulkTanimotoSimilarity(fingerprint, self.train)))
        if similarity >= self.in_domain_similarity:
            status = "in_domain"
        elif similarity >= self.limited_similarity:
            status = "limited"
        else:
            status = "out_of_domain"
        return DomainResult(
            status=status,
            score=similarity,
            method="max_ecfp4_tanimoto_to_training_ligand",
            reason=f"nearest training ligand ECFP4 Tanimoto={similarity:.4f}",
        )


def joint_status(ligand: DomainResult, protein: DomainResult) -> str:
    order = {"in_domain": 0, "limited": 1, "out_of_domain": 2}
    return max((ligand.status, protein.status), key=order.__getitem__)
