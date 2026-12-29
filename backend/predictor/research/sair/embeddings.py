"""Extract reproducible, sequence-level ESM-2 embeddings.

Only unique normalized sequences are encoded.  Long proteins are split into
overlapping chunks and pooled by residue count; truncation is never silent.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np

from .features import (
    FEATURE_SCHEMA_VERSION,
    ProteinEmbeddingCache,
    normalize_sequence,
    sequence_sha256,
)


DEFAULT_MODEL_ID = "facebook/esm2_t12_35M_UR50D"


def chunk_sequence(sequence: str, *, chunk_size: int, overlap: int) -> list[str]:
    sequence = normalize_sequence(sequence)
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must lie in [0, chunk_size)")
    if len(sequence) <= chunk_size:
        return [sequence]
    step = chunk_size - overlap
    final_start = len(sequence) - chunk_size
    starts = list(range(0, final_start + 1, step))
    if starts[-1] != final_start:
        starts.append(final_start)
    return [sequence[start : start + chunk_size] for start in starts]


def _mean_pool(hidden, attention_mask, special_tokens_mask):
    residue_mask = attention_mask.bool() & ~special_tokens_mask.bool()
    weights = residue_mask.unsqueeze(-1).to(hidden.dtype)
    counts = weights.sum(dim=1).clamp_min(1.0)
    pooled = (hidden * weights).sum(dim=1) / counts
    return pooled, residue_mask.sum(dim=1)


def extract_embeddings(
    sequences: Iterable[str],
    *,
    model_id: str,
    revision: str,
    batch_size: int,
    chunk_size: int,
    overlap: int,
    device: str | None,
    local_files_only: bool,
) -> ProteinEmbeddingCache:
    import torch
    from transformers import AutoModel, AutoTokenizer

    normalized = sorted({normalize_sequence(sequence) for sequence in sequences})
    if not normalized:
        raise ValueError("no protein sequences supplied")
    if not revision.strip():
        raise ValueError("a pinned model revision is required")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=revision,
        local_files_only=local_files_only,
    )
    model = AutoModel.from_pretrained(
        model_id,
        revision=revision,
        local_files_only=local_files_only,
    ).to(resolved_device)
    model.eval()

    chunk_rows: list[tuple[int, str]] = []
    for sequence_index, sequence in enumerate(normalized):
        chunk_rows.extend(
            (sequence_index, chunk)
            for chunk in chunk_sequence(sequence, chunk_size=chunk_size, overlap=overlap)
        )

    weighted_sums: list[np.ndarray | None] = [None] * len(normalized)
    total_weights = np.zeros(len(normalized), dtype=np.float64)
    with torch.inference_mode():
        for start in range(0, len(chunk_rows), batch_size):
            batch = chunk_rows[start : start + batch_size]
            encoded = tokenizer(
                [chunk for _, chunk in batch],
                padding=True,
                return_tensors="pt",
                return_special_tokens_mask=True,
            )
            special = encoded.pop("special_tokens_mask").to(resolved_device)
            encoded = {key: value.to(resolved_device) for key, value in encoded.items()}
            output = model(**encoded)
            pooled, counts = _mean_pool(
                output.last_hidden_state,
                encoded["attention_mask"],
                special,
            )
            pooled_np = pooled.float().cpu().numpy()
            counts_np = counts.cpu().numpy().astype(np.float64)
            for (sequence_index, _), vector, weight in zip(batch, pooled_np, counts_np):
                contribution = vector.astype(np.float64) * weight
                if weighted_sums[sequence_index] is None:
                    weighted_sums[sequence_index] = contribution
                else:
                    weighted_sums[sequence_index] += contribution
                total_weights[sequence_index] += weight

    embeddings = np.vstack(
        [
            vector / total_weights[index]
            for index, vector in enumerate(weighted_sums)
            if vector is not None
        ]
    ).astype(np.float32)
    if len(embeddings) != len(normalized):
        raise RuntimeError("failed to produce one embedding per sequence")

    return ProteinEmbeddingCache(
        sequence_hashes=np.asarray([sequence_sha256(value) for value in normalized]),
        embeddings=embeddings,
        metadata={
            "cache_version": "toxagent-sair-protein-embeddings-v1",
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "model_id": model_id,
            "revision": revision,
            "pooling": "residue_mean; chunk means weighted by residue count",
            "chunk_size": chunk_size,
            "overlap": overlap,
            "sequence_count": len(normalized),
            "embedding_dimension": int(embeddings.shape[1]),
            "embedding_dtype": "float32",
        },
    )


def main(argv: list[str] | None = None) -> int:
    import pandas as pd

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--revision", required=True, help="pinned Hugging Face revision")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--overlap", type=int, default=128)
    parser.add_argument("--device", default=None)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args(argv)

    frame = pd.read_parquet(args.phase1, columns=["protein_sequence"])
    cache = extract_embeddings(
        frame["protein_sequence"],
        model_id=args.model_id,
        revision=args.revision,
        batch_size=args.batch_size,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        device=args.device,
        local_files_only=args.local_files_only,
    )
    cache.save(args.out)
    print(args.out)
    print(json.dumps(cache.metadata, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
