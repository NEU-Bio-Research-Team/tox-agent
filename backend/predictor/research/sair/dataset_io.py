"""File identity and deterministic sampling for offline SAIR datasets."""

import hashlib
from pathlib import Path


def file_sha256(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def stable_sample(frame, *, limit: int, salt: str):
    if limit <= 0 or len(frame) <= limit:
        return frame.copy()
    key_column = "activity_row_id" if "activity_row_id" in frame else "entry_id"
    ranks = frame[key_column].map(
        lambda value: int.from_bytes(
            hashlib.sha256(f"{salt}\0{value}".encode()).digest()[:8], "big"
        )
    )
    return frame.loc[ranks.nsmallest(limit).index].copy()
