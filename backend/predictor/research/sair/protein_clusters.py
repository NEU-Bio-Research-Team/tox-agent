"""Export protein FASTA and freeze externally generated homology clusters.

MMseqs2/CD-HIT are intentionally external to the Python environment.  This
module gives them stable sequence-hash identifiers and validates that a cluster
TSV covers every sequence exactly once before it can influence a split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .dataset_io import file_sha256 as file_sha256
from .features import normalize_sequence, sequence_sha256


def export_fasta(phase1: Path, out: Path) -> dict[str, str]:
    import pandas as pd

    sequences = sorted(
        {
            normalize_sequence(value)
            for value in pd.read_parquet(phase1, columns=["protein_sequence"])["protein_sequence"]
        }
    )
    mapping = {sequence_sha256(sequence): sequence for sequence in sequences}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as handle:
        for digest, sequence in mapping.items():
            handle.write(f">{digest}\n{sequence}\n")
    return mapping


def freeze_cluster_map(
    *,
    phase1: Path,
    cluster_tsv: Path,
    out: Path,
    identity_threshold: float,
    tool: str,
    tool_version: str,
) -> dict[str, object]:
    import pandas as pd

    if not 0 < identity_threshold <= 1:
        raise ValueError("identity_threshold must lie in (0, 1]")
    expected = {
        sequence_sha256(value)
        for value in pd.read_parquet(phase1, columns=["protein_sequence"])["protein_sequence"]
    }
    mapping: dict[str, str] = {}
    for line_number, line in enumerate(cluster_tsv.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            raise ValueError(f"cluster TSV line {line_number} has fewer than two fields")
        representative, member = parts[0].strip(), parts[1].strip()
        if member in mapping and mapping[member] != representative:
            raise ValueError(f"sequence {member} belongs to multiple clusters")
        mapping[member] = representative
    missing = sorted(expected - set(mapping))
    extra = sorted(set(mapping) - expected)
    if missing or extra:
        raise ValueError(f"cluster coverage mismatch: missing={len(missing)}, extra={len(extra)}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(mapping, indent=2, sort_keys=True) + "\n")
    manifest = {
        "manifest_version": "toxagent-sair-protein-clusters-v1",
        "phase1_sha256": file_sha256(phase1),
        "cluster_tsv_sha256": file_sha256(cluster_tsv),
        "cluster_map_sha256": file_sha256(out),
        "tool": tool,
        "tool_version": tool_version,
        "identity_threshold": identity_threshold,
        "sequence_count": len(expected),
        "cluster_count": len(set(mapping.values())),
    }
    manifest_path = out.with_suffix(out.suffix + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    export = subparsers.add_parser("export-fasta")
    export.add_argument("--phase1", type=Path, required=True)
    export.add_argument("--out", type=Path, required=True)
    freeze = subparsers.add_parser("freeze-map")
    freeze.add_argument("--phase1", type=Path, required=True)
    freeze.add_argument("--cluster-tsv", type=Path, required=True)
    freeze.add_argument("--out", type=Path, required=True)
    freeze.add_argument("--identity-threshold", type=float, required=True)
    freeze.add_argument("--tool", required=True)
    freeze.add_argument("--tool-version", required=True)
    args = parser.parse_args(argv)

    if args.command == "export-fasta":
        mapping = export_fasta(args.phase1, args.out)
        print(args.out)
        print(json.dumps({"sequence_count": len(mapping)}))
        return 0
    manifest = freeze_cluster_map(
        phase1=args.phase1,
        cluster_tsv=args.cluster_tsv,
        out=args.out,
        identity_threshold=args.identity_threshold,
        tool=args.tool,
        tool_version=args.tool_version,
    )
    print(args.out)
    print(json.dumps(manifest, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
