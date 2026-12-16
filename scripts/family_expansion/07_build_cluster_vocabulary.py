#!/usr/bin/env python3
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from Bio import SeqIO

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "data/family_expansion/reference"
DEST = REF / "clusters"


def main():
    if DEST.exists():
        raise FileExistsError(DEST)

    table = pd.read_csv(
        REF / "mmseqs/train_ref_cluster.tsv",
        sep="\t", header=None,
        names=["cluster_id", "protein_id"], dtype=str
    )
    if table.isna().any().any() or table["protein_id"].duplicated().any():
        raise ValueError("Invalid cluster membership")

    protein_ids = [
        rec.id for rec in SeqIO.parse(
            str(REF / "prodigal/train_proteins.faa"), "fasta"
        )
    ]
    if len(protein_ids) != len(set(protein_ids)):
        raise ValueError("Duplicate reference protein IDs")
    if set(table["protein_id"]) != set(protein_ids):
        raise ValueError("Cluster/reference ID mismatch")

    representatives = sorted(table["cluster_id"].unique())
    if not set(representatives).issubset(set(protein_ids)):
        raise ValueError("Unknown representatives")

    vocab = pd.DataFrame({
        "cluster_id": representatives,
        "cluster_index": range(len(representatives)),
    })
    index_map = dict(zip(vocab["cluster_id"], vocab["cluster_index"]))
    table["cluster_index"] = table["cluster_id"].map(index_map)
    table = table.sort_values("protein_id")

    with TemporaryDirectory(prefix=".vocab_", dir=REF) as td:
        tmp = Path(td)
        vocab.to_csv(tmp / "cluster_vocab.tsv", sep="\t", index=False)
        table[["protein_id", "cluster_id"]].to_csv(
            tmp / "reference_protein_to_cluster.tsv", sep="\t", index=False
        )
        table[["protein_id", "cluster_index"]].to_csv(
            tmp / "reference_protein_to_cluster_index.tsv",
            sep="\t", index=False
        )
        tmp.rename(DEST)

    print("REFERENCE_PROTEINS:", len(table))
    print("REFERENCE_CLUSTERS:", len(vocab))
    print("OUTPUT:", DEST)
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
