#!/usr/bin/env python3
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import importlib.util
import json
import shutil

import pandas as pd
from Bio import SeqIO

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/family_expansion/contigs/10000/train"
DEST = ROOT / "data/family_expansion/reference/orfs"


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    if shutil.which("prodigal") is None:
        raise RuntimeError("Prodigal not found")

    fasta = SOURCE / "sequences.fasta"
    labels = pd.read_csv(SOURCE / "labels.csv", dtype=str)
    ids = [rec.id for rec in SeqIO.parse(str(fasta), "fasta")]

    if len(ids) != 17245 or len(set(ids)) != len(ids):
        raise ValueError("Expected 17245 unique contigs")
    if labels["contig_id"].duplicated().any():
        raise ValueError("Duplicate label IDs")
    if set(ids) != set(labels["contig_id"]):
        raise ValueError("FASTA/label mismatch")
    if labels["family"].nunique() != 40:
        raise ValueError("Expected 40 families")

    spec = importlib.util.spec_from_file_location(
        "expansion_query_preparation",
        ROOT / "scripts/prepare_query.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    DEST.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".orfs_", dir=DEST.parent) as td:
        tmp = Path(td)
        faa = tmp / "train_proteins.faa"
        mapping = tmp / "train_protein_to_contig.tsv"

        n_contigs, n_orfs = module.make_proteins(
            fasta, faa, mapping, tmp
        )
        if n_contigs != len(ids) or n_orfs == 0:
            raise ValueError("Unexpected ORF output counts")

        protein_map = pd.read_csv(mapping, sep="\t", dtype=str)
        if len(protein_map) != n_orfs:
            raise ValueError("Protein mapping count mismatch")
        if protein_map["protein_id"].duplicated().any():
            raise ValueError("Duplicate protein IDs")
        if not set(protein_map["contig_id"]).issubset(set(ids)):
            raise ValueError("Unknown parent contigs")

        counts = protein_map["contig_id"].value_counts()
        statistics = pd.DataFrame({"contig_id": ids})
        statistics["n_orfs"] = (
            statistics["contig_id"].map(counts).fillna(0).astype(int)
        )
        statistics.to_csv(tmp / "orf_statistics.csv", index=False)

        digest = hashlib.sha256()
        with fasta.open("rb") as handle:
            for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
                digest.update(block)

        (tmp / "orf_manifest.json").write_text(
            json.dumps({
                "input_fasta": str(fasta),
                "input_sha256": digest.hexdigest(),
                "n_contigs": n_contigs,
                "n_orfs": n_orfs,
                "prodigal_mode": "meta",
                "ambiguous_bases": "retained",
            }, indent=2),
            encoding="utf-8"
        )
        tmp.rename(DEST)

    print("CONTIGS:", n_contigs)
    print("PROTEINS:", n_orfs)
    print("CONTIGS_WITHOUT_ORFS:",
          int(statistics["n_orfs"].eq(0).sum()))
    print("OUTPUT:", DEST)
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
