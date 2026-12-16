#!/usr/bin/env python3
from pathlib import Path
from tempfile import TemporaryDirectory
import importlib.util
import json

import numpy as np
import pandas as pd
from Bio import SeqIO
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/family_expansion"
REF = DATA / "reference"
SOURCE = DATA / "contigs/10000/train"
DEST = DATA / "features/10000/train"


def main():
    if DEST.exists():
        raise FileExistsError(DEST)

    ids = [
        rec.id for rec in SeqIO.parse(
            str(SOURCE / "sequences.fasta"), "fasta"
        )
    ]
    labels = pd.read_csv(SOURCE / "labels.csv", dtype=str)

    if len(ids) != 17245 or len(set(ids)) != len(ids):
        raise ValueError("Expected 17245 unique contigs")
    if labels["contig_id"].duplicated().any():
        raise ValueError("Duplicate label IDs")
    if set(ids) != set(labels["contig_id"]):
        raise ValueError("FASTA/label mismatch")
    if labels["family"].nunique() != 40:
        raise ValueError("Expected 40 families")

    vocab = pd.read_csv(REF / "clusters/cluster_vocab.tsv", sep="\t")
    n_clusters = len(vocab)
    if vocab["cluster_index"].tolist() != list(range(n_clusters)):
        raise ValueError("Invalid cluster indices")
    if n_clusters != 36724:
        raise ValueError("Unexpected reference vocabulary size")

    reference_map = pd.read_csv(
        REF / "clusters/reference_protein_to_cluster_index.tsv",
        sep="\t", dtype={"protein_id": str}
    )
    if reference_map["protein_id"].duplicated().any():
        raise ValueError("Duplicate reference protein IDs")
    if not reference_map["cluster_index"].between(0, n_clusters - 1).all():
        raise ValueError("Invalid reference cluster index")
    protein_to_cluster = dict(zip(
        reference_map["protein_id"],
        reference_map["cluster_index"].astype(int)
    ))

    query_map = pd.read_csv(
        REF / "orfs/train_protein_to_contig.tsv",
        sep="\t", dtype=str
    )
    if query_map.isna().any().any():
        raise ValueError("Missing query protein mappings")
    if query_map["protein_id"].duplicated().any():
        raise ValueError("Duplicate query protein IDs")

    contig_to_row = {cid: i for i, cid in enumerate(ids)}
    if not set(query_map["contig_id"]).issubset(contig_to_row):
        raise ValueError("Unknown parent contig")

    protein_to_row = {
        pid: contig_to_row[cid]
        for pid, cid in query_map[
            ["protein_id", "contig_id"]
        ].itertuples(index=False, name=None)
    }
    total_orfs = np.bincount(
        query_map["contig_id"].map(contig_to_row).to_numpy(dtype=int),
        minlength=len(ids)
    )

    # Reuse the validated best-hit implementation.
    spec = importlib.util.spec_from_file_location(
        "query_preparation", ROOT / "scripts/prepare_query.py"
    )
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)

    hits = DATA / "mapping/10000/train/search_hits.tsv"
    X, mapped_orfs, n_hits = helper.map_hits(
        hits, protein_to_row, protein_to_cluster,
        len(ids), n_clusters, 250000
    )

    if X.shape != (len(ids), n_clusters):
        raise ValueError("Feature shape mismatch")
    if X.nnz == 0 or not np.all(X.data == 1):
        raise ValueError("Expected nonempty binary features")
    if np.any(mapped_orfs > total_orfs):
        raise ValueError("Mapped ORFs exceed total ORFs")

    rates = np.divide(
        mapped_orfs, total_orfs,
        out=np.zeros(len(ids), dtype=float),
        where=total_orfs > 0
    )
    stats = pd.DataFrame({
        "contig_id": ids,
        "total_orfs": total_orfs,
        "mapped_orfs": mapped_orfs,
        "mapping_rate": rates,
        "active_clusters": np.diff(X.indptr),
    })

    ordered_labels = labels.set_index("contig_id").loc[ids].reset_index()

    DEST.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".features_", dir=DEST.parent) as td:
        tmp = Path(td)
        sparse.save_npz(tmp / "node_features_sparse.npz", X, compressed=True)
        np.save(tmp / "contig_ids.npy", np.asarray(ids, dtype=str))
        ordered_labels.to_csv(tmp / "labels.csv", index=False)
        stats.to_csv(tmp / "mapping_statistics.csv", index=False)

        (tmp / "feature_info.json").write_text(
            json.dumps({
                "n_contigs": len(ids),
                "n_clusters": n_clusters,
                "n_query_proteins": len(query_map),
                "n_alignment_hits": int(n_hits),
                "n_mapped_orfs": int(mapped_orfs.sum()),
                "nnz": int(X.nnz),
                "encoding": "binary cluster presence",
                "best_hit_rule": "bits descending, evalue ascending, target ascending",
            }, indent=2),
            encoding="utf-8"
        )
        tmp.rename(DEST)

    print("CONTIGS:", len(ids))
    print("FAMILIES:", ordered_labels["family"].nunique())
    print("QUERY_PROTEINS:", len(query_map))
    print("FEATURE_SHAPE:", X.shape)
    print("NONZERO_FEATURES:", X.nnz)
    print("MAPPED_ORFS:", int(mapped_orfs.sum()))
    print("MEDIAN_MAPPING_RATE:", float(np.median(rates)))
    print("CONTIGS_WITHOUT_ORFS:", int((total_orfs == 0).sum()))
    print("CONTIGS_WITHOUT_MAPPED_ORFS:", int((mapped_orfs == 0).sum()))
    print("OUTPUT:", DEST)
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
