#!/usr/bin/env python3
from pathlib import Path
from types import SimpleNamespace
import argparse
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from Bio import SeqIO
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from phatcl_pipeline import seed_all, query_edges, config_model
from phatcl_utils import load_fcgr
from run_phatcl_experiments import model_for
from src.core.models.dual_cl_model import DualCLModel

DATA = ROOT / "data/family_expansion"
FEATURES = DATA / "features/10000/train"
GRAPH = DATA / "graphs/10000/k10"
OUT = ROOT / "results/family_expansion/PALACE/full_sequence"
CHECKPOINT = (
    ROOT / "checkpoints/family_expansion/10000/Dual-CL/ablation_final.pth"
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    cli = parser.parse_args()

    if (OUT / "predictions.csv").exists():
        raise FileExistsError(OUT / "predictions.csv")

    manifest = json.loads(
        (OUT / "manifest.json").read_text(encoding="utf-8")
    )
    if manifest.get("status") != "prepared":
        raise ValueError("Query preparation incomplete")

    fasta = Path(manifest["input_fasta"])
    if sha256(fasta) != manifest["input_sha256"]:
        raise ValueError("Query FASTA changed")
    for filename, key in [
        ("cluster_vocab.tsv", "reference_vocab_sha256"),
        ("reference_protein_to_cluster_index.tsv", "reference_map_sha256"),
    ]:
        if sha256(DATA / "reference/clusters" / filename) != manifest[key]:
            raise ValueError("Reference mapping changed: " + filename)

    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if ckpt["variant"] != "Dual-CL" or len(ckpt["classes"]) != 40:
        raise ValueError("Unexpected checkpoint")
    if ckpt["epoch"] != ckpt["target_epochs"]:
        raise ValueError("Checkpoint is not final")

    # Verify that the training inputs and model source remain unchanged.
    for path, expected in ckpt["input_contract"].items():
        if sha256(path) != expected:
            raise ValueError("Training input/source changed: " + path)

    hp = ckpt["hyperparameters"]
    seed_all(hp["seed"])
    device = torch.device(cli.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    ref_ids = np.load(
        FEATURES / "contig_ids.npy", allow_pickle=False
    ).astype(str)
    graph_ids = np.load(
        GRAPH / "contig_ids.npy", allow_pickle=False
    ).astype(str)
    query_ids = np.load(
        OUT / "contig_ids.npy", allow_pickle=False
    ).astype(str)
    fasta_ids = [rec.id for rec in SeqIO.parse(str(fasta), "fasta")]

    if not np.array_equal(ref_ids, graph_ids):
        raise ValueError("Reference/graph ID mismatch")
    if not np.array_equal(query_ids, fasta_ids):
        raise ValueError("Query/FASTA ID mismatch")
    if len(query_ids) != 3504 or len(set(query_ids)) != len(query_ids):
        raise ValueError("Expected 3504 unique queries")
    if set(ref_ids) & set(query_ids):
        raise ValueError("Reference/query ID overlap")

    xs = sparse.load_npz(FEATURES / "node_features_sparse.npz").tocsr()
    q = sparse.load_npz(OUT / "node_features_sparse.npz").tocsr()
    width = ckpt["model_config"]["graph_input_dim"]
    if xs.shape != (len(ref_ids), width) or q.shape != (len(query_ids), width):
        raise ValueError("Feature dimensions differ from checkpoint")

    labels = pd.read_csv(FEATURES / "labels.csv", dtype=str)
    if not np.array_equal(labels["contig_id"].to_numpy(), ref_ids):
        raise ValueError("Reference label order mismatch")
    classes = sorted(labels["family"].unique().tolist())
    if classes != ckpt["classes"]:
        raise ValueError("Class order mismatch")

    ref = {"sparse_x": xs, "classes": classes}
    if config_model(ref) != ckpt["model_config"]:
        raise ValueError("Model configuration mismatch")
    args = SimpleNamespace(variant="Dual-CL")
    model = model_for(args, DualCLModel, ref, device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    del ckpt

    reference_edges = np.load(GRAPH / "edge_index.npy", allow_pickle=False)
    query_edge_array = query_edges(xs, q, hp["k"], batch_size=128)
    nref = len(ref_ids)

    if len(query_edge_array):
        if not (
            np.all(query_edge_array[:, 0] >= 0)
            and np.all(query_edge_array[:, 0] < nref)
            and np.all(query_edge_array[:, 1] >= nref)
            and np.all(query_edge_array[:, 1] < nref + len(query_ids))
        ):
            raise ValueError("Invalid reference-to-query edges")

    edges = np.concatenate([reference_edges, query_edge_array], axis=0)
    edge_index = torch.from_numpy(edges.T.copy()).long().to(device)

    # Construct one float32 matrix; do not save a dense matrix to disk.
    all_features = sparse.vstack([xs, q], format="csr")
    dense = all_features.astype(np.float32).toarray()
    graph_x = torch.from_numpy(dense).to(device)
    del dense, all_features

    ref_fcgr = np.load(FEATURES / "fcgr.npy", allow_pickle=False)
    query_fcgr = load_fcgr(fasta, query_ids)
    fcgr = torch.from_numpy(
        np.concatenate([ref_fcgr, query_fcgr], axis=0)
    ).to(device)
    indices = torch.arange(
        nref, nref + len(query_ids), device=device
    )

    print("CHECKPOINT:", CHECKPOINT, flush=True)
    print("DEVICE:", device, flush=True)
    print("REFERENCE_NODES:", nref, flush=True)
    print("QUERY_CONTIGS:", len(query_ids), flush=True)
    print("CLASSES:", len(classes), flush=True)
    print("FUNCTIONAL_DIMENSION:", width, flush=True)
    print("QUERY_EDGES:", len(query_edge_array), flush=True)

    with torch.inference_mode():
        pred, confidence = model.infer(
            fcgr, graph_x, edge_index, indices
        )
    pred = np.asarray(pred, dtype=int)
    confidence = np.asarray(confidence, dtype=float)
    if pred.shape != (3504,) or confidence.shape != (3504,):
        raise ValueError("Unexpected prediction shape")
    if np.any(pred < 0) or np.any(pred >= len(classes)):
        raise ValueError("Invalid class index")
    if (
        not np.isfinite(confidence).all()
        or np.any(confidence < 0)
        or np.any(confidence > 1)
    ):
        raise ValueError("Invalid confidence")

    predictions = pd.DataFrame({
        "contig_id": query_ids,
        "predicted_family": [classes[i] for i in pred],
        "confidence": confidence,
    })

    meta = pd.read_excel(
        ROOT / "data/casestudy/PALACE/Caudoviricetes_all_Accession3504.xlsx",
        dtype=str
    )[["Accession", "Dataset"]].rename(
        columns={"Accession": "contig_id", "Dataset": "cohort"}
    )
    if meta.isna().any().any():
        raise ValueError("Missing PALACE metadata")
    meta["contig_id"] = meta["contig_id"].str.strip()
    if meta["contig_id"].duplicated().any():
        raise ValueError("Duplicate metadata IDs")
    if set(meta["contig_id"]) != set(query_ids):
        raise ValueError("Metadata/query ID mismatch")

    merged = predictions.merge(
        meta, on="contig_id", validate="one_to_one"
    )
    counts = (
        predictions["predicted_family"].value_counts()
        .rename_axis("predicted_family").reset_index(name="n_contigs")
    )

    info = {
        "checkpoint": str(CHECKPOINT),
        "checkpoint_sha256": sha256(CHECKPOINT),
        "n_query": len(query_ids),
        "n_classes": len(classes),
        "classes": classes,
        "reference_clusters": width,
        "query_edges": len(query_edge_array),
        "input_fasta": str(fasta),
        "input_sha256": manifest["input_sha256"],
        "rejection_applied": False,
    }

    predictions.to_csv(OUT / "predictions.csv", index=False)
    merged.to_csv(OUT / "predictions_with_metadata.csv", index=False)
    counts.to_csv(OUT / "family_counts_overall.csv", index=False)
    pd.crosstab(
        merged["cohort"], merged["predicted_family"]
    ).to_csv(OUT / "family_counts_by_cohort.csv")
    (OUT / "prediction_info.json").write_text(
        json.dumps(info, indent=2), encoding="utf-8"
    )

    print("\nFAMILY_COUNTS:")
    print(counts.to_string(index=False))
    print("\nCONFIDENCE_QUANTILES:")
    print(predictions["confidence"].quantile(
        [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1]
    ).to_string())
    print("\nSUCCESS:", OUT / "predictions.csv", flush=True)


if __name__ == "__main__":
    main()
