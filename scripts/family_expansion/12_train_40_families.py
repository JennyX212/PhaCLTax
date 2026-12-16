#!/usr/bin/env python3
from pathlib import Path
from types import SimpleNamespace
import argparse
import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from phatcl_pipeline import seed_all, config_model
from run_phatcl_experiments import model_for, epoch_train
from src.core.models.dual_cl_model import DualCLModel

DATA = ROOT / "data/family_expansion"
FEATURES = DATA / "features/10000/train"
GRAPH = DATA / "graphs/10000/k10"
OUT = ROOT / "checkpoints/family_expansion/10000/Dual-CL"
RESULT = ROOT / "results/family_expansion/10000/Dual-CL"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_save(value, path):
    temporary = path.with_name(path.name + ".partial")
    torch.save(value, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cross-chunk-size", type=int, default=256)
    cli = parser.parse_args()
    if cli.cross_chunk_size < 1:
        raise ValueError("Invalid contrastive chunk size")

    cfg_path = DATA / "metadata/training_config_40.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    target_epochs = int(cfg["target_epochs"])
    hp = cfg["hyperparameters"]
    if cfg["variant"] != "Dual-CL" or target_epochs != 409:
        raise ValueError("Unexpected fixed training configuration")

    OUT.mkdir(parents=True, exist_ok=True)
    RESULT.mkdir(parents=True, exist_ok=True)
    latest = OUT / "latest.pth"
    final = OUT / "ablation_final.pth"

    if final.exists():
        raise FileExistsError("Final model already exists: " + str(final))
    if latest.exists() and not cli.resume:
        raise FileExistsError("Use --resume to continue the existing run")
    if cli.resume and not latest.exists():
        raise FileNotFoundError(latest)

    contract_paths = [
        cfg_path,
        FEATURES / "node_features_sparse.npz",
        FEATURES / "contig_ids.npy",
        FEATURES / "labels.csv",
        FEATURES / "fcgr.npy",
        GRAPH / "edge_index.npy",
        DATA / "reference/clusters/cluster_vocab.tsv",
        DATA / "reference/clusters/reference_protein_to_cluster_index.tsv",
        ROOT / "scripts/run_phatcl_experiments.py",
        ROOT / "scripts/phatcl_pipeline.py",
        ROOT / "scripts/phatcl_utils.py",
    ]
    contract_paths.extend(sorted((ROOT / "src/core/models").rglob("*.py")))
    contract = {str(p): sha256(p) for p in contract_paths}

    args = SimpleNamespace(
        **hp, variant="Dual-CL",
        cross_chunk_size=cli.cross_chunk_size
    )
    seed_all(args.seed)
    device = torch.device(cli.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    ids = np.load(FEATURES / "contig_ids.npy", allow_pickle=False).astype(str)
    graph_ids = np.load(GRAPH / "contig_ids.npy", allow_pickle=False).astype(str)
    labels = pd.read_csv(FEATURES / "labels.csv", dtype=str)
    xs = sparse.load_npz(FEATURES / "node_features_sparse.npz").tocsr()
    edges = np.load(GRAPH / "edge_index.npy", allow_pickle=False)
    fcgr = np.load(FEATURES / "fcgr.npy", allow_pickle=False)

    if not np.array_equal(ids, graph_ids):
        raise ValueError("Graph/feature ID order mismatch")
    if not np.array_equal(ids, labels["contig_id"].to_numpy()):
        raise ValueError("Label/feature ID order mismatch")
    if xs.shape != (17245, 36724) or fcgr.shape != (17245, 1, 8, 8):
        raise ValueError("Unexpected input dimensions")
    if edges.ndim != 2 or edges.shape[1] != 2 or not len(edges):
        raise ValueError("Invalid edges")
    if edges.min() < 0 or edges.max() >= len(ids):
        raise ValueError("Edge index out of range")

    classes = sorted(labels["family"].unique().tolist())
    if len(classes) != 40:
        raise ValueError("Expected 40 classes")
    lookup = {family: i for i, family in enumerate(classes)}
    y = labels["family"].map(lookup).to_numpy(dtype=np.int64)

    print("DEVICE:", device, flush=True)
    print("NODES:", len(ids), "| FEATURES:", xs.shape[1],
          "| CLASSES:", len(classes), "| EDGES:", len(edges), flush=True)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(device), flush=True)

    # Convert directly to float32 to avoid a float64 dense intermediate.
    dense = xs.astype(np.float32).toarray()
    ref = {
        "sparse_x": xs,
        "classes": classes,
        "graph_x": torch.from_numpy(dense).to(device),
        "edge_index": torch.from_numpy(edges.T.copy()).long().to(device),
        "fcgr": torch.from_numpy(fcgr).to(device),
        "y": torch.from_numpy(y).long().to(device),
    }
    del dense

    model = model_for(args, DualCLModel, ref, device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    indices = torch.arange(len(ids), device=device)
    history = []
    start_epoch = 1

    if cli.resume:
        # Trusted checkpoint created by this script.
        saved = torch.load(latest, map_location="cpu", weights_only=False)
        if saved["input_contract"] != contract:
            raise ValueError("Inputs or source code changed since checkpoint")
        if saved["cross_chunk_size"] != cli.cross_chunk_size:
            raise ValueError("Contrastive chunk size changed")
        if saved["classes"] != classes:
            raise ValueError("Class order mismatch")
        model.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        history = saved["history"]
        start_epoch = saved["epoch"] + 1
        torch.set_rng_state(saved["torch_rng_state"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng_state"], device=device)
        del saved
        print("RESUMING_AT_EPOCH:", start_epoch, flush=True)

    def checkpoint(epoch, include_optimizer):
        value = {
            "state_dict": model.state_dict(),
            "variant": "Dual-CL",
            "model_config": config_model(ref),
            "classes": classes,
            "target_epochs": target_epochs,
            "hyperparameters": hp,
            "epoch": epoch,
            "input_contract": contract,
            "cross_chunk_size": cli.cross_chunk_size,
            "history": history,
            "training_scope": "All selected genomes; no held-out split",
        }
        if include_optimizer:
            value.update({
                "optimizer_state_dict": optimizer.state_dict(),
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": (
                    torch.cuda.get_rng_state(device)
                    if device.type == "cuda" else None
                ),
            })
        return value

    print("FIXED_TARGET_EPOCHS:", target_epochs, flush=True)
    for epoch in range(start_epoch, target_epochs + 1):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()

        losses = epoch_train(model, optimizer, ref, indices, args)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds = time.perf_counter() - start
        peak = (
            torch.cuda.max_memory_allocated(device) / 1024**3
            if device.type == "cuda" else 0
        )
        history.append({
            "epoch": epoch, **losses,
            "seconds": seconds, "peak_allocated_GiB": peak
        })

        if epoch <= 3 or epoch % 10 == 0 or epoch == target_epochs:
            print(
                f"Epoch {epoch}/{target_epochs} "
                f"loss={losses['total_loss']:.6f} "
                f"cls={losses['cls_loss']:.6f} "
                f"proto={losses['proto_loss']:.6f} "
                f"cross={losses['cross_loss']:.6f} "
                f"seconds={seconds:.1f} peak_GiB={peak:.2f}",
                flush=True
            )

        if epoch == 1 or epoch % 25 == 0 or epoch == target_epochs:
            atomic_save(checkpoint(epoch, True), latest)
            pd.DataFrame(history).to_csv(
                RESULT / "training_history.csv", index=False
            )

    atomic_save(checkpoint(target_epochs, False), final)
    (OUT / "family_classes.json").write_text(
        json.dumps(classes, indent=2), encoding="utf-8"
    )
    (OUT / "training_config.json").write_text(
        json.dumps(cfg, indent=2), encoding="utf-8"
    )
    print("FINAL_MODEL:", final, flush=True)
    print("STATUS: PASS", flush=True)


if __name__ == "__main__":
    main()
