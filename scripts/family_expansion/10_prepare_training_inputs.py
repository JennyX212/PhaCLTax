#!/usr/bin/env python3
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from phatcl_utils import load_fcgr

DATA = ROOT / "data/family_expansion"
FEATURES = DATA / "features/10000/train"


def main():
    fcgr_path = FEATURES / "fcgr.npy"
    config_path = DATA / "metadata/training_config_40.json"
    classes_path = DATA / "metadata/family_classes.json"

    for path in [fcgr_path, config_path, classes_path]:
        if path.exists():
            raise FileExistsError(path)

    ids = np.load(
        FEATURES / "contig_ids.npy", allow_pickle=False
    ).astype(str)
    labels = pd.read_csv(FEATURES / "labels.csv", dtype=str)
    X = sparse.load_npz(FEATURES / "node_features_sparse.npz")

    if X.shape != (17245, 36724):
        raise ValueError("Unexpected feature shape")
    if labels["contig_id"].duplicated().any():
        raise ValueError("Duplicate label IDs")
    if not np.array_equal(labels["contig_id"].to_numpy(), ids):
        raise ValueError("Label/feature order mismatch")

    classes = sorted(labels["family"].unique().tolist())
    if len(classes) != 40:
        raise ValueError("Expected 40 families")

    fcgr = load_fcgr(
        DATA / "contigs/10000/train/sequences.fasta", ids
    )
    if fcgr.shape != (17245, 1, 8, 8):
        raise ValueError("Unexpected FCGR shape")
    if not np.isfinite(fcgr).all():
        raise ValueError("Nonfinite FCGR values")

    original = json.loads((
        ROOT / "checkpoints/unified_experiments/10000/"
        "Dual-CL/training_config.json"
    ).read_text(encoding="utf-8"))

    if original["variant"] != "Dual-CL":
        raise ValueError("Unexpected original variant")

    config = {
        "variant": "Dual-CL",
        "contig_length": 10000,
        "num_classes": 40,
        "graph_input_dim": int(X.shape[1]),
        "target_epochs": int(original["target_epochs"]),
        "hyperparameters": original["hyperparameters"],
        "training_scope": "All 3449 selected genomes; no held-out split",
        "initialization": "From scratch",
        "epoch_selection": "Fixed from original 10-kbp configuration",
    }

    np.save(fcgr_path, fcgr.astype(np.float32, copy=False))
    config_path.write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    classes_path.write_text(
        json.dumps(classes, indent=2), encoding="utf-8"
    )

    print("FCGR_SHAPE:", fcgr.shape)
    print("FCGR_FILE_MiB:", round(fcgr.nbytes / 1024**2, 2))
    print("ZERO_FCGR_CONTIGS:",
          int((fcgr.sum(axis=(1, 2, 3)) == 0).sum()))
    print("DENSE_FUNCTIONAL_INPUT_GiB:",
          round(X.shape[0] * X.shape[1] * 4 / 1024**3, 2))
    print("FIXED_EPOCHS:", config["target_epochs"])
    print("CONFIG:", config_path)
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
