#!/usr/bin/env python3
from pathlib import Path
from tempfile import TemporaryDirectory
import importlib.util
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/family_expansion"
FEATURES = DATA / "features/10000/train"
DEST = DATA / "graphs/10000/k10"


def main():
    if DEST.exists():
        raise FileExistsError(DEST)

    spec = importlib.util.spec_from_file_location(
        "original_graph_builder", ROOT / "scripts/build_reference_graph.py"
    )
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)

    x = helper.normalized_features(
        FEATURES / "node_features_sparse.npz"
    )
    ids = np.load(FEATURES / "contig_ids.npy", allow_pickle=False)
    if x.shape != (17245, 36724) or len(ids) != x.shape[0]:
        raise ValueError("Unexpected feature dimensions")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate IDs")

    src, dst, weights = [], [], []
    counts = np.zeros(len(ids), dtype=np.int32)

    for i, neighbors, similarities in helper.topk_sparse_rows(
        x, x, k=10, batch_size=128, exclude_self=True
    ):
        counts[i] = len(neighbors)
        src.extend(neighbors.tolist())
        dst.extend([i] * len(neighbors))
        weights.extend(similarities.tolist())

    edges = np.column_stack((src, dst)).astype(np.int64)
    if edges.size == 0 or np.any(edges[:, 0] == edges[:, 1]):
        raise ValueError("Empty graph or unexpected self-loops")

    stats = {
        "n_nodes": len(ids),
        "n_features": x.shape[1],
        "k": 10,
        "n_edges": len(edges),
        "zero_neighbor_nodes": int((counts == 0).sum()),
        "mean_neighbors": float(counts.mean()),
        "edge_direction": "neighbor -> current node",
        "similarity": "positive cosine",
        "self_loops": False,
    }

    DEST.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".graph_", dir=DEST.parent) as td:
        tmp = Path(td)
        np.save(tmp / "edge_index.npy", edges)
        np.save(tmp / "edge_weight.npy", np.asarray(weights, dtype=np.float32))
        np.save(tmp / "contig_ids.npy", ids)
        np.save(tmp / "neighbors_per_node.npy", counts)
        (tmp / "graph_statistics.json").write_text(
            json.dumps(stats, indent=2), encoding="utf-8"
        )
        tmp.rename(DEST)

    print(json.dumps(stats, indent=2))
    print("OUTPUT:", DEST)
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
