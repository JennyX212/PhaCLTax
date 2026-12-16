#!/usr/bin/env python3
"""Build reference-only kNN graph and optional inductive test-to-reference mapping."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz
from sklearn.preprocessing import normalize

BASE = Path('/home/xiaozhen/PhaTCL-Inference')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--contig-length', type=int, choices=[2000, 3000, 5000, 10000], required=True)
    p.add_argument('--k', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--with-test', action='store_true', help='Also compute test-to-reference neighbors (no test-test edges).')
    args = p.parse_args()
    if args.k < 1 or args.batch_size < 1:
        p.error('--k and --batch-size must be positive')
    return args


def normalized_features(path):
    x = load_npz(path).tocsr()
    x = normalize(x.astype(np.float32), norm='l2', axis=1, copy=True).tocsr()
    x.sort_indices()
    return x


def topk_sparse_rows(query, reference, k, batch_size, exclude_self=False):
    """Yield (query index, reference indices, similarities), excluding zero similarities."""
    ref_t = reference.T.tocsr()
    n_query = query.shape[0]
    for start in range(0, n_query, batch_size):
        end = min(start + batch_size, n_query)
        sim = (query[start:end] @ ref_t).tocsr()
        for local_i in range(end - start):
            i = start + local_i
            a, b = sim.indptr[local_i:local_i + 2]
            ids = sim.indices[a:b]
            vals = sim.data[a:b]
            valid = vals > 0
            if exclude_self:
                valid &= (ids != i)
            ids, vals = ids[valid], vals[valid]
            if ids.size:
                order = np.lexsort((ids, -vals))[:k]
                ids, vals = ids[order], vals[order]
            yield i, ids, vals
        print(f'Processed {end}/{n_query} queries', end='\r', flush=True)
    print()


def main():
    args = parse_args()
    root = BASE / 'data/contigs' / str(args.contig_length)
    train_dir = root / 'final_train'
    output_dir = BASE / 'data/graphs' / str(args.contig_length) / f'k{args.k}'
    output_dir.mkdir(parents=True, exist_ok=True)

    x_ref = normalized_features(train_dir / 'node_features_sparse.npz')
    ref_ids = np.load(train_dir / 'contig_ids.npy', allow_pickle=False)
    if x_ref.shape[0] != len(ref_ids):
        raise ValueError('Reference features and contig_ids have different lengths')
    if len(np.unique(ref_ids)) != len(ref_ids):
        raise ValueError('Duplicate reference contig IDs')

    src, dst, weights = [], [], []
    neighbors_per_node = np.zeros(x_ref.shape[0], dtype=np.int32)
    print(f'Building reference graph: length={args.contig_length}, k={args.k}, nodes={x_ref.shape[0]}')
    for i, ids, vals in topk_sparse_rows(x_ref, x_ref, args.k, args.batch_size, exclude_self=True):
        neighbors_per_node[i] = ids.size
        src.extend(ids.tolist())
        dst.extend([i] * ids.size)
        weights.extend(vals.tolist())

    edge_index = np.empty((0, 2), dtype=np.int64) if not src else np.column_stack((src, dst)).astype(np.int64)
    edge_weight = np.asarray(weights, dtype=np.float32)
    np.save(output_dir / 'edge_index.npy', edge_index)
    np.save(output_dir / 'edge_weight.npy', edge_weight)
    np.save(output_dir / 'contig_ids.npy', ref_ids)
    np.save(output_dir / 'neighbors_per_node.npy', neighbors_per_node)

    stats = {
        'n_nodes': int(x_ref.shape[0]),
        'n_features': int(x_ref.shape[1]),
        'k': int(args.k),
        'n_edges': int(len(edge_index)),
        'zero_feature_nodes': int(np.sum(np.diff(x_ref.indptr) == 0)),
        'zero_neighbor_nodes': int(np.sum(neighbors_per_node == 0)),
        'mean_neighbors': float(neighbors_per_node.mean()) if len(neighbors_per_node) else 0.0,
        'min_neighbors': int(neighbors_per_node.min()) if len(neighbors_per_node) else 0,
        'max_neighbors': int(neighbors_per_node.max()) if len(neighbors_per_node) else 0,
        'mean_edge_similarity': float(edge_weight.mean()) if edge_weight.size else 0.0,
    }
    with (output_dir / 'graph_statistics.json').open('w') as f:
        json.dump(stats, f, indent=4)
    print('Reference graph:', stats)

    if args.with_test:
        test_dir = root / 'test'
        x_test = normalized_features(test_dir / 'node_features_sparse.npz')
        test_ids = np.load(test_dir / 'contig_ids.npy', allow_pickle=False)
        if x_test.shape[0] != len(test_ids) or x_test.shape[1] != x_ref.shape[1]:
            raise ValueError('Test feature matrix and IDs/dimensions mismatch')
        if len(np.unique(test_ids)) != len(test_ids):
            raise ValueError('Duplicate test contig IDs')
        if np.intersect1d(ref_ids, test_ids).size:
            raise ValueError('Reference/test contig IDs overlap')

        # Each row is a test query; entries are *reference-local* indices.
        # -1 marks missing neighbors, and 0.0 marks missing similarities.
        query_neighbors = np.full((len(test_ids), args.k), -1, dtype=np.int64)
        query_weights = np.zeros((len(test_ids), args.k), dtype=np.float32)
        query_counts = np.zeros(len(test_ids), dtype=np.int32)
        print(f'Mapping test queries: n={len(test_ids)} to reference n={len(ref_ids)}')
        for i, ids, vals in topk_sparse_rows(x_test, x_ref, args.k, args.batch_size):
            n = len(ids)
            query_neighbors[i, :n] = ids
            query_weights[i, :n] = vals
            query_counts[i] = n

        np.save(output_dir / 'test_contig_ids.npy', test_ids)
        np.save(output_dir / 'test_neighbor_indices.npy', query_neighbors)
        np.save(output_dir / 'test_neighbor_weights.npy', query_weights)
        np.save(output_dir / 'test_neighbors_per_node.npy', query_counts)
        test_stats = {
            'n_test': int(len(test_ids)),
            'zero_feature_test_nodes': int(np.sum(np.diff(x_test.indptr) == 0)),
            'zero_neighbor_test_nodes': int(np.sum(query_counts == 0)),
            'mean_test_neighbors': float(query_counts.mean()) if len(query_counts) else 0.0,
            'reference_indexing': '0-based index into final_train/contig_ids.npy; -1 is padding',
        }
        with (output_dir / 'test_mapping_statistics.json').open('w') as f:
            json.dump(test_stats, f, indent=4)
        print('Test mapping:', test_stats)
    print('Saved to:', output_dir)


if __name__ == '__main__':
    main()
