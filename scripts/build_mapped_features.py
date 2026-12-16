#!/usr/bin/env python3
"""Build fixed-vocabulary binary contig-by-cluster features from MMseqs2 hits.

Keeps the globally best hit per query ORF across all input chunks using
(bits descending, evalue ascending, target ascending). Does not densify by default.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import SeqIO
from scipy.sparse import csr_matrix, save_npz

BASE = Path(__file__).resolve().parents[1]
SOURCE_BASE = BASE / 'data' / 'contigs'
REF = BASE / 'data/reference/clusters'
COLS = ['query', 'target', 'fident', 'alnlen', 'evalue', 'bits']


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--contig-length', type=int, choices=[2000, 3000, 5000, 10000], required=True)
    p.add_argument('--split', choices=['final_train', 'test'], required=True)
    p.add_argument('--chunksize', type=int, default=250_000)
    p.add_argument('--save-dense', action='store_true', help='Also save node_features.npy (large).')
    return p.parse_args()


def load_contig_ids(path):
    ids = [record.id for record in SeqIO.parse(str(path), 'fasta')]
    if not ids:
        raise ValueError(f'No contigs in {path}')
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate contig IDs detected')
    return ids


def main():
    args = parse_args()
    if args.chunksize <= 0:
        raise ValueError('--chunksize must be positive')
    source = SOURCE_BASE / str(args.contig_length) / args.split
    output = BASE / 'data/contigs' / str(args.contig_length) / args.split
    fasta = source / 'sequences.fasta'
    proteins = source / 'proteins.faa'
    hits_file = output / 'search_hits.tsv'
    vocab_file = REF / 'cluster_vocab.tsv'
    map_file = REF / 'reference_protein_to_cluster_index.tsv'
    for path in (fasta, proteins, hits_file, vocab_file, map_file):
        if not path.is_file():
            raise FileNotFoundError(path)
    output.mkdir(parents=True, exist_ok=True)

    vocab = pd.read_csv(vocab_file, sep='\t')
    n_clusters = len(vocab)
    if vocab['cluster_index'].tolist() != list(range(n_clusters)):
        raise ValueError('Invalid cluster vocabulary indices')
    ref_map = pd.read_csv(map_file, sep='\t', usecols=['protein_id', 'cluster_index'])
    if ref_map['protein_id'].duplicated().any():
        raise ValueError('Duplicate reference protein IDs')
    if ref_map['cluster_index'].isna().any() or not ref_map['cluster_index'].between(0, n_clusters - 1).all():
        raise ValueError('Reference mapping has invalid cluster indices')
    protein_to_cluster = dict(zip(ref_map['protein_id'].astype(str), ref_map['cluster_index'].astype(np.int32)))

    contig_ids = load_contig_ids(fasta)
    contig_to_idx = {cid: i for i, cid in enumerate(contig_ids)}
    n_contigs = len(contig_ids)
    protein_to_contig = {}
    total_orfs = np.zeros(n_contigs, dtype=np.int32)
    for rec in SeqIO.parse(str(proteins), 'fasta'):
        protein_id = rec.id
        contig_id = protein_id.rsplit('_', 1)[0]
        if contig_id not in contig_to_idx:
            raise ValueError(f'Unknown contig ID for protein {protein_id}: {contig_id}')
        if protein_id in protein_to_contig:
            raise ValueError(f'Duplicate protein ID: {protein_id}')
        idx = contig_to_idx[contig_id]
        protein_to_contig[protein_id] = idx
        total_orfs[idx] += 1

    print(f'Processing length={args.contig_length}, split={args.split}', flush=True)
    print(f'Contigs={n_contigs:,}, predicted ORFs={len(protein_to_contig):,}, clusters={n_clusters:,}', flush=True)

    # query -> (bits, evalue, target), updated across ALL chunks.
    # Using only one record per query avoids holding 15M rows in RAM.
    best = {}
    total_hits = 0
    reader = pd.read_csv(
        hits_file, sep='\t', header=None, names=COLS,
        usecols=['query', 'target', 'evalue', 'bits'],
        dtype={'query': str, 'target': str, 'evalue': np.float64, 'bits': np.float64},
        chunksize=args.chunksize,
    )
    for chunk_num, chunk in enumerate(reader, start=1):
        total_hits += len(chunk)
        if chunk[['query', 'target', 'evalue', 'bits']].isna().any().any():
            raise ValueError(f'Missing fields in hits chunk {chunk_num}')
        # Stable ordering matches the original script's sort + drop_duplicates.
        chunk.sort_values(
            ['query', 'bits', 'evalue', 'target'],
            ascending=[True, False, True, True], kind='mergesort', inplace=True,
        )
        chunk.drop_duplicates(subset='query', keep='first', inplace=True)
        for query, target, evalue, bits in chunk[['query', 'target', 'evalue', 'bits']].itertuples(index=False, name=None):
            prev = best.get(query)
            if prev is None or bits > prev[0] or (bits == prev[0] and (evalue < prev[1] or (evalue == prev[1] and target < prev[2]))):
                best[query] = (bits, evalue, target)
        if chunk_num % 10 == 0:
            print(f'  chunks={chunk_num:,}, hits={total_hits:,}, unique ORFs={len(best):,}', flush=True)
    print(f'Total hits={total_hits:,}, ORFs with hits={len(best):,}', flush=True)

    rows = np.empty(len(best), dtype=np.int32)
    cols = np.empty(len(best), dtype=np.int32)
    mapped_orfs = np.zeros(n_contigs, dtype=np.int32)
    for j, (query, (_bits, _evalue, target)) in enumerate(best.items()):
        if query not in protein_to_contig:
            raise ValueError(f'Unknown query protein: {query}')
        if target not in protein_to_cluster:
            raise ValueError(f'Unknown reference protein: {target}')
        row = protein_to_contig[query]
        rows[j] = row
        cols[j] = protein_to_cluster[target]
        mapped_orfs[row] += 1
    del best

    X = csr_matrix(
        (np.ones(len(rows), dtype=np.uint8), (rows, cols)),
        shape=(n_contigs, n_clusters), dtype=np.uint8,
    )
    X.data[:] = 1  # Binary presence, even if multiple ORFs hit the same cluster.
    save_npz(output / 'node_features_sparse.npz', X, compressed=True)
    np.save(output / 'contig_ids.npy', np.asarray(contig_ids, dtype=str))
    if args.save_dense:
        estimated_gib = n_contigs * n_clusters / (1024 ** 3)
        print(f'WARNING: dense uint8 output will use about {estimated_gib:.2f} GiB.', flush=True)
        np.save(output / 'node_features.npy', X.toarray())

    mapping_rate = np.divide(
        mapped_orfs, total_orfs,
        out=np.zeros(n_contigs, dtype=float), where=total_orfs > 0,
    )
    active_clusters = np.diff(X.indptr)
    pd.DataFrame({
        'contig_id': contig_ids,
        'total_orfs': total_orfs,
        'mapped_orfs': mapped_orfs,
        'mapping_rate': mapping_rate,
        'active_clusters': active_clusters,
    }).to_csv(output / 'mapping_statistics.csv', index=False)

    print('\n===== Mapping summary =====')
    print('Feature shape:', X.shape)
    print('Nonzero entries:', X.nnz)
    print('Total ORFs:', int(total_orfs.sum()))
    print('Mapped ORFs:', int(mapped_orfs.sum()))
    print('Overall ORF mapping rate:', round(float(mapped_orfs.sum()) / max(int(total_orfs.sum()), 1), 4))
    print('Mean contig mapping rate:', round(float(mapping_rate.mean()), 4))
    print('Contigs with zero mapped ORFs:', int((mapped_orfs == 0).sum()))
    print('Mean active clusters per contig:', round(float(active_clusters.mean()), 2))
    print('Saved to:', output)


if __name__ == '__main__':
    main()
