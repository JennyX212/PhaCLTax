#!/usr/bin/env python3
"""Prepare external FASTA for PhaTCL using the *fixed* training protein clusters.

Writes only to results/family_expansion/PALACE/<run-name>; never changes reference data.
MMseqs parameters and best-hit rule follow the existing mapping scripts.
"""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import SeqIO
from scipy.sparse import csr_matrix, save_npz

ROOT = Path(__file__).resolve().parents[2]
COLS = ['query', 'target', 'fident', 'alnlen', 'evalue', 'bits']


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def command(argv, verbose=True):
    if verbose:
        print('+', ' '.join(map(str, argv)), flush=True)
    subprocess.run([str(x) for x in argv], check=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fasta', type=Path, required=True, help='Query nucleotide FASTA')
    p.add_argument('--run-name', required=True, help='Unique name: letters, digits, _ or -')
    p.add_argument('--threads', type=int, default=16)
    p.add_argument('--chunksize', type=int, default=250_000)
    return p.parse_args()


def read_ids(fasta):
    ids = []
    for rec in SeqIO.parse(str(fasta), 'fasta'):
        if not rec.id or '\t' in rec.id or '\n' in rec.id:
            raise ValueError('Invalid FASTA sequence ID')
        ids.append(rec.id)
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('FASTA must have nonempty, unique sequence IDs')
    return ids


def make_proteins(fasta, faa_path, map_path, run_dir):
    # Reuse the previously validated PALACE query proteins and mapping.
    old = ROOT / "results/casestudy/PALACE/full_sequence"
    old_manifest = json.loads(
        (old / "manifest.json").read_text(encoding="utf-8")
    )
    if old_manifest.get("status") != "prepared":
        raise ValueError("Old PALACE preparation is incomplete")
    if sha256(fasta) != old_manifest["input_sha256"]:
        raise ValueError("PALACE nucleotide FASTA changed")

    source_faa = old / "query_proteins.faa"
    source_map = old / "query_protein_to_contig.tsv"
    mapping = pd.read_csv(source_map, sep="\t", dtype=str)
    if mapping[["protein_id", "contig_id"]].isna().any().any():
        raise ValueError("Missing query protein mapping values")
    if mapping["protein_id"].duplicated().any():
        raise ValueError("Duplicate query protein IDs")

    ids = read_ids(fasta)
    if len(ids) != 3504:
        raise ValueError("Expected 3504 PALACE sequences")
    if not set(mapping["contig_id"]).issubset(set(ids)):
        raise ValueError("Unknown protein parent contigs")

    proteins = set()
    for rec in SeqIO.parse(str(source_faa), "fasta"):
        if rec.id in proteins:
            raise ValueError("Duplicate protein FASTA ID")
        proteins.add(rec.id)
    if proteins != set(mapping["protein_id"]):
        raise ValueError("Query protein FASTA/mapping mismatch")
    if len(proteins) != int(old_manifest["n_orfs"]):
        raise ValueError("Protein count differs from old manifest")

    # Links avoid duplicating existing protein files.
    faa_path.symlink_to(source_faa.resolve())
    map_path.symlink_to(source_map.resolve())

    print("REUSED_QUERY_PROTEINS:", len(proteins), flush=True)
    print("QUERY_CONTIGS:", len(ids), flush=True)
    return len(ids), len(proteins)


def map_hits(hits_file, protein_to_row, protein_to_cluster, n_contigs, n_clusters, chunksize):
    best = {}
    n_hits = 0
    if hits_file.stat().st_size:
        reader = pd.read_csv(
            hits_file, sep='\t', header=None, names=COLS,
            usecols=['query', 'target', 'evalue', 'bits'],
            dtype={'query': str, 'target': str, 'evalue': np.float64, 'bits': np.float64},
            chunksize=chunksize,
        )
        for chunk in reader:
            n_hits += len(chunk)
            if chunk[['query', 'target', 'evalue', 'bits']].isna().any().any():
                raise ValueError('MMseqs2 hit table contains missing values')
            chunk.sort_values(['query', 'bits', 'evalue', 'target'],
                              ascending=[True, False, True, True],
                              kind='mergesort', inplace=True)
            chunk.drop_duplicates(subset='query', keep='first', inplace=True)
            for query, target, evalue, bits in chunk[['query', 'target', 'evalue', 'bits']].itertuples(index=False, name=None):
                prev = best.get(query)
                if (prev is None or bits > prev[0] or
                    (bits == prev[0] and (evalue < prev[1] or
                     (evalue == prev[1] and target < prev[2])))):
                    best[query] = (bits, evalue, target)
    rows, cols = [], []
    mapped_orfs = np.zeros(n_contigs, dtype=np.int32)
    for query, (_, _, target) in best.items():
        if query not in protein_to_row:
            raise ValueError(f'Unknown query protein in MMseqs2 hits: {query}')
        if target not in protein_to_cluster:
            raise ValueError(f'Unknown reference target in MMseqs2 hits: {target}')
        row = protein_to_row[query]
        rows.append(row)
        cols.append(protein_to_cluster[target])
        mapped_orfs[row] += 1
    X = csr_matrix((np.ones(len(rows), dtype=np.uint8), (rows, cols)),
                   shape=(n_contigs, n_clusters), dtype=np.uint8)
    X.data[:] = 1
    return X, mapped_orfs, n_hits


def main():
    a = parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', a.run_name):
        raise ValueError('--run-name must contain only letters, digits, underscore, hyphen')
    if a.threads < 1 or a.chunksize < 1:
        raise ValueError('--threads and --chunksize must be positive')
    fasta = a.fasta.expanduser().resolve(strict=True)
    if not fasta.is_file():
        raise ValueError('Input FASTA is not a regular file')
    for exe in ('prodigal', 'mmseqs'):
        if shutil.which(exe) is None:
            raise RuntimeError(f'Required executable not found on PATH: {exe}')

    ref = ROOT / 'data' / 'family_expansion' / 'reference'
    db = ref / 'search_db' / 'train_proteins_db'
    vocab_path = ref / 'clusters' / 'cluster_vocab.tsv'
    map_path = ref / 'clusters' / 'reference_protein_to_cluster_index.tsv'
    for p in (db.with_suffix('.dbtype'), vocab_path, map_path):
        if not p.is_file():
            raise FileNotFoundError(p)
    ids = read_ids(fasta)
    vocab = pd.read_csv(vocab_path, sep='\t')
    n_clusters = len(vocab)
    if vocab['cluster_index'].tolist() != list(range(n_clusters)):
        raise ValueError('Invalid reference cluster indices')
    if n_clusters != 36724:
        raise ValueError(f'Expected 36724 fixed clusters; found {n_clusters}')
    mapping = pd.read_csv(map_path, sep='\t', usecols=['protein_id', 'cluster_index'])
    if mapping['protein_id'].duplicated().any() or mapping['cluster_index'].isna().any():
        raise ValueError('Invalid reference protein mapping')
    if not mapping['cluster_index'].between(0, n_clusters - 1).all():
        raise ValueError('Out-of-range cluster index')
    protein_to_cluster = dict(zip(mapping['protein_id'].astype(str),
                                  mapping['cluster_index'].astype(np.int32)))

    out = ROOT / 'results' / 'family_expansion' / 'PALACE' / a.run_name
    # This intentionally refuses to reuse or overwrite any previous run.
    out.mkdir(parents=True, exist_ok=False)
    faa_path = out / 'query_proteins.faa'
    qmap_path = out / 'query_protein_to_contig.tsv'
    print('Query FASTA:', fasta, flush=True)
    print('Output:', out, flush=True)
    print('Contigs:', len(ids), '| Fixed clusters:', n_clusters, flush=True)
    n_contigs, n_orfs = make_proteins(fasta, faa_path, qmap_path, out)
    if n_contigs != len(ids):
        raise RuntimeError('ORF stage changed query contig count')
    contig_to_row = {cid: i for i, cid in enumerate(ids)}
    protein_to_row = {}
    total_orfs = np.zeros(len(ids), dtype=np.int32)
    qmap = pd.read_csv(qmap_path, sep='\t', dtype=str)
    for pid, cid in qmap[['protein_id', 'contig_id']].itertuples(index=False, name=None):
        if pid in protein_to_row or cid not in contig_to_row:
            raise ValueError('Invalid query protein mapping')
        row = contig_to_row[cid]
        protein_to_row[pid] = row
        total_orfs[row] += 1

    hits = out / 'search_hits.tsv'
    if n_orfs:
        with tempfile.TemporaryDirectory(prefix='mmseqs_', dir=out) as td:
            td = Path(td)
            qdb = td / 'query_db'
            res = td / 'search_result'
            tmp = td / 'tmp'
            command(['mmseqs', 'createdb', faa_path, qdb])
            command(['mmseqs', 'search', qdb, db, res, tmp,
                     '--min-seq-id', '0.2', '-c', '0.5', '--cov-mode', '0',
                     '--threads', str(a.threads)])
            command(['mmseqs', 'convertalis', qdb, db, res, hits,
                     '--format-output', 'query,target,fident,alnlen,evalue,bits'])
    else:
        hits.touch()

    X, mapped_orfs, n_hits = map_hits(hits, protein_to_row, protein_to_cluster,
                                      len(ids), n_clusters, a.chunksize)
    save_npz(out / 'node_features_sparse.npz', X, compressed=True)
    np.save(out / 'contig_ids.npy', np.asarray(ids, dtype=str))
    rate = np.divide(mapped_orfs, total_orfs, out=np.zeros(len(ids), dtype=float),
                     where=total_orfs > 0)
    pd.DataFrame({'contig_id': ids, 'total_orfs': total_orfs,
                  'mapped_orfs': mapped_orfs, 'mapping_rate': rate,
                  'active_clusters': np.diff(X.indptr)}).to_csv(out / 'mapping_statistics.csv', index=False)
    manifest = {'status': 'prepared', 'input_fasta': str(fasta), 'input_sha256': sha256(fasta),
                'n_contigs': len(ids), 'n_orfs': n_orfs, 'n_hits': n_hits,
                'n_clusters': n_clusters, 'nnz': int(X.nnz),
                'reference_vocab_sha256': sha256(vocab_path),
                'reference_map_sha256': sha256(map_path),
                'mmseqs_parameters': {'min_seq_id': 0.2, 'coverage': 0.5, 'cov_mode': 0},
                'run_name': a.run_name}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('PREPARED:', X.shape, 'nonzeros=', X.nnz, 'mapped ORFs=', int(mapped_orfs.sum()), flush=True)
    if not X.nnz:
        print('WARNING: No mapped functional clusters. Predictions may be unreliable.', flush=True)


if __name__ == '__main__':
    main()
