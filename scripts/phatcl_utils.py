import numpy as np
import torch
import torch.nn.functional as F
from Bio import SeqIO
from torch.utils.checkpoint import checkpoint

NT_MAP = {'A': (0, 0), 'C': (0, 1), 'G': (1, 0), 'T': (1, 1)}


def fcgr3(seq):
    matrix = np.zeros((8, 8), dtype=np.float32)
    seq = str(seq).upper()
    for i in range(len(seq) - 2):
        kmer = seq[i:i+3]
        if any(nt not in NT_MAP for nt in kmer):
            continue
        r = c = 0
        for nt in kmer:
            rr, cc = NT_MAP[nt]
            r = r * 2 + rr
            c = c * 2 + cc
        matrix[r, c] += 1
    total = matrix.sum()
    if total:
        matrix /= total
    return matrix


def load_fcgr(fasta, contig_ids):
    wanted = set(contig_ids)
    matrices = {}
    for rec in SeqIO.parse(str(fasta), 'fasta'):
        if rec.id in wanted:
            if rec.id in matrices:
                raise ValueError(f'Duplicate FASTA ID: {rec.id}')
            matrices[rec.id] = fcgr3(rec.seq)
    missing = wanted - matrices.keys()
    if missing:
        raise ValueError(f'{len(missing)} contigs absent from FASTA; first: {next(iter(missing))}')
    return np.stack([matrices[cid] for cid in contig_ids])[:, None, :, :]


def prototype_loss(embeddings, labels, temperature):
    # Mathematically equivalent to the original PrototypeContrastiveLoss:
    # per-class arithmetic mean -> L2-normalized prototype -> CE.
    unique, inverse, counts = torch.unique(
        labels, sorted=True, return_inverse=True, return_counts=True
    )
    sums = embeddings.new_zeros((unique.numel(), embeddings.shape[1]))
    sums.index_add_(0, inverse, embeddings)
    prototypes = F.normalize(sums / counts.unsqueeze(1), dim=1)
    logits = F.normalize(embeddings, dim=1) @ prototypes.T / temperature
    return F.cross_entropy(logits, inverse)


def _chunk_ce(anchors, candidates, target_indices, temperature):
    logits = (anchors @ candidates.T) / temperature
    return F.cross_entropy(logits, target_indices, reduction='sum')


def cross_stream_loss(emb_g, emb_o, temperature, chunk_size):
    # Exact symmetric full-dataset InfoNCE, with checkpointed row blocks.
    # No detach: all negatives contribute gradients to both modalities.
    g = F.normalize(emb_g, dim=1)
    o = F.normalize(emb_o, dim=1)
    n = g.shape[0]
    total = g.new_zeros(())
    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        targets = torch.arange(start, stop, device=g.device)
        total = total + checkpoint(
            lambda a, b, t: _chunk_ce(a, b, t, temperature),
            g[start:stop], o, targets, use_reentrant=False
        )
        total = total + checkpoint(
            lambda a, b, t: _chunk_ce(a, b, t, temperature),
            o[start:stop], g, targets, use_reentrant=False
        )
    return total / (2 * n)

