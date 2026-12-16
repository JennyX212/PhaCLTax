#!/usr/bin/env python3
"""PhaTCL 3kb shared-reference-graph 5-fold CV -> final training -> inductive test.

Requires train_phatcl.py (smoke-test utilities) in the same scripts directory.
Five-fold CV is TRANSDUCTIVE-STYLE: all final_train nodes occur in the graph.
The independent test is QUERY-ONLY: reference -> query edges, no query -> ref.
"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)
import torch
import torch.nn.functional as F

from phatcl_utils import load_fcgr, prototype_loss, cross_stream_loss


def args_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', default=str(PROJECT_ROOT))
    p.add_argument('--original-code', default=str(PROJECT_ROOT / 'src' / 'core'))
    p.add_argument('--original-data', default=str(PROJECT_ROOT / 'data' / 'contigs' / '3000'))
    p.add_argument('--out-dir', default=None)
    p.add_argument('--max-epochs', type=int, default=200)
    p.add_argument('--patience', type=int, default=10,
                   help='Stop a fold after this many epochs without Val Macro-F1 improvement; 0 disables')
    p.add_argument('--min-delta', type=float, default=0.0)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--weight-decay', type=float, default=5e-4)
    p.add_argument('--temperature', type=float, default=0.1)
    p.add_argument('--lambda-proto', type=float, default=0.1)
    p.add_argument('--lambda-cross', type=float, default=0.1)
    p.add_argument('--cross-chunk-size', type=int, default=256)
    p.add_argument('--query-search-batch-size', type=int, default=128)
    p.add_argument('--k', type=int, default=10)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--mode', choices=['all', 'cv', 'final', 'test'], default='all',
                   help='all: CV + final + test; final requires CV summary; test requires final checkpoint')
    return p.parse_args()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')


def metrics(y_true, y_pred):
    return {'ACC': float(accuracy_score(y_true, y_pred)),
            'Precision': float(precision_score(y_true, y_pred, average='macro', zero_division=0)),
            'Recall': float(recall_score(y_true, y_pred, average='macro', zero_division=0)),
            'Macro_F1': float(f1_score(y_true, y_pred, average='macro', zero_division=0))}


def load_reference(a, device):
    project = Path(a.project)
    ref = project / 'data/contigs/3000/final_train'
    graph = project / f'data/graphs/3000/k{a.k}'
    xs = sparse.load_npz(ref / 'node_features_sparse.npz').tocsr()
    ids = np.load(ref / 'contig_ids.npy', allow_pickle=True).astype(str)
    graph_ids = np.load(graph / 'contig_ids.npy', allow_pickle=True).astype(str)
    df = pd.read_csv(ref / 'aligned_labels.csv')
    if 'phage_id' not in df.columns:
        original_labels = pd.read_csv(Path(a.original_data) / 'final_train/labels.csv')
        if not {'contig_id', 'phage_id'}.issubset(original_labels.columns):
            raise ValueError('Need contig_id and phage_id to check genome-disjoint folds')
        df = df.merge(original_labels[['contig_id', 'phage_id']], on='contig_id', validate='one_to_one')
    if not (len(ids) == xs.shape[0] == len(df)):
        raise ValueError('Reference row count mismatch')
    if not (np.array_equal(ids, graph_ids) and np.array_equal(ids, df['contig_id'].astype(str).to_numpy())):
        raise ValueError('Reference feature, graph and labels ordering mismatch')
    edge = np.load(graph / 'edge_index.npy')
    if edge.ndim != 2 or edge.shape[1] != 2 or (edge.size and (edge.min() < 0 or edge.max() >= len(ids))):
        raise ValueError('Invalid reference edge_index')
    if xs.shape[1] != 21532:
        raise ValueError(f'Unexpected feature dimension {xs.shape[1]}')
    classes = sorted(df['family'].astype(str).unique().tolist())
    if len(classes) != 20:
        raise ValueError(f'Expected 20 families, found {len(classes)}')
    lookup = {name: idx for idx, name in enumerate(classes)}
    labels = df['family'].astype(str).map(lookup).to_numpy(dtype=np.int64)
    fcgr = load_fcgr(Path(a.original_data) / 'final_train/sequences.fasta', ids)
    print(f'Reference: {len(ids)} nodes, {xs.shape[1]} features, {len(edge)} edges, {len(classes)} classes', flush=True)
    return {'ids': ids, 'id_to_idx': {v: i for i, v in enumerate(ids)},
            'df': df, 'classes': classes, 'labels_np': labels, 'sparse_x': xs,
            'graph_x': torch.from_numpy(xs.toarray().astype(np.float32, copy=False)).to(device),
            'edge_np': edge.astype(np.int64, copy=False),
            'edge_index': torch.from_numpy(edge.T.copy()).long().to(device),
            'fcgr': torch.from_numpy(fcgr).to(device),
            'y': torch.from_numpy(labels).long().to(device)}


def config_model(ref):
    return dict(num_classes=len(ref['classes']), fcgr_embedding_dim=256,
                orf_embedding_dim=256, fusion_dim=256, projection_dim=256,
                projection_hidden_dim=256, graph_input_dim=ref['sparse_x'].shape[1],
                graph_hidden_dim=256)


def train_epoch(model, optimizer, graph_x, edge_index, fcgr, labels, indices, a):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    out = model(fcgr_x=fcgr[indices], graph_x=graph_x,
                edge_index=edge_index, node_indices=indices)
    y = labels[indices]
    cls = F.cross_entropy(out['logits'], y)
    proto = 0.5 * (prototype_loss(out['z_fcgr'], y, a.temperature)
                   + prototype_loss(out['z_orf'], y, a.temperature))
    cross = cross_stream_loss(out['z_fcgr'], out['z_orf'],
                              a.temperature, a.cross_chunk_size)
    total = cls + a.lambda_proto * proto + a.lambda_cross * cross
    if not torch.isfinite(total).item():
        raise FloatingPointError('Nonfinite training loss')
    total.backward()
    optimizer.step()
    return {'total_loss': float(total.item()), 'cls_loss': float(cls.item()),
            'proto_loss': float(proto.item()), 'cross_loss': float(cross.item())}


@torch.no_grad()
def predict_indices(model, graph_x, edge_index, fcgr, indices, batch=512):
    model.eval()
    # Evaluation of full reference graph repeated per FCGR batch; correct but costly.
    # Instead calculate ORF embeddings ONCE, then classify FCGR batches.
    h_orf_all = model.orf_encoder(graph_x, edge_index)
    predictions = []
    logits_all = []
    for sub in indices.split(batch):
        h_fcgr = model.fcgr_encoder(fcgr[sub])
        h_orf = h_orf_all[sub]
        fused = model.fusion_layer(torch.cat((h_fcgr, h_orf), dim=1))
        logits = model.classifier(fused)
        logits_all.append(logits.cpu())
        predictions.append(logits.argmax(dim=1).cpu())
    return torch.cat(predictions).numpy(), torch.cat(logits_all).numpy()


def load_fold_indices(a, ref, fold):
    original = Path(a.original_data)
    def one(part):
        path = original / f'fold{fold}/{part}/labels.csv'
        df = pd.read_csv(path)
        if not {'contig_id', 'phage_id', 'family'}.issubset(df.columns):
            raise ValueError(f'Fold labels missing columns: {path}')
        if df['contig_id'].duplicated().any():
            raise ValueError(f'Duplicate contig IDs in {path}')
        unknown = set(df['contig_id'].astype(str)) - set(ref['id_to_idx'])
        if unknown:
            raise ValueError(f'Fold {fold} {part} has unknown IDs, e.g. {next(iter(unknown))}')
        idx = np.array([ref['id_to_idx'][c] for c in df['contig_id'].astype(str)], dtype=np.int64)
        aligned = ref['df'].iloc[idx]
        if not np.array_equal(df['family'].astype(str).to_numpy(), aligned['family'].astype(str).to_numpy()):
            raise ValueError(f'Fold {fold} {part} family label mismatch')
        if not np.array_equal(df['phage_id'].astype(str).to_numpy(), aligned['phage_id'].astype(str).to_numpy()):
            raise ValueError(f'Fold {fold} {part} phage_id mismatch')
        return idx, df
    train_idx, train_df = one('train')
    val_idx, val_df = one('val')
    if set(train_idx) & set(val_idx):
        raise ValueError(f'Fold {fold} has overlapping contigs')
    if set(train_df['phage_id'].astype(str)) & set(val_df['phage_id'].astype(str)):
        raise ValueError(f'Fold {fold} is NOT genome-disjoint')
    if len(train_idx) + len(val_idx) != len(ref['ids']):
        raise ValueError(f'Fold {fold} does not cover all final_train contigs')
    return train_idx, val_idx


def run_cv(a, ref, device, Model, out_dir):
    fold_summaries = []
    model_config = config_model(ref)
    for fold in range(1, 6):
        train_np, val_np = load_fold_indices(a, ref, fold)
        train_idx = torch.from_numpy(train_np).to(device)
        val_idx = torch.from_numpy(val_np).to(device)
        print(f'\nFold {fold}: train={len(train_idx)} val={len(val_idx)}', flush=True)
        seed_all(a.seed + fold)
        model = Model(**model_config).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
        best_f1, best_epoch, best_metrics, stale = -1.0, 0, None, 0
        history = []
        for epoch in range(1, a.max_epochs + 1):
            losses = train_epoch(model, optimizer, ref['graph_x'], ref['edge_index'],
                                 ref['fcgr'], ref['y'], train_idx, a)
            pred, _ = predict_indices(model, ref['graph_x'], ref['edge_index'],
                                      ref['fcgr'], val_idx)
            val_m = metrics(ref['labels_np'][val_np], pred)
            rec = {'fold': fold, 'epoch': epoch, **losses,
                   **{'val_' + k: v for k, v in val_m.items()}}
            history.append(rec)
            if val_m['Macro_F1'] > best_f1 + a.min_delta:
                best_f1, best_epoch, best_metrics, stale = val_m['Macro_F1'], epoch, val_m, 0
                torch.save({'model_state_dict': model.state_dict(), 'model_config': model_config,
                            'classes': ref['classes'], 'fold': fold, 'best_epoch': epoch,
                            'validation_metrics': val_m, 'shared_graph_validation': True},
                           out_dir / f'best_model_fold{fold}.pth')
            else:
                stale += 1
            if epoch == 1 or epoch % 5 == 0 or epoch == best_epoch:
                print(f"Fold {fold} Epoch {epoch:03d} | loss={losses['total_loss']:.4f} "
                      f"| val_f1={val_m['Macro_F1']:.4f} | best={best_f1:.4f}@{best_epoch}", flush=True)
            if a.patience and epoch >= a.min_epochs and stale >= a.patience:
                print(f'Fold {fold} early stop at epoch {epoch}', flush=True)
                break
        pd.DataFrame(history).to_csv(out_dir / f'fold{fold}_history.csv', index=False)
        fold_summaries.append({'fold': fold, 'train_contigs': len(train_np),
                               'val_contigs': len(val_np), 'best_epoch': best_epoch,
                               **best_metrics})
        del model, optimizer
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    pd.DataFrame(fold_summaries).to_csv(out_dir / 'fold_results.csv', index=False)
    best_epochs = [r['best_epoch'] for r in fold_summaries]
    target = max(1, int(np.floor(np.mean(best_epochs) + 0.5)))
    metric_names = ['ACC', 'Precision', 'Recall', 'Macro_F1']
    summary = {'validation_type': 'shared-reference-graph (transductive-style)',
               'best_epochs': best_epochs, 'mean_best_epoch_rounded': target,
               'hyperparameters': {key: getattr(a, key) for key in ['k','lr','weight_decay','temperature','lambda_proto','lambda_cross','seed']},
               'metrics': {k: {'mean': float(np.mean([r[k] for r in fold_summaries])),
                               'std': float(np.std([r[k] for r in fold_summaries]))}
                           for k in metric_names}}
    save_json(out_dir / 'cv_summary.json', summary)
    print('\nCV summary:', json.dumps(summary, indent=2), flush=True)
    return target


def get_target_epochs(out_dir):
    path = out_dir / 'cv_summary.json'
    if not path.is_file():
        raise FileNotFoundError(f'CV summary missing: {path}; run --mode cv first')
    return int(json.loads(path.read_text())['mean_best_epoch_rounded'])


def run_final(a, ref, device, Model, out_dir, target_epochs):
    print(f'\nFinal training for {target_epochs} epochs on {len(ref["ids"])} contigs', flush=True)
    seed_all(a.seed)
    cfg = config_model(ref)
    model = Model(**cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    indices = torch.arange(len(ref['ids']), device=device)
    history = []
    for epoch in range(1, target_epochs + 1):
        losses = train_epoch(model, optimizer, ref['graph_x'], ref['edge_index'],
                             ref['fcgr'], ref['y'], indices, a)
        history.append({'epoch': epoch, **losses})
        if epoch == 1 or epoch % 5 == 0 or epoch == target_epochs:
            print(f'Final Epoch {epoch:03d}/{target_epochs} | loss={losses["total_loss"]:.4f}', flush=True)
        pd.DataFrame(history).to_csv(out_dir / 'final_training_history.csv', index=False)
    checkpoint = {'model_state_dict': model.state_dict(), 'model_config': cfg,
                  'family_classes': ref['classes'], 'epoch': target_epochs,
                  'training_config': vars(a),
                  'reference_graph_dir': str(Path(a.project) / f'data/graphs/3000/k{a.k}'),
                  'reference_features_path': str(Path(a.project) / 'data/contigs/3000/final_train/node_features_sparse.npz'),
                  'validation_type': 'shared-reference-graph (transductive-style)'}
    torch.save(checkpoint, out_dir / 'phatcl_final.pth')
    save_json(out_dir / 'family_classes.json', ref['classes'])
    save_json(out_dir / 'training_config.json', {'target_epochs': target_epochs, **vars(a)})
    print('Final checkpoint:', out_dir / 'phatcl_final.pth', flush=True)
    return model


def query_edges(reference_features, query_features, k, batch_size):
    """Top-k positive cosine neighbors, reference -> query, deterministic ties."""
    nref = reference_features.shape[0]
    if reference_features.shape[1] != query_features.shape[1]:
        raise ValueError('Query/reference feature widths differ')
    ref = reference_features.tocsr().astype(np.float32)
    query = query_features.tocsr().astype(np.float32)
    ref_norm = np.sqrt(ref.multiply(ref).sum(axis=1)).A1
    q_norm = np.sqrt(query.multiply(query).sum(axis=1)).A1
    ref_norm[ref_norm == 0] = 1.0
    q_norm[q_norm == 0] = 1.0
    ref = sparse.diags(1.0 / ref_norm) @ ref
    query = sparse.diags(1.0 / q_norm) @ query
    src, dst = [], []
    for start in range(0, query.shape[0], batch_size):
        end = min(start + batch_size, query.shape[0])
        similarities = (query[start:end] @ ref.T).tocsr()
        for local in range(end - start):
            row = similarities.getrow(local)
            positive = row.data > 0
            cand, score = row.indices[positive], row.data[positive]
            if not len(cand):
                continue
            # Stable ranking: similarity descending, reference index ascending.
            order = np.lexsort((cand, -score))[:k]
            neighbors = cand[order]
            src.extend(neighbors.tolist())
            dst.extend([nref + start + local] * len(neighbors))
    if not src:
        return np.empty((0, 2), dtype=np.int64)
    return np.stack([src, dst], axis=1).astype(np.int64)


def run_test(a, ref, device, Model, out_dir, model=None):
    print('\nIndependent query-only test...', flush=True)
    path = out_dir / 'phatcl_final.pth'
    if not path.is_file():
        raise FileNotFoundError(f'Final model missing: {path}')
    # Load only our own checkpoint (PyTorch 1.x/2.x compatible).
    ckpt = torch.load(path, map_location=device)
    if ckpt['family_classes'] != ref['classes']:
        raise ValueError('Checkpoint classes do not match reference labels')
    if int(ckpt['training_config']['k']) != int(a.k):
        raise ValueError('Inference graph k differs from the final checkpoint training k')
    if ckpt['model_config']['graph_input_dim'] != ref['sparse_x'].shape[1]:
        raise ValueError('Checkpoint feature dimension mismatch')
    if model is None:
        model = Model(**ckpt['model_config']).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    project = Path(a.project)
    test_dir = project / 'data/contigs/3000/test'
    q_sparse = sparse.load_npz(test_dir / 'node_features_sparse.npz').tocsr()
    q_ids = np.load(test_dir / 'contig_ids.npy', allow_pickle=True).astype(str)
    if len(q_ids) != q_sparse.shape[0] or len(set(q_ids)) != len(q_ids):
        raise ValueError('Test features/IDs mismatch or duplicate IDs')
    if set(q_ids) & set(ref['ids']):
        raise ValueError('Test and reference contig IDs overlap')
    q_fcgr = load_fcgr(Path(a.original_data) / 'test/sequences.fasta', q_ids)
    print(f'Query contigs={len(q_ids)}; constructing positive-cosine top-{a.k} ref->query edges', flush=True)
    q_edges = query_edges(ref['sparse_x'], q_sparse, a.k, a.query_search_batch_size)
    all_edges = np.concatenate([ref['edge_np'], q_edges], axis=0)
    nref = len(ref['ids'])
    assert (not len(q_edges)) or (np.all(q_edges[:, 0] < nref) and np.all(q_edges[:, 1] >= nref))
    # Reproduce reference SAGEConv inference with frozen reference nodes.
    graph_x = torch.cat((ref['graph_x'],
                         torch.from_numpy(q_sparse.toarray().astype(np.float32, copy=False)).to(device)), dim=0)
    edge_index = torch.from_numpy(all_edges.T.copy()).long().to(device)
    query_fcgr = torch.from_numpy(q_fcgr).to(device)
    with torch.no_grad():
        # Reference and query nodes are encoded in the same directed graph.
        h_orf = model.orf_encoder(graph_x, edge_index)[nref:]
        pred_chunks, prob_chunks = [], []
        for start in range(0, len(q_ids), 512):
            end = min(start + 512, len(q_ids))
            h_fcgr = model.fcgr_encoder(query_fcgr[start:end])
            logits = model.classifier(model.fusion_layer(torch.cat((h_fcgr, h_orf[start:end]), dim=1)))
            probs = F.softmax(logits, dim=1)
            pred_chunks.append(logits.argmax(dim=1).cpu().numpy())
            prob_chunks.append(probs.max(dim=1).values.cpu().numpy())
    pred = np.concatenate(pred_chunks)
    confidence = np.concatenate(prob_chunks)
    prediction = pd.DataFrame({'contig_id': q_ids, 'predicted_family': [ref['classes'][i] for i in pred],
                               'confidence': confidence})
    prediction.to_csv(out_dir / 'independent_test_predictions.csv', index=False)
    print('Query-only predictions:', out_dir / 'independent_test_predictions.csv', flush=True)
    print('Queries:', len(q_ids), '| Query edges:', len(q_edges), flush=True)
    return out_dir / 'independent_test_predictions.csv'

def make_parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--project', default=str(PROJECT_ROOT))
    p.add_argument('--original-code', default=str(PROJECT_ROOT / 'src' / 'core'))
    p.add_argument('--original-data', default=str(PROJECT_ROOT / 'data' / 'contigs' / '3000'))
    p.add_argument('--out-dir', default=None)
    p.add_argument('--max-epochs', type=int, default=200)
    p.add_argument('--patience', type=int, default=20)
    p.add_argument('--min-epochs', type=int, default=60, help='Minimum epochs before early stopping is allowed')
    p.add_argument('--min-delta', type=float, default=0.0)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--weight-decay', type=float, default=5e-4)
    p.add_argument('--temperature', type=float, default=0.1)
    p.add_argument('--lambda-proto', type=float, default=0.1)
    p.add_argument('--lambda-cross', type=float, default=0.1)
    p.add_argument('--cross-chunk-size', type=int, default=256)
    p.add_argument('--query-search-batch-size', type=int, default=128)
    p.add_argument('--k', type=int, default=10)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return p


def setup(a):
    if a.min_epochs < 1 or a.max_epochs < a.min_epochs:
        raise ValueError('Require 1 <= min-epochs <= max-epochs')
    if a.max_epochs < 1 or a.cross_chunk_size < 1 or a.query_search_batch_size < 1 or a.k < 1:
        raise ValueError('Invalid epochs, chunk size, query batch size, or k')
    seed_all(a.seed)
    from src.core.models.dual_cl_model import DualCLModel
    device = torch.device(a.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    out_dir = Path(a.out_dir) if a.out_dir else Path(a.project) / 'checkpoints/phatcl_3000_cv_final'
    out_dir.mkdir(parents=True, exist_ok=True)
    return device, DualCLModel, out_dir
