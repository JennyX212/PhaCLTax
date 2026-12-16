#!/usr/bin/env python3
"""Six-variant 3kb PhaTCL ablation: shared-reference CV, query-only test.

No early stopping; CV records the best validation Macro-F1 epoch but does
not save per-fold model checkpoints. Final model checkpoint is still saved.
Evo uses 64-sample mini-batches; all other variants use full-batch training.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
import gc
import sys
from sklearn.metrics import classification_report, confusion_matrix
import torch
from torch import nn
import torch.nn.functional as F

from phatcl_pipeline import (make_parser, seed_all, load_fold_indices,
                             config_model, metrics, save_json, query_edges)
from phatcl_utils import load_fcgr, prototype_loss, cross_stream_loss

VARIANTS = ('Evo', 'Func', 'Dual', 'Dual-IntraCL', 'Dual-CrossCL', 'Dual-CL')
DUAL = set(VARIANTS[2:])


class AblationNet(nn.Module):
    """Reuse original CNN, GraphSAGE, fusion and classifier modules."""
    def __init__(self, original_model_class, cfg, variant):
        super().__init__()
        self.variant = variant
        original = original_model_class(**cfg)
        if variant in DUAL:
            self.core = original
        else:
            self.encoder = (original.fcgr_encoder if variant == 'Evo'
                            else original.orf_encoder)
            self.classifier = original.classifier

    def train_outputs(self, fcgr, graph_x, edge_index, indices):
        if self.variant in DUAL:
            return self.core(fcgr_x=fcgr[indices], graph_x=graph_x,
                             edge_index=edge_index, node_indices=indices)
        if self.variant == 'Evo':
            z = self.encoder(fcgr[indices])
        else:
            z = self.encoder(graph_x, edge_index)[indices]
        return {'logits': self.classifier(z)}

    @torch.no_grad()
    def infer(self, fcgr, graph_x, edge_index, indices, batch_size=512):
        self.eval()
        use_graph = self.variant != 'Evo'
        h_graph = None
        if use_graph:
            encoder = self.core.orf_encoder if self.variant in DUAL else self.encoder
            h_graph = encoder(graph_x, edge_index)
        predictions, probabilities = [], []
        for idx in indices.split(batch_size):
            h_fcgr = None
            if self.variant != 'Func':
                encoder = self.core.fcgr_encoder if self.variant in DUAL else self.encoder
                h_fcgr = encoder(fcgr[idx])
            if self.variant in DUAL:
                fused = self.core.fusion_layer(torch.cat((h_fcgr, h_graph[idx]), dim=1))
                logits = self.core.classifier(fused)
            elif self.variant == 'Evo':
                logits = self.classifier(h_fcgr)
            else:
                logits = self.classifier(h_graph[idx])
            p = F.softmax(logits, dim=1)
            predictions.append(p.argmax(1).cpu().numpy())
            probabilities.append(p.max(1).values.cpu().numpy())
        return np.concatenate(predictions), np.concatenate(probabilities)


def epoch_train(model, optimizer, ref, indices, args):
    # Evo: original FCGR-CNN mini-batch optimization.
    if args.variant == 'Evo':
        model.train()
        perm = indices[torch.randperm(indices.numel(), device=indices.device)]
        total_loss, total_count = 0.0, 0
        for batch_indices in perm.split(64):
            optimizer.zero_grad(set_to_none=True)
            z = model.encoder(ref['fcgr'][batch_indices])
            logits = model.classifier(z)
            loss = F.cross_entropy(logits, ref['y'][batch_indices])
            if not torch.isfinite(loss).item():
                raise FloatingPointError('Nonfinite Evo loss')
            loss.backward()
            optimizer.step()
            n = batch_indices.numel()
            total_loss += float(loss.item()) * n
            total_count += n
        mean_loss = total_loss / total_count
        return {'total_loss': mean_loss, 'cls_loss': mean_loss,
                'proto_loss': 0.0, 'cross_loss': 0.0}

    # Remaining variants: full-batch optimization.
    model.train()
    optimizer.zero_grad(set_to_none=True)
    out = model.train_outputs(ref['fcgr'], ref['graph_x'], ref['edge_index'], indices)
    y = ref['y'][indices]
    cls = F.cross_entropy(out['logits'], y)
    proto = cls.new_zeros(())
    cross = cls.new_zeros(())
    if args.variant in ('Dual-IntraCL', 'Dual-CL'):
        proto = .5 * (prototype_loss(out['z_fcgr'], y, args.temperature) +
                      prototype_loss(out['z_orf'], y, args.temperature))
    if args.variant in ('Dual-CrossCL', 'Dual-CL'):
        cross = cross_stream_loss(out['z_fcgr'], out['z_orf'],
                                  args.temperature, args.cross_chunk_size)
    loss = cls + args.lambda_proto * proto + args.lambda_cross * cross
    if not torch.isfinite(loss).item():
        raise FloatingPointError('Nonfinite loss')
    loss.backward()
    optimizer.step()
    return {'total_loss': float(loss.item()), 'cls_loss': float(cls.item()),
            'proto_loss': float(proto.item()), 'cross_loss': float(cross.item())}


def model_for(args, original_cls, ref, device):
    return AblationNet(original_cls, config_model(ref), args.variant).to(device)


def cv(args, original_cls, ref, device, out):
    results = []
    for fold in range(1, 6):
        tr, va = load_fold_indices(args, ref, fold)
        train_idx = torch.from_numpy(tr).to(device)
        val_idx = torch.from_numpy(va).to(device)
        seed_all(args.seed + fold)
        model = model_for(args, original_cls, ref, device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                     weight_decay=args.weight_decay)
        scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.max_epochs) if args.variant == 'Evo' else None)
        best_f1, best_epoch, best_m = -1.0, 0, None
        history = []
        print(f'[{args.variant}] Fold {fold} | train={len(tr)} val={len(va)}', flush=True)
        for ep in range(1, args.max_epochs + 1):
            loss = epoch_train(model, optimizer, ref, train_idx, args)
            if scheduler is not None:
                scheduler.step()
            pred, _ = model.infer(ref['fcgr'], ref['graph_x'], ref['edge_index'], val_idx)
            m = metrics(ref['labels_np'][va], pred)
            history.append({'fold': fold, 'epoch': ep, **loss,
                            **{'val_' + k: v for k, v in m.items()}})
            if m['Macro_F1'] > best_f1 + args.min_delta:
                best_f1, best_epoch, best_m = m['Macro_F1'], ep, m
            if ep == 1 or ep % 10 == 0 or ep == args.max_epochs:
                print(f'[{args.variant}] Fold {fold} epoch {ep:03d} '
                      f'val_f1={m["Macro_F1"]:.4f} best={best_f1:.4f}@{best_epoch}',
                      flush=True)
        pd.DataFrame(history).to_csv(out / f'fold{fold}_history.csv', index=False)
        results.append({'fold': fold, 'train_contigs': len(tr), 'val_contigs': len(va),
                        'best_epoch': best_epoch, **best_m})
        del model, optimizer
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    pd.DataFrame(results).to_csv(out / 'fold_results.csv', index=False)
    epochs = [r['best_epoch'] for r in results]
    target = max(1, int(np.floor(np.mean(epochs) + .5)))
    names = ('ACC', 'Precision', 'Recall', 'Macro_F1')
    summary = {
        'variant': args.variant,
        'validation_type': 'shared-reference-graph (transductive-style)',
        'training_protocol': {
            'optimization': 'mini-batch' if args.variant == 'Evo' else 'full-batch',
            'max_epochs': args.max_epochs,
            'early_stopping': False,
            'save_cv_checkpoints': False,
            'min_delta': args.min_delta
        },
        'best_epochs': epochs,
        'mean_best_epoch_rounded': target,
        'hyperparameters': {k: getattr(args, k) for k in
                            ('k', 'lr', 'weight_decay', 'temperature',
                             'lambda_proto', 'lambda_cross', 'seed')},
        'metrics': {k: {'mean': float(np.mean([r[k] for r in results])),
                        'std': float(np.std([r[k] for r in results]))}
                    for k in names}
    }
    save_json(out / 'cv_summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


def final_train(args, original_cls, ref, device, out):
    summary_file = out / 'cv_summary.json'
    if not summary_file.exists():
        raise FileNotFoundError(f'Run --mode cv first: {summary_file}')
    summary = json.loads(summary_file.read_text())
    if summary['variant'] != args.variant:
        raise ValueError('CV variant mismatch')
    for k, v in summary['hyperparameters'].items():
        if getattr(args, k) != v:
            raise ValueError(f'CV/final hyperparameter mismatch: {k}: {v} vs {getattr(args,k)}')
    target = int(summary['mean_best_epoch_rounded'])
    seed_all(args.seed)
    model = model_for(args, original_cls, ref, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 weight_decay=args.weight_decay)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=target) if args.variant == 'Evo' else None)
    idx = torch.arange(len(ref['ids']), device=device)
    hist = []
    print(f'[{args.variant}] Final training {target} epochs', flush=True)
    for ep in range(1, target + 1):
        loss = epoch_train(model, optimizer, ref, idx, args)
        if scheduler is not None:
            scheduler.step()
        hist.append({'epoch': ep, **loss,
                     'lr': optimizer.param_groups[0]['lr']})
        if ep == 1 or ep % 10 == 0 or ep == target:
            print(f'[{args.variant}] Final epoch {ep:03d}/{target} loss={loss["total_loss"]:.4f}',
                  flush=True)
    pd.DataFrame(hist).to_csv(out / 'final_training_history.csv', index=False)
    torch.save({'state_dict': model.state_dict(), 'variant': args.variant,
                'model_config': config_model(ref), 'classes': ref['classes'],
                'target_epochs': target, 'hyperparameters': summary['hyperparameters']},
               out / 'ablation_final.pth')
    save_json(out / 'family_classes.json', ref['classes'])
    save_json(out / 'training_config.json', {
        'variant': args.variant,
        'target_epochs': target,
        'hyperparameters': summary['hyperparameters']
    })


def independent_test(args, original_cls, ref, device, out):
    checkpoint_path = out / 'ablation_final.pth'
    if not checkpoint_path.exists():
        raise FileNotFoundError(f'Run --mode final first: {checkpoint_path}')
    ckpt = torch.load(checkpoint_path, map_location=device)
    if ckpt['variant'] != args.variant or ckpt['classes'] != ref['classes']:
        raise ValueError('Variant/classes mismatch')
    for k, v in ckpt['hyperparameters'].items():
        if getattr(args, k) != v:
            raise ValueError(f'Test hyperparameter mismatch: {k}')
    model = model_for(args, original_cls, ref, device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    test = Path(args.project) / 'data' / 'contigs' / str(args.contig_length) / 'test'
    ids = np.load(test / 'contig_ids.npy', allow_pickle=True).astype(str)
    if len(set(ids)) != len(ids) or set(ids) & set(ref['ids']):
        raise ValueError('Duplicate test IDs or reference/test ID overlap')
    fcgr = torch.from_numpy(load_fcgr(Path(args.original_data) / 'test/sequences.fasta', ids)).to(device)
    if args.variant == 'Evo':
        # Evo is sequence-only: no functional test features or graph needed.
        pred, conf = model.infer(fcgr, None, None,
                                 torch.arange(len(ids), device=device))
    else:
        q = sparse.load_npz(test / 'node_features_sparse.npz').tocsr()
        if q.shape != (len(ids), ref['sparse_x'].shape[1]):
            raise ValueError(f'Query feature shape mismatch: {q.shape}')
        edges_q = query_edges(ref['sparse_x'], q, args.k, args.query_search_batch_size)
        nref = len(ref['ids'])
        assert len(edges_q) == 0 or (np.all(edges_q[:, 0] < nref) and
                                     np.all(edges_q[:, 1] >= nref))
        graph_x = torch.cat((ref['graph_x'],
                             torch.from_numpy(q.toarray().astype(np.float32, copy=False)).to(device)), 0)
        edges = np.concatenate((ref['edge_np'], edges_q), axis=0)
        edge_index = torch.from_numpy(edges.T.copy()).long().to(device)
        # FCGR index must refer to test sequence, not reference.
        # model.infer indexes fcgr with full-graph node IDs; pad reference rows.
        fcgr_full = torch.cat((ref['fcgr'], fcgr), 0) if args.variant != 'Func' else None
        idx = torch.arange(nref, nref + len(ids), device=device)
        pred, conf = model.infer(fcgr_full, graph_x, edge_index, idx)
        print(f'[{args.variant}] Test query edges: {len(edges_q)}', flush=True)
    predictions = pd.DataFrame({'contig_id': ids,
                                'predicted_family': [ref['classes'][i] for i in pred],
                                'confidence': conf})
    predictions.to_csv(out / 'independent_test_predictions.csv', index=False)
    label_path = Path(args.original_data) / 'test/labels.csv'
    labels = pd.read_csv(label_path)
    if labels['contig_id'].duplicated().any():
        raise ValueError('Duplicate test label IDs')
    joined = predictions.merge(labels[['contig_id', 'phage_id', 'family']],
                               on='contig_id', validate='one_to_one', how='left')
    if joined['family'].isna().any() or len(joined) != len(labels):
        raise ValueError('Test labels do not match query IDs')
    if not set(joined['family']).issubset(ref['classes']):
        raise ValueError('Unknown test families')
    y = joined['family'].to_numpy()
    yp = joined['predicted_family'].to_numpy()
    class_ids = {x: i for i, x in enumerate(ref['classes'])}
    m = metrics(np.array([class_ids[x] for x in y]),
                np.array([class_ids[x] for x in yp]))
    m.update({'variant': args.variant, 'n_test_contigs': len(joined),
              'n_test_genomes': int(joined['phage_id'].nunique()),
              'inference_type': 'reference-to-query only' if args.variant != 'Evo'
                                else 'sequence-only'})
    save_json(out / 'independent_test_metrics.json', m)
    rep = classification_report(y, yp, labels=ref['classes'],
                                output_dict=True, zero_division=0)
    pd.DataFrame([{'family': c, **rep[c]} for c in ref['classes']]).to_csv(
        out / 'independent_test_per_family.csv', index=False)
    pd.DataFrame(confusion_matrix(y, yp, labels=ref['classes']),
                 index=ref['classes'], columns=ref['classes']).to_csv(
        out / 'independent_test_confusion_matrix.csv')
    print(f'[{args.variant}] TEST {json.dumps(m)}', flush=True)




def load_reference(args, device):
    """Length-parameterized replacement for phatcl_pipeline.load_reference.

    Original fold and reference labels remain the source of truth. An optional
    aligned_labels.csv is validated when present but is not required.
    """
    length = str(args.contig_length)
    root = Path(args.project)
    ref_dir = root / 'data' / 'contigs' / length / 'final_train'
    graph_dir = root / 'data' / 'graphs' / length / f'k{args.k}'
    original = Path(args.original_data)
    xs = sparse.load_npz(ref_dir / 'node_features_sparse.npz').tocsr()
    ids = np.load(ref_dir / 'contig_ids.npy', allow_pickle=True).astype(str)
    graph_ids = np.load(graph_dir / 'contig_ids.npy', allow_pickle=True).astype(str)
    if len(ids) != len(set(ids)):
        raise ValueError(f'Duplicate reference IDs at {length} bp')
    if not np.array_equal(ids, graph_ids):
        raise ValueError(f'Reference feature/graph IDs not aligned: {length} bp')
    if xs.shape[0] != len(ids) or xs.shape[1] != 21532:
        raise ValueError(f'Unexpected feature matrix shape: {xs.shape}')
    df = pd.read_csv(original / 'final_train' / 'labels.csv', dtype={'contig_id': str, 'phage_id': str})
    required = {'contig_id', 'phage_id', 'family'}
    if not required.issubset(df.columns) or df['contig_id'].duplicated().any():
        raise ValueError('Invalid original final_train labels')
    df = pd.DataFrame({'contig_id': ids}).merge(df[list(required)], on='contig_id',
                                                how='left', validate='one_to_one', sort=False)
    if df[['family', 'phage_id']].isna().any().any():
        raise ValueError('Reference IDs not all found in original labels')
    aligned = ref_dir / 'aligned_labels.csv'
    if aligned.exists():
        saved = pd.read_csv(aligned, dtype={'contig_id': str})
        if not np.array_equal(saved['contig_id'].astype(str).to_numpy(), ids):
            raise ValueError('aligned_labels.csv contig order mismatch')
        if 'family' in saved and not np.array_equal(saved['family'].astype(str).to_numpy(),
                                                     df['family'].astype(str).to_numpy()):
            raise ValueError('aligned_labels.csv family mismatch')
    edge = np.load(graph_dir / 'edge_index.npy')
    if edge.ndim != 2 or edge.shape[1] != 2 or (edge.size and (edge.min() < 0 or edge.max() >= len(ids))):
        raise ValueError('Invalid reference edge_index')
    classes = sorted(df['family'].astype(str).unique().tolist())
    if len(classes) != 20:
        raise ValueError(f'Expected 20 families; got {len(classes)}')
    lut = {c: i for i, c in enumerate(classes)}
    labels = df['family'].map(lut).to_numpy(dtype=np.int64)
    fcgr = load_fcgr(original / 'final_train' / 'sequences.fasta', ids)
    print(f'[{length}] Reference {len(ids)} nodes, {xs.shape[1]} features, '
          f'{len(edge)} edges, {len(classes)} classes', flush=True)
    return {
        'ids': ids, 'id_to_idx': {c: i for i, c in enumerate(ids)},
        'df': df, 'classes': classes, 'labels_np': labels, 'sparse_x': xs,
        'graph_x': torch.from_numpy(xs.toarray().astype(np.float32, copy=False)).to(device),
        'edge_np': edge.astype(np.int64, copy=False),
        'edge_index': torch.from_numpy(edge.T.copy()).long().to(device),
        'fcgr': torch.from_numpy(fcgr).to(device),
        'y': torch.from_numpy(labels).long().to(device)
    }


def summarize_runs(project, lengths, variants, experiment_name=None):
    base = Path(project) / 'results' / 'genome_disjoint'
    dest = base
    dest.mkdir(parents=True, exist_ok=True)
    cv_rows, test_rows = [], []
    for length in lengths:
        for variant in variants:
            d = base / str(length) / variant
            cvfile = d / 'cv_summary.json'
            testfile = d / 'independent_test_metrics.json'
            if cvfile.exists():
                s = json.loads(cvfile.read_text())
                row = {'contig_length': length, 'variant': variant,
                       'final_epochs': s['mean_best_epoch_rounded']}
                for name, value in s['metrics'].items():
                    row[f'{name}_mean'] = value['mean']
                    row[f'{name}_std'] = value['std']
                cv_rows.append(row)
            if testfile.exists():
                row = {'contig_length': length, 'variant': variant}
                row.update(json.loads(testfile.read_text()))
                test_rows.append(row)
    if cv_rows:
        pd.DataFrame(cv_rows).to_csv(dest / 'cv_summary_all.csv', index=False)
    if test_rows:
        pd.DataFrame(test_rows).to_csv(dest / 'independent_test_all.csv', index=False)
    print(f'Aggregate results: {dest}', flush=True)


def main():
    p = make_parser('PhaTCL multi-length six-variant experiments; original 3kb protocol')
    p.add_argument('--contig-length', type=int, nargs='+', default=[2000, 5000, 10000],
                   choices=(2000, 3000, 5000, 10000),
                   help='One or more lengths. Default excludes previously completed 3000 bp.')
    p.add_argument('--variants', nargs='+', choices=VARIANTS + ('all',), default=['all'])
    p.add_argument('--mode', choices=('cv', 'final', 'test', 'all'), default='all')
    p.add_argument('--evo-max-epochs', type=int, default=50)
    p.add_argument('--other-max-epochs', type=int, default=600)
    p.add_argument('--experiment-name', default=None,
                   help='Isolated parameter experiment name, e.g. lambda_0.20')
    p.add_argument('--overwrite', action='store_true',
                   help='Explicitly recompute existing stages in unified_experiments only')
    p.add_argument('--include-3000', action='store_true',
                   help='Allow 3000 bp reruns; outputs remain separate from original results')
    p.set_defaults(patience=0)
    args = p.parse_args()
    if args.out_dir is not None:
        p.error('Use --experiment-name instead of --out-dir')
    if args.experiment_name is not None:
        name = args.experiment_name
        if (not name or name in ('.', '..') or
                not all(c.isalnum() or c in '_-' for c in name) or
                name in ('unified_experiments', 'parameter_experiments')):
            p.error('Invalid --experiment-name: use letters, digits, _ or -')
    else:
        p.error('Explicit --experiment-name is required to protect historical results')
    if args.patience != 0:
        p.error('Original ablation protocol has no early stopping: specify --patience 0')
    if 3000 in args.contig_length and not args.include_3000:
        p.error('3000 bp is protected. Add --include-3000 to run it into a NEW directory')
    if min(args.evo_max_epochs, args.other_max_epochs) < 1:
        p.error('Epoch counts must be >= 1')
    if args.k < 1 or args.cross_chunk_size < 1 or args.query_search_batch_size < 1:
        p.error('Invalid k/chunk size')
    variants = list(VARIANTS) if 'all' in args.variants else list(dict.fromkeys(args.variants))
    lengths = list(dict.fromkeys(args.contig_length))
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA requested but unavailable')
    from src.core.models.dual_cl_model import DualCLModel
    base = Path(args.project) / 'results' / 'genome_disjoint'
    original_root = Path(args.original_data).parent
    for length in lengths:
        args.contig_length = length
        args.original_data = str(original_root / str(length))
        ref = load_reference(args, device)
        for variant in variants:
            args.variant = variant
            args.max_epochs = (args.evo_max_epochs if variant == 'Evo'
                               else args.other_max_epochs)
            out = base / str(length) / variant
            out.mkdir(parents=True, exist_ok=True)
            print(f'\n=== {length} bp | {variant} | max_epochs={args.max_epochs} ===', flush=True)
            seed_all(args.seed)
            config_path = out / 'experiment_config.json'
            config = {'contig_length': length, 'variant': variant, 'k': args.k,
                      'seed': args.seed, 'max_epochs': args.max_epochs,
                      'lr': args.lr, 'weight_decay': args.weight_decay,
                      'temperature': args.temperature, 'lambda_proto': args.lambda_proto,
                      'lambda_cross': args.lambda_cross, 'min_delta': args.min_delta,
                      'cross_chunk_size': args.cross_chunk_size,
                      'cv_protocol': 'shared-reference-graph', 'early_stopping': False}
            if config_path.exists() and not args.overwrite:
                previous = json.loads(config_path.read_text())
                if previous != config:
                    raise ValueError(f'Existing experiment config differs: {config_path}')
            else:
                save_json(config_path, config)
            stages = [('cv', out / 'cv_summary.json'),
                      ('final', out / 'ablation_final.pth'),
                      ('test', out / 'independent_test_metrics.json')]
            for stage, marker in stages:
                if args.mode not in (stage, 'all'):
                    continue
                if marker.exists() and not args.overwrite:
                    print(f'SKIP completed {stage}: {marker}', flush=True)
                    continue
                if stage == 'cv':
                    for fold in range(1, 6):
                        load_fold_indices(args, ref, fold)
                    cv(args, DualCLModel, ref, device, out)
                elif stage == 'final':
                    final_train(args, DualCLModel, ref, device, out)
                else:
                    independent_test(args, DualCLModel, ref, device, out)
                summarize_runs(args.project, lengths, variants, args.experiment_name)
                gc.collect()
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
        del ref
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    summarize_runs(args.project, lengths, variants, args.experiment_name)


if __name__ == '__main__':
    main()
