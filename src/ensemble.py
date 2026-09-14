"""
Track 3: Ensemble predictions from multiple trained models.
Average probabilities from models with different inductive biases.

Usage:
    python src/ensemble.py --virus HIV --gpu 0
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    precision_score, recall_score, confusion_matrix,
)

sys.path.insert(0, os.path.dirname(__file__))
from advanced_model import V2Dataset, collate_fn as eval_collate
from enhanced_model import EnhancedVISModel
from ablation import CombinedModel
from train_v2 import DualBranchFeatureCNN


def load_model(model_class, checkpoint_path, n_features, device, **kwargs):
    """Load a trained model from checkpoint."""
    model = model_class(n_features=n_features, **kwargs).to(device)
    ckpt = torch.load(checkpoint_path, weights_only=True)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return model


def predict(model, loader, device, scaler_mean=None, scaler_std=None):
    """Get predictions from a model."""
    all_probs = []
    with torch.no_grad():
        for batch in loader:
            x, feat, y = batch
            x = x.to(device)
            if feat is not None:
                feat = feat.to(device)
            logits = model(x, feat)
            all_probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(all_probs)


def find_optimal_threshold(probs, labels):
    best_f1, best_t = 0, 0.5
    for t in np.arange(0.05, 0.95, 0.01):
        f = f1_score(labels, (probs >= t).astype(int), zero_division=0)
        if f > best_f1: best_f1, best_t = f, t
    return best_t, best_f1


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--virus', required=True, choices=['HPV', 'HBV', 'HIV', 'HTLV'])
    p.add_argument('--data_dir', default='data/processed')
    p.add_argument('--runs_dir', default='runs')
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--batch_size', type=int, default=256)
    args = p.parse_args()

    device = torch.device(f'cuda:{args.gpu}')
    virus_dir = os.path.join(args.data_dir, args.virus)

    # Load test data
    test_ds = V2Dataset(virus_dir, args.virus, 'test', use_features=True, mode='eval')
    val_ds = V2Dataset(virus_dir, args.virus, 'val', use_features=True, mode='eval')

    # Apply scaler from training
    train_ds = V2Dataset(virus_dir, args.virus, 'train', use_features=True, mode='eval')
    if train_ds.F is not None:
        mean = train_ds.F.mean(axis=0)
        std = train_ds.F.std(axis=0).clip(min=1e-6)
        if test_ds.F is not None:
            test_ds.F = (test_ds.F - mean) / std
        if val_ds.F is not None:
            val_ds.F = (val_ds.F - mean) / std
    del train_ds

    n_feat = test_ds.n_features
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=4, pin_memory=True, collate_fn=eval_collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=4, pin_memory=True, collate_fn=eval_collate)

    test_labels = test_ds.labels.astype(np.float32)
    val_labels = val_ds.labels.astype(np.float32)

    # Define models to ensemble
    models_config = [
        {
            'name': 'Enhanced',
            'class': EnhancedVISModel,
            'path': f'{args.runs_dir}/{args.virus}_v2_enhanced/best_model.pt',
            'kwargs': {'dropout': 0.0},
        },
        {
            'name': 'VariantA',
            'class': CombinedModel,
            'path': f'{args.runs_dir}/{args.virus}_v2_variantA/best_model.pt',
            'kwargs': {'dropout': 0.0},
        },
        {
            'name': 'DualFeat',
            'class': DualBranchFeatureCNN,
            'path': f'{args.runs_dir}/{args.virus}_v2_dual_feat/best_model.pt',
            'kwargs': {'dropout': 0.0},
        },
    ]

    # Get predictions from each model
    print(f"=== {args.virus} Ensemble ===")
    all_test_probs = []
    all_val_probs = []

    for cfg in models_config:
        if not os.path.exists(cfg['path']):
            print(f"  SKIP {cfg['name']}: {cfg['path']} not found")
            continue

        model = load_model(cfg['class'], cfg['path'], n_feat, device, **cfg['kwargs'])
        test_probs = predict(model, test_loader, device)
        val_probs = predict(model, val_loader, device)

        auroc = roc_auc_score(test_labels, test_probs)
        print(f"  {cfg['name']}: test AUROC={auroc:.4f}")

        all_test_probs.append(test_probs)
        all_val_probs.append(val_probs)
        del model
        torch.cuda.empty_cache()

    if len(all_test_probs) < 2:
        print("Not enough models for ensemble")
        return

    # Simple average ensemble
    ens_test = np.mean(all_test_probs, axis=0)
    ens_val = np.mean(all_val_probs, axis=0)

    # Find optimal threshold on val
    opt_thresh, _ = find_optimal_threshold(ens_val, val_labels)

    auroc = roc_auc_score(test_labels, ens_test)
    auprc = average_precision_score(test_labels, ens_test)
    preds = (ens_test >= 0.5).astype(int)
    preds_opt = (ens_test >= opt_thresh).astype(int)
    cm = confusion_matrix(test_labels, preds_opt)

    print(f"\n  Ensemble ({len(all_test_probs)} models):")
    print(f"    Test AUROC: {auroc:.4f}")
    print(f"    Test AUPRC: {auprc:.4f}")
    print(f"    F1 (t=0.50): {f1_score(test_labels, preds):.4f}")
    print(f"    F1 (t={opt_thresh:.2f}): {f1_score(test_labels, preds_opt):.4f}")
    print(f"    CM: TN={cm[0,0]} FP={cm[0,1]} FN={cm[1,0]} TP={cm[1,1]}")

    # Weighted ensemble (optimize weights on val)
    best_w_auroc = auroc
    best_weights = [1.0 / len(all_val_probs)] * len(all_val_probs)

    for _ in range(1000):
        w = np.random.dirichlet(np.ones(len(all_val_probs)))
        ens_val_w = sum(w[i] * all_val_probs[i] for i in range(len(all_val_probs)))
        val_auroc = roc_auc_score(val_labels, ens_val_w)
        if val_auroc > best_w_auroc:
            best_w_auroc = val_auroc
            best_weights = w.tolist()

    ens_test_w = sum(best_weights[i] * all_test_probs[i] for i in range(len(all_test_probs)))
    w_auroc = roc_auc_score(test_labels, ens_test_w)
    w_auprc = average_precision_score(test_labels, ens_test_w)

    print(f"\n  Weighted ensemble (weights={[f'{w:.2f}' for w in best_weights]}):")
    print(f"    Test AUROC: {w_auroc:.4f}")
    print(f"    Test AUPRC: {w_auprc:.4f}")

    # Save
    exp_dir = os.path.join(args.runs_dir, f'{args.virus}_v2_ensemble')
    os.makedirs(exp_dir, exist_ok=True)
    results = {
        'auroc_avg': float(auroc), 'auprc_avg': float(auprc),
        'auroc_weighted': float(w_auroc), 'auprc_weighted': float(w_auprc),
        'weights': best_weights,
        'n_models': len(all_test_probs),
        'models': [cfg['name'] for cfg in models_config if os.path.exists(cfg['path'])],
    }
    with open(os.path.join(exp_dir, 'test_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n  Saved to {exp_dir}/")


if __name__ == '__main__':
    main()
