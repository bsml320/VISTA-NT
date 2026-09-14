"""
Track 2: Hyperparameter search for the Enhanced CNN model.
Random search over key hyperparameters with early stopping.

Usage:
    python src/hparam_search.py --virus HPV --n_trials 15 --gpu 0
"""

import argparse
import json
import math
import os
import sys
import time
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, os.path.dirname(__file__))
from enhanced_model import (
    V2ContrastiveDataset, EnhancedVISModel, SupConLoss,
    get_scheduler, train_collate, eval_collate,
)


def sample_hparams():
    """Sample random hyperparameter configuration."""
    return {
        'lr': random.choice([3e-4, 5e-4, 1e-3, 2e-3]),
        'dropout': random.choice([0.2, 0.3, 0.4, 0.5]),
        'con_weight': random.choice([0.01, 0.05, 0.1, 0.2, 0.5]),
        'con_temp': random.choice([0.05, 0.1, 0.2, 0.5]),
        'label_smoothing': random.choice([0, 0.02, 0.05, 0.1]),
        'warmup_epochs': random.choice([2, 3, 5]),
    }


def run_trial(trial_id, hparams, loaders, n_feat, pos_weight, device,
              max_epochs=25):
    """Run a single trial with early stopping."""
    model = EnhancedVISModel(
        n_features=n_feat, dropout=hparams['dropout']).to(device)

    bce = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], device=device))
    con = SupConLoss(temperature=hparams['con_temp'])

    optimizer = AdamW(model.parameters(), lr=hparams['lr'], weight_decay=1e-4)
    spe = len(loaders['train'])
    scheduler = get_scheduler(
        optimizer, hparams['warmup_epochs'], max_epochs, spe)

    best_auprc = 0
    best_epoch = 0
    patience = 5
    no_improve = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for x1, x2, feat, y in loaders['train']:
            x1, x2, feat, y = (x1.to(device), x2.to(device),
                                feat.to(device), y.to(device))
            optimizer.zero_grad()
            emb1 = model.encode(x1, feat)
            emb2 = model.encode(x2, feat)
            logits = model.head(emb1).squeeze(-1)
            bce_loss = bce(logits, y)
            z1 = model.project(emb1)
            z2 = model.project(emb2)
            con_loss = con(z1, z2, (y > 0.5).long())
            loss = bce_loss + hparams['con_weight'] * con_loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()

        # Eval
        model.eval()
        probs_l, labels_l = [], []
        with torch.no_grad():
            for x, feat, y in loaders['val']:
                x, feat = x.to(device), feat.to(device)
                probs_l.append(torch.sigmoid(model(x, feat)).cpu())
                labels_l.append(y)
        probs = torch.cat(probs_l).numpy()
        labels = torch.cat(labels_l).numpy()
        auprc = average_precision_score(labels, probs)
        auroc = roc_auc_score(labels, probs)

        if auprc > best_auprc:
            best_auprc = auprc
            best_auroc = auroc
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            break

    return {'best_auprc': best_auprc, 'best_auroc': best_auroc,
            'best_epoch': best_epoch, 'epochs_run': epoch}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--virus', required=True, choices=['HPV', 'HBV', 'HIV', 'HTLV'])
    p.add_argument('--data_dir', default='data/processed')
    p.add_argument('--n_trials', type=int, default=15)
    p.add_argument('--max_epochs', type=int, default=25)
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--output_dir', default='runs')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(f'cuda:{args.gpu}')
    virus_dir = os.path.join(args.data_dir, args.virus)

    # Load data once
    print(f"Loading {args.virus} v2 data...")
    loaders = {}
    scaler_mean, scaler_std = None, None

    for split in ['train', 'val']:
        mode = 'train' if split == 'train' else 'eval'
        ds = V2ContrastiveDataset(
            virus_dir, args.virus, split, use_features=True,
            mode=mode, label_smoothing=0.05)
        print(f"  {split}: {len(ds)}")

        if split == 'train':
            pos_weight = ds.pos_weight
            n_feat = ds.n_features
            if ds.F is not None:
                scaler_mean = ds.F.mean(axis=0)
                scaler_std = ds.F.std(axis=0).clip(min=1e-6)
                ds.F = (ds.F - scaler_mean) / scaler_std
            loaders[split] = DataLoader(
                ds, batch_size=args.batch_size, shuffle=True,
                num_workers=args.num_workers, pin_memory=True,
                drop_last=True, collate_fn=train_collate)
        else:
            if ds.F is not None and scaler_mean is not None:
                ds.F = (ds.F - scaler_mean) / scaler_std
            loaders[split] = DataLoader(
                ds, batch_size=args.batch_size, shuffle=False,
                num_workers=args.num_workers, pin_memory=True,
                collate_fn=eval_collate)

    # Run trials
    print(f"\nRunning {args.n_trials} trials (max {args.max_epochs} epochs each)...")
    print(f"{'#':>3} {'LR':>8} {'Drop':>5} {'ConW':>6} {'Temp':>5} {'LS':>5} "
          f"{'AUROC':>7} {'AUPRC':>7} {'Ep':>3}")
    print('-' * 60)

    results = []
    for trial in range(args.n_trials):
        hp = sample_hparams()
        t0 = time.time()
        r = run_trial(trial, hp, loaders, n_feat, pos_weight, device,
                      args.max_epochs)
        elapsed = time.time() - t0

        print(f"{trial+1:3d} {hp['lr']:8.1e} {hp['dropout']:5.2f} "
              f"{hp['con_weight']:6.3f} {hp['con_temp']:5.2f} "
              f"{hp['label_smoothing']:5.2f} "
              f"{r['best_auroc']:7.4f} {r['best_auprc']:7.4f} "
              f"{r['best_epoch']:3d}  ({elapsed:.0f}s)")

        results.append({**hp, **r})

    # Sort by AUPRC
    results.sort(key=lambda x: x['best_auprc'], reverse=True)

    print(f"\n=== Top 5 Configurations ===")
    for i, r in enumerate(results[:5]):
        print(f"  {i+1}. AUROC={r['best_auroc']:.4f} AUPRC={r['best_auprc']:.4f} "
              f"lr={r['lr']:.0e} drop={r['dropout']:.1f} "
              f"con_w={r['con_weight']:.2f} temp={r['con_temp']:.2f} "
              f"ls={r['label_smoothing']:.2f} ep={r['best_epoch']}")

    # Save
    exp_dir = os.path.join(args.output_dir, f'{args.virus}_v2_hpsearch')
    os.makedirs(exp_dir, exist_ok=True)
    with open(os.path.join(exp_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {exp_dir}/")


if __name__ == '__main__':
    main()
