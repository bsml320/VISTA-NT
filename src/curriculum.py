"""
Track 4: Curriculum learning + asymmetric loss for Enhanced CNN.
- Phase 1 (epochs 1-15): standard training
- Phase 2 (epochs 16-30): upweight hard examples (confidence 0.3-0.7)
- Asymmetric BCE: FN weight > FP weight

Usage:
    python src/curriculum.py --virus HPV --gpu 0
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    confusion_matrix,
)

import sys; sys.path.insert(0, os.path.dirname(__file__))
from enhanced_model import (
    V2ContrastiveDataset, EnhancedVISModel, SupConLoss,
    get_scheduler, find_optimal_threshold, train_collate, eval_collate,
)


class AsymmetricBCE(nn.Module):
    """BCE with different weights for false positives vs false negatives."""
    def __init__(self, fn_weight=2.0, fp_weight=1.0, pos_weight=None):
        super().__init__()
        self.fn_weight = fn_weight
        self.fp_weight = fp_weight
        self.pos_weight = pos_weight

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, reduction='none',
            pos_weight=self.pos_weight)
        # FN: target=1, pred<0.5 → weight more
        # FP: target=0, pred>0.5 → weight less
        probs = torch.sigmoid(logits)
        is_fn = (targets > 0.5) & (probs < 0.5)
        is_fp = (targets < 0.5) & (probs > 0.5)
        weights = torch.ones_like(bce)
        weights[is_fn] = self.fn_weight
        weights[is_fp] = self.fp_weight
        return (weights * bce).mean()


class HardExampleMiner(nn.Module):
    """Upweight samples with prediction confidence near 0.5 (hard examples)."""
    def __init__(self, easy_weight=0.5, hard_weight=2.0, boundary=0.3):
        super().__init__()
        self.easy_weight = easy_weight
        self.hard_weight = hard_weight
        self.boundary = boundary

    def get_weights(self, logits):
        probs = torch.sigmoid(logits).detach()
        confidence = (probs - 0.5).abs()  # 0=uncertain, 0.5=confident
        # Hard examples: confidence < boundary
        weights = torch.where(
            confidence < self.boundary,
            torch.tensor(self.hard_weight, device=logits.device),
            torch.tensor(self.easy_weight, device=logits.device))
        return weights


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--virus', required=True, choices=['HPV', 'HBV', 'HIV', 'HTLV'])
    p.add_argument('--data_dir', default='data/processed')
    p.add_argument('--epochs', type=int, default=35)
    p.add_argument('--curriculum_start', type=int, default=15,
                   help='Epoch to start hard example mining')
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--lr', type=float, default=2e-3)
    p.add_argument('--dropout', type=float, default=0.4)
    p.add_argument('--con_weight', type=float, default=0.1)
    p.add_argument('--con_temp', type=float, default=0.1)
    p.add_argument('--label_smoothing', type=float, default=0.02)
    p.add_argument('--fn_weight', type=float, default=2.0)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--output_dir', default='runs')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device(f'cuda:{args.gpu}')
    virus_dir = os.path.join(args.data_dir, args.virus)
    exp_name = f'{args.virus}_v2_curriculum'
    exp_dir = os.path.join(args.output_dir, exp_name)
    os.makedirs(exp_dir, exist_ok=True)

    with open(os.path.join(exp_dir, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    # Data
    print(f"Loading {args.virus} v2 data...")
    loaders = {}
    scaler_mean, scaler_std = None, None

    for split in ['train', 'val', 'test']:
        mode = 'train' if split == 'train' else 'eval'
        ds = V2ContrastiveDataset(
            virus_dir, args.virus, split, use_features=True, mode=mode,
            label_smoothing=args.label_smoothing if split == 'train' else 0)
        print(f"  {split}: {len(ds)} (pos={int(ds.labels.sum())})")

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

    # Model
    model = EnhancedVISModel(n_features=n_feat, dropout=args.dropout).to(device)
    print(f"Model: {sum(p.numel() for p in model.parameters()):,} params")

    # Loss components
    pw = torch.tensor([pos_weight], device=device)
    standard_bce = nn.BCEWithLogitsLoss(pos_weight=pw)
    asymmetric_bce = AsymmetricBCE(fn_weight=args.fn_weight, pos_weight=pw)
    con_criterion = SupConLoss(temperature=args.con_temp)
    hard_miner = HardExampleMiner()

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    spe = len(loaders['train'])
    scheduler = get_scheduler(optimizer, 3, args.epochs, spe)

    best_auprc = 0
    print(f"\nTraining: {args.epochs} epochs (curriculum starts at {args.curriculum_start})")
    print(f"{'Ep':>3} {'Phase':>8} {'BCE':>7} {'Con':>7} {'AUROC':>7} {'AUPRC':>7}")
    print('-' * 50)

    for epoch in range(1, args.epochs + 1):
        model.train()
        use_curriculum = epoch >= args.curriculum_start
        phase = 'HARD' if use_curriculum else 'standard'
        bce_sum, con_sum, nb = 0, 0, 0
        t0 = time.time()

        for x1, x2, feat, y in loaders['train']:
            x1, x2, feat, y = (x1.to(device), x2.to(device),
                                feat.to(device), y.to(device))
            optimizer.zero_grad()

            emb1 = model.encode(x1, feat)
            emb2 = model.encode(x2, feat)
            logits = model.head(emb1).squeeze(-1)

            # Phase-dependent loss
            if use_curriculum:
                bce_loss = asymmetric_bce(logits, y)
                # Upweight hard examples
                hw = hard_miner.get_weights(logits)
                bce_loss = (hw * F.binary_cross_entropy_with_logits(
                    logits, y, reduction='none', pos_weight=pw)).mean()
            else:
                bce_loss = standard_bce(logits, y)

            # Contrastive
            z1 = model.project(emb1)
            z2 = model.project(emb2)
            con_loss = con_criterion(z1, z2, (y > 0.5).long())

            loss = bce_loss + args.con_weight * con_loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()

            bce_sum += bce_loss.item()
            con_sum += con_loss.item()
            nb += 1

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
        auroc = roc_auc_score(labels, probs)
        auprc = average_precision_score(labels, probs)
        elapsed = time.time() - t0

        print(f"{epoch:3d} {phase:>8} {bce_sum/nb:7.4f} {con_sum/nb:7.4f} "
              f"{auroc:7.4f} {auprc:7.4f}  ({elapsed:.0f}s)")

        if auprc > best_auprc:
            best_auprc = auprc
            torch.save({
                'epoch': epoch, 'model_state_dict': model.state_dict(),
                'val_auprc': float(auprc), 'val_auroc': float(auroc),
            }, os.path.join(exp_dir, 'best_model.pt'))

    # Test
    print(f"\n{'='*50}")
    ckpt = torch.load(os.path.join(exp_dir, 'best_model.pt'), weights_only=True)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f"Best: epoch {ckpt['epoch']} (val AUPRC={ckpt['val_auprc']:.4f})")

    opt_thresh, _ = find_optimal_threshold(probs, labels)

    model.eval()
    tp, tl = [], []
    with torch.no_grad():
        for x, feat, y in loaders['test']:
            x, feat = x.to(device), feat.to(device)
            tp.append(torch.sigmoid(model(x, feat)).cpu())
            tl.append(y)
    tp = torch.cat(tp).numpy()
    tl = torch.cat(tl).numpy()

    auroc = roc_auc_score(tl, tp)
    auprc = average_precision_score(tl, tp)
    cm = confusion_matrix(tl, (tp >= opt_thresh).astype(int))

    print(f"\nTest AUROC: {auroc:.4f}  AUPRC: {auprc:.4f}")
    print(f"F1 (t={opt_thresh:.2f}): {f1_score(tl, (tp >= opt_thresh).astype(int)):.4f}")
    print(f"CM: TN={cm[0,0]} FP={cm[0,1]} FN={cm[1,0]} TP={cm[1,1]}")

    results = {
        'auroc': float(auroc), 'auprc': float(auprc),
        'best_epoch': int(ckpt['epoch']),
    }
    with open(os.path.join(exp_dir, 'test_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Saved to {exp_dir}/")


if __name__ == '__main__':
    main()
