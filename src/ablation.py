"""
Ablation study: variants of the advanced model to find optimal architecture.

Variants:
  A: Combined (dilated conv + center branch + features) — merge best of both
  B: Wider advanced (2x channels)
  C: No feature gating (simple concat)

Usage:
    python src/ablation.py --virus HIV --variant A --gpu 0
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
    precision_score, recall_score, confusion_matrix,
)

# Reuse dataset from advanced_model
import sys; sys.path.insert(0, os.path.dirname(__file__))
from advanced_model import V2Dataset, collate_fn, get_cosine_warmup_scheduler, find_optimal_threshold


# ---------------------------------------------------------------------------
# Variant A: Combined (dilated + center branch + features)
# ---------------------------------------------------------------------------

class CombinedModel(nn.Module):
    """
    Best of both worlds:
    - Center branch with standard convolutions (captures VIS target-site)
    - Flanking branch with dilated convolutions (captures chromatin context)
    - Feature branch with gating
    - Positional attention on flanking branch
    """
    def __init__(self, n_features=4, dropout=0.3):
        super().__init__()
        self.center_frac = 0.2

        # Center branch: standard conv on ±20% center
        self.c_conv1 = nn.Conv1d(4, 128, kernel_size=11, padding=5)
        self.c_bn1 = nn.BatchNorm1d(128)
        self.c_conv2 = nn.Conv1d(128, 192, kernel_size=7, padding=3)
        self.c_bn2 = nn.BatchNorm1d(192)
        self.c_pool = nn.MaxPool1d(4)
        self.c_pool_final = nn.AdaptiveAvgPool1d(1)

        # Flanking branch: dilated conv on full sequence
        self.f_conv1 = nn.Conv1d(4, 64, kernel_size=8, dilation=1, padding='same')
        self.f_bn1 = nn.BatchNorm1d(64)
        self.f_conv2 = nn.Conv1d(64, 128, kernel_size=8, dilation=4, padding='same')
        self.f_bn2 = nn.BatchNorm1d(128)
        self.f_conv3 = nn.Conv1d(128, 192, kernel_size=8, dilation=16, padding='same')
        self.f_bn3 = nn.BatchNorm1d(192)

        # Positional attention on flanking
        self.f_attn = nn.Sequential(
            nn.Conv1d(192, 48, kernel_size=1), nn.GELU(),
            nn.Conv1d(48, 1, kernel_size=1),
        )

        # Feature branch
        self.use_features = n_features > 0
        if self.use_features:
            self.feat_branch = nn.Sequential(
                nn.Linear(n_features, 64), nn.BatchNorm1d(64), nn.GELU(),
                nn.Linear(64, 32), nn.BatchNorm1d(32), nn.GELU(),
            )
            feat_dim = 32
        else:
            feat_dim = 0

        self.dropout = nn.Dropout(dropout)

        # Fusion: center(192) + flanking(192) + features(32) = 416
        fusion_dim = 192 + 192 + feat_dim
        self.head = nn.Sequential(
            nn.Linear(fusion_dim, 192), nn.BatchNorm1d(192), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(192, 64), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

        self.last_attn_weights = None

    def forward(self, x, features=None):
        seq_len = x.size(2)
        center = seq_len // 2
        hw = int(seq_len * self.center_frac)

        # Center branch
        xc = x[:, :, center-hw:center+hw]
        xc = self.dropout(self.c_pool(F.gelu(self.c_bn1(self.c_conv1(xc)))))
        xc = self.dropout(F.gelu(self.c_bn2(self.c_conv2(xc))))
        xc = self.c_pool_final(xc).squeeze(-1)  # (B, 192)

        # Flanking branch with dilated conv
        xf = self.dropout(F.gelu(self.f_bn1(self.f_conv1(x))))
        xf = self.dropout(F.gelu(self.f_bn2(self.f_conv2(xf))))
        xf = self.dropout(F.gelu(self.f_bn3(self.f_conv3(xf))))  # (B, 192, L)

        # Positional attention
        attn_logits = self.f_attn(xf).squeeze(1)  # (B, L)
        attn_weights = torch.softmax(attn_logits, dim=-1)
        self.last_attn_weights = attn_weights.detach()
        xf = torch.bmm(xf, attn_weights.unsqueeze(-1)).squeeze(-1)  # (B, 192)

        parts = [xc, xf]
        if self.use_features and features is not None:
            parts.append(self.feat_branch(features))

        return self.head(torch.cat(parts, dim=1)).squeeze(-1)


# ---------------------------------------------------------------------------
# Variant B: Wider advanced model (2x channels)
# ---------------------------------------------------------------------------

class WiderAdvancedModel(nn.Module):
    """Advanced model with 2x channel width."""
    def __init__(self, n_features=4, dropout=0.3):
        super().__init__()
        # 2x wider dilated blocks
        self.block1 = nn.Sequential(
            nn.Conv1d(4, 96, kernel_size=8, dilation=1, padding='same'),
            nn.BatchNorm1d(96), nn.GELU(),
            nn.Conv1d(96, 96, kernel_size=8, dilation=4, padding='same'),
            nn.BatchNorm1d(96), nn.GELU(),
        )
        self.block2 = nn.Sequential(
            nn.Conv1d(96, 256, kernel_size=8, dilation=1, padding='same'),
            nn.BatchNorm1d(256), nn.GELU(),
            nn.Conv1d(256, 256, kernel_size=8, dilation=16, padding='same'),
            nn.BatchNorm1d(256), nn.GELU(),
        )
        self.block3 = nn.Sequential(
            nn.Conv1d(256, 384, kernel_size=8, dilation=1, padding='same'),
            nn.BatchNorm1d(384), nn.GELU(),
            nn.Conv1d(384, 384, kernel_size=8, dilation=64, padding='same'),
            nn.BatchNorm1d(384), nn.GELU(),
        )

        # Attention
        self.attn = nn.Sequential(
            nn.Conv1d(384, 64, kernel_size=1), nn.GELU(),
            nn.Conv1d(64, 1, kernel_size=1),
        )

        self.use_features = n_features > 0
        if self.use_features:
            self.feat_branch = nn.Sequential(
                nn.Linear(n_features, 64), nn.BatchNorm1d(64), nn.GELU(),
                nn.Linear(64, 32), nn.BatchNorm1d(32), nn.GELU(),
            )
            feat_dim = 32
        else:
            feat_dim = 0

        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(384 + feat_dim, 192), nn.BatchNorm1d(192), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(192, 1),
        )
        self.last_attn_weights = None

    def forward(self, x, features=None):
        h = self.dropout(self.block1(x))
        h = self.dropout(self.block2(h))
        h = self.dropout(self.block3(h))

        attn = torch.softmax(self.attn(h).squeeze(1), dim=-1)
        self.last_attn_weights = attn.detach()
        h = torch.bmm(h, attn.unsqueeze(-1)).squeeze(-1)

        parts = [h]
        if self.use_features and features is not None:
            parts.append(self.feat_branch(features))

        return self.head(torch.cat(parts, dim=1)).squeeze(-1)


# ---------------------------------------------------------------------------
# Variant C: No feature gating (simple concat like dual_feat)
# ---------------------------------------------------------------------------

class NoGatingModel(nn.Module):
    """Advanced dilated model but features are simply concatenated, no gating."""
    def __init__(self, n_features=4, dropout=0.3):
        super().__init__()
        from advanced_model import MultiScaleDilatedBlock, PositionalAttention

        self.block1 = MultiScaleDilatedBlock(4, 128, dilations=(1, 4, 16))
        self.block2 = MultiScaleDilatedBlock(128, 256, dilations=(1, 4, 16))
        self.block3 = MultiScaleDilatedBlock(256, 256, dilations=(1, 8, 64))
        self.pos_attn = PositionalAttention(256)

        self.use_features = n_features > 0
        if self.use_features:
            self.feat_branch = nn.Sequential(
                nn.Linear(n_features, 64), nn.BatchNorm1d(64), nn.GELU(),
                nn.Linear(64, 32), nn.BatchNorm1d(32), nn.GELU(),
            )
            feat_dim = 32
        else:
            feat_dim = 0

        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(256 + feat_dim, 128), nn.BatchNorm1d(128), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(128, 1),
        )
        self.last_attn_weights = None

    def forward(self, x, features=None):
        h = self.dropout(self.block1(x))
        h = self.dropout(self.block2(h))
        h = self.dropout(self.block3(h))
        seq_emb, attn = self.pos_attn(h)
        self.last_attn_weights = attn.detach()

        parts = [seq_emb]
        if self.use_features and features is not None:
            parts.append(self.feat_branch(features))

        return self.head(torch.cat(parts, dim=1)).squeeze(-1)


VARIANTS = {
    'A': CombinedModel,
    'B': WiderAdvancedModel,
    'C': NoGatingModel,
}


# ---------------------------------------------------------------------------
# Training (same loop as advanced_model.py)
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--virus', required=True, choices=['HPV','HBV','HIV','HTLV'])
    p.add_argument('--variant', required=True, choices=['A','B','C'])
    p.add_argument('--data_dir', default='data/processed')
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--dropout', type=float, default=0.3)
    p.add_argument('--warmup_epochs', type=int, default=3)
    p.add_argument('--label_smoothing', type=float, default=0.05)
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
    exp_name = f'{args.virus}_v2_variant{args.variant}'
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
        ds = V2Dataset(virus_dir, args.virus, split, use_features=True,
                       mode=mode,
                       label_smoothing=args.label_smoothing if split == 'train' else 0)
        n_pos = int(ds.labels.sum())
        print(f"  {split}: {len(ds)} (pos={n_pos})")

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
                drop_last=True, collate_fn=collate_fn)
        else:
            if ds.F is not None and scaler_mean is not None:
                ds.F = (ds.F - scaler_mean) / scaler_std
            loaders[split] = DataLoader(
                ds, batch_size=args.batch_size, shuffle=False,
                num_workers=args.num_workers, pin_memory=True,
                collate_fn=collate_fn)

    # Model
    ModelClass = VARIANTS[args.variant]
    model = ModelClass(n_features=n_feat, dropout=args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Variant {args.variant}: {ModelClass.__name__} ({n_params:,} params)")

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], device=device))
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    spe = len(loaders['train'])
    scheduler = get_cosine_warmup_scheduler(
        optimizer, args.warmup_epochs, args.epochs, spe)

    best_auprc = 0
    print(f"\n{'Ep':>3} {'TrLoss':>8} {'VLoss':>8} {'AUROC':>7} {'AUPRC':>7} {'F1':>7}")
    print('-' * 50)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, nb = 0, 0
        t0 = time.time()
        for X, feat, y in loaders['train']:
            X, y = X.to(device), y.to(device)
            feat = feat.to(device) if feat is not None else None
            optimizer.zero_grad()
            loss = criterion(model(X, feat), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item(); nb += 1

        model.eval()
        probs_l, labels_l = [], []
        vl, vn = 0, 0
        with torch.no_grad():
            for X, feat, y in loaders['val']:
                X, y = X.to(device), y.to(device)
                feat = feat.to(device) if feat is not None else None
                logits = model(X, feat)
                vl += criterion(logits, y).item(); vn += 1
                probs_l.append(torch.sigmoid(logits).cpu())
                labels_l.append(y.cpu())

        probs = torch.cat(probs_l).numpy()
        labels = torch.cat(labels_l).numpy()
        auroc = roc_auc_score(labels, probs)
        auprc = average_precision_score(labels, probs)
        f1 = f1_score(labels, (probs >= 0.5).astype(int))
        elapsed = time.time() - t0

        print(f"{epoch:3d} {total_loss/nb:8.4f} {vl/vn:8.4f} "
              f"{auroc:7.4f} {auprc:7.4f} {f1:7.4f}  ({elapsed:.0f}s)")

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
        for X, feat, y in loaders['test']:
            X = X.to(device)
            feat = feat.to(device) if feat is not None else None
            tp.append(torch.sigmoid(model(X, feat)).cpu())
            tl.append(y)

    tp = torch.cat(tp).numpy()
    tl = torch.cat(tl).numpy()
    auroc = roc_auc_score(tl, tp)
    auprc = average_precision_score(tl, tp)
    preds = (tp >= opt_thresh).astype(int)
    cm = confusion_matrix(tl, preds)

    print(f"\nTest AUROC: {auroc:.4f}  AUPRC: {auprc:.4f}")
    print(f"Test F1 (t={opt_thresh:.2f}): {f1_score(tl, preds):.4f}")
    print(f"CM: TN={cm[0,0]} FP={cm[0,1]} FN={cm[1,0]} TP={cm[1,1]}")

    results = {
        'auroc': float(auroc), 'auprc': float(auprc),
        'f1_optimal': float(f1_score(tl, preds)),
        'best_epoch': int(ckpt['epoch']),
        'variant': args.variant,
        'params': n_params,
    }
    with open(os.path.join(exp_dir, 'test_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Saved to {exp_dir}/")


if __name__ == '__main__':
    main()
