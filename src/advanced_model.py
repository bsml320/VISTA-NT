"""
Advanced VIS prediction model for v2 data.
Designed for both strong performance AND biological interpretability.

Architecture: Multi-scale Dilated CNN + Feature-Gated Attention + Interpretable Head

Key innovations over baseline:
1. Multi-scale dilated convolutions (8bp → 512bp receptive field without downsampling)
2. Positional attention: learns which sequence regions matter (interpretable)
3. Feature-gated modulation: genomic features modulate sequence representation
4. Interpretable outputs: attention weights + feature importances extractable

Usage:
    python src/advanced_model.py --virus HIV --gpu 0
    python src/advanced_model.py --virus HPV --gpu 1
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
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    precision_score, recall_score, confusion_matrix,
)


# ---------------------------------------------------------------------------
# Dataset (same as train_v2.py)
# ---------------------------------------------------------------------------

class V2Dataset(Dataset):
    def __init__(self, data_dir, virus, split, use_features=True,
                 mode='train', label_smoothing=0.0):
        X = np.load(os.path.join(data_dir, f'{virus}_{split}_X.npy'))
        y = np.load(os.path.join(data_dir, f'{virus}_{split}_y.npy'))
        self.X = X.astype(np.float32)
        self.y = y.astype(np.float32)
        self.mode = mode
        self.label_smoothing = label_smoothing
        self.F = None
        if use_features:
            fp = os.path.join(data_dir, f'{virus}_{split}_features_selected.npy')
            if os.path.exists(fp):
                self.F = np.nan_to_num(np.load(fp).astype(np.float32), nan=0.0)
        self.labels = y.astype(np.int64)

    def __len__(self):
        return len(self.y)

    def _rc(self, x):
        return x[::-1, [3,2,1,0]].copy()

    def __getitem__(self, idx):
        x = self.X[idx]
        y = self.y[idx]
        if self.label_smoothing > 0 and self.mode == 'train':
            y = y * (1 - self.label_smoothing) + 0.5 * self.label_smoothing
        if self.mode == 'train' and np.random.random() < 0.5:
            x = self._rc(x)
        x = x.transpose(1, 0)
        if self.F is not None:
            return torch.from_numpy(x), torch.from_numpy(self.F[idx]), torch.tensor(y)
        return torch.from_numpy(x), torch.tensor(y)

    @property
    def n_features(self):
        return self.F.shape[1] if self.F is not None else 0

    @property
    def pos_weight(self):
        return (len(self.labels) - self.labels.sum()) / max(self.labels.sum(), 1)


# ---------------------------------------------------------------------------
# Advanced Model
# ---------------------------------------------------------------------------

class MultiScaleDilatedBlock(nn.Module):
    """Parallel dilated convolutions at multiple scales."""
    def __init__(self, in_ch, out_ch, dilations=(1, 4, 16)):
        super().__init__()
        per_d = out_ch // len(dilations)
        remainder = out_ch - per_d * len(dilations)
        self.convs = nn.ModuleList()
        for i, d in enumerate(dilations):
            c = per_d + (remainder if i == 0 else 0)
            self.convs.append(nn.Sequential(
                nn.Conv1d(in_ch, c, kernel_size=8, dilation=d, padding='same'),
                nn.BatchNorm1d(c),
                nn.GELU(),
            ))

    def forward(self, x):
        return torch.cat([conv(x) for conv in self.convs], dim=1)


class PositionalAttention(nn.Module):
    """
    Learns position-wise attention weights over the sequence.
    Output: weighted sum of features + attention map (for interpretability).
    """
    def __init__(self, channels):
        super().__init__()
        self.query = nn.Sequential(
            nn.Conv1d(channels, channels // 4, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(channels // 4, 1, kernel_size=1),
        )

    def forward(self, x):
        """x: (B, C, L) → attended: (B, C), attn_weights: (B, L)"""
        attn_logits = self.query(x).squeeze(1)  # (B, L)
        attn_weights = torch.softmax(attn_logits, dim=-1)  # (B, L)
        attended = torch.bmm(x, attn_weights.unsqueeze(-1)).squeeze(-1)  # (B, C)
        return attended, attn_weights


class FeatureGating(nn.Module):
    """
    Genomic features modulate the sequence representation via gating.
    This allows features to up/down-weight specific sequence channels.
    """
    def __init__(self, seq_dim, feat_dim):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(feat_dim, seq_dim),
            nn.Sigmoid(),
        )

    def forward(self, seq_emb, feat):
        """
        seq_emb: (B, seq_dim)
        feat: (B, feat_dim)
        Returns: gated seq_emb (B, seq_dim)
        """
        g = self.gate(feat)  # (B, seq_dim)
        return seq_emb * g


class AdvancedVISModel(nn.Module):
    """
    Multi-scale dilated CNN with positional attention and feature gating.

    Interpretable outputs:
    - self.last_attn_weights: (B, L) position attention for each sample
    - self.last_gate_values: (B, seq_dim) feature gating values

    Architecture:
        Input (4, 1000) → MultiScaleDilated ×3 → PositionalAttention
        → FeatureGating (modulated by genomic features) → Classification head
    """
    def __init__(self, n_features=4, dropout=0.3):
        super().__init__()

        # Multi-scale dilated convolution stack
        # Block 1: sees 8, 32, 128 bp simultaneously
        self.block1 = MultiScaleDilatedBlock(4, 128, dilations=(1, 4, 16))
        self.drop1 = nn.Dropout(dropout)

        # Block 2: sees 8, 32, 128 bp on top of block1 features
        self.block2 = MultiScaleDilatedBlock(128, 256, dilations=(1, 4, 16))
        self.drop2 = nn.Dropout(dropout)

        # Block 3: deepest features
        self.block3 = MultiScaleDilatedBlock(256, 256, dilations=(1, 8, 64))
        self.drop3 = nn.Dropout(dropout)

        # Positional attention (interpretable)
        self.pos_attn = PositionalAttention(256)

        # Feature gating
        self.use_features = n_features > 0
        if self.use_features:
            self.feat_encoder = nn.Sequential(
                nn.Linear(n_features, 64), nn.BatchNorm1d(64), nn.GELU(),
                nn.Linear(64, 32), nn.BatchNorm1d(32), nn.GELU(),
            )
            self.feature_gate = FeatureGating(256, 32)
            head_in = 256 + 32  # gated seq + feat embedding
        else:
            head_in = 256

        # Classification head
        self.head = nn.Sequential(
            nn.Linear(head_in, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

        # For interpretability
        self.last_attn_weights = None
        self.last_gate_values = None

    def forward(self, x, features=None):
        """
        x: (B, 4, 1000)
        features: (B, K) optional genomic features
        """
        # Multi-scale dilated convolutions (preserve sequence length)
        h = self.drop1(self.block1(x))    # (B, 128, 1000)
        h = self.drop2(self.block2(h))    # (B, 256, 1000)
        h = self.drop3(self.block3(h))    # (B, 256, 1000)

        # Positional attention → (B, 256) + attention map
        seq_emb, attn_weights = self.pos_attn(h)
        self.last_attn_weights = attn_weights.detach()

        parts = []
        if self.use_features and features is not None:
            feat_emb = self.feat_encoder(features)  # (B, 32)
            gated_seq = self.feature_gate(seq_emb, feat_emb)
            self.last_gate_values = self.feature_gate.gate(feat_emb).detach()
            parts = [gated_seq, feat_emb]
        else:
            parts = [seq_emb]

        combined = torch.cat(parts, dim=1)
        return self.head(combined).squeeze(-1)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def get_cosine_warmup_scheduler(optimizer, warmup_epochs, total_epochs, spe):
    ws = warmup_epochs * spe
    ts = total_epochs * spe
    def lr_lambda(step):
        if step < ws: return step / max(ws, 1)
        return 0.5 * (1 + math.cos(math.pi * (step - ws) / max(ts - ws, 1)))
    return LambdaLR(optimizer, lr_lambda)


def collate_fn(batch):
    if len(batch[0]) == 3:
        return (torch.stack([b[0] for b in batch]),
                torch.stack([b[1] for b in batch]),
                torch.stack([b[2] for b in batch]))
    return (torch.stack([b[0] for b in batch]),
            None,
            torch.stack([b[1] for b in batch]))


def find_optimal_threshold(probs, labels):
    best_f1, best_t = 0, 0.5
    for t in np.arange(0.05, 0.95, 0.01):
        f = f1_score(labels, (probs >= t).astype(int), zero_division=0)
        if f > best_f1: best_f1, best_t = f, t
    return best_t, best_f1


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--virus', required=True, choices=['HPV','HBV','HIV','HTLV'])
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
    exp_name = f'{args.virus}_v2_advanced'
    exp_dir = os.path.join(args.output_dir, exp_name)
    os.makedirs(exp_dir, exist_ok=True)

    with open(os.path.join(exp_dir, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    # Data
    print(f"Loading v2 data for {args.virus}...")
    loaders = {}
    scaler_mean, scaler_std = None, None

    for split in ['train', 'val', 'test']:
        mode = 'train' if split == 'train' else 'eval'
        ds = V2Dataset(virus_dir, args.virus, split, use_features=True,
                       mode=mode,
                       label_smoothing=args.label_smoothing if split == 'train' else 0)
        n_pos = int(ds.labels.sum())
        print(f"  {split}: {len(ds)} (pos={n_pos}, neg={len(ds)-n_pos})")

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
    model = AdvancedVISModel(n_features=n_feat, dropout=args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: AdvancedVISModel ({n_params:,} params, {n_feat} features)")

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], device=device))
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    spe = len(loaders['train'])
    scheduler = get_cosine_warmup_scheduler(
        optimizer, args.warmup_epochs, args.epochs, spe)

    best_auprc = 0
    history = []
    print(f"\nTraining for {args.epochs} epochs...")
    print(f"{'Ep':>3} {'TrLoss':>8} {'VLoss':>8} {'AUROC':>7} {'AUPRC':>7} {'F1':>7} {'LR':>9}")
    print('-' * 60)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, n_batches = 0, 0
        t0 = time.time()

        for X, feat, y in loaders['train']:
            X, y = X.to(device), y.to(device)
            feat = feat.to(device) if feat is not None else None
            optimizer.zero_grad()
            logits = model(X, feat)
            loss = criterion(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
            n_batches += 1
        train_loss = total_loss / n_batches

        # Eval
        model.eval()
        all_probs, all_labels = [], []
        val_loss, val_n = 0, 0
        with torch.no_grad():
            for X, feat, y in loaders['val']:
                X, y = X.to(device), y.to(device)
                feat = feat.to(device) if feat is not None else None
                logits = model(X, feat)
                val_loss += criterion(logits, y).item()
                val_n += 1
                all_probs.append(torch.sigmoid(logits).cpu())
                all_labels.append(y.cpu())

        probs = torch.cat(all_probs).numpy()
        labels = torch.cat(all_labels).numpy()
        auroc = roc_auc_score(labels, probs)
        auprc = average_precision_score(labels, probs)
        f1 = f1_score(labels, (probs >= 0.5).astype(int))
        lr = optimizer.param_groups[0]['lr']
        elapsed = time.time() - t0

        print(f"{epoch:3d} {train_loss:8.4f} {val_loss/val_n:8.4f} "
              f"{auroc:7.4f} {auprc:7.4f} {f1:7.4f} {lr:9.2e} ({elapsed:.0f}s)")

        history.append({
            'epoch': epoch, 'train_loss': train_loss,
            'val_auroc': float(auroc), 'val_auprc': float(auprc),
        })

        if auprc > best_auprc:
            best_auprc = auprc
            torch.save({
                'epoch': epoch, 'model_state_dict': model.state_dict(),
                'val_auprc': float(auprc), 'val_auroc': float(auroc),
            }, os.path.join(exp_dir, 'best_model.pt'))

    with open(os.path.join(exp_dir, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    # Test
    print(f"\n{'='*60}")
    ckpt = torch.load(os.path.join(exp_dir, 'best_model.pt'), weights_only=True)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f"Best: epoch {ckpt['epoch']} (val AUPRC={ckpt['val_auprc']:.4f})")

    opt_thresh, _ = find_optimal_threshold(probs, labels)

    model.eval()
    test_probs, test_labels = [], []
    all_attn = []
    with torch.no_grad():
        for X, feat, y in loaders['test']:
            X = X.to(device)
            feat = feat.to(device) if feat is not None else None
            logits = model(X, feat)
            test_probs.append(torch.sigmoid(logits).cpu())
            test_labels.append(y)
            all_attn.append(model.last_attn_weights.cpu())

    test_probs = torch.cat(test_probs).numpy()
    test_labels = torch.cat(test_labels).numpy()
    all_attn = torch.cat(all_attn).numpy()

    auroc = roc_auc_score(test_labels, test_probs)
    auprc = average_precision_score(test_labels, test_probs)
    preds_opt = (test_probs >= opt_thresh).astype(int)
    cm = confusion_matrix(test_labels, preds_opt)

    print(f"\nTest Results (threshold=0.50):")
    print(f"  AUROC:     {auroc:.4f}")
    print(f"  AUPRC:     {auprc:.4f}")
    print(f"  F1:        {f1_score(test_labels, (test_probs >= 0.5).astype(int)):.4f}")

    print(f"\nTest Results (threshold={opt_thresh:.2f}):")
    print(f"  F1:        {f1_score(test_labels, preds_opt):.4f}")
    print(f"  Precision: {precision_score(test_labels, preds_opt, zero_division=0):.4f}")
    print(f"  Recall:    {recall_score(test_labels, preds_opt, zero_division=0):.4f}")
    print(f"  CM: TN={cm[0,0]} FP={cm[0,1]} FN={cm[1,0]} TP={cm[1,1]}")

    # Attention analysis
    pos_attn = all_attn[test_labels == 1].mean(axis=0)
    neg_attn = all_attn[test_labels == 0].mean(axis=0)
    diff_attn = pos_attn - neg_attn

    center = len(diff_attn) // 2
    print(f"\nAttention analysis (1000 positions):")
    print(f"  Center (VIS ±50bp) avg attention diff: {diff_attn[center-50:center+50].mean():.6f}")
    print(f"  Flanking avg attention diff:           {np.concatenate([diff_attn[:200], diff_attn[800:]]).mean():.6f}")
    peak_pos = np.argmax(np.abs(diff_attn))
    print(f"  Strongest diff at position {peak_pos}: {diff_attn[peak_pos]:+.6f}")

    results = {
        'auroc': float(auroc), 'auprc': float(auprc),
        'f1_default': float(f1_score(test_labels, (test_probs >= 0.5).astype(int))),
        'f1_optimal': float(f1_score(test_labels, preds_opt)),
        'optimal_threshold': float(opt_thresh),
        'best_epoch': int(ckpt['epoch']),
    }
    with open(os.path.join(exp_dir, 'test_results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    # Save attention maps for downstream analysis
    np.save(os.path.join(exp_dir, 'test_attn_pos.npy'), all_attn[test_labels == 1])
    np.save(os.path.join(exp_dir, 'test_attn_neg.npy'), all_attn[test_labels == 0])

    print(f"\nSaved to {exp_dir}/ (including attention maps)")


if __name__ == '__main__':
    main()
