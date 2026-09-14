"""
Enhanced training on v2 preprocessed data.
Combines our best architectural findings with v2's improved data pipeline:
- Hard negatives from open chromatin
- 4 selected discriminatory features (cpg_obs_exp, dnase_frac, atac_frac, tss_dist_log)
- Dual-branch CNN (center + flanking) + feature MLP fusion
- RC augmentation + label smoothing + warmup scheduler

Usage:
    python src/train_v2.py --virus HIV --model dual_feat --gpu 0
    python src/train_v2.py --virus HPV --model dual_feat --gpu 1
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
# Dataset for v2 numpy data
# ---------------------------------------------------------------------------

class V2Dataset(Dataset):
    """Load v2 preprocessed numpy arrays with RC augmentation."""

    def __init__(self, data_dir, virus, split, use_features=True,
                 mode='train', label_smoothing=0.0):
        X = np.load(os.path.join(data_dir, f'{virus}_{split}_X.npy'))
        y = np.load(os.path.join(data_dir, f'{virus}_{split}_y.npy'))

        # (N, 1000, 4) uint8 → keep as-is, transpose in __getitem__
        self.X = X.astype(np.float32)
        self.y = y.astype(np.float32)
        self.mode = mode
        self.label_smoothing = label_smoothing

        self.F = None
        if use_features:
            feat_path = os.path.join(data_dir, f'{virus}_{split}_features_selected.npy')
            if os.path.exists(feat_path):
                self.F = np.nan_to_num(
                    np.load(feat_path).astype(np.float32), nan=0.0)

        self.labels = y.astype(np.int64)

    def __len__(self):
        return len(self.y)

    def _rc_augment(self, x):
        """Reverse complement: swap A↔T, C↔G and reverse."""
        # x: (1000, 4) with channels [A, C, G, T]
        complement = x[:, [3, 2, 1, 0]]  # swap A↔T, C↔G
        return complement[::-1].copy()  # reverse

    def __getitem__(self, idx):
        x = self.X[idx]  # (1000, 4)
        y = self.y[idx]

        # Label smoothing
        if self.label_smoothing > 0 and self.mode == 'train':
            y = y * (1 - self.label_smoothing) + 0.5 * self.label_smoothing

        # RC augmentation during training
        if self.mode == 'train' and np.random.random() < 0.5:
            x = self._rc_augment(x)

        # Transpose to (4, 1000) for Conv1d
        x = x.transpose(1, 0)

        if self.F is not None:
            f = self.F[idx]
            return torch.from_numpy(x), torch.from_numpy(f), torch.tensor(y)
        return torch.from_numpy(x), torch.tensor(y)

    @property
    def n_features(self):
        return self.F.shape[1] if self.F is not None else 0

    @property
    def pos_weight(self):
        n_pos = self.labels.sum()
        n_neg = len(self.labels) - n_pos
        return n_neg / max(n_pos, 1)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class DualBranchFeatureCNN(nn.Module):
    """
    Our best architecture enhanced with feature fusion:
    - Center branch: ±20% around VIS center (integrase target preference)
    - Flanking branch: full 1000bp (chromatin context)
    - Feature branch: MLP on 4 discriminatory genomic features
    - Dilated convolutions for multi-scale context
    """

    def __init__(self, n_features=4, dropout=0.3):
        super().__init__()
        self.center_frac = 0.2  # ±20% = 400bp center window

        # Center branch (target-site preference)
        self.c_conv1 = nn.Conv1d(4, 128, kernel_size=11, padding=5)
        self.c_bn1 = nn.BatchNorm1d(128)
        self.c_conv2 = nn.Conv1d(128, 256, kernel_size=7, padding=3)
        self.c_bn2 = nn.BatchNorm1d(256)

        # Flanking branch with dilated convolutions (multi-scale context)
        self.f_conv1 = nn.Conv1d(4, 64, kernel_size=8, padding='same')
        self.f_bn1 = nn.BatchNorm1d(64)
        self.f_conv2 = nn.Conv1d(64, 128, kernel_size=8, padding='same', dilation=4)
        self.f_bn2 = nn.BatchNorm1d(128)
        self.f_conv3 = nn.Conv1d(128, 256, kernel_size=8, padding='same', dilation=16)
        self.f_bn3 = nn.BatchNorm1d(256)

        # Feature branch (genomic features MLP)
        self.use_features = n_features > 0
        if self.use_features:
            self.feat_branch = nn.Sequential(
                nn.Linear(n_features, 64), nn.BatchNorm1d(64), nn.ReLU(),
                nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(),
            )
            feat_dim = 32
        else:
            feat_dim = 0

        self.pool4 = nn.MaxPool1d(4)
        self.pool_final = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)

        # Fusion: center(256) + flanking(256) + features(32) = 544
        fusion_dim = 256 + 256 + feat_dim
        self.head = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x, features=None):
        """
        x: (B, 4, 1000) one-hot sequence
        features: (B, K) genomic features (optional)
        """
        seq_len = x.size(2)
        center = seq_len // 2
        half_win = int(seq_len * self.center_frac)

        # Center branch
        xc = x[:, :, center - half_win:center + half_win]
        xc = self.dropout(self.pool4(F.relu(self.c_bn1(self.c_conv1(xc)))))
        xc = self.dropout(F.relu(self.c_bn2(self.c_conv2(xc))))
        xc = self.pool_final(xc).squeeze(-1)  # (B, 256)

        # Flanking branch (dilated — no pooling between layers)
        xf = self.dropout(F.relu(self.f_bn1(self.f_conv1(x))))
        xf = self.dropout(F.relu(self.f_bn2(self.f_conv2(xf))))
        xf = self.dropout(F.relu(self.f_bn3(self.f_conv3(xf))))
        xf = self.pool_final(xf).squeeze(-1)  # (B, 256)

        # Feature branch
        parts = [xc, xf]
        if self.use_features and features is not None:
            xfeat = self.feat_branch(features)  # (B, 32)
            parts.append(xfeat)

        return self.head(torch.cat(parts, dim=1)).squeeze(-1)


class SeqOnlyCNN(nn.Module):
    """Baseline CNN without features (for ablation)."""

    def __init__(self, dropout=0.3, **kwargs):
        super().__init__()
        self.conv1 = nn.Conv1d(4, 128, kernel_size=19, padding=9)
        self.bn1 = nn.BatchNorm1d(128)
        self.conv2 = nn.Conv1d(128, 256, kernel_size=11, padding=5)
        self.bn2 = nn.BatchNorm1d(256)
        self.conv3 = nn.Conv1d(256, 256, kernel_size=7, padding=3)
        self.bn3 = nn.BatchNorm1d(256)
        self.pool4 = nn.MaxPool1d(4)
        self.pool_final = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, x, features=None):
        x = self.dropout(self.pool4(F.relu(self.bn1(self.conv1(x)))))
        x = self.dropout(self.pool4(F.relu(self.bn2(self.conv2(x)))))
        x = self.dropout(F.relu(self.bn3(self.conv3(x))))
        x = self.pool_final(x).squeeze(-1)
        return self.head(x).squeeze(-1)


# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------

def get_cosine_warmup_scheduler(optimizer, warmup_epochs, total_epochs, spe):
    ws = warmup_epochs * spe
    ts = total_epochs * spe
    def lr_lambda(step):
        if step < ws: return step / max(ws, 1)
        return 0.5 * (1 + math.cos(math.pi * (step - ws) / max(ts - ws, 1)))
    return LambdaLR(optimizer, lr_lambda)


def make_weighted_sampler(labels):
    n_pos = labels.sum()
    n_neg = len(labels) - n_pos
    weights = np.where(labels == 1, 1.0/max(n_pos,1), 1.0/max(n_neg,1))
    return WeightedRandomSampler(
        torch.from_numpy(weights).double(), len(labels), replacement=True)


def find_optimal_threshold(probs, labels):
    best_f1, best_t = 0, 0.5
    for t in np.arange(0.05, 0.95, 0.01):
        f = f1_score(labels, (probs >= t).astype(int), zero_division=0)
        if f > best_f1: best_f1, best_t = f, t
    return best_t, best_f1


def collate_fn(batch):
    if len(batch[0]) == 3:
        X = torch.stack([b[0] for b in batch])
        F = torch.stack([b[1] for b in batch])
        y = torch.stack([b[2] for b in batch])
        return X, F, y
    else:
        X = torch.stack([b[0] for b in batch])
        y = torch.stack([b[1] for b in batch])
        return X, None, y


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--virus', required=True, choices=['HPV','HBV','HIV','HTLV'])
    p.add_argument('--data_dir', default='data/processed')
    p.add_argument('--model', default='dual_feat', choices=['dual_feat', 'seq_only'])
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--dropout', type=float, default=0.3)
    p.add_argument('--warmup_epochs', type=int, default=3)
    p.add_argument('--label_smoothing', type=float, default=0.05)
    p.add_argument('--use_sampler', action='store_true')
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
    exp_name = f'{args.virus}_v2_{args.model}'
    exp_dir = os.path.join(args.output_dir, exp_name)
    os.makedirs(exp_dir, exist_ok=True)

    with open(os.path.join(exp_dir, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    use_features = args.model == 'dual_feat'

    # Data
    print(f"Loading v2 data for {args.virus}...")
    loaders = {}
    scaler_mean, scaler_std = None, None

    for split in ['train', 'val', 'test']:
        mode = 'train' if split == 'train' else 'eval'
        ds = V2Dataset(virus_dir, args.virus, split,
                       use_features=use_features, mode=mode,
                       label_smoothing=args.label_smoothing if split == 'train' else 0)
        n_pos = int(ds.labels.sum())
        print(f"  {split}: {len(ds)} samples (pos={n_pos}, neg={len(ds)-n_pos})")

        if split == 'train':
            pos_weight = ds.pos_weight
            n_feat = ds.n_features

            # Fit feature scaler on training data
            if ds.F is not None:
                scaler_mean = ds.F.mean(axis=0)
                scaler_std = ds.F.std(axis=0).clip(min=1e-6)
                ds.F = (ds.F - scaler_mean) / scaler_std

            sampler = make_weighted_sampler(ds.labels) if args.use_sampler else None
            loaders[split] = DataLoader(
                ds, batch_size=args.batch_size,
                shuffle=(sampler is None), sampler=sampler,
                num_workers=args.num_workers, pin_memory=True,
                drop_last=True, collate_fn=collate_fn)
        else:
            # Apply training scaler to val/test
            if ds.F is not None and scaler_mean is not None:
                ds.F = (ds.F - scaler_mean) / scaler_std
            loaders[split] = DataLoader(
                ds, batch_size=args.batch_size, shuffle=False,
                num_workers=args.num_workers, pin_memory=True,
                collate_fn=collate_fn)

    # Model
    if args.model == 'dual_feat':
        model = DualBranchFeatureCNN(n_features=n_feat, dropout=args.dropout).to(device)
    else:
        model = SeqOnlyCNN(dropout=args.dropout).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {args.model} ({n_params:,} params, features={n_feat})")
    print(f"pos_weight: {pos_weight:.2f}, label_smoothing: {args.label_smoothing}")

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], device=device))
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    spe = len(loaders['train'])
    scheduler = get_cosine_warmup_scheduler(
        optimizer, args.warmup_epochs, args.epochs, spe)

    # Train
    best_auprc = 0
    history = []
    print(f"\nTraining for {args.epochs} epochs...")
    print(f"{'Ep':>3} {'TrLoss':>8} {'VLoss':>8} {'AUROC':>7} {'AUPRC':>7} {'F1':>7} {'LR':>9}")
    print('-' * 60)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, n_batches = 0, 0
        t0 = time.time()

        for batch in loaders['train']:
            X, feat, y = batch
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
            for batch in loaders['val']:
                X, feat, y = batch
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
            'val_f1': float(f1), 'lr': lr,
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
    with torch.no_grad():
        for batch in loaders['test']:
            X, feat, y = batch
            X = X.to(device)
            feat = feat.to(device) if feat is not None else None
            logits = model(X, feat)
            test_probs.append(torch.sigmoid(logits).cpu())
            test_labels.append(y)

    test_probs = torch.cat(test_probs).numpy()
    test_labels = torch.cat(test_labels).numpy()

    auroc = roc_auc_score(test_labels, test_probs)
    auprc = average_precision_score(test_labels, test_probs)
    preds = (test_probs >= 0.5).astype(int)
    preds_opt = (test_probs >= opt_thresh).astype(int)
    cm = confusion_matrix(test_labels, preds_opt)

    print(f"\nTest Results (threshold=0.50):")
    print(f"  AUROC:     {auroc:.4f}")
    print(f"  AUPRC:     {auprc:.4f}")
    print(f"  F1:        {f1_score(test_labels, preds):.4f}")

    print(f"\nTest Results (threshold={opt_thresh:.2f}):")
    print(f"  F1:        {f1_score(test_labels, preds_opt):.4f}")
    print(f"  Precision: {precision_score(test_labels, preds_opt, zero_division=0):.4f}")
    print(f"  Recall:    {recall_score(test_labels, preds_opt, zero_division=0):.4f}")
    print(f"  CM: TN={cm[0,0]} FP={cm[0,1]} FN={cm[1,0]} TP={cm[1,1]}")

    results = {
        'auroc': float(auroc), 'auprc': float(auprc),
        'f1_default': float(f1_score(test_labels, preds)),
        'f1_optimal': float(f1_score(test_labels, preds_opt)),
        'optimal_threshold': float(opt_thresh),
        'best_epoch': int(ckpt['epoch']),
    }
    with open(os.path.join(exp_dir, 'test_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {exp_dir}/")


if __name__ == '__main__':
    main()
