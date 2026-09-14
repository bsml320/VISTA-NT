"""
Enhanced model with DNA structural features for HPV/HBV.
Adds 7 structural channels to one-hot + all previous components.

Features 1-9 from brainstorm:
1-6: DNA structural features (G4, R-loop, flexibility, palindrome, microhomology, entropy)
7: Different window strategy (narrow center ±25bp, wider jitter ±100bp)
8: Multi-task (break propensity auxiliary head)
9: Enhanced tokenization via structural channels (implicit — model sees structure)

Usage:
    python src/structural_model.py --virus HPV --gpu 0
    python src/structural_model.py --virus HBV --gpu 1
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
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, confusion_matrix

import sys; sys.path.insert(0, os.path.dirname(__file__))
from enhanced_model import SupConLoss, get_scheduler, find_optimal_threshold
from dna_features import extract_all_structural


# ---------------------------------------------------------------------------
# Dataset with structural features
# ---------------------------------------------------------------------------

class StructuralV2Dataset(Dataset):
    """V2 data + 7 structural channels + wider jitter."""

    def __init__(self, data_dir, virus, split, use_features=True,
                 mode='train', label_smoothing=0.0, jitter=100):
        X = np.load(os.path.join(data_dir, f'{virus}_{split}_X.npy'))
        y = np.load(os.path.join(data_dir, f'{virus}_{split}_y.npy'))
        self.X = X.astype(np.float32)
        self.y = y.astype(np.float32)
        self.mode = mode
        self.label_smoothing = label_smoothing
        self.jitter = jitter

        self.F = None
        if use_features:
            fp = os.path.join(data_dir, f'{virus}_{split}_features_selected.npy')
            if os.path.exists(fp):
                self.F = np.nan_to_num(np.load(fp).astype(np.float32), nan=0.0)

        self.labels = y.astype(np.int64)

        # Load precomputed structural features (check cache dir first)
        cache_dir = 'data/structural_cache/v3'
        struct_path = os.path.join(cache_dir, f'{virus}_{split}_structural.npy')
        if not os.path.exists(struct_path):
            struct_path = os.path.join(data_dir, f'{virus}_{split}_structural.npy')
        if os.path.exists(struct_path):
            self.structural = np.load(struct_path)
            print(f"    Loaded precomputed structural: {self.structural.shape}")
        else:
            # Fallback: compute on-the-fly (slow)
            nucs = ['A', 'C', 'G', 'T']
            print(f"    Computing structural features for {split}...")
            self.structural = np.zeros((len(X), 7, X.shape[1]), dtype=np.float32)
            for i in range(len(X)):
                seq = ''.join(nucs[np.argmax(X[i, j])] if X[i, j].max() > 0 else 'N'
                              for j in range(X[i].shape[0]))
                self.structural[i] = extract_all_structural(seq)
                if (i + 1) % 10000 == 0:
                    print(f"      {i+1}/{len(X)}")
            print(f"    Done: {self.structural.shape}")

    def __len__(self):
        return len(self.y)

    def _rc(self, x):
        return x[::-1, [3, 2, 1, 0]].copy()

    def _rc_structural(self, s):
        """Reverse structural features (flip positions)."""
        return s[:, ::-1].copy()

    def _jitter(self, x, s):
        """Random circular shift."""
        shift = np.random.randint(-self.jitter, self.jitter + 1)
        return np.roll(x, shift, axis=0), np.roll(s, shift, axis=1)

    def _mask(self, x, prob=0.03):
        mask = np.random.random(x.shape[0]) > prob
        return x * mask[:, None]

    def _augment(self, x, s):
        if np.random.random() < 0.5:
            x = self._rc(x)
            s = self._rc_structural(s)
        if np.random.random() < 0.5:
            x, s = self._jitter(x, s)
        x = self._mask(x, prob=0.03)
        return x, s

    def __getitem__(self, idx):
        x = self.X[idx]  # (1000, 4)
        s = self.structural[idx]  # (7, 1000)
        y = self.y[idx]
        f = self.F[idx] if self.F is not None else np.zeros(1, dtype=np.float32)

        if self.label_smoothing > 0 and self.mode == 'train':
            y = y * (1 - self.label_smoothing) + 0.5 * self.label_smoothing

        if self.mode == 'train':
            x1, s1 = self._augment(x.copy(), s.copy())
            x2, s2 = self._augment(x.copy(), s.copy())
            # Concat one-hot + structural: (11, 1000)
            xs1 = np.concatenate([x1.transpose(1, 0), s1], axis=0)
            xs2 = np.concatenate([x2.transpose(1, 0), s2], axis=0)
            return (torch.from_numpy(xs1), torch.from_numpy(xs2),
                    torch.from_numpy(f), torch.tensor(y))
        else:
            xs = np.concatenate([x.transpose(1, 0), s], axis=0)  # (11, 1000)
            return torch.from_numpy(xs), torch.from_numpy(f), torch.tensor(y)

    @property
    def n_features(self):
        return self.F.shape[1] if self.F is not None else 0

    @property
    def pos_weight(self):
        return (len(self.labels) - self.labels.sum()) / max(self.labels.sum(), 1)


# ---------------------------------------------------------------------------
# Model with structural features + multi-task
# ---------------------------------------------------------------------------

class StructuralEnhancedModel(nn.Module):
    """
    Enhanced model with 11 input channels (4 one-hot + 7 structural).
    Features:
    - Dilated conv flanking branch (11 channels in)
    - Multi-resolution center: very narrow ±25bp + medium ±100bp + wide ±200bp
    - Multi-task: main VIS head + auxiliary break-propensity head
    - Cross-attention between genomic features and sequence
    - Contrastive projection
    """

    def __init__(self, n_features=4, dropout=0.3, in_channels=11):
        super().__init__()

        # Dilated conv on full 11-channel input
        self.conv1 = nn.Conv1d(in_channels, 64, kernel_size=8, dilation=1, padding='same')
        self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=8, dilation=4, padding='same')
        self.bn2 = nn.BatchNorm1d(128)
        self.conv3 = nn.Conv1d(128, 192, kernel_size=8, dilation=16, padding='same')
        self.bn3 = nn.BatchNorm1d(192)

        # Self-attention pooling
        self.attn = nn.Sequential(
            nn.Conv1d(192, 32, kernel_size=1), nn.GELU(),
            nn.Conv1d(32, 1, kernel_size=1))

        # Multi-resolution center: ±25bp, ±100bp, ±200bp
        self.center_narrow = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64), nn.GELU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten())  # → 64

        self.center_medium = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64), nn.GELU(),
            nn.MaxPool1d(4),
            nn.Conv1d(64, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64), nn.GELU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten())  # → 64

        self.center_wide = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=11, padding=5),
            nn.BatchNorm1d(64), nn.GELU(),
            nn.MaxPool1d(4),
            nn.Conv1d(64, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64), nn.GELU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten())  # → 64

        # Feature encoder
        self.use_features = n_features > 0
        if self.use_features:
            self.feat_enc = nn.Sequential(
                nn.Linear(n_features, 64), nn.BatchNorm1d(64), nn.GELU(),
                nn.Linear(64, 32), nn.BatchNorm1d(32), nn.GELU())
            feat_dim = 32
        else:
            feat_dim = 0

        self.dropout = nn.Dropout(dropout)

        # Fusion: flanking(192) + narrow(64) + medium(64) + wide(64) + feat(32) = 416
        fusion_dim = 192 + 64 + 64 + 64 + feat_dim

        # Main VIS classification head
        self.vis_head = nn.Sequential(
            nn.Linear(fusion_dim, 192), nn.BatchNorm1d(192), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(192, 64), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(64, 1))

        # Auxiliary break-propensity head (multi-task)
        self.break_head = nn.Sequential(
            nn.Linear(fusion_dim, 64), nn.GELU(),
            nn.Linear(64, 1))

        # Contrastive projection
        self.con_proj = nn.Sequential(
            nn.Linear(fusion_dim, 128), nn.GELU(),
            nn.Linear(128, 64))

        self.last_attn = None

    def encode(self, x, features=None):
        """x: (B, 11, 1000), features: (B, K)"""
        seq_len = x.size(2)
        center = seq_len // 2

        # Dilated flanking
        h = self.dropout(F.gelu(self.bn1(self.conv1(x))))
        h = self.dropout(F.gelu(self.bn2(self.conv2(h))))
        h = self.dropout(F.gelu(self.bn3(self.conv3(h))))

        # Attention pooling
        attn_w = torch.softmax(self.attn(h).squeeze(1), dim=-1)
        self.last_attn = attn_w.detach()
        flanking = torch.bmm(h, attn_w.unsqueeze(-1)).squeeze(-1)  # (B, 192)

        # Multi-res center crops
        narrow = self.center_narrow(x[:, :, center-25:center+25])    # (B, 64)
        medium = self.center_medium(x[:, :, center-100:center+100])  # (B, 64)
        wide = self.center_wide(x[:, :, center-200:center+200])      # (B, 64)

        parts = [flanking, narrow, medium, wide]
        if self.use_features and features is not None:
            parts.append(self.feat_enc(features))

        return torch.cat(parts, dim=1)

    def forward(self, x, features=None):
        emb = self.encode(x, features)
        return self.vis_head(emb).squeeze(-1)

    def forward_multitask(self, x, features=None):
        emb = self.encode(x, features)
        vis_logits = self.vis_head(emb).squeeze(-1)
        break_logits = self.break_head(emb).squeeze(-1)
        return vis_logits, break_logits

    def project(self, emb):
        return F.normalize(self.con_proj(emb), dim=-1)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_collate(batch):
    return (torch.stack([b[0] for b in batch]),
            torch.stack([b[1] for b in batch]),
            torch.stack([b[2] for b in batch]),
            torch.stack([b[3] for b in batch]))

def eval_collate(batch):
    return (torch.stack([b[0] for b in batch]),
            torch.stack([b[1] for b in batch]),
            torch.stack([b[2] for b in batch]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--virus', required=True, choices=['HPV', 'HBV', 'HIV', 'HTLV'])
    p.add_argument('--data_dir', default='data/processed')
    p.add_argument('--epochs', type=int, default=35)
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--lr', type=float, default=2e-3)
    p.add_argument('--dropout', type=float, default=0.4)
    p.add_argument('--con_weight', type=float, default=0.1)
    p.add_argument('--con_temp', type=float, default=0.1)
    p.add_argument('--break_weight', type=float, default=0.3,
                   help='Weight for auxiliary break-propensity task')
    p.add_argument('--label_smoothing', type=float, default=0.02)
    p.add_argument('--jitter', type=int, default=100)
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
    exp_name = f'{args.virus}_v2_structural'
    exp_dir = os.path.join(args.output_dir, exp_name)
    os.makedirs(exp_dir, exist_ok=True)

    with open(os.path.join(exp_dir, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    # Data
    print(f"Loading {args.virus} v2 data with structural features...")
    loaders = {}
    scaler_mean, scaler_std = None, None

    for split in ['train', 'val', 'test']:
        mode = 'train' if split == 'train' else 'eval'
        ds = StructuralV2Dataset(
            virus_dir, args.virus, split, use_features=True, mode=mode,
            label_smoothing=args.label_smoothing if split == 'train' else 0,
            jitter=args.jitter if split == 'train' else 0)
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
    model = StructuralEnhancedModel(
        n_features=n_feat, dropout=args.dropout, in_channels=11).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {n_params:,} params (11 input channels: 4 onehot + 7 structural)")

    pw = torch.tensor([pos_weight], device=device)
    bce = nn.BCEWithLogitsLoss(pos_weight=pw)
    con = SupConLoss(temperature=args.con_temp)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    spe = len(loaders['train'])
    scheduler = get_scheduler(optimizer, 3, args.epochs, spe)

    best_auprc = 0
    print(f"\n{'Ep':>3} {'BCE':>7} {'Break':>7} {'Con':>7} {'AUROC':>7} {'AUPRC':>7}")
    print('-' * 50)

    for epoch in range(1, args.epochs + 1):
        model.train()
        bce_s, brk_s, con_s, nb = 0, 0, 0, 0
        t0 = time.time()

        for xs1, xs2, feat, y in loaders['train']:
            xs1, xs2, feat, y = (xs1.to(device), xs2.to(device),
                                  feat.to(device), y.to(device))
            optimizer.zero_grad()

            emb1 = model.encode(xs1, feat)
            emb2 = model.encode(xs2, feat)

            # Main VIS loss
            vis_logits = model.vis_head(emb1).squeeze(-1)
            bce_loss = bce(vis_logits, y)

            # Multi-task: break propensity (same label — if it's a VIS, it's a break)
            break_logits = model.break_head(emb1).squeeze(-1)
            break_loss = bce(break_logits, y)

            # Contrastive
            z1 = model.project(emb1)
            z2 = model.project(emb2)
            con_loss = con(z1, z2, (y > 0.5).long())

            loss = bce_loss + args.break_weight * break_loss + args.con_weight * con_loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()

            bce_s += bce_loss.item()
            brk_s += break_loss.item()
            con_s += con_loss.item()
            nb += 1

        # Eval
        model.eval()
        probs_l, labels_l = [], []
        with torch.no_grad():
            for xs, feat, y in loaders['val']:
                xs, feat = xs.to(device), feat.to(device)
                probs_l.append(torch.sigmoid(model(xs, feat)).cpu())
                labels_l.append(y)
        probs = torch.cat(probs_l).numpy()
        labels = torch.cat(labels_l).numpy()
        auroc = roc_auc_score(labels, probs)
        auprc = average_precision_score(labels, probs)
        elapsed = time.time() - t0

        print(f"{epoch:3d} {bce_s/nb:7.4f} {brk_s/nb:7.4f} {con_s/nb:7.4f} "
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
        for xs, feat, y in loaders['test']:
            xs, feat = xs.to(device), feat.to(device)
            tp.append(torch.sigmoid(model(xs, feat)).cpu())
            tl.append(y)
    tp = torch.cat(tp).numpy()
    tl = torch.cat(tl).numpy()

    auroc = roc_auc_score(tl, tp)
    auprc = average_precision_score(tl, tp)
    preds = (tp >= opt_thresh).astype(int)
    cm = confusion_matrix(tl, preds)

    print(f"\nTest AUROC: {auroc:.4f}  AUPRC: {auprc:.4f}")
    print(f"F1 (t={opt_thresh:.2f}): {f1_score(tl, preds):.4f}")
    print(f"CM: TN={cm[0,0]} FP={cm[0,1]} FN={cm[1,0]} TP={cm[1,1]}")

    results = {
        'auroc': float(auroc), 'auprc': float(auprc),
        'f1_optimal': float(f1_score(tl, preds)),
        'best_epoch': int(ckpt['epoch']),
    }
    with open(os.path.join(exp_dir, 'test_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Saved to {exp_dir}/")


if __name__ == '__main__':
    main()
