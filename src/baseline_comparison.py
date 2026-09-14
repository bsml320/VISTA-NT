"""
Comparison with published methods: DeepHINT (HIV) and DeepHTLV (HTLV).
Re-implements both architectures in PyTorch and trains on our V2 data
for a fair comparison.

Usage:
    python src/baseline_comparison.py --gpu 0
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
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

import sys; sys.path.insert(0, os.path.dirname(__file__))
from enhanced_model import V2ContrastiveDataset, get_scheduler, find_optimal_threshold


# ---------------------------------------------------------------------------
# DeepHINT architecture (HIV) — PyTorch reimplementation
# ---------------------------------------------------------------------------

class DeepHINTAttention(nn.Module):
    """Custom attention layer from DeepHINT."""
    def __init__(self, input_dim, hidden=256):
        super().__init__()
        self.W0 = nn.Linear(input_dim, hidden)
        self.W = nn.Linear(hidden, 1)

    def forward(self, x):
        """x: (B, L, C) -> attended: (B, C), attn_weights: (B, L)"""
        att = self.W(torch.tanh(self.W0(x))).squeeze(-1)  # (B, L)
        att_weights = torch.softmax(att, dim=-1)  # (B, L)
        attended = torch.bmm(att_weights.unsqueeze(1), x).squeeze(1)  # (B, C)
        return attended, att_weights


class DeepHINT(nn.Module):
    """
    DeepHINT: CNN + Attention for HIV integration site prediction.
    Original: 2000bp input, 64 filters k=6, attention hidden=256.
    Adapted: 1000bp input (our V2 data).
    """
    def __init__(self, seq_len=1000, n_features=0, dropout=0.3):
        super().__init__()
        self.conv = nn.Conv1d(4, 64, kernel_size=6, padding=0)
        self.pool = nn.MaxPool1d(3)
        self.dropout1 = nn.Dropout(0.598)
        self.dropout2 = nn.Dropout(0.301)

        # After conv+pool: L_out = (seq_len - 6 + 1) // 3
        conv_out_len = (seq_len - 5) // 3
        self.attention = DeepHINTAttention(64, hidden=256)

        # Two pathways merged
        self.dense_conv = nn.Linear(64 * conv_out_len, 1)
        self.dense_attn = nn.Linear(64, 1)
        self.dense_final = nn.Linear(2, 1)

        # Optional feature branch
        self.use_features = n_features > 0
        if self.use_features:
            self.feat_branch = nn.Sequential(
                nn.Linear(n_features, 32), nn.ReLU(),
                nn.Linear(32, 1))
            self.dense_final = nn.Linear(3, 1)

    def forward(self, x_seq, x_feat=None):
        """x_seq: (B, 4, L)"""
        h = F.relu(self.conv(x_seq))  # (B, 64, L')
        h = self.pool(h)  # (B, 64, L'')
        h = self.dropout1(h)

        # Attention pathway
        h_t = h.transpose(1, 2)  # (B, L'', 64)
        attended, _ = self.attention(h_t)  # (B, 64)
        out_attn = self.dense_attn(attended)  # (B, 1)

        # Conv pathway
        out_conv = self.dense_conv(self.dropout2(h.reshape(h.size(0), -1)))  # (B, 1)

        parts = [out_attn, out_conv]
        if self.use_features and x_feat is not None:
            parts.append(self.feat_branch(x_feat))

        merged = torch.cat(parts, dim=1)  # (B, 2 or 3)
        return self.dense_final(merged).squeeze(-1)


# ---------------------------------------------------------------------------
# DeepHTLV architecture (HTLV) — PyTorch reimplementation
# ---------------------------------------------------------------------------

class DeepHTLV(nn.Module):
    """
    DeepHTLV: CNN + Attention for HTLV integration site prediction.
    Original: 1000bp input, 256 filters k=9, attention hidden=256.
    """
    def __init__(self, seq_len=1000, n_features=0, dropout=0.3):
        super().__init__()
        self.conv = nn.Conv1d(4, 256, kernel_size=9, padding=0)
        self.bn = nn.BatchNorm1d(256)
        self.pool = nn.MaxPool1d(3)
        self.dropout1 = nn.Dropout(0.598)
        self.dropout2 = nn.Dropout(0.501)

        conv_out_len = (seq_len - 8) // 3
        self.attention = DeepHINTAttention(256, hidden=256)

        self.dense_conv = nn.Linear(256 * conv_out_len, 1)
        self.dense_attn = nn.Linear(256, 1)
        self.dense_final = nn.Linear(2, 1)

        self.use_features = n_features > 0
        if self.use_features:
            self.feat_branch = nn.Sequential(
                nn.Linear(n_features, 32), nn.ReLU(),
                nn.Linear(32, 1))
            self.dense_final = nn.Linear(3, 1)

    def forward(self, x_seq, x_feat=None):
        h = self.pool(F.relu(self.bn(self.conv(x_seq))))
        h = self.dropout1(h)

        h_t = h.transpose(1, 2)
        attended, _ = self.attention(h_t)
        out_attn = self.dense_attn(attended)

        out_conv = self.dense_conv(self.dropout2(h.reshape(h.size(0), -1)))

        parts = [out_attn, out_conv]
        if self.use_features and x_feat is not None:
            parts.append(self.feat_branch(x_feat))

        merged = torch.cat(parts, dim=1)
        return self.dense_final(merged).squeeze(-1)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_and_eval(model, virus, data_dir, device, epochs=50, batch_size=256,
                   lr=1e-3, model_name="baseline"):
    """Train a model and return test metrics."""

    loaders = {}
    scaler_mean, scaler_std = None, None

    for split in ['train', 'val', 'test']:
        mode = 'train' if split == 'train' else 'eval'
        ds = V2ContrastiveDataset(
            os.path.join(data_dir, virus), virus, split,
            use_features=True, mode=mode,
            label_smoothing=0.0)

        if split == 'train':
            pos_weight = ds.pos_weight
            n_feat = ds.n_features
            if ds.F is not None:
                scaler_mean = ds.F.mean(axis=0)
                scaler_std = ds.F.std(axis=0).clip(min=1e-6)
                ds.F = (ds.F - scaler_mean) / scaler_std
            loaders[split] = DataLoader(
                ds, batch_size=batch_size, shuffle=True,
                num_workers=4, pin_memory=True, drop_last=True,
                collate_fn=lambda b: (
                    torch.stack([x[0] for x in b]),
                    torch.stack([x[1] for x in b]),
                    torch.stack([x[2] for x in b]),
                    torch.stack([x[3] for x in b])))
        else:
            if ds.F is not None and scaler_mean is not None:
                ds.F = (ds.F - scaler_mean) / scaler_std
            loaders[split] = DataLoader(
                ds, batch_size=batch_size, shuffle=False,
                num_workers=4, pin_memory=True,
                collate_fn=lambda b: (
                    torch.stack([x[0] for x in b]),
                    torch.stack([x[1] for x in b]),
                    torch.stack([x[2] for x in b])))

    model = model.to(device)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], device=device))
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    spe = len(loaders['train'])
    scheduler = get_scheduler(optimizer, 3, epochs, spe)

    best_auprc = 0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, nb = 0, 0
        for x1, x2, feat, y in loaders['train']:
            x1, feat, y = x1.to(device), feat.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x1, feat)
            loss = criterion(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item(); nb += 1

        # Val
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

        if epoch % 10 == 0 or epoch == 1:
            print(f"  {model_name} ep{epoch}: loss={total_loss/nb:.4f} "
                  f"AUROC={auroc:.4f} AUPRC={auprc:.4f}")

        if auprc > best_auprc:
            best_auprc = auprc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch

    # Test
    model.load_state_dict(best_state)
    model.to(device)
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

    print(f"  {model_name} TEST: AUROC={auroc:.4f} AUPRC={auprc:.4f} (best ep={best_epoch})")
    return {'auroc': float(auroc), 'auprc': float(auprc), 'best_epoch': best_epoch}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', default='data/processed')
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--epochs', type=int, default=50)
    args = p.parse_args()

    np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    device = torch.device(f'cuda:{args.gpu}')

    results = {}

    # HIV comparison
    print(f"\n{'='*60}")
    print(f"  HIV: DeepHINT vs Our Enhanced Model")
    print(f"{'='*60}")

    deephint = DeepHINT(seq_len=1000, n_features=4)
    print(f"  DeepHINT params: {sum(p.numel() for p in deephint.parameters()):,}")
    results['HIV_DeepHINT'] = train_and_eval(
        deephint, 'HIV', args.data_dir, device, args.epochs, model_name='DeepHINT')

    # HTLV comparison
    print(f"\n{'='*60}")
    print(f"  HTLV: DeepHTLV vs Our Enhanced Model")
    print(f"{'='*60}")

    deephtlv = DeepHTLV(seq_len=1000, n_features=4)
    print(f"  DeepHTLV params: {sum(p.numel() for p in deephtlv.parameters()):,}")
    results['HTLV_DeepHTLV'] = train_and_eval(
        deephtlv, 'HTLV', args.data_dir, device, args.epochs, model_name='DeepHTLV')

    # Our best results (from existing runs)
    results['HIV_Ours_Enhanced'] = {'auroc': 0.747, 'auprc': 0.499}
    results['HIV_Ours_NT'] = {'auroc': 0.804, 'auprc': 0.569}
    results['HTLV_Ours_Enhanced'] = {'auroc': 0.646, 'auprc': 0.414}
    results['HTLV_Ours_NT'] = {'auroc': 0.746, 'auprc': 0.456}

    # Summary
    print(f"\n{'='*60}")
    print(f"  COMPARISON SUMMARY")
    print(f"{'='*60}")
    print(f"  {'Model':<25} {'AUROC':>7} {'AUPRC':>7}")
    print(f"  {'-'*42}")
    print(f"  {'HIV — DeepHINT (reimpl)':<25} {results['HIV_DeepHINT']['auroc']:>7.4f} {results['HIV_DeepHINT']['auprc']:>7.4f}")
    print(f"  {'HIV — Our Enhanced CNN':<25} {results['HIV_Ours_Enhanced']['auroc']:>7.4f} {results['HIV_Ours_Enhanced']['auprc']:>7.4f}")
    print(f"  {'HIV — Our NT+Enhanced':<25} {results['HIV_Ours_NT']['auroc']:>7.4f} {results['HIV_Ours_NT']['auprc']:>7.4f}")
    print(f"  {'-'*42}")
    print(f"  {'HTLV — DeepHTLV (reimpl)':<25} {results['HTLV_DeepHTLV']['auroc']:>7.4f} {results['HTLV_DeepHTLV']['auprc']:>7.4f}")
    print(f"  {'HTLV — Our Enhanced CNN':<25} {results['HTLV_Ours_Enhanced']['auroc']:>7.4f} {results['HTLV_Ours_Enhanced']['auprc']:>7.4f}")
    print(f"  {'HTLV — Our NT+Enhanced':<25} {results['HTLV_Ours_NT']['auroc']:>7.4f} {results['HTLV_Ours_NT']['auprc']:>7.4f}")

    with open('runs/baseline_comparison.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to runs/baseline_comparison.json")


if __name__ == '__main__':
    main()
