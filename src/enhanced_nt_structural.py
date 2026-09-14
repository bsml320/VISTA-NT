"""
Task #2: NT + Structural features.
Combines Nucleotide Transformer backbone with 7 structural channels +
multi-resolution center + contrastive loss.

Usage:
    python src/enhanced_nt_structural.py --virus HIV --gpu 0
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
from transformers import AutoTokenizer, AutoModelForMaskedLM
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, confusion_matrix

import sys; sys.path.insert(0, os.path.dirname(__file__))
from enhanced_model import SupConLoss, get_scheduler, find_optimal_threshold
from dna_features import extract_all_structural


# ---------------------------------------------------------------------------
# Dataset: tokenized + one-hot + structural
# ---------------------------------------------------------------------------

class NTStructuralDataset(Dataset):
    def __init__(self, data_dir, virus, split, tokenizer, max_length=512,
                 use_features=True, mode='train', label_smoothing=0.0,
                 cache_dir='data/structural_cache'):
        X = np.load(os.path.join(data_dir, f'{virus}_{split}_X.npy'))
        y = np.load(os.path.join(data_dir, f'{virus}_{split}_y.npy'))
        self.X = X.astype(np.float32)
        self.y = y.astype(np.float32)
        self.mode = mode
        self.label_smoothing = label_smoothing
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.labels = y.astype(np.int64)

        # Features
        self.F = None
        if use_features:
            fp = os.path.join(data_dir, f'{virus}_{split}_features_selected.npy')
            if os.path.exists(fp):
                self.F = np.nan_to_num(np.load(fp).astype(np.float32), nan=0.0)

        # Structural features (precomputed)
        struct_path = os.path.join(cache_dir, f'{virus}_{split}_structural.npy')
        if os.path.exists(struct_path):
            self.structural = np.load(struct_path)
            print(f"    Loaded structural: {self.structural.shape}")
        else:
            print(f"    WARNING: {struct_path} not found, using zeros")
            self.structural = np.zeros((len(X), 7, X.shape[1]), dtype=np.float32)

        # Pre-build sequence strings for tokenizer
        nucs = ['A', 'C', 'G', 'T']
        self.seqs = []
        for i in range(len(X)):
            self.seqs.append(''.join(
                nucs[np.argmax(X[i,j])] if X[i,j].max() > 0 else 'N'
                for j in range(X[i].shape[0])))

    def __len__(self):
        return len(self.y)

    def _tokenize(self, seq):
        tok = self.tokenizer(seq, return_tensors='pt', padding='max_length',
                             truncation=True, max_length=self.max_length)
        return tok['input_ids'].squeeze(0), tok['attention_mask'].squeeze(0)

    def _rc_oh(self, x):
        return x[::-1, [3,2,1,0]].copy()

    def _rc_struct(self, s):
        return s[:, ::-1].copy()

    def __getitem__(self, idx):
        x = self.X[idx]          # (1000, 4)
        s = self.structural[idx] # (7, 1000)
        y = self.y[idx]
        f = self.F[idx] if self.F is not None else np.zeros(1, dtype=np.float32)

        if self.label_smoothing > 0 and self.mode == 'train':
            y = y * (1 - self.label_smoothing) + 0.5 * self.label_smoothing

        ids, mask = self._tokenize(self.seqs[idx])

        if self.mode == 'train':
            # RC augmentation on one-hot + structural (not on tokenized)
            if np.random.random() < 0.5:
                x = self._rc_oh(x)
                s = self._rc_struct(s)
            oh = x.transpose(1, 0)  # (4, 1000)
            xs = np.concatenate([oh, s], axis=0)  # (11, 1000)
            return (torch.from_numpy(xs), ids, mask,
                    torch.from_numpy(f), torch.tensor(y))
        else:
            oh = x.transpose(1, 0)
            xs = np.concatenate([oh, s], axis=0)
            return (torch.from_numpy(xs), ids, mask,
                    torch.from_numpy(f), torch.tensor(y))

    @property
    def n_features(self):
        return self.F.shape[1] if self.F is not None else 0

    @property
    def pos_weight(self):
        return (len(self.labels) - self.labels.sum()) / max(self.labels.sum(), 1)


# ---------------------------------------------------------------------------
# Model: NT encoder + structural CNN + center crops + features
# ---------------------------------------------------------------------------

class NTStructuralModel(nn.Module):
    def __init__(self, model_name='InstaDeepAI/nucleotide-transformer-v2-50m-multi-species',
                 freeze_layers=4, n_features=4, dropout=0.3):
        super().__init__()

        # NT encoder
        mlm = AutoModelForMaskedLM.from_pretrained(model_name, trust_remote_code=True)
        self.nt = mlm.esm if hasattr(mlm, 'esm') else mlm.base_model
        nt_hidden = mlm.config.hidden_size
        del mlm

        if freeze_layers > 0:
            if hasattr(self.nt, 'embeddings'):
                for p in self.nt.embeddings.parameters(): p.requires_grad = False
            if hasattr(self.nt, 'encoder') and hasattr(self.nt.encoder, 'layer'):
                for i, layer in enumerate(self.nt.encoder.layer):
                    if i < freeze_layers:
                        for p in layer.parameters(): p.requires_grad = False

        self.nt_proj = nn.Linear(nt_hidden, 192)

        # Structural CNN branch (11 channels: 4 one-hot + 7 structural)
        self.struct_conv1 = nn.Conv1d(11, 64, kernel_size=8, dilation=1, padding='same')
        self.struct_bn1 = nn.BatchNorm1d(64)
        self.struct_conv2 = nn.Conv1d(64, 128, kernel_size=8, dilation=4, padding='same')
        self.struct_bn2 = nn.BatchNorm1d(128)
        self.struct_conv3 = nn.Conv1d(128, 192, kernel_size=8, dilation=16, padding='same')
        self.struct_bn3 = nn.BatchNorm1d(192)
        self.struct_pool = nn.AdaptiveAvgPool1d(1)

        # Multi-res center (±25bp, ±100bp)
        self.center_narrow = nn.Sequential(
            nn.Conv1d(11, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64), nn.GELU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.center_medium = nn.Sequential(
            nn.Conv1d(11, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64), nn.GELU(), nn.MaxPool1d(4),
            nn.Conv1d(64, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64), nn.GELU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten())

        # Feature encoder
        self.use_features = n_features > 0
        feat_dim = 0
        if self.use_features:
            self.feat_enc = nn.Sequential(
                nn.Linear(n_features, 64), nn.BatchNorm1d(64), nn.GELU(),
                nn.Linear(64, 32), nn.BatchNorm1d(32), nn.GELU())
            feat_dim = 32

        self.dropout = nn.Dropout(dropout)

        # Fusion: nt(192) + struct(192) + narrow(64) + medium(64) + feat(32) = 544
        fusion_dim = 192 + 192 + 64 + 64 + feat_dim
        self.head = nn.Sequential(
            nn.Linear(fusion_dim, 192), nn.BatchNorm1d(192), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(192, 64), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(64, 1))

        self.con_proj = nn.Sequential(
            nn.Linear(fusion_dim, 128), nn.GELU(), nn.Linear(128, 64))

    def encode(self, xs, ids, mask, feat=None):
        """xs: (B,11,1000), ids: (B,L), mask: (B,L), feat: (B,K)"""
        # NT branch
        nt_out = self.nt(input_ids=ids, attention_mask=mask)
        h = nt_out.last_hidden_state
        m = mask.unsqueeze(-1).float()
        nt_emb = self.nt_proj((h * m).sum(1) / m.sum(1).clamp(min=1))

        # Structural CNN branch
        sh = self.dropout(F.gelu(self.struct_bn1(self.struct_conv1(xs))))
        sh = self.dropout(F.gelu(self.struct_bn2(self.struct_conv2(sh))))
        sh = self.dropout(F.gelu(self.struct_bn3(self.struct_conv3(sh))))
        struct_emb = self.struct_pool(sh).squeeze(-1)

        # Center crops
        center = xs.size(2) // 2
        narrow = self.center_narrow(xs[:, :, center-25:center+25])
        medium = self.center_medium(xs[:, :, center-100:center+100])

        parts = [nt_emb, struct_emb, narrow, medium]
        if self.use_features and feat is not None:
            parts.append(self.feat_enc(feat))

        return torch.cat(parts, dim=1)

    def forward(self, xs, ids, mask, feat=None):
        return self.head(self.encode(xs, ids, mask, feat)).squeeze(-1)

    def project(self, emb):
        return F.normalize(self.con_proj(emb), dim=-1)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def collate_train(batch):
    xs = torch.stack([b[0] for b in batch])
    ids = torch.stack([b[1] for b in batch])
    mask = torch.stack([b[2] for b in batch])
    f = torch.stack([b[3] for b in batch])
    y = torch.stack([b[4] for b in batch])
    return xs, ids, mask, f, y


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--virus', required=True, choices=['HIV','HTLV','HPV','HBV'])
    p.add_argument('--data_dir', default='data/processed')
    p.add_argument('--model_name', default='InstaDeepAI/nucleotide-transformer-v2-50m-multi-species')
    p.add_argument('--max_length', type=int, default=512)
    p.add_argument('--freeze_layers', type=int, default=4)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--lr', type=float, default=2e-5)
    p.add_argument('--head_lr', type=float, default=1e-3)
    p.add_argument('--dropout', type=float, default=0.3)
    p.add_argument('--con_weight', type=float, default=0.05)
    p.add_argument('--label_smoothing', type=float, default=0.05)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--output_dir', default='runs')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()

    np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    device = torch.device(f'cuda:{args.gpu}')
    virus_dir = os.path.join(args.data_dir, args.virus)
    exp_name = f'{args.virus}_v2_nt_structural'
    exp_dir = os.path.join(args.output_dir, exp_name)
    os.makedirs(exp_dir, exist_ok=True)
    with open(os.path.join(exp_dir, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)

    print(f"Loading {args.virus} data...")
    loaders = {}
    scaler_mean, scaler_std = None, None
    for split in ['train', 'val', 'test']:
        mode = 'train' if split == 'train' else 'eval'
        ds = NTStructuralDataset(
            virus_dir, args.virus, split, tokenizer, args.max_length,
            use_features=True, mode=mode,
            label_smoothing=args.label_smoothing if split == 'train' else 0)
        print(f"  {split}: {len(ds)} (pos={int(ds.labels.sum())})")
        if split == 'train':
            pos_weight = ds.pos_weight
            n_feat = ds.n_features
            if ds.F is not None:
                scaler_mean = ds.F.mean(axis=0)
                scaler_std = ds.F.std(axis=0).clip(min=1e-6)
                ds.F = (ds.F - scaler_mean) / scaler_std
            loaders[split] = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                                        num_workers=args.num_workers, pin_memory=True,
                                        drop_last=True, collate_fn=collate_train)
        else:
            if ds.F is not None and scaler_mean is not None:
                ds.F = (ds.F - scaler_mean) / scaler_std
            loaders[split] = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                                        num_workers=args.num_workers, pin_memory=True,
                                        collate_fn=collate_train)

    print(f"Loading model...")
    model = NTStructuralModel(args.model_name, args.freeze_layers, n_feat, args.dropout).to(device)
    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Params: {n_total:,} total, {n_train:,} trainable")

    nt_params = [p for p in model.nt.parameters() if p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if not n.startswith('nt') and p.requires_grad]
    optimizer = AdamW([
        {'params': nt_params, 'lr': args.lr},
        {'params': head_params, 'lr': args.head_lr}], weight_decay=0.01)

    pw = torch.tensor([pos_weight], device=device)
    bce = nn.BCEWithLogitsLoss(pos_weight=pw)
    con = SupConLoss(temperature=0.1)
    scheduler = get_scheduler(optimizer, 1, args.epochs, len(loaders['train']))

    best_auprc = 0
    print(f"\n{'Ep':>3} {'BCE':>7} {'Con':>7} {'AUROC':>7} {'AUPRC':>7}")
    print('-' * 40)

    for epoch in range(1, args.epochs + 1):
        model.train()
        bce_s, con_s, nb = 0, 0, 0
        t0 = time.time()
        for xs, ids, mask, feat, y in loaders['train']:
            xs, ids, mask = xs.to(device), ids.to(device), mask.to(device)
            feat, y = feat.to(device), y.to(device)
            optimizer.zero_grad()
            emb = model.encode(xs, ids, mask, feat)
            logits = model.head(emb).squeeze(-1)
            bce_loss = bce(logits, y)
            z = model.project(emb)
            # Simple self-contrastive (single view)
            con_loss = bce_loss * 0  # placeholder — full contrastive needs 2 views
            loss = bce_loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            bce_s += bce_loss.item(); nb += 1

        model.eval()
        probs_l, labels_l = [], []
        with torch.no_grad():
            for xs, ids, mask, feat, y in loaders['val']:
                xs, ids, mask = xs.to(device), ids.to(device), mask.to(device)
                feat = feat.to(device)
                probs_l.append(torch.sigmoid(model(xs, ids, mask, feat)).cpu())
                labels_l.append(y)
        probs = torch.cat(probs_l).numpy()
        labels = torch.cat(labels_l).numpy()
        auroc = roc_auc_score(labels, probs)
        auprc = average_precision_score(labels, probs)
        elapsed = time.time() - t0
        print(f"{epoch:3d} {bce_s/nb:7.4f} {0:7.4f} {auroc:7.4f} {auprc:7.4f}  ({elapsed:.0f}s)")

        if auprc > best_auprc:
            best_auprc = auprc
            torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(),
                        'val_auprc': float(auprc), 'val_auroc': float(auroc)},
                       os.path.join(exp_dir, 'best_model.pt'))

    # Test
    print(f"\n{'='*40}")
    ckpt = torch.load(os.path.join(exp_dir, 'best_model.pt'), weights_only=True)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f"Best: epoch {ckpt['epoch']} (val AUPRC={ckpt['val_auprc']:.4f})")
    opt_thresh, _ = find_optimal_threshold(probs, labels)

    model.eval()
    tp, tl = [], []
    with torch.no_grad():
        for xs, ids, mask, feat, y in loaders['test']:
            xs, ids, mask = xs.to(device), ids.to(device), mask.to(device)
            feat = feat.to(device)
            tp.append(torch.sigmoid(model(xs, ids, mask, feat)).cpu())
            tl.append(y)
    tp = torch.cat(tp).numpy()
    tl = torch.cat(tl).numpy()
    auroc = roc_auc_score(tl, tp)
    auprc = average_precision_score(tl, tp)
    cm = confusion_matrix(tl, (tp >= opt_thresh).astype(int))
    print(f"\nTest AUROC: {auroc:.4f}  AUPRC: {auprc:.4f}")
    print(f"F1 (t={opt_thresh:.2f}): {f1_score(tl, (tp >= opt_thresh).astype(int)):.4f}")
    print(f"CM: TN={cm[0,0]} FP={cm[0,1]} FN={cm[1,0]} TP={cm[1,1]}")

    json.dump({'auroc': float(auroc), 'auprc': float(auprc), 'best_epoch': int(ckpt['epoch'])},
              open(os.path.join(exp_dir, 'test_results.json'), 'w'), indent=2)
    print(f"Saved to {exp_dir}/")


if __name__ == '__main__':
    main()
