"""
Track 1: Nucleotide Transformer + Enhanced Components.
Combines pre-trained NT backbone with contrastive loss, cross-attention,
and multi-resolution center crops.

Usage:
    python src/enhanced_nt.py --virus HIV --gpu 0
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
from transformers import AutoTokenizer, AutoModelForMaskedLM
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    confusion_matrix,
)

import sys; sys.path.insert(0, os.path.dirname(__file__))
from enhanced_model import (
    V2ContrastiveDataset, SupConLoss, CrossAttention,
    MultiResCenterBranch, get_scheduler, find_optimal_threshold,
)


# ---------------------------------------------------------------------------
# NT + Enhanced Model
# ---------------------------------------------------------------------------

class EnhancedNTModel(nn.Module):
    """
    Nucleotide Transformer backbone + enhanced components:
    1. Pre-trained NT encoder (frozen lower layers)
    2. Multi-resolution center branch (CNN on one-hot, ±50bp + ±200bp)
    3. Cross-attention between genomic features and NT hidden states
    4. Contrastive projection head
    """

    def __init__(self, model_name='InstaDeepAI/nucleotide-transformer-v2-50m-multi-species',
                 freeze_layers=4, n_features=4, dropout=0.3):
        super().__init__()

        # Load NT encoder
        mlm_model = AutoModelForMaskedLM.from_pretrained(
            model_name, trust_remote_code=True)
        if hasattr(mlm_model, 'esm'):
            self.nt_encoder = mlm_model.esm
        else:
            self.nt_encoder = mlm_model.base_model
        self.nt_hidden = mlm_model.config.hidden_size  # 512 for 50M
        del mlm_model

        # Freeze lower layers
        if freeze_layers > 0:
            if hasattr(self.nt_encoder, 'embeddings'):
                for param in self.nt_encoder.embeddings.parameters():
                    param.requires_grad = False
            if hasattr(self.nt_encoder, 'encoder') and hasattr(self.nt_encoder.encoder, 'layer'):
                for i, layer in enumerate(self.nt_encoder.encoder.layer):
                    if i < freeze_layers:
                        for param in layer.parameters():
                            param.requires_grad = False

        # Multi-resolution center branch (on raw one-hot, not tokenized)
        self.center_branch = MultiResCenterBranch(embed_dim=96, dropout=dropout)

        # Feature encoder + cross-attention
        self.use_features = n_features > 0
        if self.use_features:
            self.feat_encoder = nn.Sequential(
                nn.Linear(n_features, 64), nn.BatchNorm1d(64), nn.GELU(),
                nn.Linear(64, 32), nn.BatchNorm1d(32), nn.GELU(),
            )
            feat_dim = 32
        else:
            feat_dim = 0

        # NT pooling: mean pool over tokens
        self.nt_proj = nn.Linear(self.nt_hidden, 256)

        # Fusion: nt(256) + center(96) + features(32) = 384
        fusion_dim = 256 + 96 + feat_dim
        self.head = nn.Sequential(
            nn.Linear(fusion_dim, 192), nn.BatchNorm1d(192), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(192, 64), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

        # Contrastive projection
        self.con_proj = nn.Sequential(
            nn.Linear(fusion_dim, 128), nn.GELU(),
            nn.Linear(128, 64),
        )

    def encode(self, input_ids, attention_mask, one_hot, features=None):
        """
        input_ids: (B, L_tok) tokenized sequence
        attention_mask: (B, L_tok)
        one_hot: (B, 4, 1000) raw one-hot for center branch
        features: (B, K) genomic features
        """
        # NT encoder
        nt_out = self.nt_encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = nt_out.last_hidden_state  # (B, L_tok, H)
        mask = attention_mask.unsqueeze(-1).float()
        nt_pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)  # (B, H)
        nt_emb = self.nt_proj(nt_pooled)  # (B, 256)

        # Center branch on raw one-hot
        center_emb = self.center_branch(one_hot)  # (B, 96)

        parts = [nt_emb, center_emb]
        if self.use_features and features is not None:
            feat_emb = self.feat_encoder(features)
            parts.append(feat_emb)

        return torch.cat(parts, dim=1)  # (B, fusion_dim)

    def forward(self, input_ids, attention_mask, one_hot, features=None):
        emb = self.encode(input_ids, attention_mask, one_hot, features)
        return self.head(emb).squeeze(-1)

    def project(self, emb):
        return F.normalize(self.con_proj(emb), dim=-1)


# ---------------------------------------------------------------------------
# Dataset that provides both tokenized + one-hot
# ---------------------------------------------------------------------------

class NTContrastiveDataset(V2ContrastiveDataset):
    """Extends V2ContrastiveDataset to also provide tokenized sequences."""

    def __init__(self, data_dir, virus, split, tokenizer, max_length=512,
                 use_features=True, mode='train', label_smoothing=0.0):
        super().__init__(data_dir, virus, split, use_features, mode, label_smoothing)
        self.tokenizer = tokenizer
        self.max_length = max_length

        # Pre-load raw sequences for tokenization
        # X is (N, 1000, 4) — convert back to string for tokenizer
        self.seq_strings = []
        nucs = ['A', 'C', 'G', 'T']
        for i in range(len(self.X)):
            seq = ''.join(nucs[np.argmax(self.X[i, j])] if self.X[i, j].max() > 0 else 'N'
                          for j in range(self.X[i].shape[0]))
            self.seq_strings.append(seq)

    def _tokenize(self, seq_str):
        tokens = self.tokenizer(
            seq_str, return_tensors='pt', padding='max_length',
            truncation=True, max_length=self.max_length)
        return {k: v.squeeze(0) for k, v in tokens.items()}

    def __getitem__(self, idx):
        x = self.X[idx]
        y = self.y[idx]

        if self.label_smoothing > 0 and self.mode == 'train':
            y = y * (1 - self.label_smoothing) + 0.5 * self.label_smoothing

        f = self.F[idx] if self.F is not None else np.zeros(1, dtype=np.float32)
        seq_str = self.seq_strings[idx]

        if self.mode == 'train':
            # Two augmented views
            x1 = self._augment(x).transpose(1, 0)
            x2 = self._augment(x).transpose(1, 0)
            # Tokenize original (augmentation is on one-hot only)
            tok = self._tokenize(seq_str)
            return (torch.from_numpy(x1), torch.from_numpy(x2),
                    tok['input_ids'], tok['attention_mask'],
                    torch.from_numpy(f), torch.tensor(y))
        else:
            x_oh = x.transpose(1, 0)
            tok = self._tokenize(seq_str)
            return (torch.from_numpy(x_oh),
                    tok['input_ids'], tok['attention_mask'],
                    torch.from_numpy(f), torch.tensor(y))


def train_collate(batch):
    x1 = torch.stack([b[0] for b in batch])
    x2 = torch.stack([b[1] for b in batch])
    ids = torch.stack([b[2] for b in batch])
    mask = torch.stack([b[3] for b in batch])
    f = torch.stack([b[4] for b in batch])
    y = torch.stack([b[5] for b in batch])
    return x1, x2, ids, mask, f, y


def eval_collate(batch):
    x = torch.stack([b[0] for b in batch])
    ids = torch.stack([b[1] for b in batch])
    mask = torch.stack([b[2] for b in batch])
    f = torch.stack([b[3] for b in batch])
    y = torch.stack([b[4] for b in batch])
    return x, ids, mask, f, y


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--virus', required=True, choices=['HPV', 'HBV', 'HIV', 'HTLV'])
    p.add_argument('--data_dir', default='data/processed')
    p.add_argument('--model_name', default='InstaDeepAI/nucleotide-transformer-v2-50m-multi-species')
    p.add_argument('--max_length', type=int, default=512)
    p.add_argument('--freeze_layers', type=int, default=4)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--lr', type=float, default=2e-5)
    p.add_argument('--head_lr', type=float, default=1e-3)
    p.add_argument('--dropout', type=float, default=0.3)
    p.add_argument('--warmup_ratio', type=float, default=0.1)
    p.add_argument('--con_weight', type=float, default=0.1)
    p.add_argument('--con_temp', type=float, default=0.1)
    p.add_argument('--label_smoothing', type=float, default=0.05)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--output_dir', default='runs')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device(f'cuda:{args.gpu}')
    virus_dir = os.path.join(args.data_dir, args.virus)
    exp_name = f'{args.virus}_v2_enhanced_nt'
    exp_dir = os.path.join(args.output_dir, exp_name)
    os.makedirs(exp_dir, exist_ok=True)

    with open(os.path.join(exp_dir, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    # Tokenizer
    print(f"Loading tokenizer: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)

    # Data
    print(f"Loading {args.virus} v2 data...")
    loaders = {}
    scaler_mean, scaler_std = None, None

    for split in ['train', 'val', 'test']:
        mode = 'train' if split == 'train' else 'eval'
        ds = NTContrastiveDataset(
            virus_dir, args.virus, split, tokenizer, args.max_length,
            use_features=True, mode=mode,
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
                drop_last=True, collate_fn=train_collate)
        else:
            if ds.F is not None and scaler_mean is not None:
                ds.F = (ds.F - scaler_mean) / scaler_std
            loaders[split] = DataLoader(
                ds, batch_size=args.batch_size, shuffle=False,
                num_workers=args.num_workers, pin_memory=True,
                collate_fn=eval_collate)

    # Model
    print(f"Loading NT model (freeze {args.freeze_layers} layers)...")
    model = EnhancedNTModel(
        args.model_name, freeze_layers=args.freeze_layers,
        n_features=n_feat, dropout=args.dropout).to(device)

    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Params: {n_total:,} total, {n_train:,} trainable")

    # Two LR groups: NT backbone (low LR) and heads (high LR)
    nt_params = list(model.nt_encoder.parameters())
    head_params = [p for n, p in model.named_parameters()
                   if not n.startswith('nt_encoder') and p.requires_grad]
    optimizer = AdamW([
        {'params': [p for p in nt_params if p.requires_grad], 'lr': args.lr},
        {'params': head_params, 'lr': args.head_lr},
    ], weight_decay=0.01)

    total_steps = len(loaders['train']) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_scheduler(optimizer, 1, args.epochs, len(loaders['train']))

    bce_criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], device=device))
    con_criterion = SupConLoss(temperature=args.con_temp)

    best_auprc = 0
    print(f"\nTraining for {args.epochs} epochs...")
    print(f"{'Ep':>3} {'BCE':>7} {'Con':>7} {'AUROC':>7} {'AUPRC':>7} {'F1':>7}")
    print('-' * 45)

    for epoch in range(1, args.epochs + 1):
        model.train()
        bce_sum, con_sum, nb = 0, 0, 0
        t0 = time.time()

        for x1, x2, ids, mask, feat, y in loaders['train']:
            x1, x2 = x1.to(device), x2.to(device)
            ids, mask = ids.to(device), mask.to(device)
            feat, y = feat.to(device), y.to(device)

            optimizer.zero_grad()

            # Forward: NT uses tokenized input, center branch uses one-hot
            emb1 = model.encode(ids, mask, x1, feat)
            emb2 = model.encode(ids, mask, x2, feat)

            logits = model.head(emb1).squeeze(-1)
            bce_loss = bce_criterion(logits, y)

            z1 = model.project(emb1)
            z2 = model.project(emb2)
            binary_y = (y > 0.5).long()
            con_loss = con_criterion(z1, z2, binary_y)

            loss = bce_loss + args.con_weight * con_loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            bce_sum += bce_loss.item()
            con_sum += con_loss.item()
            nb += 1

        # Eval
        model.eval()
        probs_l, labels_l = [], []
        with torch.no_grad():
            for x, ids, mask, feat, y in loaders['val']:
                x, ids, mask = x.to(device), ids.to(device), mask.to(device)
                feat = feat.to(device)
                logits = model(ids, mask, x, feat)
                probs_l.append(torch.sigmoid(logits).cpu())
                labels_l.append(y)

        probs = torch.cat(probs_l).numpy()
        labels = torch.cat(labels_l).numpy()
        auroc = roc_auc_score(labels, probs)
        auprc = average_precision_score(labels, probs)
        f1 = f1_score(labels, (probs >= 0.5).astype(int))
        elapsed = time.time() - t0

        print(f"{epoch:3d} {bce_sum/nb:7.4f} {con_sum/nb:7.4f} "
              f"{auroc:7.4f} {auprc:7.4f} {f1:7.4f}  ({elapsed:.0f}s)")

        if auprc > best_auprc:
            best_auprc = auprc
            torch.save({
                'epoch': epoch, 'model_state_dict': model.state_dict(),
                'val_auprc': float(auprc), 'val_auroc': float(auroc),
            }, os.path.join(exp_dir, 'best_model.pt'))

    # Test
    print(f"\n{'='*45}")
    ckpt = torch.load(os.path.join(exp_dir, 'best_model.pt'), weights_only=True)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f"Best: epoch {ckpt['epoch']} (val AUPRC={ckpt['val_auprc']:.4f})")

    opt_thresh, _ = find_optimal_threshold(probs, labels)

    model.eval()
    tp, tl = [], []
    with torch.no_grad():
        for x, ids, mask, feat, y in loaders['test']:
            x, ids, mask = x.to(device), ids.to(device), mask.to(device)
            feat = feat.to(device)
            tp.append(torch.sigmoid(model(ids, mask, x, feat)).cpu())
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
