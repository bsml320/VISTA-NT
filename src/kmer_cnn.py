"""
CNN with learnable k-mer embeddings and motif-based features for VIS prediction.
Designed for HPV/HBV where raw one-hot encoding captures minimal signal.

Two enhancements over baseline CNN:
1. K-mer embedding: encode overlapping k-mers as learned dense vectors
   (captures local sequence context that one-hot misses)
2. Motif scanning: scan for known regulatory motifs (CpG islands, TATA-box,
   CTCF, etc.) and encode as positional features

Usage:
    python src/kmer_cnn.py --virus HPV_modified --gpu 0
    python src/kmer_cnn.py --virus HBV_modified --gpu 1
"""

import argparse
import itertools
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    precision_score, recall_score, confusion_matrix,
)

sys.path.insert(0, os.path.dirname(__file__))
from dataset import parse_fasta, parse_header, one_hot_encode


# ---------------------------------------------------------------------------
# K-mer encoding
# ---------------------------------------------------------------------------

def build_kmer_vocab(k):
    """Build vocabulary mapping k-mers to integer indices."""
    kmers = [''.join(p) for p in itertools.product('ACGT', repeat=k)]
    vocab = {km: i for i, km in enumerate(kmers)}
    vocab['N' * k] = len(kmers)  # unknown k-mer
    return vocab


def sequence_to_kmer_ids(sequence, k, vocab, stride=1):
    """Convert DNA sequence to array of k-mer token IDs."""
    seq = sequence.upper()
    ids = []
    for i in range(0, len(seq) - k + 1, stride):
        kmer = seq[i:i+k]
        ids.append(vocab.get(kmer, vocab['N' * k]))
    return np.array(ids, dtype=np.int64)


# ---------------------------------------------------------------------------
# Motif scanning features
# ---------------------------------------------------------------------------

# Simple motif patterns (position-independent scanning)
MOTIF_PATTERNS = {
    'CpG': 'CG',
    'TpA': 'TA',
    'TATA': 'TATAAA',
    'GATA': 'GATA',
    'SP1': 'GGGCGG',
    'AP1': 'TGACTCA',
    'CAAT': 'CCAAT',
    'GC_rich': 'GCGCGC',
    'AT_rich': 'ATATAT',
    'palindrome_4': None,  # computed separately
}


def scan_motifs(sequence, window=20):
    """
    Scan sequence for motif features. Returns (n_features, seq_len) array.
    Each feature is a sliding-window density of the motif.
    """
    seq = sequence.upper()
    n = len(seq)
    n_motifs = len(MOTIF_PATTERNS)
    features = np.zeros((n_motifs, n), dtype=np.float32)

    for mi, (name, pattern) in enumerate(MOTIF_PATTERNS.items()):
        if name == 'palindrome_4':
            # Scan for 4bp palindromes (e.g., ACGT, AATT, CATG...)
            complement = {'A': 'T', 'T': 'A', 'G': 'C', 'C': 'G'}
            for i in range(n - 3):
                s = seq[i:i+4]
                rc = ''.join(complement.get(c, 'N') for c in reversed(s))
                if s == rc and all(c in 'ACGT' for c in s):
                    features[mi, i:i+4] = 1.0
        else:
            plen = len(pattern)
            for i in range(n - plen + 1):
                if seq[i:i+plen] == pattern:
                    features[mi, i:i+plen] = 1.0

    # Smooth with sliding window for density
    if window > 1:
        kernel = np.ones(window, dtype=np.float32) / window
        for mi in range(n_motifs):
            features[mi] = np.convolve(features[mi], kernel, mode='same')

    return features


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class KmerMotifDataset(Dataset):
    """Dataset with one-hot + k-mer IDs + motif features."""

    def __init__(self, fasta_path, kmer_k=4, mode='train', max_samples=None):
        all_records = parse_fasta(fasta_path)
        self.mode = mode
        self.kmer_k = kmer_k
        self.vocab = build_kmer_vocab(kmer_k)

        self.sites = []
        for i in range(0, len(all_records), 2):
            header0, seq0 = all_records[i]
            _, seq1 = all_records[i + 1]
            info = parse_header(header0)
            label = 1 if info['type'] == 'pos' else 0
            self.sites.append((seq0, seq1, label))

        if max_samples:
            self.sites = self.sites[:max_samples]
        self.labels = np.array([s[2] for s in self.sites], dtype=np.int64)

    def _encode(self, seq):
        oh = one_hot_encode(seq)  # (4, L)
        motifs = scan_motifs(seq)  # (n_motifs, L)
        kmer_ids = sequence_to_kmer_ids(seq, self.kmer_k, self.vocab)
        return oh, motifs, kmer_ids

    def __len__(self):
        return len(self.sites)

    def __getitem__(self, idx):
        seq0, seq1, label = self.sites[idx]
        y = torch.tensor(label, dtype=torch.float32)

        if self.mode == 'train':
            seq = seq0 if torch.rand(1).item() < 0.5 else seq1
            oh, motifs, kmer_ids = self._encode(seq)
            return (torch.from_numpy(oh), torch.from_numpy(motifs),
                    torch.from_numpy(kmer_ids), y)
        else:
            oh0, motifs0, kmer0 = self._encode(seq0)
            oh1, motifs1, kmer1 = self._encode(seq1)
            return (torch.from_numpy(oh0), torch.from_numpy(motifs0),
                    torch.from_numpy(kmer0),
                    torch.from_numpy(oh1), torch.from_numpy(motifs1),
                    torch.from_numpy(kmer1), y)

    @property
    def class_counts(self):
        n_pos = int(self.labels.sum())
        return {'pos': n_pos, 'neg': len(self.labels) - n_pos}


# ---------------------------------------------------------------------------
# Model: CNN with k-mer embeddings + motif features
# ---------------------------------------------------------------------------

class KmerMotifCNN(nn.Module):
    """
    Three-branch CNN:
    1. One-hot branch: standard Conv1D on (4, L)
    2. K-mer embedding branch: embed k-mer tokens, then Conv1D
    3. Motif branch: Conv1D on motif scanning features
    All branches fused for classification.
    """

    def __init__(self, kmer_k=4, kmer_embed_dim=32, n_motifs=10,
                 dropout=0.3):
        super().__init__()
        vocab_size = 4 ** kmer_k + 1  # +1 for unknown

        # K-mer embedding branch
        self.kmer_embed = nn.Embedding(vocab_size, kmer_embed_dim)
        self.kmer_conv1 = nn.Conv1d(kmer_embed_dim, 128, kernel_size=11, padding=5)
        self.kmer_bn1 = nn.BatchNorm1d(128)
        self.kmer_conv2 = nn.Conv1d(128, 128, kernel_size=7, padding=3)
        self.kmer_bn2 = nn.BatchNorm1d(128)

        # One-hot branch
        self.oh_conv1 = nn.Conv1d(4, 128, kernel_size=19, padding=9)
        self.oh_bn1 = nn.BatchNorm1d(128)
        self.oh_conv2 = nn.Conv1d(128, 128, kernel_size=11, padding=5)
        self.oh_bn2 = nn.BatchNorm1d(128)
        self.oh_conv3 = nn.Conv1d(128, 128, kernel_size=7, padding=3)
        self.oh_bn3 = nn.BatchNorm1d(128)

        # Motif branch
        self.motif_conv1 = nn.Conv1d(n_motifs, 64, kernel_size=11, padding=5)
        self.motif_bn1 = nn.BatchNorm1d(64)
        self.motif_conv2 = nn.Conv1d(64, 64, kernel_size=7, padding=3)
        self.motif_bn2 = nn.BatchNorm1d(64)

        self.pool4 = nn.MaxPool1d(4)
        self.pool_final = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)

        # Fusion: oh(128) + kmer(128) + motif(64) = 320
        self.head = nn.Sequential(
            nn.Linear(320, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, oh, motifs, kmer_ids):
        """
        oh: (B, 4, L) one-hot
        motifs: (B, n_motifs, L) motif features
        kmer_ids: (B, L') k-mer token IDs
        """
        # One-hot branch
        x_oh = self.dropout(self.pool4(F.relu(self.oh_bn1(self.oh_conv1(oh)))))
        x_oh = self.dropout(self.pool4(F.relu(self.oh_bn2(self.oh_conv2(x_oh)))))
        x_oh = F.relu(self.oh_bn3(self.oh_conv3(x_oh)))
        x_oh = self.pool_final(x_oh).squeeze(-1)  # (B, 128)

        # K-mer embedding branch
        x_km = self.kmer_embed(kmer_ids)  # (B, L', embed_dim)
        x_km = x_km.transpose(1, 2)  # (B, embed_dim, L')
        x_km = self.dropout(self.pool4(F.relu(self.kmer_bn1(self.kmer_conv1(x_km)))))
        x_km = F.relu(self.kmer_bn2(self.kmer_conv2(x_km)))
        x_km = self.pool_final(x_km).squeeze(-1)  # (B, 128)

        # Motif branch
        x_mo = self.dropout(self.pool4(F.relu(self.motif_bn1(self.motif_conv1(motifs)))))
        x_mo = F.relu(self.motif_bn2(self.motif_conv2(x_mo)))
        x_mo = self.pool_final(x_mo).squeeze(-1)  # (B, 64)

        # Fuse
        fused = torch.cat([x_oh, x_km, x_mo], dim=1)  # (B, 320)
        return self.head(fused)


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


def find_optimal_threshold(probs, labels):
    best_f1, best_t = 0, 0.5
    for t in np.arange(0.05, 0.95, 0.01):
        f = f1_score(labels, (probs >= t).astype(int), zero_division=0)
        if f > best_f1: best_f1, best_t = f, t
    return best_t, best_f1


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', default='VISDB')
    p.add_argument('--virus', default='HPV_modified')
    p.add_argument('--kmer_k', type=int, default=4)
    p.add_argument('--kmer_embed_dim', type=int, default=32)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--dropout', type=float, default=0.3)
    p.add_argument('--warmup_epochs', type=int, default=3)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--max_samples', type=int, default=None)
    p.add_argument('--exp_name', default=None)
    p.add_argument('--output_dir', default='runs')
    args = p.parse_args()

    if args.exp_name is None:
        args.exp_name = f'{args.virus}_kmer_motif_cnn'

    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    device = torch.device(f'cuda:{args.gpu}')
    exp_dir = os.path.join(args.output_dir, args.exp_name)
    os.makedirs(exp_dir, exist_ok=True)

    with open(os.path.join(exp_dir, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    # Data
    base_name = args.virus.split('_')[0] if '_' in args.virus else args.virus
    fasta_dir = os.path.join(args.data_dir, args.virus, 'fasta')
    print(f"Loading {args.virus} with k-mer (k={args.kmer_k}) + motif features...")

    loaders = {}
    for split in ['train', 'val', 'test']:
        fasta_path = os.path.join(fasta_dir, f'{base_name}_{split}_combined.fa')
        mode = 'train' if split == 'train' else 'eval'
        ds = KmerMotifDataset(fasta_path, kmer_k=args.kmer_k,
                              mode=mode, max_samples=args.max_samples)
        counts = ds.class_counts
        print(f"  {split}: {len(ds)} sites (pos={counts['pos']}, neg={counts['neg']})")

        if split == 'train':
            # Balanced data — no sampler needed for 1:1
            pos_ratio = counts['pos'] / len(ds)
            use_sampler = pos_ratio < 0.4 or pos_ratio > 0.6
            if use_sampler:
                n_pos = ds.labels.sum()
                n_neg = len(ds.labels) - n_pos
                weights = np.where(ds.labels == 1,
                                   1.0/max(n_pos,1), 1.0/max(n_neg,1))
                sampler = WeightedRandomSampler(
                    torch.from_numpy(weights).double(), len(ds), replacement=True)
                loaders[split] = DataLoader(
                    ds, batch_size=args.batch_size, sampler=sampler,
                    num_workers=args.num_workers, pin_memory=True, drop_last=True)
            else:
                loaders[split] = DataLoader(
                    ds, batch_size=args.batch_size, shuffle=True,
                    num_workers=args.num_workers, pin_memory=True, drop_last=True)
        else:
            loaders[split] = DataLoader(
                ds, batch_size=args.batch_size, shuffle=False,
                num_workers=args.num_workers, pin_memory=True)

    # Model
    model = KmerMotifCNN(
        kmer_k=args.kmer_k, kmer_embed_dim=args.kmer_embed_dim,
        n_motifs=len(MOTIF_PATTERNS), dropout=args.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: KmerMotifCNN ({n_params:,} params)")

    criterion = nn.BCEWithLogitsLoss()
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    spe = len(loaders['train'])
    scheduler = get_cosine_warmup_scheduler(
        optimizer, args.warmup_epochs, args.epochs, spe)

    # Train
    best_auprc = 0
    history = []
    print(f"\nTraining for {args.epochs} epochs...")
    print(f"{'Epoch':>5} {'Train Loss':>11} {'Val Loss':>9} "
          f"{'AUROC':>7} {'AUPRC':>7} {'F1':>7} {'LR':>10}")
    print('-' * 70)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, n_batches = 0, 0
        t0 = time.time()

        for batch in loaders['train']:
            oh, motifs, kmer_ids, y = batch
            oh, motifs = oh.to(device), motifs.to(device)
            kmer_ids, y = kmer_ids.to(device), y.to(device)

            optimizer.zero_grad()
            logits = model(oh, motifs, kmer_ids).squeeze(-1)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
            n_batches += 1
        train_loss = total_loss / n_batches

        # Eval with TTA
        model.eval()
        all_probs, all_labels = [], []
        val_loss, val_n = 0, 0
        with torch.no_grad():
            for batch in loaders['val']:
                oh0, motifs0, kmer0, oh1, motifs1, kmer1, y = batch
                oh0, motifs0, kmer0 = oh0.to(device), motifs0.to(device), kmer0.to(device)
                oh1, motifs1, kmer1 = oh1.to(device), motifs1.to(device), kmer1.to(device)
                y = y.to(device)

                p0 = torch.sigmoid(model(oh0, motifs0, kmer0).squeeze(-1))
                p1 = torch.sigmoid(model(oh1, motifs1, kmer1).squeeze(-1))
                avg = (p0 + p1) / 2

                loss = criterion(model(oh0, motifs0, kmer0).squeeze(-1), y)
                val_loss += loss.item()
                val_n += 1
                all_probs.append(avg.cpu())
                all_labels.append(y.cpu())

        probs = torch.cat(all_probs).numpy()
        labels = torch.cat(all_labels).numpy()
        auroc = roc_auc_score(labels, probs)
        auprc = average_precision_score(labels, probs)
        f1 = f1_score(labels, (probs >= 0.5).astype(int))
        lr = optimizer.param_groups[0]['lr']
        elapsed = time.time() - t0

        print(f"{epoch:5d} {train_loss:11.4f} {val_loss/val_n:9.4f} "
              f"{auroc:7.4f} {auprc:7.4f} {f1:7.4f} {lr:10.2e}  ({elapsed:.1f}s)")

        history.append({
            'epoch': epoch, 'train_loss': train_loss,
            'val_auroc': float(auroc), 'val_auprc': float(auprc),
            'val_f1': float(f1), 'lr': lr,
        })

        if auprc > best_auprc:
            best_auprc = auprc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_auprc': float(auprc),
                'val_auroc': float(auroc),
            }, os.path.join(exp_dir, 'best_model.pt'))

    with open(os.path.join(exp_dir, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    # Test
    print(f"\n{'='*70}")
    ckpt = torch.load(os.path.join(exp_dir, 'best_model.pt'), weights_only=True)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f"Best: epoch {ckpt['epoch']} (val AUPRC={ckpt['val_auprc']:.4f})")

    opt_thresh, _ = find_optimal_threshold(probs, labels)
    print(f"Optimal threshold: {opt_thresh:.2f}")

    model.eval()
    test_probs, test_labels = [], []
    with torch.no_grad():
        for batch in loaders['test']:
            oh0, motifs0, kmer0, oh1, motifs1, kmer1, y = batch
            oh0, motifs0, kmer0 = oh0.to(device), motifs0.to(device), kmer0.to(device)
            oh1, motifs1, kmer1 = oh1.to(device), motifs1.to(device), kmer1.to(device)

            p0 = torch.sigmoid(model(oh0, motifs0, kmer0).squeeze(-1))
            p1 = torch.sigmoid(model(oh1, motifs1, kmer1).squeeze(-1))
            test_probs.append(((p0 + p1) / 2).cpu())
            test_labels.append(y)

    test_probs = torch.cat(test_probs).numpy()
    test_labels = torch.cat(test_labels).numpy()

    auroc = roc_auc_score(test_labels, test_probs)
    auprc = average_precision_score(test_labels, test_probs)
    preds_opt = (test_probs >= opt_thresh).astype(int)
    f1_opt = f1_score(test_labels, preds_opt)
    cm = confusion_matrix(test_labels, preds_opt)

    print(f"\nTest Results (threshold=0.50):")
    print(f"  AUROC:     {auroc:.4f}")
    print(f"  AUPRC:     {auprc:.4f}")
    print(f"  F1:        {f1_score(test_labels, (test_probs >= 0.5).astype(int)):.4f}")

    print(f"\nTest Results (threshold={opt_thresh:.2f}):")
    print(f"  F1:        {f1_opt:.4f}")
    print(f"  Precision: {precision_score(test_labels, preds_opt, zero_division=0):.4f}")
    print(f"  Recall:    {recall_score(test_labels, preds_opt, zero_division=0):.4f}")
    print(f"  Confusion Matrix:\n    TN={cm[0,0]}  FP={cm[0,1]}\n"
          f"    FN={cm[1,0]}  TP={cm[1,1]}")

    results = {
        'auroc': float(auroc), 'auprc': float(auprc),
        'f1_optimal': float(f1_opt),
        'optimal_threshold': float(opt_thresh),
        'best_epoch': int(ckpt['epoch']),
    }
    with open(os.path.join(exp_dir, 'test_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {exp_dir}/")


if __name__ == '__main__':
    main()
