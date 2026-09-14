"""
DNA structural feature encoding for HPV/HBV integration site prediction.
Encodes sequences using DNA shape parameters and structural properties
instead of/in addition to one-hot encoding.

Key features:
1. DNA shape: minor groove width, roll, propeller twist, helix twist
   (approximated from dinucleotide/trinucleotide lookup tables)
2. Sequence complexity: entropy in sliding windows
3. Strand-symmetric encoding: average of forward + RC one-hot
4. Flexible window sizes: narrow center, wide flanking
"""

import os
import sys
import json
import time
import math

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

sys.path.insert(0, os.path.dirname(__file__))
from dataset import parse_fasta, parse_header, one_hot_encode, NUCLEOTIDE_MAP


# ---------------------------------------------------------------------------
# DNA Shape lookup tables (from Rohs et al., dinucleotide step parameters)
# Values are normalized z-scores for each dinucleotide
# ---------------------------------------------------------------------------

# Minor Groove Width (Angstroms, relative to mean)
MGW = {
    'AA': -0.28, 'AC':  0.17, 'AG': -0.08, 'AT': -0.75,
    'CA':  0.65, 'CC':  0.08, 'CG':  1.20, 'CT': -0.08,
    'GA':  0.29, 'GC':  0.65, 'GG':  0.08, 'GT':  0.17,
    'TA':  0.80, 'TC':  0.29, 'TG':  0.65, 'TT': -0.28,
}

# Roll (degrees, relative to mean)
ROLL = {
    'AA': -1.40, 'AC':  0.60, 'AG':  0.80, 'AT': -1.50,
    'CA':  0.90, 'CC':  0.10, 'CG':  3.40, 'CT':  0.80,
    'GA':  1.20, 'GC':  0.90, 'GG':  0.10, 'GT':  0.60,
    'TA':  3.30, 'TC':  1.20, 'TG':  0.90, 'TT': -1.40,
}

# Propeller Twist (degrees)
PROT = {
    'AA': -16.0, 'AC': -13.7, 'AG': -14.0, 'AT': -15.0,
    'CA': -11.8, 'CC': -11.1, 'CG':  -9.1, 'CT': -14.0,
    'GA': -13.3, 'GC': -11.8, 'GG': -11.1, 'GT': -13.7,
    'TA': -11.7, 'TC': -13.3, 'TG': -11.8, 'TT': -16.0,
}

# Helix Twist (degrees)
HELT = {
    'AA': 35.6, 'AC': 34.4, 'AG': 27.7, 'AT': 31.5,
    'CA': 34.5, 'CC': 33.7, 'CG': 29.8, 'CT': 27.7,
    'GA': 36.9, 'GC': 40.0, 'GG': 33.7, 'GT': 34.4,
    'TA': 36.0, 'TC': 36.9, 'TG': 34.5, 'TT': 35.6,
}


def encode_dna_shape(sequence):
    """
    Encode DNA shape features from sequence.
    Returns (4, seq_len-1) array: MGW, Roll, ProT, HelT per dinucleotide step.
    """
    seq = sequence.upper()
    n = len(seq) - 1
    shape = np.zeros((4, n), dtype=np.float32)

    for i in range(n):
        di = seq[i:i+2]
        if all(c in 'ACGT' for c in di):
            shape[0, i] = MGW.get(di, 0)
            shape[1, i] = ROLL.get(di, 0)
            shape[2, i] = PROT.get(di, 0) / 16.0  # normalize
            shape[3, i] = (HELT.get(di, 34.0) - 34.0) / 5.0  # normalize

    # Pad to seq_len
    shape = np.pad(shape, ((0, 0), (0, 1)), mode='edge')
    return shape


def sequence_complexity(sequence, window=50, stride=1):
    """Shannon entropy in sliding windows. Low entropy = repetitive/fragile."""
    seq = sequence.upper()
    n = len(seq)
    entropy = np.zeros(n, dtype=np.float32)

    for i in range(0, n - window + 1, stride):
        window_seq = seq[i:i+window]
        counts = np.array([window_seq.count(c) for c in 'ACGT'], dtype=np.float32)
        counts = counts / counts.sum()
        counts = counts[counts > 0]
        h = -np.sum(counts * np.log2(counts))
        # Assign entropy to center of window
        center = i + window // 2
        if center < n:
            entropy[center] = h

    # Fill edges
    entropy[:window//2] = entropy[window//2]
    entropy[-(window//2):] = entropy[-(window//2+1)]
    return entropy.reshape(1, -1)  # (1, seq_len)


def strand_symmetric_onehot(seq_fwd, seq_rc):
    """Average one-hot encoding of forward and reverse complement."""
    oh_fwd = one_hot_encode(seq_fwd)
    oh_rc = one_hot_encode(seq_rc)
    return (oh_fwd + oh_rc) / 2.0


# ---------------------------------------------------------------------------
# Dataset with structural features
# ---------------------------------------------------------------------------

class StructuralDataset(Dataset):
    """
    Dataset with multiple encoding channels:
    - One-hot (4 channels)
    - DNA shape (4 channels: MGW, Roll, ProT, HelT)
    - Sequence complexity (1 channel)
    Total: 9 channels per position
    """

    def __init__(self, fasta_path, mode='train', use_symmetric=False,
                 max_samples=None):
        all_records = parse_fasta(fasta_path)
        self.mode = mode
        self.use_symmetric = use_symmetric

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

    def _encode(self, seq_fwd, seq_rc=None):
        """Encode a sequence with all features."""
        if self.use_symmetric and seq_rc is not None:
            oh = strand_symmetric_onehot(seq_fwd, seq_rc)  # (4, L)
        else:
            oh = one_hot_encode(seq_fwd)  # (4, L)

        shape = encode_dna_shape(seq_fwd)     # (4, L)
        complexity = sequence_complexity(seq_fwd)  # (1, L)
        return np.concatenate([oh, shape, complexity], axis=0)  # (9, L)

    def __len__(self):
        return len(self.sites)

    def __getitem__(self, idx):
        seq0, seq1, label = self.sites[idx]
        y = torch.tensor(label, dtype=torch.float32)

        if self.mode == 'train':
            if torch.rand(1).item() < 0.5:
                x = self._encode(seq0, seq1 if self.use_symmetric else None)
            else:
                x = self._encode(seq1, seq0 if self.use_symmetric else None)
            return torch.from_numpy(x), y
        else:
            # Eval: return both for TTA
            x0 = self._encode(seq0, seq1 if self.use_symmetric else None)
            x1 = self._encode(seq1, seq0 if self.use_symmetric else None)
            return torch.from_numpy(x0), torch.from_numpy(x1), y

    @property
    def pos_weight(self):
        n_pos = self.labels.sum()
        n_neg = len(self.labels) - n_pos
        return n_neg / max(n_pos, 1)

    @property
    def class_counts(self):
        n_pos = int(self.labels.sum())
        return {'pos': n_pos, 'neg': len(self.labels) - n_pos}


# ---------------------------------------------------------------------------
# CNN for structural features (9 input channels)
# ---------------------------------------------------------------------------

class StructuralCNN(nn.Module):
    """CNN with 9 input channels (one-hot + DNA shape + complexity)."""

    def __init__(self, in_channels=9, dropout=0.2):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, 128, kernel_size=19, padding=9)
        self.bn1 = nn.BatchNorm1d(128)
        self.conv2 = nn.Conv1d(128, 256, kernel_size=11, padding=5)
        self.bn2 = nn.BatchNorm1d(256)
        self.conv3 = nn.Conv1d(256, 256, kernel_size=7, padding=3)
        self.bn3 = nn.BatchNorm1d(256)
        self.conv4 = nn.Conv1d(256, 512, kernel_size=5, padding=2)
        self.bn4 = nn.BatchNorm1d(512)
        self.pool4 = nn.MaxPool1d(4)
        self.pool5 = nn.MaxPool1d(5)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 5, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        x = self.dropout(self.pool4(F.relu(self.bn1(self.conv1(x)))))
        x = self.dropout(self.pool4(F.relu(self.bn2(self.conv2(x)))))
        x = self.dropout(self.pool5(F.relu(self.bn3(self.conv3(x)))))
        x = self.dropout(self.pool5(F.relu(self.bn4(self.conv4(x)))))
        return self.head(x)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def get_cosine_warmup_scheduler(optimizer, warmup_epochs, total_epochs, steps_per_epoch):
    warmup_steps = warmup_epochs * steps_per_epoch
    total_steps = total_epochs * steps_per_epoch
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + math.cos(math.pi * progress))
    return LambdaLR(optimizer, lr_lambda)


def make_weighted_sampler(labels):
    n_pos = labels.sum()
    n_neg = len(labels) - n_pos
    weights = np.where(labels == 1, 1.0 / max(n_pos, 1), 1.0 / max(n_neg, 1))
    return WeightedRandomSampler(
        torch.from_numpy(weights).double(), len(labels), replacement=True)


def find_optimal_threshold(probs, labels):
    best_f1, best_thresh = 0, 0.5
    for thresh in np.arange(0.05, 0.95, 0.01):
        f = f1_score(labels, (probs >= thresh).astype(int), zero_division=0)
        if f > best_f1:
            best_f1, best_thresh = f, thresh
    return best_thresh, best_f1


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', default='VISDB')
    p.add_argument('--virus', default='HPV')
    p.add_argument('--symmetric', action='store_true',
                   help='Use strand-symmetric encoding')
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
        sym = '_symmetric' if args.symmetric else ''
        args.exp_name = f'{args.virus}_structural_cnn{sym}'

    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    device = torch.device(f'cuda:{args.gpu}')
    exp_dir = os.path.join(args.output_dir, args.exp_name)
    os.makedirs(exp_dir, exist_ok=True)

    with open(os.path.join(exp_dir, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    # Data
    fasta_dir = os.path.join(args.data_dir, args.virus, 'fasta')
    print(f"Loading {args.virus} data with structural features "
          f"(symmetric={args.symmetric})...")

    loaders = {}
    for split in ['train', 'val', 'test']:
        fasta_path = os.path.join(fasta_dir, f'{args.virus}_{split}_combined.fa')
        mode = 'train' if split == 'train' else 'eval'
        ds = StructuralDataset(fasta_path, mode=mode,
                               use_symmetric=args.symmetric,
                               max_samples=args.max_samples)
        counts = ds.class_counts
        print(f"  {split}: {len(ds)} sites "
              f"(pos={counts['pos']}, neg={counts['neg']})")

        if split == 'train':
            sampler = make_weighted_sampler(ds.labels)
            loaders[split] = DataLoader(
                ds, batch_size=args.batch_size, sampler=sampler,
                num_workers=args.num_workers, pin_memory=True, drop_last=True)
        else:
            loaders[split] = DataLoader(
                ds, batch_size=args.batch_size, shuffle=False,
                num_workers=args.num_workers, pin_memory=True)

    # Model
    model = StructuralCNN(in_channels=9, dropout=args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: StructuralCNN ({n_params:,} params, 9 input channels)")

    criterion = nn.BCEWithLogitsLoss()
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = len(loaders['train'])
    scheduler = get_cosine_warmup_scheduler(
        optimizer, args.warmup_epochs, args.epochs, steps_per_epoch)

    # Train
    best_auprc = 0
    print(f"\nTraining for {args.epochs} epochs...")
    print(f"{'Epoch':>5} {'Train Loss':>11} {'Val Loss':>9} "
          f"{'AUROC':>7} {'AUPRC':>7} {'F1':>7} {'LR':>10}")
    print('-' * 70)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, n_batches = 0, 0
        t0 = time.time()
        for x, y in loaders['train']:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x).squeeze(-1)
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
            for x0, x1, y in loaders['val']:
                x0, x1, y = x0.to(device), x1.to(device), y.to(device)
                p0 = torch.sigmoid(model(x0).squeeze(-1))
                p1 = torch.sigmoid(model(x1).squeeze(-1))
                avg = (p0 + p1) / 2
                loss = criterion(model(x0).squeeze(-1), y)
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

        if auprc > best_auprc:
            best_auprc = auprc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_auprc': float(auprc),
                'val_auroc': float(auroc),
            }, os.path.join(exp_dir, 'best_model.pt'))

    # Test
    print(f"\n{'='*70}")
    ckpt = torch.load(os.path.join(exp_dir, 'best_model.pt'), weights_only=True)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f"Best: epoch {ckpt['epoch']} (val AUPRC={ckpt['val_auprc']:.4f})")

    opt_thresh, opt_f1 = find_optimal_threshold(probs, labels)
    print(f"Optimal threshold: {opt_thresh:.2f}")

    model.eval()
    test_probs, test_labels = [], []
    with torch.no_grad():
        for x0, x1, y in loaders['test']:
            x0, x1, y = x0.to(device), x1.to(device), y.to(device)
            p0 = torch.sigmoid(model(x0).squeeze(-1))
            p1 = torch.sigmoid(model(x1).squeeze(-1))
            test_probs.append(((p0 + p1) / 2).cpu())
            test_labels.append(y.cpu())

    test_probs = torch.cat(test_probs).numpy()
    test_labels = torch.cat(test_labels).numpy()

    auroc = roc_auc_score(test_labels, test_probs)
    auprc = average_precision_score(test_labels, test_probs)
    preds = (test_probs >= 0.5).astype(int)
    preds_opt = (test_probs >= opt_thresh).astype(int)

    print(f"\nTest Results (threshold=0.50):")
    print(f"  AUROC:     {auroc:.4f}")
    print(f"  AUPRC:     {auprc:.4f}")
    print(f"  F1:        {f1_score(test_labels, preds):.4f}")

    cm = confusion_matrix(test_labels, preds_opt)
    print(f"\nTest Results (threshold={opt_thresh:.2f}):")
    print(f"  F1:        {f1_score(test_labels, preds_opt):.4f}")
    print(f"  Precision: {precision_score(test_labels, preds_opt, zero_division=0):.4f}")
    print(f"  Recall:    {recall_score(test_labels, preds_opt, zero_division=0):.4f}")
    print(f"  Confusion Matrix:\n    TN={cm[0,0]}  FP={cm[0,1]}\n"
          f"    FN={cm[1,0]}  TP={cm[1,1]}")

    results = {
        'auroc': float(auroc), 'auprc': float(auprc),
        'f1_optimal': float(f1_score(test_labels, preds_opt)),
        'optimal_threshold': float(opt_thresh),
        'best_epoch': int(ckpt['epoch']),
    }
    with open(os.path.join(exp_dir, 'test_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {exp_dir}/")


if __name__ == '__main__':
    main()
