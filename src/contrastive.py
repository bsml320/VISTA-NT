"""
Phase 3: Contrastive pre-training for VIS prediction.
SimCLR-style: learn DNA sequence embeddings where augmented views
of the same site are similar, then fine-tune for classification.

Usage:
    # Stage 1: Contrastive pre-training
    python src/contrastive.py pretrain --virus HPV,HBV,HIV,HTLV --epochs 30

    # Stage 2: Fine-tune for classification
    python src/contrastive.py finetune --virus HPV,HBV,HIV,HTLV --pretrained runs/ALL_contrastive/encoder.pt
"""

import argparse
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
# DNA Augmentations
# ---------------------------------------------------------------------------

def augment_mask(sequence, mask_prob=0.15):
    """Randomly mask nucleotides with N (zero in one-hot)."""
    seq = list(sequence)
    for i in range(len(seq)):
        if np.random.random() < mask_prob:
            seq[i] = 'N'
    return ''.join(seq)


def augment_shift(sequence, max_shift=50):
    """Random circular shift of the sequence."""
    shift = np.random.randint(-max_shift, max_shift + 1)
    if shift > 0:
        return sequence[-shift:] + sequence[:-shift]
    elif shift < 0:
        return sequence[-shift:] + sequence[:-shift]
    return sequence


def augment_mutate(sequence, mut_prob=0.05):
    """Random single nucleotide mutations."""
    nucs = 'ACGT'
    seq = list(sequence)
    for i in range(len(seq)):
        if np.random.random() < mut_prob:
            seq[i] = nucs[np.random.randint(4)]
    return ''.join(seq)


# ---------------------------------------------------------------------------
# Contrastive Dataset: returns two augmented views per site
# ---------------------------------------------------------------------------

class ContrastiveDataset(Dataset):
    """Each item returns two augmented views of the same genomic site."""

    def __init__(self, fasta_path, mask_prob=0.15, mut_prob=0.05,
                 max_shift=50, max_samples=None):
        all_records = parse_fasta(fasta_path)
        self.mask_prob = mask_prob
        self.mut_prob = mut_prob
        self.max_shift = max_shift

        # Group into sites (rc=0, rc=1 pairs)
        self.sites = []
        for i in range(0, len(all_records), 2):
            _, seq0 = all_records[i]
            _, seq1 = all_records[i + 1]
            self.sites.append((seq0, seq1))

        if max_samples:
            self.sites = self.sites[:max_samples]

    def __len__(self):
        return len(self.sites)

    def _augment(self, seq):
        """Apply random augmentations to a sequence."""
        seq = augment_mutate(seq, self.mut_prob)
        seq = augment_mask(seq, self.mask_prob)
        seq = augment_shift(seq, self.max_shift)
        return one_hot_encode(seq)

    def __getitem__(self, idx):
        seq0, seq1 = self.sites[idx]

        # View 1: randomly pick strand + augment
        s1 = seq0 if np.random.random() < 0.5 else seq1
        x1 = torch.from_numpy(self._augment(s1))

        # View 2: independently pick strand + augment
        s2 = seq0 if np.random.random() < 0.5 else seq1
        x2 = torch.from_numpy(self._augment(s2))

        return x1, x2


# ---------------------------------------------------------------------------
# Encoder with projection head (for contrastive pre-training)
# ---------------------------------------------------------------------------

class CNNEncoder(nn.Module):
    """CNN backbone that outputs embeddings. Same architecture as CNNBaseline."""

    def __init__(self, embed_dim=256, dropout=0.2):
        super().__init__()
        self.conv1 = nn.Conv1d(4, 128, kernel_size=19, padding=9)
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

        self.projector = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 5, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, embed_dim),
        )

    def forward(self, x):
        x = self.dropout(self.pool4(F.relu(self.bn1(self.conv1(x)))))
        x = self.dropout(self.pool4(F.relu(self.bn2(self.conv2(x)))))
        x = self.dropout(self.pool5(F.relu(self.bn3(self.conv3(x)))))
        x = self.dropout(self.pool5(F.relu(self.bn4(self.conv4(x)))))
        return self.projector(x)  # (B, embed_dim)


class ContrastiveModel(nn.Module):
    """Encoder + projection head for SimCLR-style training."""

    def __init__(self, embed_dim=256, proj_dim=128, dropout=0.2):
        super().__init__()
        self.encoder = CNNEncoder(embed_dim=embed_dim, dropout=dropout)
        self.projection_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, proj_dim),
        )

    def forward(self, x):
        h = self.encoder(x)       # embedding
        z = self.projection_head(h)  # projection for contrastive loss
        return h, F.normalize(z, dim=-1)


def nt_xent_loss(z1, z2, temperature=0.1):
    """NT-Xent (Normalized Temperature-scaled Cross Entropy) loss."""
    B = z1.size(0)
    z = torch.cat([z1, z2], dim=0)  # (2B, D)
    sim = torch.mm(z, z.t()) / temperature  # (2B, 2B)

    # Mask out self-similarity
    mask = torch.eye(2 * B, device=z.device).bool()
    sim.masked_fill_(mask, -1e9)

    # Positive pairs: (i, i+B) and (i+B, i)
    labels = torch.cat([
        torch.arange(B, 2 * B, device=z.device),
        torch.arange(0, B, device=z.device),
    ])

    return F.cross_entropy(sim, labels)


# ---------------------------------------------------------------------------
# Classification head for fine-tuning
# ---------------------------------------------------------------------------

class ClassificationModel(nn.Module):
    """Pre-trained encoder + classification head."""

    def __init__(self, encoder, embed_dim=256, dropout=0.2):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        h = self.encoder(x)
        return self.head(h)


# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------

def get_cosine_warmup_scheduler(optimizer, warmup_epochs, total_epochs,
                                steps_per_epoch):
    warmup_steps = warmup_epochs * steps_per_epoch
    total_steps = total_epochs * steps_per_epoch

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Stage 1: Contrastive Pre-training
# ---------------------------------------------------------------------------

def pretrain(args):
    device = torch.device(f'cuda:{args.gpu}')
    exp_dir = os.path.join(args.output_dir, args.exp_name)
    os.makedirs(exp_dir, exist_ok=True)

    # Load data from all viruses
    viruses = [v.strip() for v in args.virus.split(',')]
    print(f"Loading contrastive data for: {', '.join(viruses)}")

    from torch.utils.data import ConcatDataset
    train_datasets = []
    for v in viruses:
        fasta_path = os.path.join(args.data_dir, v, 'fasta',
                                  f'{v}_train_combined.fa')
        ds = ContrastiveDataset(fasta_path, max_samples=args.max_samples)
        print(f"  {v}: {len(ds)} sites")
        train_datasets.append(ds)

    if len(train_datasets) == 1:
        train_ds = train_datasets[0]
    else:
        train_ds = ConcatDataset(train_datasets)
    print(f"  Total: {len(train_ds)} sites")

    loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True)

    # Model
    model = ContrastiveModel(
        embed_dim=args.embed_dim, proj_dim=128, dropout=args.dropout
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: ContrastiveModel ({n_params:,} params)")

    optimizer = AdamW(model.parameters(), lr=args.lr,
                      weight_decay=args.weight_decay)
    scheduler = get_cosine_warmup_scheduler(
        optimizer, args.warmup_epochs, args.epochs, len(loader))

    print(f"\nContrastive pre-training for {args.epochs} epochs...")
    print(f"{'Epoch':>5} {'Loss':>10} {'LR':>10}")
    print('-' * 35)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, n_batches = 0, 0
        t0 = time.time()

        for x1, x2 in loader:
            x1, x2 = x1.to(device), x2.to(device)
            optimizer.zero_grad()
            _, z1 = model(x1)
            _, z2 = model(x2)
            loss = nt_xent_loss(z1, z2, temperature=args.temperature)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
            n_batches += 1

        lr = optimizer.param_groups[0]['lr']
        avg_loss = total_loss / n_batches
        elapsed = time.time() - t0
        print(f"{epoch:5d} {avg_loss:10.4f} {lr:10.2e}  ({elapsed:.1f}s)")

    # Save encoder weights
    torch.save(model.encoder.state_dict(),
               os.path.join(exp_dir, 'encoder.pt'))
    torch.save(model.state_dict(),
               os.path.join(exp_dir, 'full_model.pt'))
    print(f"\nSaved encoder to {exp_dir}/encoder.pt")


# ---------------------------------------------------------------------------
# Stage 2: Fine-tune for classification
# ---------------------------------------------------------------------------

def finetune(args):
    device = torch.device(f'cuda:{args.gpu}')
    exp_dir = os.path.join(args.output_dir, args.exp_name + '_finetune')
    os.makedirs(exp_dir, exist_ok=True)

    with open(os.path.join(exp_dir, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    # Load data
    from dataset import get_dataloaders
    viruses_str = args.virus
    print(f"Loading data for: {viruses_str}")
    loaders = get_dataloaders(
        args.data_dir, viruses_str, batch_size=args.batch_size,
        num_workers=args.num_workers, use_sampler=True,
        max_samples=args.max_samples)

    # Load pre-trained encoder
    encoder = CNNEncoder(embed_dim=args.embed_dim, dropout=args.dropout)
    if args.pretrained:
        print(f"Loading pre-trained encoder: {args.pretrained}")
        encoder.load_state_dict(torch.load(args.pretrained, weights_only=True))

    model = ClassificationModel(
        encoder, embed_dim=args.embed_dim, dropout=args.dropout
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: ClassificationModel ({n_params:,} params)")

    criterion = nn.BCEWithLogitsLoss()
    optimizer = AdamW(model.parameters(), lr=args.lr,
                      weight_decay=args.weight_decay)
    scheduler = get_cosine_warmup_scheduler(
        optimizer, args.warmup_epochs, args.epochs, len(loaders['train']))

    best_auprc = 0
    history = []

    print(f"\nFine-tuning for {args.epochs} epochs...")
    print(f"{'Epoch':>5} {'Train Loss':>11} {'Val Loss':>9} "
          f"{'AUROC':>7} {'AUPRC':>7} {'F1':>7} {'LR':>10}")
    print('-' * 70)

    for epoch in range(1, args.epochs + 1):
        # Train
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

        # Eval (with TTA)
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

        all_probs = torch.cat(all_probs).numpy()
        all_labels = torch.cat(all_labels).numpy()

        auroc = roc_auc_score(all_labels, all_probs)
        auprc = average_precision_score(all_labels, all_probs)
        preds = (all_probs >= 0.5).astype(int)
        f1 = f1_score(all_labels, preds)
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

    # Find optimal threshold on val
    best_f1, best_thresh = 0, 0.5
    for thresh in np.arange(0.05, 0.95, 0.01):
        f = f1_score(all_labels, (all_probs >= thresh).astype(int), zero_division=0)
        if f > best_f1:
            best_f1, best_thresh = f, thresh
    print(f"Optimal threshold: {best_thresh:.2f} (val F1={best_f1:.4f})")

    # Test eval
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
    preds_opt = (test_probs >= best_thresh).astype(int)
    f1_opt = f1_score(test_labels, preds_opt)
    cm = confusion_matrix(test_labels, preds_opt)

    print(f"\nTest Results:")
    print(f"  AUROC:     {auroc:.4f}")
    print(f"  AUPRC:     {auprc:.4f}")
    print(f"  F1 (t={best_thresh:.2f}): {f1_opt:.4f}")
    print(f"  Confusion Matrix:\n    TN={cm[0,0]}  FP={cm[0,1]}\n"
          f"    FN={cm[1,0]}  TP={cm[1,1]}")

    results = {
        'auroc': float(auroc), 'auprc': float(auprc),
        'f1_optimal': float(f1_opt),
        'optimal_threshold': float(best_thresh),
        'best_epoch': int(ckpt['epoch']),
    }
    with open(os.path.join(exp_dir, 'test_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {exp_dir}/")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='stage')

    # Pretrain
    pre = sub.add_parser('pretrain')
    pre.add_argument('--data_dir', default='VISDB')
    pre.add_argument('--virus', default='HPV,HBV,HIV,HTLV')
    pre.add_argument('--epochs', type=int, default=30)
    pre.add_argument('--batch_size', type=int, default=256)
    pre.add_argument('--lr', type=float, default=1e-3)
    pre.add_argument('--weight_decay', type=float, default=1e-4)
    pre.add_argument('--warmup_epochs', type=int, default=3)
    pre.add_argument('--embed_dim', type=int, default=256)
    pre.add_argument('--dropout', type=float, default=0.2)
    pre.add_argument('--temperature', type=float, default=0.1)
    pre.add_argument('--gpu', type=int, default=0)
    pre.add_argument('--num_workers', type=int, default=8)
    pre.add_argument('--max_samples', type=int, default=None)
    pre.add_argument('--exp_name', default='ALL_contrastive')
    pre.add_argument('--output_dir', default='runs')

    # Finetune
    ft = sub.add_parser('finetune')
    ft.add_argument('--data_dir', default='VISDB')
    ft.add_argument('--virus', default='HPV,HBV,HIV,HTLV')
    ft.add_argument('--pretrained', type=str, required=True,
                    help='Path to pre-trained encoder.pt')
    ft.add_argument('--epochs', type=int, default=50)
    ft.add_argument('--batch_size', type=int, default=256)
    ft.add_argument('--lr', type=float, default=5e-4)
    ft.add_argument('--weight_decay', type=float, default=1e-4)
    ft.add_argument('--warmup_epochs', type=int, default=3)
    ft.add_argument('--embed_dim', type=int, default=256)
    ft.add_argument('--dropout', type=float, default=0.3)
    ft.add_argument('--gpu', type=int, default=0)
    ft.add_argument('--num_workers', type=int, default=8)
    ft.add_argument('--max_samples', type=int, default=None)
    ft.add_argument('--exp_name', default='ALL_contrastive')
    ft.add_argument('--output_dir', default='runs')

    args = p.parse_args()
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    if args.stage == 'pretrain':
        pretrain(args)
    elif args.stage == 'finetune':
        finetune(args)
    else:
        p.print_help()


if __name__ == '__main__':
    main()
