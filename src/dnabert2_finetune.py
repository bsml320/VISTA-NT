"""
Fine-tune DNABERT-2 for VIS prediction.
Uses pre-trained DNA language model with a classification head.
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
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from transformers import AutoTokenizer, AutoModel, AutoModelForMaskedLM
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    precision_score, recall_score, confusion_matrix,
)

sys.path.insert(0, os.path.dirname(__file__))
from dataset import parse_fasta, parse_header


# ---------------------------------------------------------------------------
# Dataset: tokenized DNA sequences for DNABERT-2
# ---------------------------------------------------------------------------

class DNABERT2Dataset(Dataset):
    """Site-level dataset with DNABERT-2 tokenization."""

    def __init__(self, fasta_path, tokenizer, max_length=512,
                 mode='train', max_samples=None):
        all_records = parse_fasta(fasta_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.mode = mode

        # Group into sites (rc=0, rc=1 pairs)
        self.sites = []
        for i in range(0, len(all_records), 2):
            header0, seq0 = all_records[i]
            header1, seq1 = all_records[i + 1]
            info = parse_header(header0)
            label = 1 if info['type'] == 'pos' else 0
            self.sites.append((seq0, seq1, label))

        if max_samples:
            self.sites = self.sites[:max_samples]

        self.labels = np.array([s[2] for s in self.sites], dtype=np.int64)

    def __len__(self):
        return len(self.sites)

    def __getitem__(self, idx):
        seq0, seq1, label = self.sites[idx]
        y = torch.tensor(label, dtype=torch.float32)

        if self.mode == 'train':
            seq = seq0 if torch.rand(1).item() < 0.5 else seq1
            tokens = self.tokenizer(
                seq, return_tensors='pt', padding='max_length',
                truncation=True, max_length=self.max_length,
            )
            return {k: v.squeeze(0) for k, v in tokens.items()}, y
        else:
            tok0 = self.tokenizer(
                seq0, return_tensors='pt', padding='max_length',
                truncation=True, max_length=self.max_length,
            )
            tok1 = self.tokenizer(
                seq1, return_tensors='pt', padding='max_length',
                truncation=True, max_length=self.max_length,
            )
            return (
                {k: v.squeeze(0) for k, v in tok0.items()},
                {k: v.squeeze(0) for k, v in tok1.items()},
                y,
            )


# ---------------------------------------------------------------------------
# Model: DNABERT-2 + classification head
# ---------------------------------------------------------------------------

class DNAFoundationClassifier(nn.Module):
    def __init__(self, model_name='InstaDeepAI/nucleotide-transformer-v2-50m-multi-species',
                 dropout=0.1, freeze_layers=0):
        super().__init__()
        # Load as MLM model and extract the base encoder
        mlm_model = AutoModelForMaskedLM.from_pretrained(
            model_name, trust_remote_code=True,
        )
        # Get the base encoder (ESM model inside the MLM wrapper)
        if hasattr(mlm_model, 'esm'):
            self.encoder = mlm_model.esm
        else:
            self.encoder = mlm_model.base_model
        hidden_size = mlm_model.config.hidden_size
        del mlm_model  # free MLM head memory

        # Freeze lower layers for efficient fine-tuning
        if freeze_layers > 0:
            if hasattr(self.encoder, 'embeddings'):
                for param in self.encoder.embeddings.parameters():
                    param.requires_grad = False
            if hasattr(self.encoder, 'encoder') and hasattr(self.encoder.encoder, 'layer'):
                for i, layer in enumerate(self.encoder.encoder.layer):
                    if i < freeze_layers:
                        for param in layer.parameters():
                            param.requires_grad = False

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def forward(self, input_ids, attention_mask, **kwargs):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # Mean pooling over non-padding tokens
        hidden = outputs.last_hidden_state  # (B, L, H)
        mask = attention_mask.unsqueeze(-1).float()  # (B, L, 1)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return self.head(pooled)  # (B, 1)


# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------

def get_cosine_warmup_scheduler(optimizer, warmup_steps, total_steps):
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


def train_one_epoch(model, loader, criterion, optimizer, scheduler, device):
    model.train()
    total_loss, n_batches = 0, 0
    for batch in loader:
        tokens, y = batch
        tokens = {k: v.to(device) for k, v in tokens.items()}
        y = y.to(device)

        optimizer.zero_grad()
        logits = model(**tokens).squeeze(-1)
        loss = criterion(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / n_batches


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    all_probs, all_labels = [], []
    total_loss, n_batches = 0, 0

    for batch in loader:
        tok0, tok1, y = batch
        tok0 = {k: v.to(device) for k, v in tok0.items()}
        tok1 = {k: v.to(device) for k, v in tok1.items()}
        y = y.to(device)

        logits0 = model(**tok0).squeeze(-1)
        logits1 = model(**tok1).squeeze(-1)
        avg_probs = (torch.sigmoid(logits0) + torch.sigmoid(logits1)) / 2

        loss = criterion(logits0, y)
        total_loss += loss.item()
        n_batches += 1
        all_probs.append(avg_probs.cpu())
        all_labels.append(y.cpu())

    all_probs = torch.cat(all_probs).numpy()
    all_labels = torch.cat(all_labels).numpy()

    auroc = roc_auc_score(all_labels, all_probs)
    auprc = average_precision_score(all_labels, all_probs)
    preds = (all_probs >= 0.5).astype(int)

    return {
        'loss': total_loss / n_batches,
        'auroc': float(auroc),
        'auprc': float(auprc),
        'f1': float(f1_score(all_labels, preds)),
        'precision': float(precision_score(all_labels, preds, zero_division=0)),
        'recall': float(recall_score(all_labels, preds, zero_division=0)),
        'probs': all_probs,
        'labels': all_labels,
    }


def find_optimal_threshold(probs, labels):
    best_f1, best_thresh = 0, 0.5
    for thresh in np.arange(0.05, 0.95, 0.01):
        f = f1_score(labels, (probs >= thresh).astype(int), zero_division=0)
        if f > best_f1:
            best_f1, best_thresh = f, thresh
    return best_thresh, best_f1


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', default='VISDB')
    p.add_argument('--virus', default='HPV')
    p.add_argument('--model_name', default='InstaDeepAI/nucleotide-transformer-v2-50m-multi-species')
    p.add_argument('--max_length', type=int, default=512)
    p.add_argument('--freeze_layers', type=int, default=4,
                   help='Freeze first N transformer layers')
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--lr', type=float, default=2e-5)
    p.add_argument('--warmup_ratio', type=float, default=0.1)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--max_samples', type=int, default=None)
    p.add_argument('--exp_name', default='HPV_dnabert2')
    p.add_argument('--output_dir', default='runs')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device(f'cuda:{args.gpu}')
    exp_dir = os.path.join(args.output_dir, args.exp_name)
    os.makedirs(exp_dir, exist_ok=True)

    with open(os.path.join(exp_dir, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    # Tokenizer
    print(f"Loading tokenizer: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name, trust_remote_code=True)

    # Data — supports multi-virus via comma-separated names
    viruses = [v.strip() for v in args.virus.split(',')]
    print(f"Loading datasets for: {', '.join(viruses)}")

    def load_multi_virus(split, mode):
        datasets = []
        for v in viruses:
            base_name = v.split('_')[0] if '_' in v else v
            fasta_path = os.path.join(args.data_dir, v, 'fasta',
                                      f'{base_name}_{split}_combined.fa')
            datasets.append(DNABERT2Dataset(
                fasta_path, tokenizer, args.max_length,
                mode=mode, max_samples=args.max_samples))
        if len(datasets) == 1:
            return datasets[0]
        # Concatenate
        from torch.utils.data import ConcatDataset
        combined = ConcatDataset(datasets)
        combined.labels = np.concatenate([ds.labels for ds in datasets])
        return combined

    train_ds = load_multi_virus('train', 'train')
    val_ds = load_multi_virus('val', 'eval')
    test_ds = load_multi_virus('test', 'eval')

    for name, ds in [('train', train_ds), ('val', val_ds), ('test', test_ds)]:
        c = ds.labels.sum()
        print(f"  {name}: {len(ds)} sites (pos={c}, neg={len(ds)-c})")

    sampler = make_weighted_sampler(train_ds.labels)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, sampler=sampler,
        num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True)

    # Model
    print(f"Loading model: {args.model_name} (freeze_layers={args.freeze_layers})")
    model = DNAFoundationClassifier(
        args.model_name, dropout=args.dropout,
        freeze_layers=args.freeze_layers).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total params: {n_params:,}, Trainable: {n_trainable:,}")

    # Optimizer
    criterion = nn.BCEWithLogitsLoss()
    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_warmup_scheduler(optimizer, warmup_steps, total_steps)

    # Train
    best_auprc = 0
    history = []
    print(f"\nTraining for {args.epochs} epochs ({total_steps} steps, "
          f"{warmup_steps} warmup)...")
    print(f"{'Epoch':>5} {'Train Loss':>11} {'Val Loss':>9} "
          f"{'AUROC':>7} {'AUPRC':>7} {'F1':>7} {'LR':>10}")
    print('-' * 70)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler, device)
        val_metrics = evaluate(model, val_loader, criterion, device)
        lr = optimizer.param_groups[0]['lr']
        elapsed = time.time() - t0

        print(f"{epoch:5d} {train_loss:11.4f} {val_metrics['loss']:9.4f} "
              f"{val_metrics['auroc']:7.4f} {val_metrics['auprc']:7.4f} "
              f"{val_metrics['f1']:7.4f} {lr:10.2e}  ({elapsed:.1f}s)")

        record = {
            'epoch': epoch, 'train_loss': train_loss,
            'val_loss': val_metrics['loss'],
            'val_auroc': val_metrics['auroc'],
            'val_auprc': val_metrics['auprc'],
            'val_f1': val_metrics['f1'], 'lr': lr,
        }
        history.append(record)

        if val_metrics['auprc'] > best_auprc:
            best_auprc = val_metrics['auprc']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_auprc': val_metrics['auprc'],
                'val_auroc': val_metrics['auroc'],
            }, os.path.join(exp_dir, 'best_model.pt'))

    with open(os.path.join(exp_dir, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    # Test
    print(f"\n{'='*70}")
    ckpt = torch.load(os.path.join(exp_dir, 'best_model.pt'), weights_only=True)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f"Best model: epoch {ckpt['epoch']} (val AUPRC={ckpt['val_auprc']:.4f})")

    val_metrics = evaluate(model, val_loader, criterion, device)
    opt_thresh, opt_f1 = find_optimal_threshold(
        val_metrics['probs'], val_metrics['labels'])
    print(f"Optimal threshold (val): {opt_thresh:.2f} (F1={opt_f1:.4f})")

    test_metrics = evaluate(model, test_loader, criterion, device)
    print(f"\nTest Results (threshold=0.50):")
    print(f"  AUROC:     {test_metrics['auroc']:.4f}")
    print(f"  AUPRC:     {test_metrics['auprc']:.4f}")
    print(f"  F1:        {test_metrics['f1']:.4f}")
    print(f"  Precision: {test_metrics['precision']:.4f}")
    print(f"  Recall:    {test_metrics['recall']:.4f}")

    cm = confusion_matrix(test_metrics['labels'],
                          (test_metrics['probs'] >= 0.5).astype(int))
    print(f"  Confusion Matrix:\n    TN={cm[0,0]}  FP={cm[0,1]}\n"
          f"    FN={cm[1,0]}  TP={cm[1,1]}")

    preds_opt = (test_metrics['probs'] >= opt_thresh).astype(int)
    f1_opt = f1_score(test_metrics['labels'], preds_opt)
    cm_opt = confusion_matrix(test_metrics['labels'], preds_opt)
    print(f"\nTest Results (threshold={opt_thresh:.2f}):")
    print(f"  F1:        {f1_opt:.4f}")
    print(f"  Confusion Matrix:\n    TN={cm_opt[0,0]}  FP={cm_opt[0,1]}\n"
          f"    FN={cm_opt[1,0]}  TP={cm_opt[1,1]}")

    results = {
        'auroc': test_metrics['auroc'],
        'auprc': test_metrics['auprc'],
        'f1_default': test_metrics['f1'],
        'f1_optimal': float(f1_opt),
        'optimal_threshold': float(opt_thresh),
        'best_epoch': int(ckpt['epoch']),
    }
    with open(os.path.join(exp_dir, 'test_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {exp_dir}/")


if __name__ == '__main__':
    main()
