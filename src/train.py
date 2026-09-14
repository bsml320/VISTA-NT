"""
Training and evaluation script for VIS prediction models.
Usage:
    python src/train.py --model cnn --epochs 50
    python src/train.py --model transformer --epochs 50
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
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    precision_score, recall_score, confusion_matrix,
)

from dataset import get_dataloaders
from models import build_model


def parse_args():
    p = argparse.ArgumentParser(description='Train VIS prediction model')
    # Data
    p.add_argument('--data_dir', type=str, default='VISDB',
                   help='Path to VISDB directory')
    p.add_argument('--virus', type=str, default='HPV')
    p.add_argument('--max_samples', type=int, default=None,
                   help='Limit samples per split (for debugging)')

    # Model
    p.add_argument('--model', type=str, default='cnn',
                   choices=['cnn', 'transformer', 'position_cnn', 'dual_cnn'])
    p.add_argument('--num_filters', type=int, default=256,
                   help='CNN: number of filters per layer')
    p.add_argument('--num_layers', type=int, default=4,
                   help='Number of conv/transformer layers')
    p.add_argument('--kernel_size', type=int, default=7,
                   help='CNN: convolution kernel size')
    p.add_argument('--embed_dim', type=int, default=256,
                   help='Transformer: embedding dimension')
    p.add_argument('--num_heads', type=int, default=8,
                   help='Transformer: attention heads')
    p.add_argument('--patch_size', type=int, default=20,
                   help='Transformer: patch size in bp')
    p.add_argument('--dropout', type=float, default=0.2)

    # Training
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch_size', type=int, default=512)
    p.add_argument('--lr', type=float, default=3e-3)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--warmup_epochs', type=int, default=5,
                   help='Number of warmup epochs')
    p.add_argument('--loss', type=str, default='focal',
                   choices=['bce', 'focal'],
                   help='Loss function: bce (weighted) or focal')
    p.add_argument('--focal_alpha', type=float, default=0.75,
                   help='Focal loss alpha (weight for positive class)')
    p.add_argument('--focal_gamma', type=float, default=2.0,
                   help='Focal loss gamma (focusing parameter)')
    p.add_argument('--use_sampler', action='store_true',
                   help='Use weighted random sampler instead of pos_weight')
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--gpu', type=int, default=0,
                   help='GPU device index')

    # Output
    p.add_argument('--output_dir', type=str, default='runs',
                   help='Directory for checkpoints and logs')
    p.add_argument('--exp_name', type=str, default=None,
                   help='Experiment name (auto-generated if not set)')

    p.add_argument('--seed', type=int, default=42)
    return p.parse_args()


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class FocalLoss(nn.Module):
    """Focal Loss for imbalanced binary classification."""

    def __init__(self, alpha=0.75, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        probs = torch.sigmoid(logits)
        p_t = targets * probs + (1 - targets) * (1 - probs)
        alpha_t = targets * self.alpha + (1 - targets) * (1 - self.alpha)
        focal_weight = alpha_t * (1 - p_t) ** self.gamma
        return (focal_weight * bce).mean()


def get_cosine_warmup_scheduler(optimizer, warmup_epochs, total_epochs,
                                steps_per_epoch):
    """Cosine annealing with linear warmup, stepping per batch."""
    warmup_steps = warmup_epochs * steps_per_epoch
    total_steps = total_epochs * steps_per_epoch

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, lr_lambda)


def train_one_epoch(model, loader, criterion, optimizer, scheduler, device):
    model.train()
    total_loss = 0
    n_batches = 0

    for x, y in loader:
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

    return total_loss / n_batches


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """
    Evaluate with test-time augmentation: predict both rc=0 and rc=1,
    average probabilities per site.
    """
    model.eval()
    all_probs, all_labels = [], []
    total_loss = 0
    n_batches = 0

    for batch in loader:
        x0, x1, y = batch
        x0, x1, y = x0.to(device), x1.to(device), y.to(device)

        # Predict both strands
        logits0 = model(x0).squeeze(-1)
        logits1 = model(x1).squeeze(-1)

        # Average probabilities (TTA)
        probs0 = torch.sigmoid(logits0)
        probs1 = torch.sigmoid(logits1)
        avg_probs = (probs0 + probs1) / 2

        # Loss on forward strand only (for monitoring)
        loss = criterion(logits0, y)
        total_loss += loss.item()
        n_batches += 1

        all_probs.append(avg_probs.cpu())
        all_labels.append(y.cpu())

    all_probs = torch.cat(all_probs).numpy()
    all_labels = torch.cat(all_labels).numpy()

    # Metrics
    auroc = roc_auc_score(all_labels, all_probs)
    auprc = average_precision_score(all_labels, all_probs)
    preds = (all_probs >= 0.5).astype(int)
    f1 = f1_score(all_labels, preds)
    precision = precision_score(all_labels, preds, zero_division=0)
    recall = recall_score(all_labels, preds, zero_division=0)

    return {
        'loss': total_loss / n_batches,
        'auroc': float(auroc),
        'auprc': float(auprc),
        'f1': float(f1),
        'precision': float(precision),
        'recall': float(recall),
        'probs': all_probs,
        'labels': all_labels,
    }


def find_optimal_threshold(probs, labels):
    """Find threshold that maximizes F1 on given predictions."""
    best_f1, best_thresh = 0, 0.5
    for thresh in np.arange(0.05, 0.95, 0.01):
        preds = (probs >= thresh).astype(int)
        f = f1_score(labels, preds, zero_division=0)
        if f > best_f1:
            best_f1 = f
            best_thresh = thresh
    return best_thresh, best_f1


def main():
    args = parse_args()
    set_seed(args.seed)

    # Experiment name
    if args.exp_name is None:
        args.exp_name = f"{args.virus}_{args.model}_{args.loss}"
    exp_dir = os.path.join(args.output_dir, args.exp_name)
    os.makedirs(exp_dir, exist_ok=True)

    # Save config
    with open(os.path.join(exp_dir, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    # Device
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Data
    print(f"Loading {args.virus} FASTA data...")
    loaders = get_dataloaders(
        args.data_dir, args.virus,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_sampler=args.use_sampler,
        max_samples=args.max_samples,
    )
    pos_weight = loaders['pos_weight']
    print(f"  pos_weight: {pos_weight:.2f}")

    # Model
    model_kwargs = {'dropout': args.dropout}
    if args.model == 'transformer':
        model_kwargs.update(dict(
            patch_size=args.patch_size,
            embed_dim=args.embed_dim,
            num_heads=args.num_heads,
            num_layers=args.num_layers,
            ff_dim=args.embed_dim * 2,
        ))

    model = build_model(args.model, **model_kwargs).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {args.model} ({n_params:,} parameters)")

    # Loss
    if args.loss == 'focal':
        criterion = FocalLoss(alpha=args.focal_alpha, gamma=args.focal_gamma)
        print(f"Loss: Focal (alpha={args.focal_alpha}, gamma={args.focal_gamma})")
    else:
        if args.use_sampler:
            # Sampler already balances batches, no pos_weight needed
            criterion = nn.BCEWithLogitsLoss()
            print(f"Loss: BCE (balanced via sampler)")
        else:
            criterion = nn.BCEWithLogitsLoss(
                pos_weight=torch.tensor([pos_weight], device=device)
            )
            print(f"Loss: BCE (pos_weight={pos_weight:.2f})")

    # Optimizer & scheduler with warmup
    optimizer = AdamW(model.parameters(), lr=args.lr,
                      weight_decay=args.weight_decay)
    steps_per_epoch = len(loaders['train'])
    scheduler = get_cosine_warmup_scheduler(
        optimizer, args.warmup_epochs, args.epochs, steps_per_epoch
    )
    print(f"Scheduler: cosine with {args.warmup_epochs} epoch warmup, "
          f"{steps_per_epoch} steps/epoch")

    # Training loop
    best_val_auprc = 0
    history = []

    print(f"\nTraining for {args.epochs} epochs...")
    print(f"{'Epoch':>5} {'Train Loss':>11} {'Val Loss':>9} "
          f"{'AUROC':>7} {'AUPRC':>7} {'F1':>7} {'LR':>10}")
    print('-' * 70)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(
            model, loaders['train'], criterion, optimizer, scheduler, device
        )
        val_metrics = evaluate(model, loaders['val'], criterion, device)

        lr = optimizer.param_groups[0]['lr']
        elapsed = time.time() - t0

        print(f"{epoch:5d} {train_loss:11.4f} {val_metrics['loss']:9.4f} "
              f"{val_metrics['auroc']:7.4f} {val_metrics['auprc']:7.4f} "
              f"{val_metrics['f1']:7.4f} {lr:10.2e}  ({elapsed:.1f}s)")

        record = {
            'epoch': epoch,
            'train_loss': train_loss,
            'val_loss': val_metrics['loss'],
            'val_auroc': val_metrics['auroc'],
            'val_auprc': val_metrics['auprc'],
            'val_f1': val_metrics['f1'],
            'val_precision': val_metrics['precision'],
            'val_recall': val_metrics['recall'],
            'lr': lr,
        }
        history.append(record)

        # Save best model by AUPRC
        if val_metrics['auprc'] > best_val_auprc:
            best_val_auprc = val_metrics['auprc']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_auprc': val_metrics['auprc'],
                'val_auroc': val_metrics['auroc'],
            }, os.path.join(exp_dir, 'best_model.pt'))

        # Save latest
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        }, os.path.join(exp_dir, 'last_model.pt'))

    # Save history
    with open(os.path.join(exp_dir, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    # Final test evaluation
    print(f"\n{'='*70}")
    print("Loading best model for test evaluation...")
    ckpt = torch.load(os.path.join(exp_dir, 'best_model.pt'),
                      weights_only=True)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f"Best model from epoch {ckpt['epoch']} "
          f"(val AUPRC={ckpt['val_auprc']:.4f})")

    # Find optimal threshold on validation set
    val_metrics = evaluate(model, loaders['val'], criterion, device)
    opt_thresh, opt_f1 = find_optimal_threshold(
        val_metrics['probs'], val_metrics['labels']
    )
    print(f"Optimal threshold (val): {opt_thresh:.2f} (F1={opt_f1:.4f})")

    # Test evaluation with both default and optimal threshold
    test_metrics = evaluate(model, loaders['test'], criterion, device)

    print(f"\nTest Results (threshold=0.50):")
    print(f"  AUROC:     {test_metrics['auroc']:.4f}")
    print(f"  AUPRC:     {test_metrics['auprc']:.4f}")
    print(f"  F1:        {test_metrics['f1']:.4f}")
    print(f"  Precision: {test_metrics['precision']:.4f}")
    print(f"  Recall:    {test_metrics['recall']:.4f}")

    cm_default = confusion_matrix(test_metrics['labels'],
                                  (test_metrics['probs'] >= 0.5).astype(int))
    print(f"  Confusion Matrix:\n    TN={cm_default[0,0]}  FP={cm_default[0,1]}\n"
          f"    FN={cm_default[1,0]}  TP={cm_default[1,1]}")

    # With optimal threshold
    preds_opt = (test_metrics['probs'] >= opt_thresh).astype(int)
    f1_opt = f1_score(test_metrics['labels'], preds_opt)
    prec_opt = precision_score(test_metrics['labels'], preds_opt, zero_division=0)
    rec_opt = recall_score(test_metrics['labels'], preds_opt, zero_division=0)
    cm_opt = confusion_matrix(test_metrics['labels'], preds_opt)

    print(f"\nTest Results (threshold={opt_thresh:.2f}):")
    print(f"  F1:        {f1_opt:.4f}")
    print(f"  Precision: {prec_opt:.4f}")
    print(f"  Recall:    {rec_opt:.4f}")
    print(f"  Confusion Matrix:\n    TN={cm_opt[0,0]}  FP={cm_opt[0,1]}\n"
          f"    FN={cm_opt[1,0]}  TP={cm_opt[1,1]}")

    # Save test results
    test_results = {
        'auroc': test_metrics['auroc'],
        'auprc': test_metrics['auprc'],
        'f1_default': test_metrics['f1'],
        'f1_optimal': float(f1_opt),
        'precision_optimal': float(prec_opt),
        'recall_optimal': float(rec_opt),
        'optimal_threshold': float(opt_thresh),
        'confusion_matrix_default': cm_default.tolist(),
        'confusion_matrix_optimal': cm_opt.tolist(),
        'best_epoch': int(ckpt['epoch']),
    }
    with open(os.path.join(exp_dir, 'test_results.json'), 'w') as f:
        json.dump(test_results, f, indent=2)

    print(f"\nAll outputs saved to {exp_dir}/")


if __name__ == '__main__':
    main()
