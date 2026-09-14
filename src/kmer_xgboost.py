"""
K-mer feature extraction + XGBoost diagnostic.
Tests whether compositional features (k-mer frequencies, GC content)
carry more signal than raw one-hot for VIS prediction.
"""

import os
import sys
import json
import time
import itertools
from collections import Counter

import numpy as np
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    precision_score, recall_score, confusion_matrix,
)
import xgboost as xgb

sys.path.insert(0, os.path.dirname(__file__))
from dataset import parse_fasta, parse_header


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def get_kmers(k):
    """Generate all possible k-mers from ACGT."""
    return [''.join(p) for p in itertools.product('ACGT', repeat=k)]


def kmer_frequencies(sequence, k):
    """Count k-mer frequencies in a sequence. Returns normalized counts."""
    seq = sequence.upper()
    counts = Counter()
    for i in range(len(seq) - k + 1):
        kmer = seq[i:i+k]
        if all(c in 'ACGT' for c in kmer):
            counts[kmer] += 1
    total = sum(counts.values())
    if total == 0:
        total = 1
    all_kmers = get_kmers(k)
    return np.array([counts[km] / total for km in all_kmers], dtype=np.float32)


def gc_content(sequence):
    """Compute GC content."""
    seq = sequence.upper()
    gc = sum(1 for c in seq if c in 'GC')
    return gc / max(len(seq), 1)


def cpg_density(sequence):
    """Compute CpG observed/expected ratio."""
    seq = sequence.upper()
    n = len(seq)
    c_count = seq.count('C')
    g_count = seq.count('G')
    cg_count = seq.count('CG')
    expected = (c_count * g_count) / max(n, 1)
    return cg_count / max(expected, 1e-6)


def positional_gc(sequence, n_windows=10):
    """GC content in sliding windows along the sequence."""
    seq = sequence.upper()
    win_size = len(seq) // n_windows
    gcs = []
    for i in range(n_windows):
        window = seq[i * win_size:(i + 1) * win_size]
        gcs.append(sum(1 for c in window if c in 'GC') / max(len(window), 1))
    return np.array(gcs, dtype=np.float32)


def extract_features(sequence, kmer_sizes=(3, 4, 5, 6)):
    """Extract all features from a single sequence."""
    features = []

    # K-mer frequencies
    for k in kmer_sizes:
        features.append(kmer_frequencies(sequence, k))

    # Global features
    features.append(np.array([
        gc_content(sequence),
        cpg_density(sequence),
    ], dtype=np.float32))

    # Positional GC (10 windows)
    features.append(positional_gc(sequence, n_windows=10))

    return np.concatenate(features)


def load_site_data(fasta_path, max_samples=None):
    """Load FASTA, group by sites (rc=0 only), extract features and labels."""
    records = parse_fasta(fasta_path)
    features, labels = [], []

    for i in range(0, len(records), 2):
        header, sequence = records[i]  # rc=0 only
        info = parse_header(header)
        if 'label' in info:
            label = int(info['label'])
        else:
            label = 1 if info['type'] == 'pos' else 0

        features.append(extract_features(sequence))
        labels.append(label)

        if max_samples and len(labels) >= max_samples:
            break

    return np.array(features), np.array(labels)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def find_optimal_threshold(probs, labels):
    best_f1, best_thresh = 0, 0.5
    for thresh in np.arange(0.05, 0.95, 0.01):
        preds = (probs >= thresh).astype(int)
        f = f1_score(labels, preds, zero_division=0)
        if f > best_f1:
            best_f1 = f
            best_thresh = thresh
    return best_thresh, best_f1


def main():
    data_dir = 'VISDB'
    virus = 'HPV'
    fasta_dir = os.path.join(data_dir, virus, 'fasta')

    print("Extracting k-mer features (3-6mer + GC + CpG + positional GC)...")
    print("This may take a few minutes...\n")

    t0 = time.time()
    X_train, y_train = load_site_data(
        os.path.join(fasta_dir, f'{virus}_train_combined.fa'))
    print(f"  Train: {X_train.shape} (pos={y_train.sum()}, neg={len(y_train)-y_train.sum()}) "
          f"[{time.time()-t0:.1f}s]")

    t1 = time.time()
    X_val, y_val = load_site_data(
        os.path.join(fasta_dir, f'{virus}_val_combined.fa'))
    print(f"  Val:   {X_val.shape} (pos={y_val.sum()}, neg={len(y_val)-y_val.sum()}) "
          f"[{time.time()-t1:.1f}s]")

    t2 = time.time()
    X_test, y_test = load_site_data(
        os.path.join(fasta_dir, f'{virus}_test_combined.fa'))
    print(f"  Test:  {X_test.shape} (pos={y_test.sum()}, neg={len(y_test)-y_test.sum()}) "
          f"[{time.time()-t2:.1f}s]")

    n_features = X_train.shape[1]
    print(f"\n  Features: {n_features} "
          f"(3mer:64 + 4mer:256 + 5mer:1024 + 6mer:4096 + GC:2 + posGC:10 = 5452)")

    # XGBoost with GPU
    print("\nTraining XGBoost...")
    scale_pos = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

    model = xgb.XGBClassifier(
        n_estimators=500,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos,
        eval_metric='aucpr',
        early_stopping_rounds=30,
        device='cuda:0',
        tree_method='hist',
        random_state=42,
        n_jobs=-1,
    )

    t3 = time.time()
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=50,
    )
    print(f"Training time: {time.time()-t3:.1f}s")
    print(f"Best iteration: {model.best_iteration}")

    # Evaluate
    probs_val = model.predict_proba(X_val)[:, 1]
    probs_test = model.predict_proba(X_test)[:, 1]

    # Find optimal threshold on val
    opt_thresh, opt_f1 = find_optimal_threshold(probs_val, y_val)
    print(f"\nOptimal threshold (val): {opt_thresh:.2f} (F1={opt_f1:.4f})")

    # Test metrics
    auroc = roc_auc_score(y_test, probs_test)
    auprc = average_precision_score(y_test, probs_test)

    # Default threshold
    preds_50 = (probs_test >= 0.5).astype(int)
    f1_50 = f1_score(y_test, preds_50)
    prec_50 = precision_score(y_test, preds_50, zero_division=0)
    rec_50 = recall_score(y_test, preds_50, zero_division=0)
    cm_50 = confusion_matrix(y_test, preds_50)

    print(f"\nTest Results (threshold=0.50):")
    print(f"  AUROC:     {auroc:.4f}")
    print(f"  AUPRC:     {auprc:.4f}")
    print(f"  F1:        {f1_50:.4f}")
    print(f"  Precision: {prec_50:.4f}")
    print(f"  Recall:    {rec_50:.4f}")
    print(f"  Confusion Matrix:\n    TN={cm_50[0,0]}  FP={cm_50[0,1]}\n"
          f"    FN={cm_50[1,0]}  TP={cm_50[1,1]}")

    # Optimal threshold
    preds_opt = (probs_test >= opt_thresh).astype(int)
    f1_opt = f1_score(y_test, preds_opt)
    prec_opt = precision_score(y_test, preds_opt, zero_division=0)
    rec_opt = recall_score(y_test, preds_opt, zero_division=0)
    cm_opt = confusion_matrix(y_test, preds_opt)

    print(f"\nTest Results (threshold={opt_thresh:.2f}):")
    print(f"  F1:        {f1_opt:.4f}")
    print(f"  Precision: {prec_opt:.4f}")
    print(f"  Recall:    {rec_opt:.4f}")
    print(f"  Confusion Matrix:\n    TN={cm_opt[0,0]}  FP={cm_opt[0,1]}\n"
          f"    FN={cm_opt[1,0]}  TP={cm_opt[1,1]}")

    # Feature importance (top 30)
    importance = model.feature_importances_
    kmer_names = []
    for k in [3, 4, 5, 6]:
        kmer_names.extend([f'{k}mer_{km}' for km in get_kmers(k)])
    kmer_names.extend(['GC_content', 'CpG_density'])
    kmer_names.extend([f'posGC_{i}' for i in range(10)])

    top_idx = np.argsort(importance)[::-1][:30]
    print(f"\nTop 30 features by importance:")
    for rank, idx in enumerate(top_idx):
        print(f"  {rank+1:3d}. {kmer_names[idx]:20s} {importance[idx]:.4f}")

    # Save results
    os.makedirs('runs/HPV_xgboost_kmer', exist_ok=True)
    results = {
        'auroc': float(auroc),
        'auprc': float(auprc),
        'f1_default': float(f1_50),
        'f1_optimal': float(f1_opt),
        'precision_optimal': float(prec_opt),
        'recall_optimal': float(rec_opt),
        'optimal_threshold': float(opt_thresh),
        'n_features': n_features,
        'best_iteration': int(model.best_iteration),
        'top_features': [
            {'name': kmer_names[idx], 'importance': float(importance[idx])}
            for idx in top_idx
        ],
    }
    with open('runs/HPV_xgboost_kmer/test_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    model.save_model('runs/HPV_xgboost_kmer/model.json')
    print(f"\nSaved to runs/HPV_xgboost_kmer/")


if __name__ == '__main__':
    main()
