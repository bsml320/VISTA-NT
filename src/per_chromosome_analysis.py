"""
Task #5: Per-chromosome detailed analysis with best models.
Evaluates per-chromosome, finds hotspot regions, compares across viruses.

Usage:
    python src/per_chromosome_analysis.py --gpu 0
"""

import json
import os
import sys
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, os.path.dirname(__file__))


def load_test_data(data_dir, virus):
    """Load test data and return sequences, features, labels, and site info."""
    X = np.load(os.path.join(data_dir, virus, f'{virus}_test_X.npy')).astype(np.float32)
    y = np.load(os.path.join(data_dir, virus, f'{virus}_test_y.npy')).astype(np.float32)
    F = None
    fp = os.path.join(data_dir, virus, f'{virus}_test_features_selected.npy')
    if os.path.exists(fp):
        F = np.nan_to_num(np.load(fp).astype(np.float32), nan=0.0)

    # Load site BED for chromosome info
    bed_path = os.path.join(data_dir, virus, f'{virus}_test_sites.bed')
    chroms = []
    positions = []
    if os.path.exists(bed_path):
        with open(bed_path) as f:
            for line in f:
                parts = line.strip().split('\t')
                if parts[0] == 'chr' or parts[1] == 'start':
                    continue  # skip header
                chroms.append(parts[0])
                try:
                    positions.append(int(parts[1]))
                except ValueError:
                    positions.append(0)
    else:
        # Fallback: no chromosome info
        chroms = ['unknown'] * len(y)
        positions = list(range(len(y)))

    return X, y, F, chroms, positions


def predict_enhanced(model_path, X, F, scaler_mean, scaler_std, device):
    """Get predictions from enhanced CNN model."""
    from enhanced_model import EnhancedVISModel
    n_feat = F.shape[1] if F is not None else 0
    model = EnhancedVISModel(n_features=n_feat, dropout=0.0).to(device)
    ckpt = torch.load(model_path, weights_only=True)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    if F is not None and scaler_mean is not None:
        F = (F - scaler_mean) / scaler_std

    probs = []
    bs = 512
    with torch.no_grad():
        for i in range(0, len(X), bs):
            x = torch.from_numpy(X[i:i+bs].transpose(0, 2, 1)).to(device)
            f = torch.from_numpy(F[i:i+bs]).to(device) if F is not None else None
            logits = model(x, f)
            probs.append(torch.sigmoid(logits).cpu().numpy())

    return np.concatenate(probs)


def analyze_per_chromosome(probs, labels, chroms, positions, virus):
    """Per-chromosome AUROC analysis."""
    # Group by chromosome
    chrom_data = {}
    for i in range(len(labels)):
        c = chroms[i]
        if c not in chrom_data:
            chrom_data[c] = {'probs': [], 'labels': [], 'positions': []}
        chrom_data[c]['probs'].append(probs[i])
        chrom_data[c]['labels'].append(labels[i])
        chrom_data[c]['positions'].append(positions[i])

    print(f"\n=== {virus} Per-Chromosome Analysis ===")
    print(f"{'Chrom':<8} {'Sites':>7} {'Pos':>5} {'Neg':>6} {'AUROC':>7} {'AUPRC':>7} {'Hotspot Region'}")
    print('-' * 75)

    results = {}
    for chrom in sorted(chrom_data.keys(), key=lambda x: (len(x), x)):
        d = chrom_data[chrom]
        y = np.array(d['labels'])
        p = np.array(d['probs'])
        pos = np.array(d['positions'])
        n_pos = int(y.sum())
        n_neg = len(y) - n_pos

        if n_pos < 5 or n_neg < 5:
            continue

        auroc = roc_auc_score(y, p)
        auprc = average_precision_score(y, p)

        # Find hotspot: region with highest positive density
        if n_pos > 0:
            pos_positions = pos[y == 1]
            # Bin into 10Mb windows
            bin_size = 10_000_000
            max_pos_in_bin = 0
            hotspot = ''
            bins = {}
            for pp in pos_positions:
                b = pp // bin_size
                bins[b] = bins.get(b, 0) + 1
            if bins:
                best_bin = max(bins, key=bins.get)
                hotspot = f"{best_bin*bin_size//1_000_000}-{(best_bin+1)*bin_size//1_000_000}Mb ({bins[best_bin]} sites)"
        else:
            hotspot = ''

        print(f"{chrom:<8} {len(y):>7} {n_pos:>5} {n_neg:>6} {auroc:>7.4f} {auprc:>7.4f} {hotspot}")

        results[chrom] = {
            'n_sites': len(y), 'n_pos': n_pos, 'n_neg': n_neg,
            'auroc': float(auroc), 'auprc': float(auprc),
            'hotspot': hotspot,
        }

    # Summary stats
    aurocs = [r['auroc'] for r in results.values()]
    print(f"\n  Mean AUROC: {np.mean(aurocs):.4f} ± {np.std(aurocs):.4f}")
    print(f"  Best:  {max(results.items(), key=lambda x: x[1]['auroc'])[0]} ({max(aurocs):.4f})")
    print(f"  Worst: {min(results.items(), key=lambda x: x[1]['auroc'])[0]} ({min(aurocs):.4f})")

    return results


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', default='data/processed')
    p.add_argument('--gpu', type=int, default=0)
    args = p.parse_args()

    device = torch.device(f'cuda:{args.gpu}')
    all_results = {}

    for virus in ['HIV', 'HTLV', 'HPV', 'HBV']:
        # Load data
        X, y, F, chroms, positions = load_test_data(args.data_dir, virus)
        print(f"\n{virus}: {len(y)} test samples, {int(y.sum())} positives")

        if len(chroms) != len(y) or chroms[0] == 'unknown':
            print(f"  WARNING: No chromosome info available for {virus}")
            continue

        # Get scaler from training data
        train_F = None
        fp = os.path.join(args.data_dir, virus, f'{virus}_train_features_selected.npy')
        if os.path.exists(fp):
            train_F = np.nan_to_num(np.load(fp).astype(np.float32), nan=0.0)
            scaler_mean = train_F.mean(axis=0)
            scaler_std = train_F.std(axis=0).clip(min=1e-6)
        else:
            scaler_mean, scaler_std = None, None

        # Use best model for each virus
        model_map = {
            'HIV': 'runs/HIV_v2_enhanced/best_model.pt',
            'HTLV': 'runs/HTLV_v2_enhanced/best_model.pt',
            'HPV': 'runs/HPV_v2_enhanced/best_model.pt',
            'HBV': 'runs/HBV_v2_enhanced/best_model.pt',
        }

        model_path = model_map.get(virus)
        if not os.path.exists(model_path):
            print(f"  Model not found: {model_path}")
            continue

        probs = predict_enhanced(model_path, X, F, scaler_mean, scaler_std, device)
        results = analyze_per_chromosome(probs, y, chroms, positions, virus)
        all_results[virus] = results

    # Cross-virus chromosome comparison
    print(f"\n{'='*60}")
    print(f"Cross-Virus Chromosome Comparison (AUROC)")
    print(f"{'='*60}")
    common_chroms = sorted(set.intersection(*[set(r.keys()) for r in all_results.values()]) if all_results else set(),
                           key=lambda x: (len(x), x))

    if common_chroms:
        print(f"{'Chrom':<8}", end='')
        for v in all_results:
            print(f" {v:>8}", end='')
        print()
        print('-' * (8 + 9 * len(all_results)))

        for chrom in common_chroms:
            print(f"{chrom:<8}", end='')
            for v in all_results:
                auroc = all_results[v].get(chrom, {}).get('auroc', 0)
                print(f" {auroc:>8.4f}", end='')
            print()

    # Save
    with open('runs/per_chromosome_analysis.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved to runs/per_chromosome_analysis.json")


if __name__ == '__main__':
    main()
