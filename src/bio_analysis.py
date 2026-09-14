"""
Biological analysis of the best VIS prediction model.
- Per-virus performance breakdown
- Per-chromosome performance
- Positional importance via occlusion analysis
- Prediction confidence distribution
"""

import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, os.path.dirname(__file__))
from dataset import parse_fasta, parse_header, one_hot_encode, VISSiteDataset


# ---------------------------------------------------------------------------
# Per-virus evaluation on the multi-virus CNN
# ---------------------------------------------------------------------------

def per_virus_eval(model, data_dir, viruses, device, batch_size=256):
    """Evaluate the model separately on each virus's test set."""
    from torch.utils.data import DataLoader

    print("\n=== Per-Virus Performance ===")
    print(f"{'Virus':<8} {'Sites':>7} {'AUROC':>7} {'AUPRC':>7} {'Pos%':>6}")
    print('-' * 42)

    results = {}
    for virus in viruses:
        fasta_path = os.path.join(data_dir, virus, 'fasta',
                                  f'{virus}_test_combined.fa')
        ds = VISSiteDataset(fasta_path, mode='eval')
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                            num_workers=4, pin_memory=True)

        all_probs, all_labels = [], []
        model.eval()
        with torch.no_grad():
            for x0, x1, y in loader:
                x0, x1 = x0.to(device), x1.to(device)
                p0 = torch.sigmoid(model(x0).squeeze(-1))
                p1 = torch.sigmoid(model(x1).squeeze(-1))
                all_probs.append(((p0 + p1) / 2).cpu())
                all_labels.append(y)

        probs = torch.cat(all_probs).numpy()
        labels = torch.cat(all_labels).numpy()

        auroc = roc_auc_score(labels, probs)
        auprc = average_precision_score(labels, probs)
        pos_pct = 100 * labels.sum() / len(labels)

        print(f"{virus:<8} {len(labels):>7} {auroc:>7.4f} {auprc:>7.4f} {pos_pct:>5.1f}%")
        results[virus] = {'auroc': float(auroc), 'auprc': float(auprc),
                          'n_sites': len(labels)}

    return results


# ---------------------------------------------------------------------------
# Per-chromosome evaluation
# ---------------------------------------------------------------------------

def per_chromosome_eval(model, data_dir, virus, device, batch_size=256):
    """Evaluate per chromosome to find chromosomes with stronger/weaker signal."""
    fasta_path = os.path.join(data_dir, virus, 'fasta',
                              f'{virus}_test_combined.fa')
    records = parse_fasta(fasta_path)

    # Group by chromosome
    chrom_data = {}
    for i in range(0, len(records), 2):
        header0, seq0 = records[i]
        _, seq1 = records[i + 1]
        info = parse_header(header0)
        chrom = info['chrom']
        label = 1 if info['type'] == 'pos' else 0

        if chrom not in chrom_data:
            chrom_data[chrom] = {'seqs0': [], 'seqs1': [], 'labels': []}
        chrom_data[chrom]['seqs0'].append(seq0)
        chrom_data[chrom]['seqs1'].append(seq1)
        chrom_data[chrom]['labels'].append(label)

    print(f"\n=== Per-Chromosome Performance ({virus}) ===")
    print(f"{'Chrom':<8} {'Sites':>7} {'Pos':>5} {'AUROC':>7} {'AUPRC':>7}")
    print('-' * 42)

    results = {}
    model.eval()
    for chrom in sorted(chrom_data.keys(), key=lambda x: (len(x), x)):
        data = chrom_data[chrom]
        labels = np.array(data['labels'])
        if labels.sum() < 5 or (len(labels) - labels.sum()) < 5:
            continue  # skip chromosomes with too few of either class

        probs = []
        with torch.no_grad():
            for j in range(0, len(data['seqs0']), batch_size):
                batch_s0 = data['seqs0'][j:j+batch_size]
                batch_s1 = data['seqs1'][j:j+batch_size]
                x0 = torch.stack([torch.from_numpy(one_hot_encode(s)) for s in batch_s0]).to(device)
                x1 = torch.stack([torch.from_numpy(one_hot_encode(s)) for s in batch_s1]).to(device)
                p0 = torch.sigmoid(model(x0).squeeze(-1))
                p1 = torch.sigmoid(model(x1).squeeze(-1))
                probs.append(((p0 + p1) / 2).cpu().numpy())

        probs = np.concatenate(probs)
        auroc = roc_auc_score(labels, probs)
        auprc = average_precision_score(labels, probs)
        n_pos = int(labels.sum())

        print(f"{chrom:<8} {len(labels):>7} {n_pos:>5} {auroc:>7.4f} {auprc:>7.4f}")
        results[chrom] = {'auroc': float(auroc), 'auprc': float(auprc),
                          'n_sites': len(labels), 'n_pos': n_pos}

    return results


# ---------------------------------------------------------------------------
# Positional occlusion analysis
# ---------------------------------------------------------------------------

def occlusion_analysis(model, data_dir, virus, device,
                       window_size=100, stride=50, n_samples=500):
    """
    Mask windows along the sequence and measure prediction change.
    Reveals which positions are most important for the model's decision.
    """
    fasta_path = os.path.join(data_dir, virus, 'fasta',
                              f'{virus}_test_combined.fa')
    records = parse_fasta(fasta_path)

    # Collect positive sites only
    pos_seqs = []
    for i in range(0, len(records), 2):
        header, seq = records[i]
        info = parse_header(header)
        if info['type'] == 'pos' and len(pos_seqs) < n_samples:
            pos_seqs.append(seq)

    print(f"\n=== Positional Occlusion Analysis ({virus}) ===")
    print(f"Using {len(pos_seqs)} positive sequences, window={window_size}bp, stride={stride}bp")

    seq_len = 2000
    positions = list(range(0, seq_len - window_size + 1, stride))

    model.eval()
    # Get baseline predictions
    baseline_probs = []
    with torch.no_grad():
        for j in range(0, len(pos_seqs), 64):
            batch = pos_seqs[j:j+64]
            x = torch.stack([torch.from_numpy(one_hot_encode(s)) for s in batch]).to(device)
            baseline_probs.append(torch.sigmoid(model(x).squeeze(-1)).cpu().numpy())
    baseline_probs = np.concatenate(baseline_probs)

    # Occlude each position and measure change
    importance = np.zeros(len(positions))

    for pi, pos in enumerate(positions):
        occluded_probs = []
        with torch.no_grad():
            for j in range(0, len(pos_seqs), 64):
                batch = pos_seqs[j:j+64]
                x = torch.stack([torch.from_numpy(one_hot_encode(s)) for s in batch]).to(device)
                # Zero out the window
                x[:, :, pos:pos+window_size] = 0
                occluded_probs.append(torch.sigmoid(model(x).squeeze(-1)).cpu().numpy())
        occluded_probs = np.concatenate(occluded_probs)

        # Importance = average drop in positive prediction
        importance[pi] = (baseline_probs - occluded_probs).mean()

    # Map to center of each window
    centers = [p + window_size // 2 for p in positions]

    print(f"\nPosition importance (center=1000 is VIS site):")
    print(f"{'Position':>10} {'Importance':>12} {'Bar'}")
    print('-' * 50)

    max_imp = max(abs(importance))
    for center, imp in zip(centers, importance):
        bar_len = int(30 * abs(imp) / max(max_imp, 1e-6))
        bar = '+' * bar_len if imp > 0 else '-' * bar_len
        marker = ' <-- VIS' if 950 <= center <= 1050 else ''
        print(f"{center:>10} {imp:>12.6f} {bar}{marker}")

    return dict(zip(centers, importance.tolist()))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--model_path', required=True,
                   help='Path to best_model.pt')
    p.add_argument('--model_type', default='cnn',
                   choices=['cnn', 'position_cnn', 'dual_cnn'])
    p.add_argument('--data_dir', default='VISDB')
    p.add_argument('--virus', default='HPV')
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--output', default=None)
    args = p.parse_args()

    device = torch.device(f'cuda:{args.gpu}')

    # Load model
    from models import build_model
    model = build_model(args.model_type, dropout=0.0).to(device)
    ckpt = torch.load(args.model_path, weights_only=True)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    print(f"Loaded model from {args.model_path} (epoch {ckpt.get('epoch', '?')})")

    viruses = ['HPV', 'HBV', 'HIV', 'HTLV']

    # 1. Per-virus evaluation
    virus_results = per_virus_eval(model, args.data_dir, viruses, device)

    # 2. Per-chromosome evaluation
    chrom_results = per_chromosome_eval(model, args.data_dir, args.virus, device)

    # 3. Positional occlusion
    occ_results = occlusion_analysis(model, args.data_dir, args.virus, device)

    # Save
    output = args.output or f'runs/bio_analysis_{args.virus}.json'
    results = {
        'per_virus': virus_results,
        'per_chromosome': chrom_results,
        'occlusion': occ_results,
    }
    with open(output, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved analysis to {output}")


if __name__ == '__main__':
    main()
