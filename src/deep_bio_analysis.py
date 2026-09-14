"""
Deep biological analysis across all 4 viruses using best model attention maps.
Generates comprehensive comparison of what each virus's model has learned.
"""

import json
import os
import sys
import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))


def analyze_attention(virus, runs_dir='runs'):
    """Analyze self-attention and cross-attention patterns."""
    # Try enhanced_nt first (retroviruses), then enhanced (DNA viruses)
    for suffix in ['enhanced_nt', 'enhanced']:
        base = os.path.join(runs_dir, f'{virus}_v2_{suffix}')
        sa_pos_path = os.path.join(base, 'self_attn_pos.npy')
        if os.path.exists(sa_pos_path):
            break
    else:
        return None

    sa_pos = np.load(sa_pos_path)
    sa_neg = np.load(os.path.join(base, 'self_attn_neg.npy'))

    result = {
        'model': suffix,
        'n_pos': len(sa_pos),
        'n_neg': len(sa_neg),
    }

    # Self-attention difference
    sa_diff = sa_pos.mean(0) - sa_neg.mean(0)
    center = len(sa_diff) // 2  # 500 for 1000bp

    # Binned analysis (20 bins of 50bp each)
    n_bins = 20
    bin_size = len(sa_diff) // n_bins
    binned = []
    for b in range(n_bins):
        s = b * bin_size
        e = s + bin_size
        binned.append({
            'position': f'{s}-{e}',
            'center_bp': s + bin_size // 2,
            'diff': float(sa_diff[s:e].mean()),
        })
    result['self_attn_binned'] = binned

    # Summary stats
    result['self_attn'] = {
        'center_25bp': float(sa_diff[center-12:center+13].mean()),
        'center_50bp': float(sa_diff[center-25:center+25].mean()),
        'center_100bp': float(sa_diff[center-50:center+50].mean()),
        'center_200bp': float(sa_diff[center-100:center+100].mean()),
        'left_flank': float(sa_diff[:200].mean()),
        'right_flank': float(sa_diff[800:].mean()),
        'peak_position': int(np.argmax(np.abs(sa_diff))),
        'peak_value': float(sa_diff[np.argmax(np.abs(sa_diff))]),
    }

    # Cross-attention if available
    ca_pos_path = os.path.join(base, 'cross_attn_pos.npy')
    if os.path.exists(ca_pos_path):
        ca_pos = np.load(ca_pos_path)
        ca_neg = np.load(os.path.join(base, 'cross_attn_neg.npy'))
        ca_diff = ca_pos.mean(0) - ca_neg.mean(0)  # (heads, L)

        feature_names = ['cpg_obs_exp', 'dnase_frac', 'atac_frac', 'tss_dist_log']
        cross_attn = {}
        for h in range(min(ca_diff.shape[0], len(feature_names))):
            hd = ca_diff[h]
            cross_attn[feature_names[h]] = {
                'center_100bp': float(hd[center-50:center+50].mean()),
                'left_flank': float(hd[:200].mean()),
                'right_flank': float(hd[800:].mean()),
                'bias': 'CENTER' if hd[center-50:center+50].mean() > np.concatenate([hd[:200], hd[800:]]).mean() else 'FLANK',
            }
        result['cross_attn'] = cross_attn

    return result


def print_attention_profile(virus, result):
    """Print attention profile as ASCII art."""
    bins = result['self_attn_binned']
    vals = [b['diff'] for b in bins]
    max_abs = max(abs(v) for v in vals) if vals else 1e-6

    print(f"\n{'='*60}")
    print(f"  {virus} — Self-Attention Profile ({result['model']})")
    print(f"  n_pos={result['n_pos']}, n_neg={result['n_neg']}")
    print(f"{'='*60}")
    print(f"  {'Position':<12} {'Diff':>10} {'Profile'}")
    print(f"  {'-'*50}")

    for b in bins:
        val = b['diff']
        bar_len = int(25 * abs(val) / max(max_abs, 1e-9))
        if val > 0:
            bar = '+' * bar_len
        else:
            bar = '-' * bar_len
        center = b['center_bp']
        marker = ' ← VIS' if 450 <= center <= 550 else ''
        print(f"  {b['position']:<12} {val:>+10.6f} {bar}{marker}")

    sa = result['self_attn']
    print(f"\n  Summary:")
    print(f"    Center ±25bp:  {sa['center_25bp']:+.6f}")
    print(f"    Center ±100bp: {sa['center_100bp']:+.6f}")
    print(f"    Left flank:    {sa['left_flank']:+.6f}")
    print(f"    Right flank:   {sa['right_flank']:+.6f}")
    print(f"    Peak at pos {sa['peak_position']}: {sa['peak_value']:+.6f}")

    if 'cross_attn' in result:
        print(f"\n  Cross-Attention (feature → sequence):")
        for feat, ca in result['cross_attn'].items():
            print(f"    {feat:20s}: center={ca['center_100bp']:+.7f} "
                  f"flank={ca['left_flank']:+.7f} → {ca['bias']}")


def main():
    viruses = ['HIV', 'HTLV', 'HPV', 'HBV']
    all_results = {}

    for virus in viruses:
        result = analyze_attention(virus)
        if result is None:
            print(f"\n{virus}: No attention maps found, skipping")
            continue
        all_results[virus] = result
        print_attention_profile(virus, result)

    # Cross-virus comparison
    print(f"\n{'='*60}")
    print(f"  Cross-Virus Comparison")
    print(f"{'='*60}")
    print(f"  {'Virus':<8} {'Model':<15} {'Center±25':>12} {'Center±100':>12} "
          f"{'L.Flank':>10} {'R.Flank':>10} {'Signal Type'}")
    print(f"  {'-'*80}")

    for virus in viruses:
        if virus not in all_results:
            continue
        r = all_results[virus]
        sa = r['self_attn']
        # Determine signal type
        center_strength = abs(sa['center_100bp'])
        flank_strength = (abs(sa['left_flank']) + abs(sa['right_flank'])) / 2
        if center_strength > 2 * flank_strength:
            sig = 'CENTER'
        elif flank_strength > 2 * center_strength:
            sig = 'FLANK'
        else:
            sig = 'MIXED'

        print(f"  {virus:<8} {r['model']:<15} {sa['center_25bp']:>+12.6f} "
              f"{sa['center_100bp']:>+12.6f} {sa['left_flank']:>+10.6f} "
              f"{sa['right_flank']:>+10.6f} {sig}")

    # Save
    with open('runs/deep_bio_analysis.json', 'w') as f:
        # Convert numpy types for JSON serialization
        json.dump(all_results, f, indent=2, default=lambda x: float(x) if hasattr(x, 'item') else x)
    print(f"\nSaved to runs/deep_bio_analysis.json")


if __name__ == '__main__':
    main()
