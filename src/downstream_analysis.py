"""
Downstream analysis for HIV and HTLV.
1. Genome-wide scoring analysis: hotspots, cold spots, distribution
2. HIV vs HTLV comparison: shared vs virus-specific integration preferences
3. Gene body analysis: integration relative to gene structure
4. Attention-based biological interpretation

Usage:
    python src/downstream_analysis.py
"""

import json
import os
import sys
import numpy as np
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))


# ---------------------------------------------------------------------------
# 1. Genome-wide scoring analysis
# ---------------------------------------------------------------------------

def load_bedgraph(path):
    """Load BedGraph file into dict of chrom -> [(start, end, score)]."""
    data = defaultdict(list)
    with open(path) as f:
        for line in f:
            if line.startswith('track') or line.startswith('#'):
                continue
            parts = line.strip().split('\t')
            if len(parts) >= 4:
                chrom = parts[0]
                start = int(parts[1])
                end = int(parts[2])
                score = float(parts[3])
                data[chrom].append((start, end, score))
    return dict(data)


def analyze_genome_scores(scores, virus):
    """Analyze genome-wide integration propensity scores."""
    print(f"\n{'='*70}")
    print(f"  {virus} Genome-Wide Integration Propensity Analysis")
    print(f"{'='*70}")

    all_scores = []
    chrom_stats = {}

    for chrom in sorted(scores.keys(), key=lambda x: (len(x), x)):
        if not chrom.startswith('chr') or len(chrom) > 5 or chrom == 'chrM':
            continue
        s = [x[2] for x in scores[chrom]]
        all_scores.extend(s)
        chrom_stats[chrom] = {
            'n_windows': len(s),
            'mean': float(np.mean(s)),
            'std': float(np.std(s)),
            'median': float(np.median(s)),
            'q90': float(np.percentile(s, 90)),
            'q99': float(np.percentile(s, 99)),
            'max': float(np.max(s)),
        }

    all_scores = np.array(all_scores)
    print(f"\n  Total windows: {len(all_scores):,}")
    print(f"  Score distribution:")
    print(f"    Mean:   {all_scores.mean():.4f}")
    print(f"    Std:    {all_scores.std():.4f}")
    print(f"    Median: {np.median(all_scores):.4f}")
    print(f"    Q90:    {np.percentile(all_scores, 90):.4f}")
    print(f"    Q99:    {np.percentile(all_scores, 99):.4f}")
    print(f"    Max:    {all_scores.max():.4f}")

    # Per-chromosome mean scores
    print(f"\n  Per-chromosome mean propensity:")
    print(f"  {'Chrom':<8} {'Windows':>8} {'Mean':>7} {'Q90':>7} {'Q99':>7} {'Max':>7}")
    print(f"  {'-'*50}")
    for chrom in sorted(chrom_stats.keys(), key=lambda x: (len(x), x)):
        cs = chrom_stats[chrom]
        print(f"  {chrom:<8} {cs['n_windows']:>8,} {cs['mean']:>7.4f} "
              f"{cs['q90']:>7.4f} {cs['q99']:>7.4f} {cs['max']:>7.4f}")

    return chrom_stats, all_scores


def find_hotspots(scores, virus, top_n=20, bin_size=1_000_000):
    """Find genomic regions with highest integration propensity."""
    print(f"\n  Top {top_n} Integration Hotspots (1Mb bins):")
    print(f"  {'Rank':>4} {'Region':<25} {'Mean Score':>10} {'Max Score':>10} {'Windows':>8}")
    print(f"  {'-'*65}")

    # Bin scores into 1Mb windows
    bins = {}
    for chrom in scores:
        if not chrom.startswith('chr') or len(chrom) > 5 or chrom == 'chrM':
            continue
        for start, end, score in scores[chrom]:
            b = start // bin_size
            key = (chrom, b)
            if key not in bins:
                bins[key] = []
            bins[key].append(score)

    # Rank by mean score
    ranked = []
    for (chrom, b), scores_list in bins.items():
        ranked.append({
            'chrom': chrom,
            'start_mb': b * bin_size // 1_000_000,
            'end_mb': (b + 1) * bin_size // 1_000_000,
            'mean': np.mean(scores_list),
            'max': np.max(scores_list),
            'n_windows': len(scores_list),
        })

    ranked.sort(key=lambda x: x['mean'], reverse=True)

    hotspots = []
    for i, r in enumerate(ranked[:top_n]):
        region = f"{r['chrom']}:{r['start_mb']}-{r['end_mb']}Mb"
        print(f"  {i+1:4d} {region:<25} {r['mean']:>10.4f} {r['max']:>10.4f} {r['n_windows']:>8}")
        hotspots.append(r)

    # Also find cold spots
    print(f"\n  Bottom {top_n} Integration Cold Spots (1Mb bins):")
    print(f"  {'Rank':>4} {'Region':<25} {'Mean Score':>10}")
    print(f"  {'-'*45}")

    coldspots = []
    for i, r in enumerate(ranked[-top_n:]):
        region = f"{r['chrom']}:{r['start_mb']}-{r['end_mb']}Mb"
        print(f"  {i+1:4d} {region:<25} {r['mean']:>10.4f}")
        coldspots.append(r)

    return hotspots, coldspots


# ---------------------------------------------------------------------------
# 2. HIV vs HTLV comparison
# ---------------------------------------------------------------------------

def compare_viruses(hiv_scores, htlv_scores):
    """Compare HIV and HTLV integration propensity patterns."""
    print(f"\n{'='*70}")
    print(f"  HIV vs HTLV Integration Pattern Comparison")
    print(f"{'='*70}")

    # Per-chromosome correlation
    hiv_means = {}
    htlv_means = {}
    bin_size = 1_000_000

    for chrom in sorted(set(hiv_scores.keys()) & set(htlv_scores.keys()),
                        key=lambda x: (len(x), x)):
        if not chrom.startswith('chr') or len(chrom) > 5 or chrom == 'chrM':
            continue

        # Bin both viruses
        hiv_bins = defaultdict(list)
        for s, e, score in hiv_scores[chrom]:
            hiv_bins[s // bin_size].append(score)

        htlv_bins = defaultdict(list)
        for s, e, score in htlv_scores[chrom]:
            htlv_bins[s // bin_size].append(score)

        # Common bins
        common = set(hiv_bins.keys()) & set(htlv_bins.keys())
        for b in common:
            key = f"{chrom}:{b}"
            hiv_means[key] = np.mean(hiv_bins[b])
            htlv_means[key] = np.mean(htlv_bins[b])

    # Compute correlation
    common_keys = sorted(set(hiv_means.keys()) & set(htlv_means.keys()))
    hiv_vals = np.array([hiv_means[k] for k in common_keys])
    htlv_vals = np.array([htlv_means[k] for k in common_keys])

    corr = np.corrcoef(hiv_vals, htlv_vals)[0, 1]
    print(f"\n  Genome-wide correlation (1Mb bins): r = {corr:.4f}")
    print(f"  Number of bins compared: {len(common_keys)}")

    # Find regions where HIV >> HTLV and vice versa
    diff = hiv_vals - htlv_vals

    print(f"\n  Score difference (HIV - HTLV):")
    print(f"    Mean: {diff.mean():+.4f}")
    print(f"    Std:  {diff.std():.4f}")

    # Top HIV-preferring regions
    top_hiv_idx = np.argsort(diff)[::-1][:10]
    print(f"\n  Top 10 HIV-preferring regions:")
    print(f"  {'Region':<25} {'HIV':>7} {'HTLV':>7} {'Diff':>7}")
    print(f"  {'-'*50}")
    for idx in top_hiv_idx:
        k = common_keys[idx]
        print(f"  {k:<25} {hiv_vals[idx]:>7.4f} {htlv_vals[idx]:>7.4f} {diff[idx]:>+7.4f}")

    # Top HTLV-preferring regions
    top_htlv_idx = np.argsort(diff)[:10]
    print(f"\n  Top 10 HTLV-preferring regions:")
    print(f"  {'Region':<25} {'HIV':>7} {'HTLV':>7} {'Diff':>7}")
    print(f"  {'-'*50}")
    for idx in top_htlv_idx:
        k = common_keys[idx]
        print(f"  {k:<25} {hiv_vals[idx]:>7.4f} {htlv_vals[idx]:>7.4f} {diff[idx]:>+7.4f}")

    return {
        'correlation': float(corr),
        'n_bins': len(common_keys),
        'mean_diff': float(diff.mean()),
    }


# ---------------------------------------------------------------------------
# 3. Score distribution analysis
# ---------------------------------------------------------------------------

def score_distribution(all_scores, virus):
    """Analyze the distribution of integration propensity scores."""
    print(f"\n  {virus} Score Distribution:")

    # Histogram (text-based)
    bins = np.linspace(0, 1, 21)
    counts, _ = np.histogram(all_scores, bins=bins)
    total = len(all_scores)
    max_count = max(counts)

    print(f"  {'Range':<12} {'Count':>10} {'%':>7} {'Histogram'}")
    print(f"  {'-'*60}")
    for i in range(len(counts)):
        pct = 100 * counts[i] / total
        bar_len = int(30 * counts[i] / max(max_count, 1))
        bar = '█' * bar_len
        print(f"  {bins[i]:.2f}-{bins[i+1]:.2f}  {counts[i]:>10,} {pct:>6.1f}% {bar}")

    # What fraction of genome is "high propensity"?
    thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    print(f"\n  Fraction of genome above threshold:")
    for t in thresholds:
        frac = (all_scores >= t).sum() / len(all_scores)
        print(f"    ≥{t:.1f}: {100*frac:.2f}% ({(all_scores >= t).sum():,} windows)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    scores_dir = 'runs/genome_scores'

    # Load scores
    print("Loading genome-wide scores...")
    hiv_path = os.path.join(scores_dir, 'HIV_integration_propensity.bedgraph')
    htlv_path = os.path.join(scores_dir, 'HTLV_integration_propensity.bedgraph')

    if not os.path.exists(hiv_path) or not os.path.exists(htlv_path):
        print(f"ERROR: BedGraph files not found in {scores_dir}/")
        return

    hiv_scores = load_bedgraph(hiv_path)
    htlv_scores = load_bedgraph(htlv_path)

    # 1. Genome-wide analysis
    hiv_stats, hiv_all = analyze_genome_scores(hiv_scores, 'HIV')
    htlv_stats, htlv_all = analyze_genome_scores(htlv_scores, 'HTLV')

    # 2. Score distributions
    score_distribution(hiv_all, 'HIV')
    score_distribution(htlv_all, 'HTLV')

    # 3. Hotspots and coldspots
    hiv_hot, hiv_cold = find_hotspots(hiv_scores, 'HIV')
    htlv_hot, htlv_cold = find_hotspots(htlv_scores, 'HTLV')

    # 4. HIV vs HTLV comparison
    comparison = compare_viruses(hiv_scores, htlv_scores)

    # 5. Shared hotspots
    print(f"\n{'='*70}")
    print(f"  Shared Integration Hotspots (HIV ∩ HTLV)")
    print(f"{'='*70}")
    hiv_hot_set = set(f"{h['chrom']}:{h['start_mb']}" for h in hiv_hot)
    htlv_hot_set = set(f"{h['chrom']}:{h['start_mb']}" for h in htlv_hot)
    shared = hiv_hot_set & htlv_hot_set
    if shared:
        print(f"  {len(shared)} shared hotspots among top 20:")
        for s in sorted(shared):
            print(f"    {s}Mb")
    else:
        print("  No shared hotspots in top 20")

    hiv_only = hiv_hot_set - htlv_hot_set
    htlv_only = htlv_hot_set - hiv_hot_set
    print(f"  HIV-specific: {len(hiv_only)}")
    print(f"  HTLV-specific: {len(htlv_only)}")

    # Save results
    results = {
        'hiv_stats': hiv_stats,
        'htlv_stats': htlv_stats,
        'hiv_hotspots': hiv_hot,
        'htlv_hotspots': htlv_hot,
        'comparison': comparison,
        'shared_hotspots': list(shared),
    }
    with open('runs/downstream_analysis.json', 'w') as f:
        json.dump(results, f, indent=2, default=lambda x: float(x) if hasattr(x, 'item') else x)
    print(f"\nSaved to runs/downstream_analysis.json")


if __name__ == '__main__':
    main()
