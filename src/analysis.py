"""
Phase 4: Negative set analysis.
Understand how negatives were constructed and whether distance/matching
affects prediction difficulty.
"""

import os
import sys
import re
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(__file__))
from dataset import parse_fasta, parse_header


def analyze_negatives(fasta_path, virus):
    """Analyze negative matching patterns in FASTA file."""
    records = parse_fasta(fasta_path)

    pos_sites = {}  # id -> (chrom, start, end)
    neg_sites = {}  # id -> (chrom, start, end, matched_pos_id)

    for i in range(0, len(records), 2):
        header, seq = records[i]
        info = parse_header(header)

        if info['type'] == 'pos':
            site_id = f"pos_{info['chrom']}_{info['start']}"
            pos_sites[site_id] = {
                'chrom': info['chrom'],
                'start': info['start'],
                'end': info['end'],
            }
        else:
            # Parse matched_pos reference from header
            parts = header.split('|')
            matched = None
            for p in parts:
                if p.startswith('matched_pos_'):
                    matched = p
                    break
            neg_id = f"neg_{info['chrom']}_{info['start']}"
            neg_sites[neg_id] = {
                'chrom': info['chrom'],
                'start': info['start'],
                'end': info['end'],
                'matched': matched,
            }

    print(f"\n=== {virus} Negative Set Analysis ===")
    print(f"Positive sites: {len(pos_sites)}")
    print(f"Negative sites: {len(neg_sites)}")
    print(f"Ratio: 1:{len(neg_sites)/max(len(pos_sites),1):.1f}")

    # Chromosome distribution
    pos_chroms = Counter(v['chrom'] for v in pos_sites.values())
    neg_chroms = Counter(v['chrom'] for v in neg_sites.values())
    print(f"\nChromosome distribution:")
    print(f"  {'Chrom':<8} {'Pos':>6} {'Neg':>6} {'Ratio':>8}")
    for chrom in sorted(pos_chroms.keys(), key=lambda x: (len(x), x)):
        p = pos_chroms[chrom]
        n = neg_chroms.get(chrom, 0)
        print(f"  {chrom:<8} {p:>6} {n:>6} {n/max(p,1):>8.1f}")

    # Check how many negatives per positive
    matched_counts = Counter()
    for v in neg_sites.values():
        if v['matched']:
            matched_counts[v['matched']] += 1

    if matched_counts:
        counts = list(matched_counts.values())
        print(f"\nNegatives per matched positive:")
        print(f"  Min: {min(counts)}, Max: {max(counts)}, "
              f"Mean: {sum(counts)/len(counts):.1f}, Median: {sorted(counts)[len(counts)//2]}")

    # Same-chromosome matching analysis
    same_chrom = 0
    diff_chrom = 0
    distances = []

    # Build pos lookup by index
    pos_by_idx = {}
    for header, _ in records[::2]:  # every other (rc=0)
        info = parse_header(header)
        if info['type'] == 'pos':
            # Try to find index from order
            pass

    # Simpler: check if negatives are on same chromosome as any positive
    pos_chrom_set = set(v['chrom'] for v in pos_sites.values())
    neg_on_pos_chrom = sum(1 for v in neg_sites.values() if v['chrom'] in pos_chrom_set)
    print(f"\nNegatives on chromosomes that have positives: "
          f"{neg_on_pos_chrom}/{len(neg_sites)} ({100*neg_on_pos_chrom/max(len(neg_sites),1):.1f}%)")

    # Position distribution analysis
    pos_starts = [v['start'] for v in pos_sites.values()]
    neg_starts = [v['start'] for v in neg_sites.values()]

    print(f"\nGenomic position ranges:")
    print(f"  Positives: {min(pos_starts):,} - {max(pos_starts):,}")
    print(f"  Negatives: {min(neg_starts):,} - {max(neg_starts):,}")

    return pos_sites, neg_sites


def main():
    data_dir = 'VISDB'

    for virus in ['HPV', 'HBV']:
        fasta_path = os.path.join(data_dir, virus, 'fasta',
                                  f'{virus}_train_combined.fa')
        if os.path.exists(fasta_path):
            analyze_negatives(fasta_path, virus)


if __name__ == '__main__':
    main()
