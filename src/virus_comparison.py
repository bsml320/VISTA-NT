"""
Compare sequence properties across viruses to understand why HIV
is much more predictable than HPV/HBV for integration site prediction.
"""

import os
import sys
import numpy as np
from collections import Counter

sys.path.insert(0, os.path.dirname(__file__))
from dataset import parse_fasta, parse_header


def compute_seq_stats(sequences, label=''):
    """Compute aggregate sequence statistics."""
    gc_contents = []
    cpg_counts = []
    dinuc_freqs = Counter()
    total_dinucs = 0

    for seq in sequences:
        seq = seq.upper()
        n = len(seq)
        gc = sum(1 for c in seq if c in 'GC') / n
        gc_contents.append(gc)
        cpg_counts.append(seq.count('CG') / (n - 1))

        for i in range(n - 1):
            di = seq[i:i+2]
            if all(c in 'ACGT' for c in di):
                dinuc_freqs[di] += 1
                total_dinucs += 1

    # Normalize dinucleotide freqs
    dinuc_norm = {k: v / max(total_dinucs, 1) for k, v in dinuc_freqs.items()}

    return {
        'gc_mean': np.mean(gc_contents),
        'gc_std': np.std(gc_contents),
        'cpg_mean': np.mean(cpg_counts),
        'cpg_std': np.std(cpg_counts),
        'dinuc': dinuc_norm,
    }


def positional_gc_profile(sequences, n_bins=40):
    """Compute GC content along the sequence in bins."""
    seq_len = len(sequences[0])
    bin_size = seq_len // n_bins
    gc_profile = np.zeros(n_bins)

    for seq in sequences:
        seq = seq.upper()
        for b in range(n_bins):
            start = b * bin_size
            end = start + bin_size
            window = seq[start:end]
            gc_profile[b] += sum(1 for c in window if c in 'GC') / len(window)

    gc_profile /= len(sequences)
    return gc_profile


def main():
    data_dir = 'VISDB'
    n_samples = 3000  # per class per virus

    viruses = ['HIV', 'HPV', 'HBV', 'HTLV']

    print("=== Cross-Virus Comparison ===\n")

    for virus in viruses:
        fasta_path = os.path.join(data_dir, virus, 'fasta',
                                  f'{virus}_train_combined.fa')
        records = parse_fasta(fasta_path)

        pos_seqs, neg_seqs = [], []
        for i in range(0, len(records), 2):
            header, seq = records[i]  # rc=0 only
            info = parse_header(header)
            is_pos = info['type'] == 'pos'
            if is_pos and len(pos_seqs) < n_samples:
                pos_seqs.append(seq)
            elif not is_pos and len(neg_seqs) < n_samples:
                neg_seqs.append(seq)

        pos_stats = compute_seq_stats(pos_seqs)
        neg_stats = compute_seq_stats(neg_seqs)

        gc_diff = pos_stats['gc_mean'] - neg_stats['gc_mean']
        cpg_diff = pos_stats['cpg_mean'] - neg_stats['cpg_mean']

        print(f"--- {virus} ---")
        print(f"  GC content: pos={pos_stats['gc_mean']:.4f}±{pos_stats['gc_std']:.4f} "
              f"neg={neg_stats['gc_mean']:.4f}±{neg_stats['gc_std']:.4f} "
              f"diff={gc_diff:+.4f}")
        print(f"  CpG freq:   pos={pos_stats['cpg_mean']:.4f}±{pos_stats['cpg_std']:.4f} "
              f"neg={neg_stats['cpg_mean']:.4f}±{neg_stats['cpg_std']:.4f} "
              f"diff={cpg_diff:+.4f}")

        # Top dinucleotide differences
        all_dinucs = sorted(set(list(pos_stats['dinuc'].keys()) +
                                list(neg_stats['dinuc'].keys())))
        diffs = {}
        for di in all_dinucs:
            p = pos_stats['dinuc'].get(di, 0)
            n = neg_stats['dinuc'].get(di, 0)
            diffs[di] = p - n

        top_diffs = sorted(diffs.items(), key=lambda x: abs(x[1]), reverse=True)[:5]
        print(f"  Top dinuc diffs (pos-neg):")
        for di, d in top_diffs:
            print(f"    {di}: {d:+.6f}")

        # Positional GC profile comparison
        pos_gc = positional_gc_profile(pos_seqs)
        neg_gc = positional_gc_profile(neg_seqs)
        gc_diff_profile = pos_gc - neg_gc

        # Find most different regions
        bin_size = 2000 // 40
        center_bins = [19, 20]  # around position 1000
        center_diff = gc_diff_profile[center_bins].mean()
        flank_diff = np.concatenate([gc_diff_profile[:10], gc_diff_profile[30:]]).mean()

        print(f"  Positional GC (pos-neg):")
        print(f"    Center (VIS ±50bp): {center_diff:+.6f}")
        print(f"    Flanks (edges):     {flank_diff:+.6f}")
        print(f"    Max diff at bin {np.argmax(np.abs(gc_diff_profile))} "
              f"(pos ~{np.argmax(np.abs(gc_diff_profile)) * bin_size}bp): "
              f"{gc_diff_profile[np.argmax(np.abs(gc_diff_profile))]:+.6f}")
        print()


if __name__ == '__main__':
    main()
