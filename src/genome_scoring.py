"""
Task #3: Genome-wide integration propensity scoring.
Slides a 1kb window across each chromosome and scores integration propensity.
Outputs a BedGraph file for visualization in genome browsers.

Usage:
    python src/genome_scoring.py --virus HIV --chrom chr1 --gpu 0
    python src/genome_scoring.py --virus HIV --chrom all --gpu 0 --step 500
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from enhanced_model import EnhancedVISModel


def load_genome_fasta(fasta_path):
    """Load genome from FASTA file. Returns dict of chrom -> sequence."""
    genome = {}
    chrom = None
    seq_parts = []
    with open(fasta_path) as f:
        for line in f:
            line = line.strip()
            if line.startswith('>'):
                if chrom:
                    genome[chrom] = ''.join(seq_parts)
                chrom = line[1:].split()[0]
                seq_parts = []
            else:
                seq_parts.append(line)
    if chrom:
        genome[chrom] = ''.join(seq_parts)
    return genome


def one_hot_encode_batch(sequences):
    """Encode batch of DNA sequences to (B, 4, L) tensor."""
    nuc_map = {'A': 0, 'C': 1, 'G': 2, 'T': 3,
               'a': 0, 'c': 1, 'g': 2, 't': 3}
    B = len(sequences)
    L = len(sequences[0])
    encoded = np.zeros((B, 4, L), dtype=np.float32)
    for b, seq in enumerate(sequences):
        for i, c in enumerate(seq):
            idx = nuc_map.get(c, -1)
            if idx >= 0:
                encoded[b, idx, i] = 1.0
    return torch.from_numpy(encoded)


def score_chromosome(model, chrom_seq, chrom_name, window=1000, step=500,
                     batch_size=512, device=None, features=None):
    """
    Slide window across chromosome and score each position.
    Returns list of (start, end, score) tuples.
    """
    seq_len = len(chrom_seq)
    positions = list(range(0, seq_len - window + 1, step))
    print(f"  {chrom_name}: {seq_len:,}bp, {len(positions):,} windows (step={step})")

    all_scores = []

    for batch_start in range(0, len(positions), batch_size):
        batch_pos = positions[batch_start:batch_start + batch_size]
        sequences = [chrom_seq[p:p+window] for p in batch_pos]

        # Skip windows with too many Ns
        valid = []
        valid_idx = []
        for i, seq in enumerate(sequences):
            n_count = seq.upper().count('N')
            if n_count < window * 0.1:  # <10% N
                valid.append(seq)
                valid_idx.append(i)

        if not valid:
            for p in batch_pos:
                all_scores.append((p, p + window, 0.0))
            continue

        x = one_hot_encode_batch(valid).to(device)

        # Create dummy features if needed
        if features is not None:
            f = torch.zeros(len(valid), features, device=device)
        else:
            f = None

        with torch.no_grad():
            logits = model(x, f)
            probs = torch.sigmoid(logits).cpu().numpy()

        # Map back
        prob_map = {}
        for i, vi in enumerate(valid_idx):
            prob_map[vi] = probs[i]

        for i, p in enumerate(batch_pos):
            score = float(prob_map.get(i, 0.0))
            all_scores.append((p, p + window, score))

    return all_scores


def write_bedgraph(scores, chrom, output_path, virus):
    """Write BedGraph format for genome browser visualization."""
    with open(output_path, 'a') as f:
        for start, end, score in scores:
            f.write(f"{chrom}\t{start}\t{end}\t{score:.4f}\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--virus', required=True, choices=['HIV', 'HTLV', 'HPV', 'HBV'])
    p.add_argument('--model_path', default=None,
                   help='Path to model checkpoint. Auto-detected if not set.')
    p.add_argument('--genome', default=None,
                   help='Path to hg38.fa. Tries common locations if not set.')
    p.add_argument('--chrom', default='chr22',
                   help='Chromosome to score, or "all" for all chroms')
    p.add_argument('--window', type=int, default=1000)
    p.add_argument('--step', type=int, default=500)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--output_dir', default='runs/genome_scores')
    args = p.parse_args()

    device = torch.device(f'cuda:{args.gpu}')
    os.makedirs(args.output_dir, exist_ok=True)

    # Find model
    if args.model_path is None:
        model_map = {
            'HIV': 'runs/HIV_v2_enhanced/best_model.pt',
            'HTLV': 'runs/HTLV_v2_enhanced/best_model.pt',
            'HPV': 'runs/HPV_v2_enhanced/best_model.pt',
            'HBV': 'runs/HBV_v2_enhanced/best_model.pt',
        }
        args.model_path = model_map[args.virus]

    # Load model
    print(f"Loading model: {args.model_path}")
    # Detect n_features from checkpoint
    ckpt = torch.load(args.model_path, weights_only=True)
    # Try to infer n_features from feat_encoder weight shape
    n_feat = 0
    for k in ckpt['model_state_dict']:
        if 'feat_encoder.0.weight' in k:
            n_feat = ckpt['model_state_dict'][k].shape[1]
            break

    model = EnhancedVISModel(n_features=n_feat, dropout=0.0).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    print(f"  Model loaded (n_features={n_feat})")

    # Find genome
    if args.genome is None:
        candidates = [
            'data/genome/hg38.fa',
            os.path.expanduser('~/genomes/hg38.fa'),
        ]
        for c in candidates:
            if os.path.exists(c):
                args.genome = c
                break

    if args.genome is None or not os.path.exists(args.genome):
        print("ERROR: hg38.fa genome not found. Please provide --genome path.")
        print("  Tried:", candidates)
        return

    # Load genome
    print(f"Loading genome: {args.genome}")
    genome = load_genome_fasta(args.genome)
    print(f"  Loaded {len(genome)} chromosomes")

    # Select chromosomes
    if args.chrom == 'all':
        chroms = sorted([c for c in genome if c.startswith('chr') and
                        len(c) <= 5 and c != 'chrM'],
                       key=lambda x: (len(x), x))
    else:
        chroms = [args.chrom]

    # Output file
    output_path = os.path.join(args.output_dir,
                               f'{args.virus}_integration_propensity.bedgraph')
    # Write header
    with open(output_path, 'w') as f:
        f.write(f'track type=bedGraph name="{args.virus}_VIS_propensity" '
                f'description="{args.virus} integration site propensity" '
                f'color=255,0,0\n')

    # Score each chromosome
    print(f"\nScoring {len(chroms)} chromosomes...")
    t0 = time.time()
    for chrom in chroms:
        if chrom not in genome:
            print(f"  {chrom}: not in genome, skipping")
            continue
        scores = score_chromosome(
            model, genome[chrom], chrom,
            window=args.window, step=args.step,
            batch_size=512, device=device,
            features=n_feat if n_feat > 0 else None)
        write_bedgraph(scores, chrom, output_path, args.virus)

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed/60:.1f} min")
    print(f"Output: {output_path}")

    # Summary stats
    print(f"\nTo visualize: upload {output_path} to UCSC Genome Browser or IGV")


if __name__ == '__main__':
    main()
