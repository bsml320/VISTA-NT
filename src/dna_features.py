"""
DNA structural and sequence features computable purely from sequence.
All features return (n_channels, seq_len) arrays to stack with one-hot.

Features:
1. G-quadruplex prediction
2. R-loop propensity (GC-skew)
3. DNA flexibility/bendability (dinucleotide steps)
4. Palindromic/hairpin density
5. Microhomology (short repeat density)
6. Sequence complexity (Shannon entropy)
"""

import re
import numpy as np


# ---------------------------------------------------------------------------
# 1. G-quadruplex prediction
# ---------------------------------------------------------------------------

G4_PATTERN = re.compile(r'(G{3,}[ACGT]{1,7}){3,}G{3,}', re.IGNORECASE)
G4_RC_PATTERN = re.compile(r'(C{3,}[ACGT]{1,7}){3,}C{3,}', re.IGNORECASE)


def g4_score(sequence, window=50):
    """
    Scan for G-quadruplex forming potential.
    Returns (2, seq_len): [G4_forward, G4_reverse_strand]
    """
    seq = sequence.upper()
    n = len(seq)
    g4_fwd = np.zeros(n, dtype=np.float32)
    g4_rev = np.zeros(n, dtype=np.float32)

    # Forward G4
    for m in G4_PATTERN.finditer(seq):
        s, e = m.start(), m.end()
        g4_fwd[s:e] = 1.0

    # Reverse strand G4 (C-rich on forward = G-rich on reverse)
    for m in G4_RC_PATTERN.finditer(seq):
        s, e = m.start(), m.end()
        g4_rev[s:e] = 1.0

    # Smooth with window for local density
    if window > 1:
        kernel = np.ones(window, dtype=np.float32) / window
        g4_fwd = np.convolve(g4_fwd, kernel, mode='same')
        g4_rev = np.convolve(g4_rev, kernel, mode='same')

    return np.stack([g4_fwd, g4_rev])  # (2, n)


# ---------------------------------------------------------------------------
# 2. R-loop propensity (GC-skew)
# ---------------------------------------------------------------------------

def gc_skew(sequence, window=50):
    """
    GC-skew = (G-C)/(G+C) in sliding windows.
    High positive skew = R-loop prone (G-rich template strand).
    Returns (1, seq_len)
    """
    seq = sequence.upper()
    n = len(seq)
    skew = np.zeros(n, dtype=np.float32)

    for i in range(n):
        start = max(0, i - window // 2)
        end = min(n, i + window // 2)
        w = seq[start:end]
        g = w.count('G')
        c = w.count('C')
        if g + c > 0:
            skew[i] = (g - c) / (g + c)

    return skew.reshape(1, -1)  # (1, n)


# ---------------------------------------------------------------------------
# 3. DNA flexibility/bendability
# ---------------------------------------------------------------------------

# Trinucleotide bendability (from Brukner et al. 1995, DNase I cutting)
BENDABILITY = {
    'AAA': 0.0, 'AAC': 0.3, 'AAG': 0.3, 'AAT': -0.1,
    'ACA': 0.7, 'ACC': 0.5, 'ACG': 0.6, 'ACT': 0.3,
    'AGA': 0.7, 'AGC': 0.5, 'AGG': 0.4, 'AGT': 0.3,
    'ATA': 0.6, 'ATC': 0.5, 'ATG': 0.5, 'ATT': -0.1,
    'CAA': 0.7, 'CAC': 0.8, 'CAG': 0.9, 'CAT': 0.5,
    'CCA': 0.8, 'CCC': 0.6, 'CCG': 0.7, 'CCT': 0.4,
    'CGA': 1.0, 'CGC': 0.8, 'CGG': 0.7, 'CGT': 0.6,
    'CTA': 0.9, 'CTC': 0.7, 'CTG': 0.9, 'CTT': 0.3,
    'GAA': 0.7, 'GAC': 0.8, 'GAG': 0.7, 'GAT': 0.5,
    'GCA': 0.8, 'GCC': 0.6, 'GCG': 0.8, 'GCT': 0.5,
    'GGA': 0.4, 'GGC': 0.6, 'GGG': 0.6, 'GGT': 0.5,
    'GTA': 0.6, 'GTC': 0.8, 'GTG': 0.8, 'GTT': 0.3,
    'TAA': 0.6, 'TAC': 0.6, 'TAG': 0.9, 'TAT': 0.6,
    'TCA': 0.7, 'TCC': 0.7, 'TCG': 1.0, 'TCT': 0.7,
    'TGA': 0.7, 'TGC': 0.8, 'TGG': 0.8, 'TGT': 0.7,
    'TTA': 0.6, 'TTC': 0.7, 'TTG': 0.7, 'TTT': 0.0,
}


def flexibility(sequence):
    """
    DNA flexibility from trinucleotide bendability scores.
    Returns (1, seq_len)
    """
    seq = sequence.upper()
    n = len(seq)
    flex = np.zeros(n, dtype=np.float32)

    for i in range(n - 2):
        tri = seq[i:i+3]
        if all(c in 'ACGT' for c in tri):
            flex[i+1] = BENDABILITY.get(tri, 0.5)

    flex[0] = flex[1]
    flex[-1] = flex[-2]
    return flex.reshape(1, -1)  # (1, n)


# ---------------------------------------------------------------------------
# 4. Palindromic/hairpin density
# ---------------------------------------------------------------------------

COMPLEMENT = {'A': 'T', 'T': 'A', 'G': 'C', 'C': 'G'}


def palindrome_density(sequence, min_len=4, max_len=8, window=30):
    """
    Scan for inverted repeats (palindromes) that can form hairpins.
    Returns (1, seq_len)
    """
    seq = sequence.upper()
    n = len(seq)
    density = np.zeros(n, dtype=np.float32)

    for k in range(min_len, max_len + 1):
        for i in range(n - k + 1):
            subseq = seq[i:i+k]
            rc = ''.join(COMPLEMENT.get(c, 'N') for c in reversed(subseq))
            if subseq == rc and all(c in 'ACGT' for c in subseq):
                density[i:i+k] += 1.0

    # Normalize and smooth
    if density.max() > 0:
        density /= density.max()

    if window > 1:
        kernel = np.ones(window, dtype=np.float32) / window
        density = np.convolve(density, kernel, mode='same')

    return density.reshape(1, -1)  # (1, n)


# ---------------------------------------------------------------------------
# 5. Microhomology (short repeat density)
# ---------------------------------------------------------------------------

def microhomology(sequence, kmer_size=4, window=100):
    """
    Fast microhomology: count k-mer repeats in sliding windows.
    Uses hash-based counting instead of O(n²) pairwise comparison.
    Returns (1, seq_len)
    """
    seq = sequence.upper()
    n = len(seq)
    mh = np.zeros(n, dtype=np.float32)
    k = kmer_size

    # Build k-mer positions index
    kmer_positions = {}
    for i in range(n - k + 1):
        kmer = seq[i:i+k]
        if 'N' not in kmer:
            if kmer not in kmer_positions:
                kmer_positions[kmer] = []
            kmer_positions[kmer].append(i)

    # For each position, count nearby repeats of its k-mer
    for i in range(n - k + 1):
        kmer = seq[i:i+k]
        if kmer in kmer_positions:
            positions = kmer_positions[kmer]
            count = sum(1 for p in positions
                       if p != i and abs(p - i) <= window)
            mh[i] = count

    if mh.max() > 0:
        mh /= mh.max()

    return mh.reshape(1, -1)  # (1, n)


# ---------------------------------------------------------------------------
# 6. Sequence complexity (Shannon entropy)
# ---------------------------------------------------------------------------

def entropy(sequence, window=30):
    """
    Shannon entropy in sliding windows.
    Low entropy = repetitive/simple → fragile.
    Returns (1, seq_len)
    """
    seq = sequence.upper()
    n = len(seq)
    ent = np.zeros(n, dtype=np.float32)

    for i in range(n):
        start = max(0, i - window // 2)
        end = min(n, i + window // 2)
        w = seq[start:end]
        counts = np.array([w.count(c) for c in 'ACGT'], dtype=np.float32)
        total = counts.sum()
        if total > 0:
            p = counts / total
            p = p[p > 0]
            ent[i] = -np.sum(p * np.log2(p))

    # Normalize to [0, 1] (max entropy = 2 bits for 4 symbols)
    ent /= 2.0
    return ent.reshape(1, -1)  # (1, n)


# ---------------------------------------------------------------------------
# Combined feature extraction
# ---------------------------------------------------------------------------

def extract_all_structural(sequence):
    """
    Extract all 7 structural feature channels from a DNA sequence.
    Returns (7, seq_len) float32 array.

    Channels:
      0: G4 forward strand
      1: G4 reverse strand
      2: GC-skew (R-loop propensity)
      3: DNA flexibility
      4: Palindrome density
      5: Microhomology density
      6: Sequence complexity (entropy)
    """
    g4 = g4_score(sequence)           # (2, n)
    skew = gc_skew(sequence)          # (1, n)
    flex = flexibility(sequence)      # (1, n)
    pali = palindrome_density(sequence)  # (1, n)
    mh = microhomology(sequence)      # (1, n)
    ent = entropy(sequence)           # (1, n)

    return np.concatenate([g4, skew, flex, pali, mh, ent], axis=0)  # (7, n)
