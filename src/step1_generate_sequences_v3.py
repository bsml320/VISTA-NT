#!/usr/bin/env python3
"""
step1_generate_sequences.py — VIS Pipeline v2
==============================================
Generate 1 kb (500 bp each side of VIS start) one-hot sequences
for all four viruses with HARD NEGATIVES.

HARD NEGATIVE STRATEGY:
  Negatives are sampled exclusively from OPEN CHROMATIN regions
  (merged ATAC + DNase peaks). This forces the model to learn
  sequence-specific integration signals rather than simple
  chromatin-accessibility differences.

  Traditional GC-matched negatives from the full genome result in
  uninformative features because GC-matching co-selects the same
  chromatin context as positives (AUROC ≈ 0.50 with 12 features).

  With open-chromatin negatives:
    • DNase/ATAC overlap is equalized → model cannot use it
    • Histone marks differ subtly between true VIS and random accessible
    • TF binding patterns, motif content, TSS proximity become discriminatory

  PERFORMANCE: All overlap checks use a sorted-array binary-search index
  (numpy searchsorted) instead of per-query pybedtools subprocess calls.
  This is ~1000× faster than the naive approach.

Parameters (hardcoded for reproducibility):
  FLANK     = 500   → 1 kb total window
  NEG_RATIO = 5     → 5 negatives per positive
  GC_TOL    = 0.02  → ±2% GC tolerance
  MAX_N_FRAC = 0.05 → discard if >5% N bases

Outputs (per virus, per split):
  output/{VIRUS}/{VIRUS}_{split}_X.npy      (N, 1000, 4) uint8
  output/{VIRUS}/{VIRUS}_{split}_y.npy      (N,)         uint8
  output/{VIRUS}/{VIRUS}_{split}_sites.bed  (N, 5)       chr/start/end/label/vis_start
  output/{VIRUS}/{VIRUS}_summary.txt

Usage:
  python step1_generate_sequences.py --virus HPV
  python step1_generate_sequences.py --virus HPV HIV HBV HTLV
  python step1_generate_sequences.py   # all 4 viruses
"""

import argparse
import os
import sys
import logging
import random
import numpy as np
import pandas as pd
from collections import Counter

logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)
log = logging.getLogger(__name__)

try:
    from pyfaidx import Fasta
except ImportError:
    sys.exit("[ERROR] pyfaidx not installed.  Run: pip install pyfaidx")

# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────
HERE      = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = "data/genome"
OUTBASE   = "data/v3_output"

VIS_FILES = {
    "HPV":  os.path.join(DATA_DIR, "hpv_deeplearning.txt"),
    "HBV":  os.path.join(DATA_DIR, "hbv_deeplearning.txt"),
    "HIV":  os.path.join(DATA_DIR, "hiv_deeplearning.txt"),
    "HTLV": os.path.join(DATA_DIR, "htlv_deeplearning.txt"),
}

GENOME_FA    = os.path.join(DATA_DIR, "hg38.fa")
BLACKLIST    = os.path.join(DATA_DIR, "hg38-blacklist.v2.bed")
REPEATS      = os.path.join(DATA_DIR, "rmsk.txt")
SEGDUP       = os.path.join(DATA_DIR, "segdup.bed")
OPEN_CHROM   = os.path.join("data/processed", "open_chromatin_merged.bed")

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
FLANK      = 500          # 500 bp each side → 1 kb window
SEQ_LEN    = FLANK * 2   # 1000 bp total
NEG_RATIO  = 5
GC_TOL     = 0.02
MAX_N_FRAC = 0.05
TRAIN_FRAC = 0.70
VAL_FRAC   = 0.15
SEED       = 42
MAX_ATTEMPTS = 3000       # per negative

VALID_CHROMS = {
    "chr1","chr2","chr3","chr4","chr5","chr6",
    "chr7","chr8","chr9","chr10","chr11","chr12",
    "chr13","chr14","chr15","chr16","chr17","chr18",
    "chr19","chr20","chr21","chr22","chrX","chrY"
}

EXCLUDED_REPEAT_CLASSES = {
    "Satellite","Simple_repeat","Low_complexity",
    "LTR","SINE","LINE","DNA",
    "rRNA","tRNA","snRNA","scRNA","srpRNA",
    "Centromeric","Unknown","Other"
}

# Hard-coded immune / polymorphic loci
HARDCODED_EXCL = [
    ("chr6",  28_510_120,  33_480_577),   # HLA / MHC
    ("chr14", 105_586_437, 106_879_844),  # IGH
    ("chr2",   88_857_361,  90_235_368),  # IGK
    ("chr22",  22_026_076,  22_922_913),  # IGL
    ("chr14",  21_621_904,  22_552_132),  # TCR alpha/delta
    ("chr7",  142_299_011, 142_813_287),  # TCR beta
]


# ─────────────────────────────────────────────────────────────────────────────
# FAST IN-MEMORY INTERVAL INDEX
# ─────────────────────────────────────────────────────────────────────────────
class IntervalIndex:
    """
    Per-chromosome sorted interval index for fast overlap queries.

    Build from a DataFrame with columns [chr, start, end].
    Uses numpy searchsorted for O(log n) per query instead of spawning
    bedtools subprocesses.

    overlaps(chrom, start, end) → True if any stored interval overlaps [start, end)
    """
    def __init__(self):
        # chrom → (starts_sorted, ends_sorted)  both numpy int32 arrays
        self._idx = {}

    @classmethod
    def from_dataframe(cls, df, chrom_col="chr", start_col="start", end_col="end"):
        obj = cls()
        for chrom, grp in df.groupby(chrom_col):
            if chrom not in VALID_CHROMS:
                continue
            starts = grp[start_col].values.astype(np.int32)
            ends   = grp[end_col].values.astype(np.int32)
            order  = np.argsort(starts)
            obj._idx[chrom] = (starts[order], ends[order])
        return obj

    def add_intervals(self, df, chrom_col="chr", start_col="start", end_col="end"):
        """Merge additional intervals into existing index."""
        for chrom, grp in df.groupby(chrom_col):
            if chrom not in VALID_CHROMS:
                continue
            new_s = grp[start_col].values.astype(np.int32)
            new_e = grp[end_col].values.astype(np.int32)
            if chrom in self._idx:
                old_s, old_e = self._idx[chrom]
                all_s = np.concatenate([old_s, new_s])
                all_e = np.concatenate([old_e, new_e])
            else:
                all_s, all_e = new_s, new_e
            order = np.argsort(all_s)
            self._idx[chrom] = (all_s[order], all_e[order])

    def overlaps(self, chrom, start, end):
        """Return True if any interval in chrom overlaps [start, end)."""
        entry = self._idx.get(chrom)
        if entry is None:
            return False
        starts, ends = entry
        # Any interval whose start < end AND whose end > start overlaps.
        # Binary search: find rightmost start < end
        i = np.searchsorted(starts, end, side="left")  # all starts[:i] < end
        if i == 0:
            return False
        # Among those, check if any end > start
        return bool(np.any(ends[:i] > start))

    def add_single(self, chrom, start, end):
        """Add one interval (used to track already-used negatives)."""
        s = np.array([start], dtype=np.int32)
        e = np.array([end],   dtype=np.int32)
        if chrom in self._idx:
            old_s, old_e = self._idx[chrom]
            all_s = np.concatenate([old_s, s])
            all_e = np.concatenate([old_e, e])
            order = np.argsort(all_s)
            self._idx[chrom] = (all_s[order], all_e[order])
        else:
            self._idx[chrom] = (s, e)


def _merge_intervals_df(df):
    """Merge overlapping intervals in a DataFrame with [chr, start, end]."""
    if len(df) == 0:
        return df
    rows = []
    for chrom, grp in df.groupby("chr"):
        arr = grp[["start","end"]].values
        arr = arr[np.argsort(arr[:,0])]
        merged = [arr[0].tolist()]
        for s, e in arr[1:]:
            if s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        for s, e in merged:
            rows.append({"chr": chrom, "start": s, "end": e})
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# SEQUENCE UTILITIES
# ─────────────────────────────────────────────────────────────────────────────
def gc_content(seq):
    valid = [b for b in seq if b in "ACGT"]
    if not valid:
        return 0.5
    return (seq.count("G") + seq.count("C")) / len(valid)

def passes_quality(seq, max_n_frac=MAX_N_FRAC):
    if seq is None or len(seq) != SEQ_LEN:
        return False
    return (seq.count("N") / SEQ_LEN) <= max_n_frac

def one_hot_encode(seq):
    """(SEQ_LEN, 4) uint8 — A/C/G/T → row index 0/1/2/3; N → zero row"""
    mapping = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
    arr = np.zeros((len(seq), 4), dtype=np.uint8)
    for i, b in enumerate(seq):
        j = mapping.get(b)
        if j is not None:
            arr[i, j] = 1
    return arr

def extract_seq(genome, chrom, start, end):
    try:
        return genome[chrom][start:end].seq.upper()
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# LOADING FILES
# ─────────────────────────────────────────────────────────────────────────────
def load_blacklist(path):
    df = pd.read_csv(path, sep="\t", header=None,
                     usecols=[0,1,2], names=["chr","start","end"],
                     dtype={"chr":str,"start":int,"end":int})
    return df[df["chr"].isin(VALID_CHROMS)].reset_index(drop=True)

def load_repeats(path):
    try:
        df = pd.read_csv(path, sep="\t", header=None,
                         usecols=[5,6,7,10],
                         names=["chr","start","end","repClass"],
                         dtype={"chr":str,"start":int,"end":int,"repClass":str})
    except Exception:
        df = pd.read_csv(path, sep="\t", header=None,
                         usecols=[0,1,2,3],
                         names=["chr","start","end","repClass"],
                         dtype={"chr":str,"start":int,"end":int,"repClass":str})
    df = df[df["chr"].isin(VALID_CHROMS)]
    mask = df["repClass"].apply(
        lambda c: any(e in str(c) for e in EXCLUDED_REPEAT_CLASSES))
    return df[mask][["chr","start","end"]].reset_index(drop=True)

def load_segdup(path):
    if not os.path.exists(path):
        return pd.DataFrame(columns=["chr","start","end"])
    df = pd.read_csv(path, sep="\t", header=None,
                     usecols=[0,1,2], names=["chr","start","end"],
                     dtype={"chr":str,"start":int,"end":int})
    return df[df["chr"].isin(VALID_CHROMS)].reset_index(drop=True)

def load_vis_bed(path):
    df = pd.read_csv(path, sep="\t", header=None,
                     names=["chr","start","end"],
                     dtype={"chr":str,"start":int,"end":int})
    df = df[df["chr"].isin(VALID_CHROMS)].drop_duplicates(
        subset=["chr","start","end"])
    return df.reset_index(drop=True)

def load_open_chromatin(path):
    if not os.path.exists(path):
        log.error(f"Open chromatin file not found: {path}")
        log.error("Run step0_prepare_open_chromatin.sh first.")
        sys.exit(1)
    df = pd.read_csv(path, sep="\t", header=None,
                     names=["chr","start","end"],
                     dtype={"chr":str,"start":int,"end":int})
    return df[df["chr"].isin(VALID_CHROMS)].reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# EXCLUSION INDEX CONSTRUCTION
# ─────────────────────────────────────────────────────────────────────────────
def build_exclusion_index(blacklist, repeats, segdup):
    log.info("Building exclusion index (fast numpy) ...")
    hc = pd.DataFrame(HARDCODED_EXCL, columns=["chr","start","end"])
    all_excl = pd.concat([blacklist, repeats, segdup, hc], ignore_index=True)
    all_excl = all_excl[all_excl["chr"].isin(VALID_CHROMS)]
    merged   = _merge_intervals_df(all_excl)
    idx = IntervalIndex.from_dataframe(merged)
    log.info(f"  Exclusion intervals: {len(merged):,}")
    return idx

def build_open_chrom_index(open_chrom_df):
    log.info("Building open chromatin index (fast numpy) ...")
    merged = _merge_intervals_df(open_chrom_df)
    idx = IntervalIndex.from_dataframe(merged)
    log.info(f"  Open chromatin intervals: {len(merged):,}")
    return idx


# ─────────────────────────────────────────────────────────────────────────────
# POSITIVE EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────
def extract_positives(vis_df, genome, excl_idx):
    log.info("Extracting positives ...")
    records, coords = [], []
    stats = Counter()

    for _, row in vis_df.iterrows():
        chrom     = row["chr"]
        vis_start = int(row["start"])
        win_start = vis_start - FLANK
        win_end   = vis_start + FLANK

        chrom_len = len(genome[chrom]) if chrom in genome else 0
        if win_start < 0 or win_end > chrom_len:
            stats["edge"] += 1; continue
        if excl_idx.overlaps(chrom, win_start, win_end):
            stats["excl"] += 1; continue
        seq = extract_seq(genome, chrom, win_start, win_end)
        if not passes_quality(seq):
            stats["qual"] += 1; continue

        header = f"pos|{chrom}|{win_start}|{win_end}|vis_start={vis_start}"
        records.append((header, seq))
        coords.append((chrom, win_start, win_end, vis_start))
        stats["kept"] += 1

    log.info(f"  Kept={stats['kept']:,} | edge={stats['edge']} | "
             f"excl={stats['excl']} | qual={stats['qual']}")
    return records, coords


# ─────────────────────────────────────────────────────────────────────────────
# SITE-BASED TRAIN/VAL/TEST SPLIT
# ─────────────────────────────────────────────────────────────────────────────
def split_sites(records, coords, seed=SEED):
    rng = random.Random(seed)
    n = len(records)
    idx = list(range(n))
    rng.shuffle(idx)

    n_train = int(n * TRAIN_FRAC)
    n_val   = int(n * VAL_FRAC)

    def target(i):
        return "train" if i < n_train else ("val" if i < n_train+n_val else "test")

    assigned = {"train": [], "val": [], "test": []}
    splits   = {"train": [], "val": [], "test": []}
    split_coords = {"train": [], "val": [], "test": []}

    # Use an IntervalIndex per split for fast cross-split overlap checks
    assigned_idx = {s: IntervalIndex() for s in ["train","val","test"]}

    skipped = 0
    for pos, site_idx in enumerate(idx):
        chrom, ws, we, vis_start = coords[site_idx]
        proposed = target(pos)

        cross_overlap = False
        for sname, sidx in assigned_idx.items():
            if sname == proposed:
                continue
            if sidx.overlaps(chrom, ws, we):
                cross_overlap = True; break
        if cross_overlap:
            skipped += 1; continue

        splits[proposed].append(records[site_idx])
        split_coords[proposed].append(coords[site_idx])
        assigned[proposed].append((chrom, ws, we))
        assigned_idx[proposed].add_single(chrom, ws, we)

    log.info(f"  Split: train={len(splits['train'])} val={len(splits['val'])} "
             f"test={len(splits['test'])} | skipped={skipped}")
    return splits, split_coords, assigned


# ─────────────────────────────────────────────────────────────────────────────
# NEGATIVE GENERATION  (HARD: from open chromatin)
# ─────────────────────────────────────────────────────────────────────────────
def build_neg_excl_index(excl_idx, all_pos_coords, buffer_bp=5000):
    """
    Extend exclusion index with all positive windows + buffer.
    buffer_bp: minimum distance (bp) between a negative window and any
               positive window edge. Prevents nearby negatives that share
               the same local structural/chromatin properties.
               Recommended: 5000-10000 bp for structural feature studies.
    """
    log.info(f"Building negative exclusion index (excl + positives ± {buffer_bp}bp buffer) ...")
    import copy
    neg_excl = copy.deepcopy(excl_idx)
    pos_df = pd.DataFrame(
        [(c, max(0, s - buffer_bp), e + buffer_bp) for c, s, e, _ in all_pos_coords],
        columns=["chr","start","end"]
    )
    neg_excl.add_intervals(pos_df)
    log.info(f"  Added {len(all_pos_coords):,} positive windows (± {buffer_bp}bp buffer) to exclusion")
    return neg_excl


def generate_negatives_for_split(
    split_name, pos_recs, pos_coords, genome,
    neg_excl_idx, open_chrom_idx, rng
):
    """
    For each positive window, sample NEG_RATIO negatives from:
      - Same chromosome
      - Must OVERLAP open chromatin (hard negative constraint)
      - GC-matched within ±GC_TOL
      - No overlap with exclusion index (positives + repeats + ...)
      - No overlap with already-accepted negatives
    All overlap checks use the fast IntervalIndex (numpy searchsorted).
    """
    neg_records  = []
    used_neg_idx = IntervalIndex()   # tracks accepted negatives to avoid overlap

    for i, ((header, pos_seq), (chrom, p_ws, p_we, _)) in enumerate(
            zip(pos_recs, pos_coords)):
        target_gc = gc_content(pos_seq)
        chrom_len = len(genome[chrom]) if chrom in genome else 0
        if chrom_len < SEQ_LEN + 2 * FLANK:
            continue

        collected = 0
        attempts  = 0
        while collected < NEG_RATIO and attempts < MAX_ATTEMPTS:
            attempts += 1
            win_start = rng.randint(FLANK, chrom_len - FLANK - 1)
            win_end   = win_start + SEQ_LEN

            # Gate 1 — exclusion (includes all positives)
            if neg_excl_idx.overlaps(chrom, win_start, win_end):
                continue
            # Gate 2 — must be in open chromatin (HARD NEGATIVE)
            if not open_chrom_idx.overlaps(chrom, win_start, win_end):
                continue
            # Gate 3 — no overlap with other accepted negatives
            if used_neg_idx.overlaps(chrom, win_start, win_end):
                continue
            # Gate 4 — sequence quality
            seq = extract_seq(genome, chrom, win_start, win_end)
            if not passes_quality(seq):
                continue
            # Gate 5 — GC match
            if abs(gc_content(seq) - target_gc) > GC_TOL:
                continue

            neg_records.append((
                f"neg|{chrom}|{win_start}|{win_end}|matched_pos_{split_name}_{i}",
                seq
            ))
            used_neg_idx.add_single(chrom, win_start, win_end)
            collected += 1

        if collected < NEG_RATIO and i % 500 == 0:
            log.debug(f"  [{split_name}] pos {i} ({chrom}): "
                      f"found {collected}/{NEG_RATIO} in {attempts} attempts")

    ratio = len(neg_records) / len(pos_recs) if pos_recs else 0
    log.info(f"  {split_name}: {len(pos_recs)} pos + {len(neg_records)} neg "
             f"(ratio 1:{ratio:.2f})")
    return neg_records


# ─────────────────────────────────────────────────────────────────────────────
# SAVING OUTPUTS
# ─────────────────────────────────────────────────────────────────────────────
def save_split(pos_recs, neg_recs, split, virus, outdir):
    all_recs = [(h, s, 1) for h, s in pos_recs] + \
               [(h, s, 0) for h, s in neg_recs]
    n = len(all_recs)

    X = np.zeros((n, SEQ_LEN, 4), dtype=np.uint8)
    y = np.zeros(n, dtype=np.uint8)
    bed_rows = []

    for i, (header, seq, label) in enumerate(all_recs):
        X[i] = one_hot_encode(seq)
        y[i] = label
        parts = header.split("|")
        chrom = parts[1]; ws = int(parts[2]); we = int(parts[3])
        vis_start = we  # fallback
        for p in parts[4:]:
            if p.startswith("vis_start="):
                vis_start = int(p.split("=")[1])
        bed_rows.append([chrom, ws, we, label, vis_start])

    os.makedirs(outdir, exist_ok=True)
    np.save(os.path.join(outdir, f"{virus}_{split}_X.npy"), X)
    np.save(os.path.join(outdir, f"{virus}_{split}_y.npy"), y)

    bed_df = pd.DataFrame(bed_rows, columns=["chr","start","end","label","vis_start"])
    bed_df.to_csv(
        os.path.join(outdir, f"{virus}_{split}_sites.bed"),
        sep="\t", index=False, header=True)

    log.info(f"  Saved: {virus}_{split}_X.npy {X.shape} | y={y.sum()} pos")
    return X.shape


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def run_virus(virus):
    log.info(f"\n{'='*60}")
    log.info(f"  VIRUS: {virus}")
    log.info(f"{'='*60}")
    outdir = os.path.join(OUTBASE, virus)
    os.makedirs(outdir, exist_ok=True)

    log.info("Loading genome ...")
    genome = Fasta(GENOME_FA)

    log.info("Loading exclusion files ...")
    bl   = load_blacklist(BLACKLIST)
    rep  = load_repeats(REPEATS)
    sd   = load_segdup(SEGDUP)
    excl_idx = build_exclusion_index(bl, rep, sd)

    log.info("Loading open chromatin index ...")
    oc_df  = load_open_chromatin(OPEN_CHROM)
    oc_idx = build_open_chrom_index(oc_df)

    log.info(f"Loading VIS sites: {VIS_FILES[virus]}")
    vis_df = load_vis_bed(VIS_FILES[virus])
    log.info(f"  Loaded {len(vis_df):,} sites")

    pos_recs, pos_coords = extract_positives(vis_df, genome, excl_idx)
    if len(pos_recs) == 0:
        log.error("No positives extracted. Check input files.")
        return

    pos_splits, pos_split_coords, assigned = split_sites(pos_recs, pos_coords)

    # Build neg exclusion (all positives + standard exclusions)
    all_pos_coords_for_excl = [
        c for coords in pos_split_coords.values() for c in coords
    ]
    neg_excl = build_neg_excl_index(excl_idx, all_pos_coords_for_excl)

    log.info("Generating HARD negatives (from open chromatin) ...")
    neg_splits = {}
    for split_name in ["train","val","test"]:
        rng = random.Random(SEED + hash(split_name) % 999)
        neg_splits[split_name] = generate_negatives_for_split(
            split_name,
            pos_splits[split_name],
            pos_split_coords[split_name],
            genome,
            neg_excl,
            oc_idx,
            rng
        )

    log.info("Saving outputs ...")
    summary_lines = [f"Virus: {virus}", f"Window: {SEQ_LEN}bp (FLANK={FLANK})",
                     "Negative strategy: open chromatin (ATAC+DNase), GC-matched",
                     ""]
    for split_name in ["train","val","test"]:
        shape = save_split(
            pos_splits[split_name], neg_splits[split_name],
            split_name, virus, outdir
        )
        n_pos = len(pos_splits[split_name])
        n_neg = len(neg_splits[split_name])
        summary_lines.append(
            f"  {split_name:5s}: {n_pos} pos + {n_neg} neg = {n_pos+n_neg} total"
        )

    with open(os.path.join(outdir, f"{virus}_summary.txt"), "w") as f:
        f.write("\n".join(summary_lines) + "\n")

    log.info(f"  Done: {virus}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--virus", nargs="+",
                        choices=["HPV","HBV","HIV","HTLV"],
                        default=["HPV","HBV","HIV","HTLV"])
    args = parser.parse_args()
    for v in args.virus:
        run_virus(v)


if __name__ == "__main__":
    main()
