"""
FASTA-based PyTorch Dataset for viral integration site prediction.
Reads FASTA files directly, one-hot encodes DNA sequences on the fly.
Supports RC-aware training (augmentation) and evaluation (TTA).
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler


# One-hot encoding: A=0, C=1, G=2, T=3
NUCLEOTIDE_MAP = {
    'A': 0, 'a': 0,
    'C': 1, 'c': 1,
    'G': 2, 'g': 2,
    'T': 3, 't': 3,
}
NUM_BASES = 4
SEQ_LEN = 2000


def parse_fasta(filepath):
    """Parse a FASTA file, returning list of (header, sequence) tuples."""
    records = []
    header = None
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith('>'):
                header = line[1:]
            else:
                if header is not None:
                    records.append((header, line))
                    header = None
    return records


def parse_header(header):
    """Extract metadata from FASTA header string."""
    parts = header.split('|')
    info = {'type': parts[0]}  # pos or neg
    if len(parts) >= 4:
        info['chrom'] = parts[1]
        info['start'] = int(parts[2])
        info['end'] = int(parts[3])
    for part in parts[4:]:
        if '=' in part:
            key, val = part.split('=', 1)
            info[key] = val
    return info


def one_hot_encode(sequence):
    """One-hot encode a DNA sequence. Returns (4, seq_len) float32 array."""
    seq_len = len(sequence)
    encoded = np.zeros((NUM_BASES, seq_len), dtype=np.float32)
    for i, nuc in enumerate(sequence):
        idx = NUCLEOTIDE_MAP.get(nuc, -1)
        if idx >= 0:
            encoded[idx, i] = 1.0
    return encoded


# ---------------------------------------------------------------------------
# RC-aware Dataset: sites as units, not individual sequences
# ---------------------------------------------------------------------------

class VISSiteDataset(Dataset):
    """
    RC-aware dataset. Each item is a genomic *site* (with both rc=0 and rc=1).

    Training mode: randomly pick rc=0 or rc=1 per site (RC augmentation).
    Eval mode: return both strands for test-time augmentation.
    """

    def __init__(self, fasta_path, mode='train', max_samples=None):
        """
        Args:
            fasta_path: Path to combined FASTA (rc=0 and rc=1 are adjacent pairs).
            mode: 'train' (random RC augmentation) or 'eval' (return both).
            max_samples: Limit number of sites (for debugging).
        """
        all_records = parse_fasta(fasta_path)
        self.mode = mode

        # Group into sites: pairs of (rc=0_seq, rc=1_seq, label)
        self.sites = []
        for i in range(0, len(all_records), 2):
            header0, seq0 = all_records[i]
            header1, seq1 = all_records[i + 1]
            info = parse_header(header0)
            if 'label' in info:
                label = int(info['label'])
            else:
                label = 1 if info['type'] == 'pos' else 0
            self.sites.append((seq0, seq1, label))

        if max_samples is not None:
            self.sites = self.sites[:max_samples]

        # Pre-extract labels for sampler
        self.labels = np.array([s[2] for s in self.sites], dtype=np.int64)

    def __len__(self):
        return len(self.sites)

    def __getitem__(self, idx):
        seq0, seq1, label = self.sites[idx]
        y = torch.tensor(label, dtype=torch.float32)

        if self.mode == 'train':
            # RC augmentation: randomly pick forward or reverse complement
            seq = seq0 if torch.rand(1).item() < 0.5 else seq1
            x = one_hot_encode(seq)
            return torch.from_numpy(x), y
        else:
            # Eval: return both strands
            x0 = torch.from_numpy(one_hot_encode(seq0))
            x1 = torch.from_numpy(one_hot_encode(seq1))
            return x0, x1, y

    @property
    def pos_weight(self):
        n_pos = self.labels.sum()
        n_neg = len(self.labels) - n_pos
        return n_neg / max(n_pos, 1)

    @property
    def class_counts(self):
        n_pos = int(self.labels.sum())
        n_neg = len(self.labels) - n_pos
        return {'pos': n_pos, 'neg': n_neg}


def make_weighted_sampler(dataset):
    """Create a WeightedRandomSampler that oversamples the minority class."""
    n_pos = dataset.labels.sum()
    n_neg = len(dataset.labels) - n_pos
    weight_pos = 1.0 / max(n_pos, 1)
    weight_neg = 1.0 / max(n_neg, 1)
    weights = np.where(dataset.labels == 1, weight_pos, weight_neg)
    return WeightedRandomSampler(
        weights=torch.from_numpy(weights).double(),
        num_samples=len(dataset),
        replacement=True,
    )


def get_dataloaders(data_dir, virus, batch_size=256, num_workers=4,
                    use_sampler=False, max_samples=None):
    """
    Build train/val/test DataLoaders from FASTA files.
    Uses RC-aware site-based dataset.
    Supports multi-virus: pass comma-separated virus names (e.g., 'HPV,HBV,HIV,HTLV').
    """
    viruses = [v.strip() for v in virus.split(',')]
    loaders = {}

    for split in ['train', 'val', 'test']:
        datasets = []
        for v in viruses:
            # Handle modified datasets: dir is e.g. HPV_modified but
            # files inside are named HPV_train_combined.fa
            base_name = v.split('_')[0] if '_' in v else v
            fasta_path = os.path.join(data_dir, v, 'fasta',
                                      f'{base_name}_{split}_combined.fa')
            mode = 'train' if split == 'train' else 'eval'
            ds = VISSiteDataset(fasta_path, mode=mode,
                                max_samples=max_samples)
            datasets.append(ds)

        if len(datasets) == 1:
            dataset = datasets[0]
        else:
            # Concatenate multi-virus datasets
            dataset = ConcatSiteDataset(datasets)

        counts = dataset.class_counts
        virus_str = ','.join(viruses) if len(viruses) > 1 else viruses[0]
        print(f"  {split}: {len(dataset)} sites "
              f"(pos={counts['pos']}, neg={counts['neg']}) [{virus_str}]")

        if split == 'train':
            pos_weight = dataset.pos_weight
            sampler = make_weighted_sampler(dataset) if use_sampler else None
            loaders[split] = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=(sampler is None),
                sampler=sampler,
                num_workers=num_workers,
                pin_memory=True,
                drop_last=True,
            )
        else:
            loaders[split] = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True,
            )

    loaders['pos_weight'] = pos_weight
    return loaders


class ConcatSiteDataset(Dataset):
    """Concatenate multiple VISSiteDatasets (for multi-virus training)."""

    def __init__(self, datasets):
        self.datasets = datasets
        self.cumulative_sizes = []
        total = 0
        for ds in datasets:
            total += len(ds)
            self.cumulative_sizes.append(total)
        self.labels = np.concatenate([ds.labels for ds in datasets])

    def __len__(self):
        return self.cumulative_sizes[-1]

    def __getitem__(self, idx):
        for i, ds in enumerate(self.datasets):
            if idx < self.cumulative_sizes[i]:
                offset = self.cumulative_sizes[i - 1] if i > 0 else 0
                return ds[idx - offset]

    @property
    def pos_weight(self):
        n_pos = self.labels.sum()
        n_neg = len(self.labels) - n_pos
        return n_neg / max(n_pos, 1)

    @property
    def class_counts(self):
        n_pos = int(self.labels.sum())
        n_neg = len(self.labels) - n_pos
        return {'pos': n_pos, 'neg': n_neg}
