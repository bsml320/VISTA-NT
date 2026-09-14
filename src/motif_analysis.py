"""
Extract and analyze learned motifs from CNN first-layer filters.
Converts conv1d filters into position weight matrices (PWMs),
identifies which sequences maximally activate each filter,
and compares to known motifs.
"""

import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from dataset import parse_fasta, parse_header, one_hot_encode
from models import build_model

NUC = ['A', 'C', 'G', 'T']


def extract_filter_pwms(model):
    """Extract first conv layer filters as PWMs."""
    # First conv layer: (out_channels, 4, kernel_size)
    weights = model.conv1.weight.detach().cpu().numpy()
    n_filters, n_channels, k_size = weights.shape
    print(f"Extracted {n_filters} filters, size {k_size}bp")
    return weights


def get_max_activating_sequences(model, sequences, device,
                                 n_top=20, batch_size=256):
    """
    For each first-layer filter, find sequences that maximally activate it
    and extract the subsequences aligned to max activation positions.
    """
    model.eval()

    # Hook to capture first conv layer output
    activations = []
    def hook_fn(module, input, output):
        activations.append(output.detach().cpu())

    handle = model.conv1.register_forward_hook(hook_fn)

    # Process all sequences
    all_acts = []
    for i in range(0, len(sequences), batch_size):
        batch_seqs = sequences[i:i+batch_size]
        x = torch.stack([
            torch.from_numpy(one_hot_encode(s)) for s in batch_seqs
        ]).to(device)
        activations.clear()
        with torch.no_grad():
            model(x)
        all_acts.append(activations[0])  # (batch, n_filters, seq_len)

    handle.remove()
    all_acts = torch.cat(all_acts, dim=0)  # (N, n_filters, seq_len)
    n_seqs, n_filters, seq_len = all_acts.shape

    kernel_size = model.conv1.weight.shape[2]

    # For each filter, find top activating positions
    filter_motifs = {}
    for f in range(n_filters):
        # Max activation per sequence
        max_vals, max_pos = all_acts[:, f, :].max(dim=1)
        # Top n_top sequences
        top_idx = max_vals.argsort(descending=True)[:n_top]

        subseqs = []
        for idx in top_idx:
            seq = sequences[idx.item()]
            pos = max_pos[idx.item()].item()
            # Extract subsequence aligned to activation
            start = max(0, pos - kernel_size // 2)
            end = min(len(seq), start + kernel_size)
            start = max(0, end - kernel_size)  # adjust if near end
            subseqs.append(seq[start:end].upper())

        # Build PWM from aligned subsequences
        pwm = np.zeros((4, kernel_size))
        for subseq in subseqs:
            for j, nuc in enumerate(subseq[:kernel_size]):
                nuc_idx = {'A': 0, 'C': 1, 'G': 2, 'T': 3}.get(nuc, -1)
                if nuc_idx >= 0:
                    pwm[nuc_idx, j] += 1
        pwm = pwm / pwm.sum(axis=0, keepdims=True).clip(min=1)

        # Max activation strength
        avg_activation = max_vals[top_idx].mean().item()

        filter_motifs[f] = {
            'pwm': pwm,
            'consensus': ''.join(NUC[np.argmax(pwm[:, j])] for j in range(kernel_size)),
            'activation': avg_activation,
            'subseqs': subseqs[:5],  # save top 5 for display
        }

    return filter_motifs


def information_content(pwm):
    """Compute per-position information content (bits)."""
    ic = np.zeros(pwm.shape[1])
    for j in range(pwm.shape[1]):
        col = pwm[:, j]
        col = col[col > 0]
        entropy = -np.sum(col * np.log2(col))
        ic[j] = 2.0 - entropy  # max entropy for 4 nucleotides = 2 bits
    return ic


def print_motif_logo(pwm, consensus, width=None):
    """Print a simple text-based motif logo."""
    if width is None:
        width = pwm.shape[1]
    ic = information_content(pwm)

    lines = {n: '' for n in NUC}
    for j in range(width):
        for ni, nuc in enumerate(NUC):
            val = pwm[ni, j]
            if val > 0.5:
                lines[nuc] += nuc.upper()
            elif val > 0.25:
                lines[nuc] += nuc.lower()
            else:
                lines[nuc] += '.'
    return lines, ic


def analyze_filter_preferences(filter_motifs, n_display=30):
    """Analyze and display the most informative filters."""
    # Rank by information content
    scored = []
    for f_id, motif in filter_motifs.items():
        ic = information_content(motif['pwm'])
        total_ic = ic.sum()
        max_ic = ic.max()
        scored.append((f_id, total_ic, max_ic, motif))

    scored.sort(key=lambda x: x[1], reverse=True)

    print(f"\nTop {n_display} most informative filters:")
    print(f"{'Filter':>8} {'TotalIC':>8} {'MaxIC':>6} {'Activation':>11} {'Consensus'}")
    print('-' * 70)

    results = []
    for f_id, total_ic, max_ic, motif in scored[:n_display]:
        consensus = motif['consensus']
        act = motif['activation']
        print(f"{f_id:>8} {total_ic:>8.2f} {max_ic:>6.2f} {act:>11.4f} {consensus}")

        # Check for known motif patterns
        notes = []
        c = consensus.upper()
        if 'CG' in c:
            notes.append('CpG')
        if 'TATA' in c:
            notes.append('TATA-like')
        if 'GATA' in c:
            notes.append('GATA-like')
        if 'CTCF' in c or ('CC' in c and 'GG' in c):
            notes.append('possible CTCF')
        # HIV integrase consensus: weak palindrome
        if any(c[i] == {'A':'T','T':'A','G':'C','C':'G'}.get(c[-(i+1)], '')
               for i in range(min(3, len(c)//2))):
            notes.append('palindromic')

        if notes:
            print(f"         → {', '.join(notes)}")

        results.append({
            'filter_id': f_id,
            'total_ic': float(total_ic),
            'max_ic': float(max_ic),
            'activation': float(act),
            'consensus': consensus,
            'top_seqs': motif['subseqs'],
        })

    return results


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--model_path', required=True)
    p.add_argument('--model_type', default='cnn')
    p.add_argument('--data_dir', default='VISDB')
    p.add_argument('--virus', default='HIV')
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--n_seqs', type=int, default=3000)
    p.add_argument('--output', default=None)
    args = p.parse_args()

    device = torch.device(f'cuda:{args.gpu}')

    # Load model
    model = build_model(args.model_type, dropout=0.0).to(device)
    ckpt = torch.load(args.model_path, weights_only=True)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    print(f"Loaded: {args.model_path}")

    # Load sequences (positives only — what the model predicts as VIS)
    fasta_path = os.path.join(args.data_dir, args.virus, 'fasta',
                              f'{args.virus}_test_combined.fa')
    records = parse_fasta(fasta_path)
    pos_seqs = []
    neg_seqs = []
    for i in range(0, len(records), 2):
        header, seq = records[i]
        info = parse_header(header)
        if info['type'] == 'pos' and len(pos_seqs) < args.n_seqs:
            pos_seqs.append(seq)
        elif info['type'] == 'neg' and len(neg_seqs) < args.n_seqs:
            neg_seqs.append(seq)

    print(f"Loaded {len(pos_seqs)} positive, {len(neg_seqs)} negative sequences")

    # Extract filter PWMs from max-activating positive sequences
    print("\n=== Analyzing filters on POSITIVE sequences ===")
    pos_motifs = get_max_activating_sequences(
        model, pos_seqs, device, n_top=50)
    pos_results = analyze_filter_preferences(pos_motifs, n_display=30)

    # Compare: which filters differentiate pos vs neg
    print("\n=== Filter activation difference (pos - neg) ===")
    model.eval()

    # Hook for activations
    acts = []
    def hook_fn(module, input, output):
        acts.append(output.detach().cpu())

    handle = model.conv1.register_forward_hook(hook_fn)

    def get_mean_activations(sequences):
        all_mean = []
        for i in range(0, len(sequences), 256):
            batch = sequences[i:i+256]
            x = torch.stack([torch.from_numpy(one_hot_encode(s)) for s in batch]).to(device)
            acts.clear()
            with torch.no_grad():
                model(x)
            # Mean activation per filter across positions
            mean_act = acts[0].mean(dim=2)  # (batch, n_filters)
            all_mean.append(mean_act)
        return torch.cat(all_mean, dim=0).mean(dim=0).numpy()  # (n_filters,)

    pos_acts = get_mean_activations(pos_seqs)
    neg_acts = get_mean_activations(neg_seqs)
    handle.remove()

    diff = pos_acts - neg_acts
    top_pos = np.argsort(diff)[::-1][:15]  # filters more active on positives
    top_neg = np.argsort(diff)[:15]  # filters more active on negatives

    print(f"\n{'Filter':>8} {'Pos Act':>8} {'Neg Act':>8} {'Diff':>8} {'Consensus'}")
    print('-' * 60)
    print("Filters MORE active on VIS-positive sequences:")
    for f_id in top_pos:
        consensus = pos_motifs[f_id]['consensus']
        print(f"{f_id:>8} {pos_acts[f_id]:>8.4f} {neg_acts[f_id]:>8.4f} "
              f"{diff[f_id]:>+8.4f} {consensus}")

    print("\nFilters MORE active on VIS-negative sequences:")
    for f_id in top_neg:
        consensus = pos_motifs[f_id]['consensus']
        print(f"{f_id:>8} {pos_acts[f_id]:>8.4f} {neg_acts[f_id]:>8.4f} "
              f"{diff[f_id]:>+8.4f} {consensus}")

    # Save
    output = args.output or f'runs/motif_analysis_{args.virus}.json'
    save_data = {
        'top_filters': pos_results,
        'pos_enriched': [
            {'filter': int(f), 'diff': float(diff[f]),
             'consensus': pos_motifs[f]['consensus']}
            for f in top_pos
        ],
        'neg_enriched': [
            {'filter': int(f), 'diff': float(diff[f]),
             'consensus': pos_motifs[f]['consensus']}
            for f in top_neg
        ],
    }
    with open(output, 'w') as f:
        json.dump(save_data, f, indent=2)
    print(f"\nSaved to {output}")


if __name__ == '__main__':
    main()
