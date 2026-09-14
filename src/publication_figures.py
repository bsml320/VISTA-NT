"""
Publication-ready figures for VIS prediction paper.

Figures:
1. Model comparison bar chart (AUROC across viruses and models)
2. Per-chromosome AUROC heatmap (HIV vs HTLV)
3. Attention profile comparison (HIV vs HTLV)
4. Epigenomic enrichment bar chart
5. Gene body preference comparison
6. Genome-wide propensity distribution
7. Top genes table (formatted)

Usage:
    python src/publication_figures.py
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

plt.rcParams.update({
    'font.size': 11,
    'font.family': 'sans-serif',
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

OUT_DIR = 'runs/figures'
os.makedirs(OUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Figure 1: Model comparison
# ---------------------------------------------------------------------------

def fig1_model_comparison():
    """Bar chart comparing AUROC across models and viruses."""
    fig, ax = plt.subplots(figsize=(10, 5))

    viruses = ['HIV', 'HTLV', 'HPV', 'HBV']
    models = {
        'NT+Enhanced': [0.804, 0.746, 0.616, 0.611],
        'Enhanced CNN': [0.747, 0.646, 0.619, 0.614],
        'Structural CNN': [0.756, 0.647, 0.615, 0.624],
        'Dual-feat CNN': [0.729, 0.638, 0.610, 0.603],
    }

    x = np.arange(len(viruses))
    width = 0.18
    colors = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0']

    for i, (model, scores) in enumerate(models.items()):
        bars = ax.bar(x + i * width, scores, width, label=model, color=colors[i],
                      edgecolor='white', linewidth=0.5)
        for bar, score in zip(bars, scores):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f'{score:.3f}', ha='center', va='bottom', fontsize=7,
                    fontweight='bold' if score == max(s[viruses.index(v)]
                    for s, v in zip(models.values(), [viruses[int(bar.get_x())]]*4)
                    if True) else 'normal')

    ax.set_xlabel('Virus')
    ax.set_ylabel('Test AUROC')
    ax.set_title('Model Comparison Across Viruses (V2 Data)')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(viruses)
    ax.set_ylim(0.5, 0.85)
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.3, label='Random')
    ax.legend(loc='upper right')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig1_model_comparison.png'))
    plt.savefig(os.path.join(OUT_DIR, 'fig1_model_comparison.pdf'))
    plt.close()
    print("  Fig 1: Model comparison saved")


# ---------------------------------------------------------------------------
# Figure 2: Per-chromosome heatmap
# ---------------------------------------------------------------------------

def fig2_chromosome_heatmap():
    """Heatmap of AUROC by chromosome for HIV and HTLV."""
    data = json.load(open('runs/per_chromosome_analysis.json'))

    chroms = [f'chr{i}' for i in range(1, 23)] + ['chrX', 'chrY']
    viruses = ['HIV', 'HTLV']

    matrix = np.zeros((len(viruses), len(chroms)))
    for vi, virus in enumerate(viruses):
        if virus in data:
            for ci, chrom in enumerate(chroms):
                if chrom in data[virus]:
                    matrix[vi, ci] = data[virus][chrom]['auroc']

    fig, ax = plt.subplots(figsize=(14, 3))
    im = ax.imshow(matrix, aspect='auto', cmap='RdYlBu_r', vmin=0.5, vmax=0.85)

    ax.set_xticks(range(len(chroms)))
    ax.set_xticklabels(chroms, rotation=45, ha='right', fontsize=9)
    ax.set_yticks(range(len(viruses)))
    ax.set_yticklabels(viruses)
    ax.set_title('Per-Chromosome AUROC')

    # Add values
    for vi in range(len(viruses)):
        for ci in range(len(chroms)):
            val = matrix[vi, ci]
            if val > 0:
                color = 'white' if val > 0.72 else 'black'
                ax.text(ci, vi, f'{val:.2f}', ha='center', va='center',
                        fontsize=7, color=color)

    plt.colorbar(im, ax=ax, label='AUROC', shrink=0.8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig2_chromosome_heatmap.png'))
    plt.savefig(os.path.join(OUT_DIR, 'fig2_chromosome_heatmap.pdf'))
    plt.close()
    print("  Fig 2: Chromosome heatmap saved")


# ---------------------------------------------------------------------------
# Figure 3: Attention profiles
# ---------------------------------------------------------------------------

def fig3_attention_profiles():
    """Self-attention profiles for HIV and HTLV."""
    data = json.load(open('runs/deep_bio_analysis.json'))

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    for vi, virus in enumerate(['HIV', 'HTLV']):
        if virus not in data:
            continue
        bins = data[virus]['self_attn_binned']
        positions = [b['center_bp'] for b in bins]
        diffs = [b['diff'] * 1e6 for b in bins]  # scale up for visibility

        ax = axes[vi]
        colors = ['#2196F3' if d > 0 else '#F44336' for d in diffs]
        ax.bar(positions, diffs, width=45, color=colors, edgecolor='none')
        ax.axhline(y=0, color='gray', linewidth=0.5)
        ax.axvline(x=500, color='red', linestyle='--', alpha=0.5, label='VIS center')
        ax.set_ylabel(f'{virus}\nAttn diff (×10⁻⁶)')
        ax.legend(loc='upper right', fontsize=9)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    axes[1].set_xlabel('Position (bp)')
    axes[0].set_title('Self-Attention Difference (Positive - Negative)')

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig3_attention_profiles.png'))
    plt.savefig(os.path.join(OUT_DIR, 'fig3_attention_profiles.pdf'))
    plt.close()
    print("  Fig 3: Attention profiles saved")


# ---------------------------------------------------------------------------
# Figure 4: Epigenomic enrichment
# ---------------------------------------------------------------------------

def fig4_epigenomic_enrichment():
    """Bar chart of epigenomic mark enrichment."""
    data = json.load(open('runs/paper_analysis.json'))

    fig, ax = plt.subplots(figsize=(8, 5))

    marks = ['H3K27ac (active enhancer/promoter)',
             'H3K4me1 (enhancer)',
             'H3K4me3 (active promoter)']
    short_marks = ['H3K27ac', 'H3K4me1', 'H3K4me3']

    x = np.arange(len(marks))
    width = 0.3

    for vi, (virus, color) in enumerate([('HIV', '#2196F3'), ('HTLV', '#4CAF50')]):
        if virus not in data or 'epigenomic' not in data[virus]:
            continue
        enrichments = []
        for mark in marks:
            if mark in data[virus]['epigenomic']:
                enrichments.append(data[virus]['epigenomic'][mark]['enrichment'])
            else:
                enrichments.append(1.0)

        bars = ax.bar(x + vi * width, enrichments, width, label=virus, color=color,
                      edgecolor='white')
        for bar, val in zip(bars, enrichments):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.03,
                    f'{val:.2f}x', ha='center', va='bottom', fontsize=9)

    ax.set_ylabel('Enrichment (in-mark / out-of-mark)')
    ax.set_title('Integration Propensity at Active Chromatin Marks')
    ax.set_xticks(x + width/2)
    ax.set_xticklabels(short_marks)
    ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.3, label='No enrichment')
    ax.legend()
    ax.set_ylim(0, 3.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig4_epigenomic_enrichment.png'))
    plt.savefig(os.path.join(OUT_DIR, 'fig4_epigenomic_enrichment.pdf'))
    plt.close()
    print("  Fig 4: Epigenomic enrichment saved")


# ---------------------------------------------------------------------------
# Figure 5: Gene body preference
# ---------------------------------------------------------------------------

def fig5_gene_body():
    """Gene body vs intergenic comparison."""
    data = json.load(open('runs/paper_analysis.json'))

    fig, ax = plt.subplots(figsize=(6, 5))

    viruses = ['HIV', 'HTLV']
    x = np.arange(len(viruses))
    width = 0.3

    gene_means = []
    inter_means = []
    for virus in viruses:
        if virus in data and 'gene_body' in data[virus]:
            gene_means.append(data[virus]['gene_body']['gene_mean'])
            inter_means.append(data[virus]['gene_body']['intergenic_mean'])
        else:
            gene_means.append(0)
            inter_means.append(0)

    ax.bar(x - width/2, gene_means, width, label='Gene body', color='#2196F3')
    ax.bar(x + width/2, inter_means, width, label='Intergenic', color='#BDBDBD')

    for i in range(len(viruses)):
        ratio = gene_means[i] / max(inter_means[i], 1e-6)
        ax.text(x[i], max(gene_means[i], inter_means[i]) + 0.01,
                f'{ratio:.2f}x', ha='center', fontsize=10, fontweight='bold')

    ax.set_ylabel('Mean Integration Propensity')
    ax.set_title('Gene Body vs Intergenic Integration Preference')
    ax.set_xticks(x)
    ax.set_xticklabels(viruses)
    ax.legend()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig5_gene_body.png'))
    plt.savefig(os.path.join(OUT_DIR, 'fig5_gene_body.pdf'))
    plt.close()
    print("  Fig 5: Gene body preference saved")


# ---------------------------------------------------------------------------
# Figure 6: Score distribution
# ---------------------------------------------------------------------------

def fig6_score_distribution():
    """Genome-wide score distribution for HIV and HTLV."""
    data = json.load(open('runs/downstream_analysis.json'))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)

    for vi, virus in enumerate(['HIV', 'HTLV']):
        ax = axes[vi]
        if virus in data and f'{virus.lower()}_stats' in data:
            pass  # stats available

        # Generate from BedGraph
        from downstream_analysis import load_bedgraph
        bg_path = f'runs/genome_scores/{virus}_integration_propensity.bedgraph'
        if os.path.exists(bg_path):
            scores = load_bedgraph(bg_path)
            all_s = []
            for chrom in scores:
                if chrom.startswith('chr') and len(chrom) <= 5 and chrom != 'chrM':
                    all_s.extend([s for _, _, s in scores[chrom]])
            all_s = np.array(all_s)

            ax.hist(all_s, bins=50, color='#2196F3' if virus == 'HIV' else '#4CAF50',
                    alpha=0.8, edgecolor='white', linewidth=0.3, density=True)
            ax.axvline(x=0.5, color='red', linestyle='--', alpha=0.5, label='0.5 threshold')
            ax.axvline(x=all_s.mean(), color='black', linestyle='-', alpha=0.5,
                      label=f'Mean={all_s.mean():.3f}')

            pct_above = 100 * (all_s >= 0.5).sum() / len(all_s)
            ax.text(0.95, 0.95, f'{pct_above:.1f}% ≥ 0.5',
                    transform=ax.transAxes, ha='right', va='top', fontsize=10,
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        ax.set_xlabel('Integration Propensity Score')
        ax.set_title(virus)
        ax.legend(fontsize=9)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    axes[0].set_ylabel('Density')
    fig.suptitle('Genome-Wide Integration Propensity Distribution', y=1.02)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig6_score_distribution.png'))
    plt.savefig(os.path.join(OUT_DIR, 'fig6_score_distribution.pdf'))
    plt.close()
    print("  Fig 6: Score distribution saved")


# ---------------------------------------------------------------------------
# Figure 7: Summary table (as figure)
# ---------------------------------------------------------------------------

def fig7_summary_table():
    """Summary results table as a figure."""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axis('off')

    columns = ['Virus', 'Best Model', 'AUROC', 'AUPRC', 'Gene Body\nEnrichment',
               'H3K27ac\nEnrichment', 'Predictable?']
    rows = [
        ['HIV', 'NT+Enhanced', '0.804', '0.569', '1.18x', '2.94x', 'Yes'],
        ['HTLV', 'NT+Enhanced', '0.746', '0.456', '1.10x', '2.50x', 'Yes'],
        ['HPV', 'Enhanced CNN', '0.623', '0.392', '—', '—', 'No*'],
        ['HBV', 'Curriculum CNN', '0.629', '0.385', '—', '—', 'No*'],
    ]

    table = ax.table(cellText=rows, colLabels=columns, loc='center',
                     cellLoc='center', colLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)

    # Color header
    for j in range(len(columns)):
        table[0, j].set_facecolor('#2196F3')
        table[0, j].set_text_props(color='white', fontweight='bold')

    # Color rows
    for i in range(1, len(rows) + 1):
        for j in range(len(columns)):
            if i <= 2:  # HIV, HTLV
                table[i, j].set_facecolor('#E3F2FD')
            else:  # HPV, HBV
                table[i, j].set_facecolor('#FFF3E0')

    ax.set_title('VIS Prediction: Final Results Summary\n'
                 '*HPV/HBV integrate at DNA break sites — not sequence-predictable',
                 fontsize=11, pad=20)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig7_summary_table.png'))
    plt.savefig(os.path.join(OUT_DIR, 'fig7_summary_table.pdf'))
    plt.close()
    print("  Fig 7: Summary table saved")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Generating publication figures...")

    fig1_model_comparison()
    fig2_chromosome_heatmap()
    fig3_attention_profiles()
    fig4_epigenomic_enrichment()
    fig5_gene_body()
    fig6_score_distribution()
    fig7_summary_table()

    print(f"\nAll figures saved to {OUT_DIR}/")
    print(f"  PNG (for review) + PDF (for publication)")
    print(f"  Files: {', '.join(os.listdir(OUT_DIR))}")


if __name__ == '__main__':
    main()
