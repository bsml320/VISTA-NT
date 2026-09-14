"""
Paper-ready analysis for HIV and HTLV VIS prediction.
1. Validate hotspots against known integration patterns
2. Gene ontology analysis of hotspot regions
3. Epigenomic mark overlap
4. Generate analysis tables and data for figures

Usage:
    python src/paper_analysis.py
"""

import json
import os
import sys
import numpy as np
from collections import defaultdict, Counter

sys.path.insert(0, os.path.dirname(__file__))


# ---------------------------------------------------------------------------
# Load annotations
# ---------------------------------------------------------------------------

def load_refgene(path):
    """Load UCSC refGene and extract gene info."""
    genes = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 13:
                continue
            genes.append({
                'name': parts[12],  # gene symbol
                'name2': parts[1],  # NM_ accession
                'chrom': parts[2],
                'strand': parts[3],
                'txStart': int(parts[4]),
                'txEnd': int(parts[5]),
                'cdsStart': int(parts[6]),
                'cdsEnd': int(parts[7]),
            })
    return genes


def load_bedgraph(path):
    """Load BedGraph scores."""
    data = defaultdict(list)
    with open(path) as f:
        for line in f:
            if line.startswith('track') or line.startswith('#'):
                continue
            parts = line.strip().split('\t')
            if len(parts) >= 4:
                data[parts[0]].append((int(parts[1]), int(parts[2]), float(parts[3])))
    return dict(data)


def load_bed(path):
    """Load BED file as list of (chrom, start, end)."""
    regions = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 3 and parts[0].startswith('chr'):
                try:
                    regions.append((parts[0], int(parts[1]), int(parts[2])))
                except ValueError:
                    continue
    return regions


# ---------------------------------------------------------------------------
# 1. Validate against known biology
# ---------------------------------------------------------------------------

def build_coverage_array(intervals_by_chrom, chrom_sizes, resolution=500):
    """Build boolean coverage array from intervals at given resolution."""
    coverage = {}
    for chrom, size in chrom_sizes.items():
        n_bins = size // resolution + 1
        arr = np.zeros(n_bins, dtype=bool)
        if chrom in intervals_by_chrom:
            for start, end in intervals_by_chrom[chrom]:
                s = start // resolution
                e = min(end // resolution + 1, n_bins)
                arr[s:e] = True
        coverage[chrom] = arr
    return coverage


def validate_gene_body_preference(scores, genes, virus):
    """Check if model scores are higher in gene bodies vs intergenic."""
    print(f"\n{'='*60}")
    print(f"  {virus} — Gene Body vs Intergenic Preference")
    print(f"{'='*60}")

    # Get chrom sizes and build fast gene coverage
    chrom_sizes = {c: max(e for _, e, _ in s) for c, s in scores.items() if s}
    gene_intervals = defaultdict(list)
    for g in genes:
        gene_intervals[g['chrom']].append((g['txStart'], g['txEnd']))
    gene_cov = build_coverage_array(gene_intervals, chrom_sizes)

    gene_scores = []
    intergenic_scores = []

    for chrom in scores:
        if chrom not in gene_cov:
            continue
        cov = gene_cov[chrom]
        for start, end, score in scores[chrom]:
            idx = (start + end) // 2 // 500
            if idx < len(cov) and cov[idx]:
                gene_scores.append(score)
            else:
                intergenic_scores.append(score)

    gene_scores = np.array(gene_scores)
    intergenic_scores = np.array(intergenic_scores)

    print(f"  Gene body windows:   {len(gene_scores):>10,}  mean={gene_scores.mean():.4f}")
    print(f"  Intergenic windows:  {len(intergenic_scores):>10,}  mean={intergenic_scores.mean():.4f}")
    print(f"  Difference:          {gene_scores.mean() - intergenic_scores.mean():>+10.4f}")
    print(f"  Ratio:               {gene_scores.mean() / max(intergenic_scores.mean(), 1e-6):>10.2f}x")

    return {
        'gene_mean': float(gene_scores.mean()),
        'intergenic_mean': float(intergenic_scores.mean()),
        'ratio': float(gene_scores.mean() / max(intergenic_scores.mean(), 1e-6)),
    }


# ---------------------------------------------------------------------------
# 2. Gene analysis of hotspots
# ---------------------------------------------------------------------------

def analyze_hotspot_genes(scores, genes, virus, top_n=50):
    """Find genes in top scoring regions."""
    print(f"\n{'='*60}")
    print(f"  {virus} — Genes in Top Integration Hotspots")
    print(f"{'='*60}")

    # Build score arrays per chrom for fast gene scoring
    chrom_arrays = {}
    for chrom in scores:
        if not scores[chrom]:
            continue
        max_pos = max(e for _, e, _ in scores[chrom])
        arr = np.zeros(max_pos // 500 + 1, dtype=np.float32)
        cnt = np.zeros(max_pos // 500 + 1, dtype=np.int32)
        for st, en, sc in scores[chrom]:
            idx = (st + en) // 2 // 500
            if idx < len(arr):
                arr[idx] += sc
                cnt[idx] += 1
        cnt[cnt == 0] = 1
        chrom_arrays[chrom] = arr / cnt

    gene_scores = []
    for g in genes:
        chrom = g['chrom']
        if chrom not in chrom_arrays:
            continue
        arr = chrom_arrays[chrom]
        s_idx = g['txStart'] // 500
        e_idx = min(g['txEnd'] // 500 + 1, len(arr))
        if e_idx - s_idx >= 5:
            region = arr[s_idx:e_idx]
            gene_scores.append({
                'name': g['name'],
                'chrom': chrom,
                'start': g['txStart'],
                'end': g['txEnd'],
                'size_kb': (g['txEnd'] - g['txStart']) / 1000,
                'mean_score': float(region.mean()),
                'max_score': float(region.max()),
                'n_windows': int(e_idx - s_idx),
            })

    gene_scores.sort(key=lambda x: x['mean_score'], reverse=True)

    # Deduplicate by gene name (keep highest scoring)
    seen = set()
    unique_genes = []
    for g in gene_scores:
        if g['name'] not in seen:
            seen.add(g['name'])
            unique_genes.append(g)

    print(f"\n  Top {top_n} genes by mean integration propensity:")
    print(f"  {'Rank':>4} {'Gene':<15} {'Chrom':<8} {'Size(kb)':>8} {'Mean':>7} {'Max':>7}")
    print(f"  {'-'*55}")

    for i, g in enumerate(unique_genes[:top_n]):
        print(f"  {i+1:4d} {g['name']:<15} {g['chrom']:<8} {g['size_kb']:>8.1f} "
              f"{g['mean_score']:>7.4f} {g['max_score']:>7.4f}")

    # Gene size distribution of top genes
    top_sizes = [g['size_kb'] for g in unique_genes[:100]]
    all_sizes = [g['size_kb'] for g in unique_genes]
    print(f"\n  Gene size analysis:")
    print(f"    Top 100 genes: median size = {np.median(top_sizes):.0f} kb")
    print(f"    All genes:     median size = {np.median(all_sizes):.0f} kb")
    print(f"    → {'Large genes preferred' if np.median(top_sizes) > np.median(all_sizes) else 'No size preference'}")

    return unique_genes[:top_n]


# ---------------------------------------------------------------------------
# 3. Epigenomic overlap
# ---------------------------------------------------------------------------

def epigenomic_overlap(scores, virus, bed_cache_dir):
    """Correlate propensity with epigenomic marks."""
    print(f"\n{'='*60}")
    print(f"  {virus} — Epigenomic Mark Correlation")
    print(f"{'='*60}")

    marks = {
        'H3K27ac (active enhancer/promoter)': 'h3k27ac.bed',
        'H3K4me1 (enhancer)': 'h3k4me1.bed',
        'H3K4me3 (active promoter)': 'h3k4me3.bed',
    }

    results = {}
    for mark_name, bed_file in marks.items():
        bed_path = os.path.join(bed_cache_dir, bed_file)
        if not os.path.exists(bed_path):
            continue

        regions = load_bed(bed_path)
        mark_by_chrom = defaultdict(list)
        for chrom, start, end in regions:
            mark_by_chrom[chrom].append((start, end))

        # Build coverage array for fast lookup
        chrom_sizes = {c: max(e for _, e, _ in s) for c, s in scores.items() if s}
        mark_cov = build_coverage_array(mark_by_chrom, chrom_sizes)

        in_mark = []
        out_mark = []

        for chrom in scores:
            if chrom not in mark_cov:
                out_mark.extend([s for _, _, s in scores[chrom]])
                continue
            cov = mark_cov[chrom]
            for start, end, score in scores[chrom]:
                idx = (start + end) // 2 // 500
                if idx < len(cov) and cov[idx]:
                    in_mark.append(score)
                else:
                    out_mark.append(score)

        if in_mark and out_mark:
            in_mean = np.mean(in_mark)
            out_mean = np.mean(out_mark)
            print(f"  {mark_name}:")
            print(f"    In mark:  {len(in_mark):>10,} windows, mean={in_mean:.4f}")
            print(f"    Outside:  {len(out_mark):>10,} windows, mean={out_mean:.4f}")
            print(f"    Enrichment: {in_mean/max(out_mean,1e-6):.3f}x")
            results[mark_name] = {
                'in_mean': float(in_mean),
                'out_mean': float(out_mean),
                'enrichment': float(in_mean/max(out_mean,1e-6)),
            }

    return results


# ---------------------------------------------------------------------------
# 4. CpG island analysis
# ---------------------------------------------------------------------------

def cpg_island_analysis(scores, virus, cpg_path):
    """Analyze propensity relative to CpG islands."""
    print(f"\n{'='*60}")
    print(f"  {virus} — CpG Island Proximity")
    print(f"{'='*60}")

    # Load CpG islands
    cpg_regions = defaultdict(list)
    with open(cpg_path) as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 4 and parts[1].startswith('chr'):
                cpg_regions[parts[1]].append((int(parts[2]), int(parts[3])))

    # Build coverage array for CpG islands
    chrom_sizes = {c: max(e for _, e, _ in s) for c, s in scores.items() if s}
    cpg_cov = build_coverage_array(cpg_regions, chrom_sizes)

    in_cpg = []
    far_cpg = []

    for chrom in scores:
        if chrom not in cpg_cov:
            far_cpg.extend([s for _, _, s in scores[chrom]])
            continue
        cov = cpg_cov[chrom]
        for start, end, score in scores[chrom]:
            idx = (start + end) // 2 // 500
            if idx < len(cov) and cov[idx]:
                in_cpg.append(score)
            else:
                far_cpg.append(score)

    if in_cpg:
        print(f"  In CpG island:     {len(in_cpg):>10,} windows, mean={np.mean(in_cpg):.4f}")
    if far_cpg:
        print(f"  Outside CpG:       {len(far_cpg):>10,} windows, mean={np.mean(far_cpg):.4f}")
    if in_cpg and far_cpg:
        print(f"  Enrichment:        {np.mean(in_cpg)/max(np.mean(far_cpg),1e-6):.3f}x")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    genome_dir = 'data/genome'
    scores_dir = 'runs/genome_scores'
    bed_cache = 'data/processed/bed_cache'

    # Load annotations
    print("Loading annotations...")
    genes = load_refgene(os.path.join(genome_dir, 'refGene.txt'))
    print(f"  {len(genes)} gene transcripts loaded")

    all_results = {}

    for virus in ['HIV', 'HTLV']:
        bg_path = os.path.join(scores_dir, f'{virus}_integration_propensity.bedgraph')
        if not os.path.exists(bg_path):
            print(f"\n{virus}: BedGraph not found, skipping")
            continue

        print(f"\nLoading {virus} scores...")
        scores = load_bedgraph(bg_path)

        results = {}

        # 1. Gene body preference
        results['gene_body'] = validate_gene_body_preference(scores, genes, virus)

        # 2. Hotspot genes
        results['top_genes'] = analyze_hotspot_genes(scores, genes, virus)

        # 3. Epigenomic overlap
        results['epigenomic'] = epigenomic_overlap(scores, virus, bed_cache)

        # 4. CpG island analysis
        cpg_path = os.path.join(genome_dir, 'cpgIslands.txt')
        if os.path.exists(cpg_path):
            cpg_island_analysis(scores, virus, cpg_path)

        all_results[virus] = results

    # Cross-virus gene comparison
    if 'HIV' in all_results and 'HTLV' in all_results:
        print(f"\n{'='*60}")
        print(f"  HIV vs HTLV — Shared Top Genes")
        print(f"{'='*60}")
        hiv_genes = set(g['name'] for g in all_results['HIV']['top_genes'])
        htlv_genes = set(g['name'] for g in all_results['HTLV']['top_genes'])
        shared = hiv_genes & htlv_genes
        print(f"  HIV top 50 genes: {len(hiv_genes)}")
        print(f"  HTLV top 50 genes: {len(htlv_genes)}")
        print(f"  Shared: {len(shared)}")
        if shared:
            print(f"  Shared genes: {', '.join(sorted(shared))}")

    # Save
    output = 'runs/paper_analysis.json'
    with open(output, 'w') as f:
        json.dump(all_results, f, indent=2,
                  default=lambda x: float(x) if hasattr(x, 'item') else x)
    print(f"\nSaved to {output}")


if __name__ == '__main__':
    main()
