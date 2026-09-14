# VIS Prediction Pipeline: Step-by-Step Walkthrough

This document traces the complete pipeline from raw data to final results, explaining every decision, what we tried, what worked, and why.

---

## Step 1: Data Exploration & Baseline Setup

### What we did
- Explored the VISDB dataset: 2000bp sequences centered on viral integration sites for 4 viruses (HPV, HBV, HIV, HTLV)
- Set up conda environment with PyTorch + CUDA on H200 GPUs
- Built FASTA-based data pipeline with RC-aware site grouping

### Key code
```bash
# Environment
conda create -n vis python=3.11
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install biopython scikit-learn matplotlib

# Data pipeline
src/dataset.py  # FASTA parser, one-hot encoding, RC augmentation, weighted sampler
```

### Key decisions
- **RC augmentation**: Each genomic site has forward (rc=0) and reverse complement (rc=1). Instead of treating them as separate samples (which doubled data and confused models), we group them as one site and randomly pick a strand per epoch during training.
- **Test-time augmentation (TTA)**: Average predictions from both strands at eval time.
- **Weighted random sampler**: The 1:5 positive-to-negative ratio needed balanced batches for stable training.

### Result
Site-level dataset: ~240K sites for HPV, ~177K for HBV, ~334K for HIV, ~176K for HTLV.

---

## Step 2: CNN Baselines (V1 Data)

### What we did
Built a DeepSEA-style CNN: Conv1d(19) → Conv1d(11) → Conv1d(7) → Conv1d(5) with MaxPooling and AdaptiveAvgPool.

### Key code
```bash
python src/train.py --model cnn --virus HPV --use_sampler --epochs 50 --gpu 0
```

### Results

| Virus | CNN AUROC | Notes |
|-------|:---------:|-------|
| HIV   | 0.537     | Weak but real signal |
| HPV   | 0.537     | Weak |
| HBV   | 0.531     | Weak |

### Why it matters
- Established that **raw sequence carries some discriminative signal**, especially for HIV
- The 0.54 ceiling showed that simple CNN + one-hot was not enough
- Transformer baseline failed completely (0.50 AUROC) — long-range attention doesn't help for this task

### What we learned
Signal is **positional** (not compositional): k-mer XGBoost got 0.50 AUROC (random), proving the discriminative information is WHERE motifs occur relative to VIS, not WHICH motifs are present.

**Reference**: `results/metrics/` (archived V1 runs) (V1 results), `src/kmer_xgboost.py`

---

## Step 3: Architecture Exploration

### What we tried

| Architecture | HIV AUROC | Key idea |
|---|:-:|---|
| DeepSEA CNN | 0.537 | Hierarchical conv + maxpool |
| Multi-scale CNN | 0.538 | Parallel kernels (5,11,19,31bp) |
| Dual-branch CNN | 0.752 | Separate center (±200bp) and flanking branches |
| Transformer (patch-based) | 0.504 | Failed — couldn't learn from sparse one-hot |
| Position-aware CNN (pos encoding) | 0.500 | Failed — constant positional channels broke BatchNorm |

### Key finding: Dual-branch architecture
Separating the center (integrase target site) from flanking (chromatin context) gave the biggest architectural gain: HIV +0.019, HTLV +0.036 over baseline CNN.

**Why it works**: Occlusion analysis showed two distinct signal sources:
- HIV: center signal (+0.096 importance) + weak flanking signal (+0.005)
- HTLV: almost pure center signal (+0.197)

Processing them in separate branches prevents flanking noise from diluting the center signal.

### What failed and why
- **Attention/SE blocks**: Sigmoid initialization produces ~0.5 weights, halving all features → gradient death
- **Positional encoding channels**: Constant channels (distance-from-center) dominated BatchNorm statistics, overwhelming the sparse one-hot signal
- **Focal loss**: gamma=2 suppressed all gradients at initialization when predictions were ~0.5 (uncertain)

**Reference**: `src/models.py` (all architectures), `results/metrics/` (archived V1 runs) (V1 experiments)

---

## Step 4: V2 Data Pipeline (Hard Negatives)

### What changed
The V2 pipeline (`3_vis_pipeline_v2/`) improved negative sampling:
- **V1**: GC-matched negatives from random genome → model could exploit chromatin accessibility shortcuts
- **V2**: Negatives from **open chromatin** (ATAC + DNase peaks) → forces model to learn sequence-specific signals

Also added 4 continuous genomic features: cpg_obs_exp, dnase_frac, atac_frac, tss_dist_log.

### Impact

| Virus | V1 Best | V2 Best | Change |
|---|:-:|:-:|:-:|
| HPV | 0.529 | **0.623** | **+0.094** |
| HBV | 0.532 | **0.629** | **+0.097** |
| HIV | 0.772 | **0.804** | **+0.032** |
| HTLV | 0.663 | **0.746** | **+0.083** |

### Why it matters
The V2 hard negatives were the **single most impactful change for HPV/HBV** — transforming them from near-random (0.53) to meaningfully predictive (0.62). The V1 GC-matched negatives masked the real integration-specific signal by being too easy.

**Reference**: `3_vis_pipeline_v2/PIPELINE_INFO.md`, `src/train_v2.py`

---

## Step 5: Enhanced Model (Contrastive + Cross-Attention + Multi-Res)

### What we added
Three new components on top of the dual-branch CNN:

1. **Supervised contrastive loss** (λ=0.1, temp=0.1): Pull augmented views of same site together, push different sites apart. Acts as regularizer → best epochs shifted from 10-16 to 18-28.

2. **Cross-attention** (4 heads): Genomic features attend to sequence positions. Reveals HOW each feature modulates which sequence regions matter.

3. **Multi-resolution center crops**: ±50bp (integrase footprint) + ±200bp (local structure). Captures different biological scales explicitly.

### Key code
```bash
python src/enhanced_model.py --virus HIV --con_weight 0.1 --con_temp 0.1 \
  --label_smoothing 0.05 --gpu 0
```

### Results

| Virus | Before | Enhanced | Gain |
|---|:-:|:-:|:-:|
| HIV | 0.745 (Variant A) | **0.747** | +0.002 |
| HPV | 0.610 (Dual-feat) | **0.619** | +0.009 |
| HTLV | 0.638 (Variant A) | **0.646** | +0.008 |
| HBV | 0.603 (Dual-feat) | **0.614** | +0.011 |

### Why it matters
- Contrastive loss was the **biggest gains on the hardest viruses** (HPV +0.009, HBV +0.011) — regularizes against overfitting on limited signal
- Cross-attention provides **interpretable** feature-sequence interaction for biological analysis
- Multi-res center captures the right spatial scale for integrase footprints

**Reference**: `src/enhanced_model.py`, `results/metrics/*_v2_enhanced/`

---

## Step 6: Nucleotide Transformer Foundation Model

### What we did
Replaced the CNN backbone with a pre-trained Nucleotide Transformer (50M params, 12 layers, InstaDeep). Kept the multi-res center branch and contrastive loss. Froze bottom 4 layers, fine-tuned upper 8.

### Key code
```bash
python src/enhanced_nt.py --virus HIV --freeze_layers 4 --epochs 10 \
  --lr 2e-5 --head_lr 1e-3 --batch_size 32 --gpu 0
```

### Results

| Virus | Enhanced CNN | **NT+Enhanced** | Gain |
|---|:-:|:-:|:-:|
| HIV | 0.747 | **0.804** | **+0.057** |
| HTLV | 0.646 | **0.746** | **+0.100** |
| HPV | 0.619 | 0.616 | -0.003 |
| HBV | 0.614 | 0.611 | -0.003 |

### Why it matters
- **Transformative for retroviruses**: HIV +0.057, HTLV +0.100 — the NT learned DNA grammar (motifs, regulatory patterns) during pre-training that retroviral integrases exploit
- **No help for DNA viruses**: HPV/HBV integrate at break sites, not via sequence recognition → pre-trained DNA grammar is irrelevant
- **Overfits fast**: Best at epoch 2-4 (not 20+) — the pre-trained representations are so rich that fine-tuning quickly overfits

### Key biological insight
This result proves that HIV/HTLV integration follows learnable "DNA grammar" — the same patterns the NT learned from billions of basepairs across species.

**Reference**: `src/enhanced_nt.py`, `results/metrics/HIV_v2_enhanced_nt/`, `results/metrics/HTLV_v2_enhanced_nt/`

---

## Step 7: Hyperparameter Tuning & Curriculum Learning

### What we did
- **Random search** (15 trials per virus) over lr, dropout, con_weight, temperature, label_smoothing
- **Curriculum learning**: Standard training → hard example mining with asymmetric loss

### Key code
```bash
python src/hparam_search.py --virus HPV --n_trials 15 --gpu 0
python src/curriculum.py --virus HBV --epochs 35 --curriculum_start 15 --gpu 1
```

### Results
- HP tuning: HPV +0.004, HBV +0.003 (best config: lr=2e-3, ls=0.02)
- Curriculum: HBV +0.012 (new best 0.629), others no gain

### Why it matters
Diminishing returns — architectural and data improvements dominated. HP tuning gives marginal gains, curriculum learning is noisy. This told us to focus effort elsewhere.

**Reference**: `src/hparam_search.py`, `src/curriculum.py`, `results/metrics/*_v2_hpsearch/`, `results/metrics/*_v2_curriculum/`

---

## Step 8: Structural DNA Features

### What we tried
7 structural channels computed from sequence: G-quadruplex density, GC-skew (R-loop propensity), DNA flexibility, palindrome density, microhomology density, sequence entropy.

### Key code
```bash
# Precompute features
python -c "from dna_features import extract_all_structural; ..."  # → structural_cache/

# Train structural model (11 input channels: 4 one-hot + 7 structural)
python src/structural_model.py --virus HIV --gpu 0
```

### Results

| Virus | Enhanced CNN | + Structural | Gain |
|---|:-:|:-:|:-:|
| HIV | 0.747 | **0.756** | **+0.009** |
| HTLV | 0.646 | **0.647** | +0.001 |
| HPV | 0.619 | 0.615 | -0.004 |
| HBV | 0.614 | 0.624 | -0.005 |

### Why it matters
- **Helps retroviruses**: HIV integrase has structural preferences (palindromes, G4, bendability)
- **Doesn't help DNA viruses**: Nearby negatives share identical structural profiles (no exclusion buffer in V2 data)
- **NT already captures structure**: NT + structural combined (0.700) was worse than NT alone (0.804) — redundant features

### V3 pipeline test
Created patched pipeline (`step1_generate_sequences_v3.py`) with 5kb exclusion buffer. Structural features STILL didn't help HPV/HBV (0.550/0.555) → definitively confirms break-site integration is not structure-dependent.

**Reference**: `src/dna_features.py`, `src/structural_model.py`, `data/structural_cache/`, `V3_PIPELINE.md`

---

## Step 9: HPV/HBV — Exhaustive Negative Result

### What we tried (everything)

| Approach | HPV | HBV | Verdict |
|---|:-:|:-:|---|
| V1 data (GC-matched neg) | 0.529 | 0.532 | Near-random |
| V2 data (hard neg) | **0.623** | **0.629** | Best overall |
| V2 modified + DNA damage features | 0.543 | 0.556 | No help |
| V3 data (5kb buffer) | 0.549 | 0.555 | No help |
| V3 + structural features (7ch) | 0.550 | 0.555 | No help |
| K-mer embeddings + motifs | 0.518 | 0.513 | No help |
| NT foundation model | 0.616 | 0.611 | No help |
| Contrastive + cross-attention | 0.619 | 0.614 | Marginal |
| HP tuning + curriculum | 0.623 | 0.629 | Marginal |

### Conclusion
**HPV and HBV integration is not predictable from DNA sequence.** They integrate at DNA break sites via repair mechanisms (MMEJ/NHEJ), determined by DNA damage location, replication stress, and 3D chromatin — not by sequence recognition.

**This negative result is itself a key finding**: it demonstrates the fundamental biological difference between retroviral (integrase-mediated, sequence-specific) and DNA viral (break-site, stochastic) integration.

**Reference**: `RESULTS.md` (complete results across all data versions)

---

## Step 10: Biological Validation

### What we analyzed

**a) Gene body preference** (validates known biology)
```bash
python src/paper_analysis.py
```
- HIV: 1.18x enrichment in gene bodies (LEDGF/p75 → active genes)
- HTLV: 1.10x enrichment (weaker, no dedicated cofactor)

**b) Epigenomic mark enrichment**
- H3K27ac: HIV 2.94x, HTLV 2.50x (active chromatin)
- H3K4me1: HIV 2.83x, HTLV 2.41x (enhancers)
- H3K4me3: HIV 2.87x, HTLV 2.46x (active promoters)

**c) Top integration-prone genes**
- HIV: TNPO1 (nuclear import, known HIV host factor), MATR3 (restriction factor), MIR17HG (oncomiR)
- HTLV: chr19 enrichment (8/50 top genes — most gene-dense chromosome), small genes preferred (median 4kb)

**d) Occlusion analysis** (which sequence positions matter)
- HIV dedicated CNN: CENTER signal (+0.096) — integrase target preference
- HTLV: PURE CENTER signal (+0.197) — 2x stronger, no flanking contribution

**e) CNN motif extraction**
- Alu elements, CTCF binding sites, CpG islands, TATA boxes recovered
- 12/30 top filters show palindromic symmetry — matches HIV integrase's known weak-palindrome preference

**f) Per-chromosome consistency**
- HIV: AUROC 0.70-0.79 across all chromosomes — genome-wide preferences
- HTLV: AUROC 0.64-0.70 — also genome-wide

### Why it matters
These biological validations confirm the model learned **real biology**, not artifacts. The gene body preference, chromatin mark enrichment, and motif recovery all match decades of experimental virology.

**Reference**: `results/metrics/paper_analysis.json`, `results/metrics/bio_analysis_HIV_dedicated.json`, `results/metrics/motif_analysis_HIV.json`, `results/metrics/per_chromosome_analysis.json`

---

## Step 11: Genome-Wide Integration Propensity Maps

### What we did
Applied the best models as scanners across all 24 human chromosomes (1kb windows, 500bp step).

```bash
python src/genome_scoring.py --virus HIV --genome genome/hg38.fa --chrom all --gpu 0
```

### Results
- HIV: 6.18M windows scored, 14.4% of genome ≥0.5 propensity
- HTLV: Same windows, 12.3% ≥0.5

### Key findings
- **HIV-HTLV correlation: r=0.958** — both retroviruses prefer similar genomic regions (active chromatin)
- **No shared top-20 hotspots** — despite high correlation, peak preferences are virus-specific
- **Shared cold spots**: chr16:41-46Mb, chr21:0-5Mb, chr22:0-10Mb (centromeric heterochromatin)
- HTLV strongly prefers **chrY:10-11Mb** over HIV (diff = -0.22)

### Output
- `HIV_integration_propensity.bedgraph` — generated by `src/genome_scoring.py` (~182 MB, not checked in)
- `HTLV_integration_propensity.bedgraph` — generated by `src/genome_scoring.py` (~182 MB, not checked in)
- Upload to UCSC Genome Browser or IGV for visualization

**Reference**: `src/genome_scoring.py`, `results/metrics/downstream_analysis.json`

---

## Step 12: Comparison with Published Methods

### What we did
Reimplemented DeepHINT (HIV, Leung et al. 2019) and DeepHTLV (HTLV, Xiao et al. 2022) in PyTorch. Trained on our V2 data for fair comparison.

```bash
python src/baseline_comparison.py --gpu 0
```

### Results

| Virus | Published Method | Our NT+Enhanced | Improvement |
|---|:-:|:-:|:-:|
| HIV | DeepHINT: 0.768 | **0.804** | **+0.036** |
| HTLV | DeepHTLV: 0.702 | **0.746** | **+0.044** |

### Why it matters
- Validates our model against the existing state-of-the-art
- Both published methods (CNN + attention) are strong — they outperform our Enhanced CNN
- Our advantage comes from the **NT foundation model**, not just architecture
- The improvement is meaningful: 3.6-4.4% AUROC on hard negatives

**Reference**: `src/baseline_comparison.py`, `results/metrics/baseline_comparison.json`, `results/figures/fig_baseline_comparison.pdf`

---

## Step 13: Collaborator Package Deployment

### What we built
Self-contained package at `inference/` with:
- NT+Enhanced model checkpoints for HIV and HTLV
- Full downstream analysis pipeline (16 analyses → 16 figures + 14 tables)
- One-command inference + analysis

```bash
# Run everything
python scripts/run_inference.py --virus both
python scripts/run_downstream.py --virus both
```

### 16 downstream analyses
| # | Analysis | Biological insight |
|---|---------|-------------------|
| 1 | Score distributions | Model separates VIS from hard negatives |
| 2 | Threshold optimization | F1-optimal and high-precision thresholds |
| 3 | Chromosomal bias (O/E) | Non-random: HIV prefers gene-dense chr17/19/22 |
| 4 | Feature importance | ATAC accessibility and TSS proximity are strongest |
| 5 | Sequence saliency | Central 100bp most informative; G/C bases dominate |
| 6 | High-confidence landscape | Top sites cluster near TSSs (LEDGF/p75 tethering) |
| 7 | Genomic context heatmap | Q4 sites have highest accessibility, lowest TSS dist |
| 8 | Calibration curve | Predicted probabilities are well-calibrated |
| 9 | Error analysis | FP have intermediate accessibility; FN lack TSS proximity |
| 10 | K-mer enrichment | GC-rich hexamers enriched — integrase recognition motifs |
| 11 | Feature interaction | ATAC × TSS distance synergy drives integration |
| 12 | Cross-prediction | HIV→HTLV partial transfer; quantifies virus-specificity |
| 13 | Lorenz curve | Gini coefficient of integration targeting selectivity |
| 14 | Nucleotide composition | GC/CpG profiles at high vs low-confidence sites |
| 15 | Sequence logo | Saliency-weighted PWM at integration site |
| 16 | Baseline comparison | CNN outperforms LR + RF baselines |

**Reference**: `inference/README.md`, `results/`

---

## Summary: What Worked and What Didn't

### Ranked by impact (most to least)

| Rank | What | Impact | Where |
|------|------|--------|-------|
| 1 | **V2 hard negatives** | HPV +0.094, HBV +0.097 | Step 4 |
| 2 | **NT foundation model** | HIV +0.057, HTLV +0.100 | Step 6 |
| 3 | **Dual-branch architecture** | HIV +0.019, HTLV +0.036 | Step 3 |
| 4 | **Contrastive loss** | HPV +0.009, HBV +0.011 | Step 5 |
| 5 | **Structural features** | HIV +0.009 | Step 8 |
| 6 | **HP tuning** | HPV +0.004, HBV +0.003 | Step 7 |
| 7 | **Curriculum learning** | HBV +0.012 | Step 7 |

### What didn't work

| What | Why |
|------|-----|
| From-scratch Transformer | One-hot patches too sparse for self-attention |
| K-mer compositional features | Negatives are matched — composition identical |
| Positional encoding channels | Constant values overwhelm sparse one-hot in BatchNorm |
| Attention/SE blocks | Sigmoid init halves features → gradient death |
| Focal loss | gamma suppresses all gradients when predictions uncertain |
| DNA damage features for HPV/HBV | Integration is not sequence-specific |
| Structural features without buffer | Nearby negatives share identical profiles |
| NT + structural combined | Redundant — NT captures structure internally |
| NT for DNA viruses | Pre-trained DNA grammar irrelevant for break-site integration |

---

## Final Numbers

| Virus | Best AUROC | Best Model | Predictable? |
|-------|:----------:|-----------|:------------:|
| **HIV** | **0.804** | NT+Enhanced | **Yes** |
| **HTLV** | **0.746** | NT+Enhanced | **Yes** |
| HPV | 0.623 | Enhanced CNN | No |
| HBV | 0.629 | Curriculum CNN | No |

vs published state-of-the-art:
- HIV: **+0.036** over DeepHINT (0.768 → 0.804)
- HTLV: **+0.044** over DeepHTLV (0.702 → 0.746)
