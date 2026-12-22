# VVISTA-NT: Adaptive fusion with Nucleotide Transformer for predicting retroviral integration patterns and characterizing their genomic context

Deep learning models for predicting viral integration sites (VIS) in the human genome, covering HIV and HTLV.

The flagship model, **NT+Enhanced**, is a multimodal architecture that combines a pretrained genomic language model (Nucleotide Transformer v2, 50M parameters) with a multi-resolution convolutional branch, an epigenomic feature encoder, and a supervised contrastive learning objective.

<img width="3091" height="1700" alt="Figure_2" src="https://github.com/user-attachments/assets/269355b8-eeec-4c47-bcbd-75ea9847a226" />



## Results

Test-set performance on hard-negative (open chromatin) data:

| Model | HIV AUROC | HIV AUPRC | HTLV AUROC | HTLV AUPRC |
|-------|:---------:|:---------:|:----------:|:----------:|
| Logistic Regression | 0.653 | 0.268 | 0.575 | 0.234 |
| Random Forest | 0.720 | 0.456 | 0.616 | 0.380 |
| Gradient Boosting | 0.732 | 0.470 | 0.624 | 0.385 |
| MLP | 0.724 | 0.448 | 0.651 | 0.386 |
| Simple CNN | 0.725 | 0.445 | 0.626 | 0.382 |
| DeepSEA CNN | 0.721 | 0.404 | 0.630 | 0.359 |
| CNN+Attention (DeepHINT / DeepHTLV) | 0.738 | 0.438 | 0.699 | 0.342 |
| Dual-Branch CNN | 0.726 | 0.420 | 0.642 | 0.377 |
| **Enhanced CNN** | 0.747 | 0.499 | 0.646 | 0.414 |
| **NT+Enhanced** | **0.804** | **0.569** | **0.746** | **0.456** |

A central finding is that retroviral integration (HIV, HTLV) is predictable from local DNA sequence, driven by sequence-specific integrase target-site preference, whereas DNA viral integration (HPV, HBV) is not — it is governed by DNA damage and host repair pathways that leave no local sequence signature. See [`docs/MANUSCRIPT.md`](docs/MANUSCRIPT.md) for full methodology and [`docs/RESULTS.md`](docs/RESULTS.md) for results across all data versions.

## Installation

```bash
git clone <repository-url>
cd vis-prediction
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Training the NT+Enhanced model requires a CUDA-capable GPU with at least 24 GB of memory.

## Data

Data is **not** included in this repository. The pipeline expects preprocessed arrays under `data/processed/{VIRUS}/`:

```
data/processed/HIV/
├── HIV_train_X.npy                   # (N, 1000, 4) one-hot sequences
├── HIV_train_y.npy                   # (N,) binary labels
├── HIV_train_features_selected.npy   # (N, 4) epigenomic features
├── HIV_val_*.npy
└── HIV_test_*.npy
```

Integration sites are obtained from [VISDB](https://bioinfo.uth.edu/VISDB/). Positive windows span 1,000 bp centered on each reported insertion coordinate (GRCh38/hg38). Negatives are sampled from open chromatin (ENCODE DNase-seq and ATAC-seq peaks), GC-matched to positives at a 5:1 ratio, which prevents models from exploiting chromatin accessibility as a shortcut.

The four epigenomic features are CpG observed/expected ratio, DNase hypersensitivity fraction, ATAC accessibility fraction, and log-transformed distance to the nearest transcription start site.

Genome-wide scoring additionally requires `data/genome/hg38.fa`.

## Usage

### Training

```bash
# NT+Enhanced (best performing)
python src/enhanced_nt.py --virus HIV --gpu 0

# Enhanced CNN (no pretrained backbone)
python src/enhanced_model.py --virus HIV --gpu 0

# Full baseline sweep (10 models, simple to complex)
python src/comprehensive_baselines.py --virus HIV --gpu 0

# Published method comparison (DeepHINT, DeepHTLV)
python src/baseline_comparison.py --gpu 0
```

All training scripts accept `--data_dir` to override the default data location.

### Inference

```bash
python inference/run_inference.py --virus HIV --device cuda:0
python inference/run_downstream.py --virus HIV
```

### Genome-wide scoring

```bash
python src/genome_scoring.py --virus HIV --gpu 0
```

Produces a BedGraph track of predicted integration propensity for visualization in the UCSC Genome Browser or IGV.

## Repository layout

```
src/
├── enhanced_nt.py              # NT+Enhanced model (best: 0.804 HIV, 0.746 HTLV)
├── enhanced_model.py           # Enhanced CNN: dilated conv + cross-attention + contrastive
├── models.py                   # Base architectures (CNN, dual-branch, transformer)
├── dataset.py                  # FASTA parsing, one-hot encoding, RC-aware sampling
├── dna_features.py             # DNA structural features (G4, flexibility, palindromes)
├── structural_model.py         # CNN with 7 structural feature channels
├── comprehensive_baselines.py  # 10-model comparison sweep
├── baseline_comparison.py      # DeepHINT / DeepHTLV reimplementations
├── ablation.py                 # Architecture ablation variants
├── curriculum.py               # Curriculum learning with hard example mining
├── ensemble.py                 # Multi-model ensembling
├── hparam_search.py            # Random hyperparameter search
├── genome_scoring.py           # Genome-wide sliding-window scoring
├── paper_analysis.py           # Gene body, epigenomic, and hotspot analysis
├── motif_analysis.py           # Convolutional filter to motif extraction
├── bio_analysis.py             # Occlusion and per-chromosome analysis
└── publication_figures.py      # Figure generation

inference/                      # Standalone inference package
docs/                           # Methodology and results
results/
├── metrics/                    # Per-experiment metrics (JSON)
└── figures/                    # Publication figures
```

## Model architecture

NT+Enhanced fuses three representation streams into a 384-dimensional vector:

1. **Nucleotide Transformer backbone** (256-d) — 12-layer ESM-style transformer pretrained on 3,202 genomes across 850 species. The embedding layer and lower 4 layers are frozen; the upper 8 are fine-tuned at a reduced learning rate (2e-5 versus 1e-3 for the task heads).

2. **Multi-resolution center branch** (96-d) — two concentric convolutional crops around the integration site: ±50 bp for the integrase target-site footprint and ±200 bp for local nucleosome context. Operates on raw one-hot input to preserve single-nucleotide resolution.

3. **Epigenomic feature encoder** (32-d) — two-layer network over the four chromatin features.

Training combines class-weighted binary cross-entropy with a supervised contrastive auxiliary loss (temperature 0.1, weight 0.1) computed over two augmented views per sample. Augmentations are reverse complement, ±50 bp positional jitter, and 3% nucleotide masking.

## Citation

If you use this code, please cite the accompanying manuscript. Reference implementations compared against:

- Yin, R. et al. DeepHINT: Understanding HIV-1 integration via deep learning with attention. *Bioinformatics* 36, 1488–1495 (2020).
- Tan, K.K. et al. DeepHTLV: A deep learning approach with optimized attention for prediction of HTLV-1 viral integration sites. *Briefings in Bioinformatics* 23, bbac395 (2022).
- Dalla-Torre, H. et al. The Nucleotide Transformer: Building and Evaluating Robust Foundation Models for Human Genomics. *bioRxiv* (2023).
- Tang, B. et al. VISDB: a manually curated database of viral integration sites in the human genome. *Nucleic Acids Research* 48, D633–D641 (2020).

## License

MIT — see [LICENSE](LICENSE).
