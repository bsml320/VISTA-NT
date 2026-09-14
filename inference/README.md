# Inference Package

Standalone scripts for running a trained NT+Enhanced model on new data and reproducing the downstream analysis.

## Requirements

Model checkpoints are **not** distributed with this repository. Train them first:

```bash
python src/enhanced_nt.py --virus HIV  --gpu 0
python src/enhanced_nt.py --virus HTLV --gpu 0
```

Then place the resulting checkpoints where the inference scripts expect them:

```
models/
├── HIV_hybrid_best.pt
└── HTLV_hybrid_best.pt
```

## Expected layout

```
models/<VIRUS>_hybrid_best.pt          # trained checkpoint
data/<VIRUS>_test_X.npy                # (N, 1000, 4) one-hot sequences
data/<VIRUS>_test_y.npy                # (N,) labels
data/<VIRUS>_test_features_selected.npy # (N, 4) epigenomic features
data/<VIRUS>_test_sites.bed            # genomic coordinates
```

## Usage

```bash
# Score the test set and write metrics
python inference/run_inference.py --virus HIV --device cuda:0

# Downstream analysis and figures
python inference/run_downstream.py --virus HIV
```

Outputs are written to `results/`:

- `<VIRUS>_scores.npy` — predicted integration probabilities
- `<VIRUS>_labels.npy` — ground-truth labels
- `inference_metrics.csv` — AUROC and AUPRC summary
- `figures/` — score distributions, calibration, saliency maps, chromosomal bias

## Notes

`model.py` defines `HybridVISModel`, a wrapper around the NT+Enhanced architecture that handles tokenization internally, so `forward(x_seq, x_feat)` accepts one-hot input directly. The NT backbone is downloaded from Hugging Face on first use (`InstaDeepAI/nucleotide-transformer-v2-50m-multi-species`, approximately 200 MB).

GPU inference is strongly recommended. On CPU, tokenizing and scoring 50,000 sequences takes several hours.
