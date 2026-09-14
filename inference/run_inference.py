"""
run_inference.py — Run a trained VIS Hybrid CNN on the test set.

Produces:
  results/<VIRUS>_scores.npy   — predicted probabilities (N,)
  results/<VIRUS>_labels.npy   — true labels (N,)
  results/inference_metrics.csv — AUROC / AUPR summary

Usage:
    python inference/run_inference.py --virus HIV   --ckpt models/HIV_hybrid_best.pt
    python inference/run_inference.py --virus HTLV  --ckpt models/HTLV_hybrid_best.pt
    python inference/run_inference.py --virus HIV   --ckpt /path/to/your/HIV_model.pt
"""

import argparse, os, sys
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import load_model

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def infer(virus: str, ckpt_path: str, data_dir: str = None, batch_size: int = 64,
          device_str: str = "cuda"):
    data_dir = data_dir or os.path.join(HERE, "data")
    out_dir  = os.path.join(HERE, "results")
    os.makedirs(out_dir, exist_ok=True)

    device = device_str if torch.cuda.is_available() and "cuda" in device_str else "cpu"
    print(f"\n[{virus}] Loading checkpoint: {ckpt_path}  (device={device})")
    model, scaler, n_feat = load_model(ckpt_path, device=device)

    X = np.load(os.path.join(data_dir, f"{virus}_test_X.npy"))
    y = np.load(os.path.join(data_dir, f"{virus}_test_y.npy")).astype(float)
    F = np.load(os.path.join(data_dir, f"{virus}_test_features_selected.npy"))
    F = np.nan_to_num(F.astype("float32"), nan=0.0, posinf=10.0, neginf=0.0)

    print(f"  Test set: {X.shape[0]:,} sites  "
          f"(pos={int(y.sum()):,}  neg={int((1-y).sum()):,})")

    X_t = torch.from_numpy(X.transpose(0, 2, 1).astype("float32"))
    F_t = torch.from_numpy(F)
    if scaler:
        F_t = (F_t - scaler["mean"].cpu()) / scaler["std"].cpu()

    probs = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(X_t), batch_size):
            logits = model(X_t[i:i+batch_size], F_t[i:i+batch_size])
            probs.extend(torch.sigmoid(logits).cpu().numpy())
    probs = np.array(probs)

    auroc = roc_auc_score(y, probs)
    aupr  = average_precision_score(y, probs)
    print(f"  AUROC = {auroc:.4f}  AUPR = {aupr:.4f}")

    np.save(os.path.join(out_dir, f"{virus}_scores.npy"), probs)
    np.save(os.path.join(out_dir, f"{virus}_labels.npy"), y)
    return auroc, aupr


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--virus",  required=True, choices=["HIV","HTLV","both"])
    ap.add_argument("--ckpt",   default=None,
                    help="Checkpoint path (default: models/<VIRUS>_hybrid_best.pt)")
    ap.add_argument("--hiv_ckpt",  default=None)
    ap.add_argument("--htlv_ckpt", default=None)
    ap.add_argument("--data_dir",  default=None)
    args = ap.parse_args()

    rows = []
    viruses = ["HIV","HTLV"] if args.virus == "both" else [args.virus]
    for v in viruses:
        ckpt = (args.hiv_ckpt if v == "HIV" else args.htlv_ckpt) or args.ckpt
        ckpt = ckpt or os.path.join(HERE, "models", f"{v}_hybrid_best.pt")
        auroc, aupr = infer(v, ckpt, args.data_dir)
        rows.append({"Virus": v, "AUROC": round(auroc,4), "AUPR": round(aupr,4),
                     "Checkpoint": ckpt})

    import pandas as pd
    df = pd.DataFrame(rows)
    out = os.path.join(HERE, "results", "inference_metrics.csv")
    df.to_csv(out, index=False)
    print(f"\nSaved metrics → {out}")
    print(df.to_string(index=False))
