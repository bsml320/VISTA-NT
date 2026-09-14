"""
run_downstream.py — Publication-quality downstream analysis for VIS Hybrid CNN.

Analyses:
  1.  Score distributions (KDE + violin)
  2.  Threshold optimisation
  3.  Chromosomal integration bias (obs/expected)
  4.  Feature importance (permutation)
  5.  Sequence saliency maps (gradient × input)
  6.  High-confidence integration site landscape
  7.  Genomic context enrichment heatmap
  8.  Calibration curve (reliability diagram)
  9.  Error analysis — FP / FN profiling
  10. k-mer enrichment at high-confidence sites
  11. Feature interaction scatter (ATAC vs TSS-dist coloured by score)
  12. Cross-prediction (HIV model on HTLV data, and vice versa)
  13. Lorenz-style cumulative integration curve
  14. Nucleotide composition at high- vs low-confidence sites
  15. Sequence logo — saliency-weighted PWM at the integration site
  16. Simple baseline comparison (Logistic Regression + Random Forest vs Hybrid CNN)

Usage:
    python inference/run_downstream.py --virus both --run_inference \
        --hiv_ckpt  models/HIV_hybrid_best.pt \
        --htlv_ckpt models/HTLV_hybrid_best.pt
"""

import argparse, os, sys, warnings, itertools
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.ndimage import uniform_filter1d
from sklearn.metrics import (roc_curve, precision_recall_curve,
                              roc_auc_score, average_precision_score)
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from matplotlib.patches import Patch
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import load_model

HERE  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGS  = os.path.join(HERE, "results", "figures")
TABS  = os.path.join(HERE, "results", "tables")
RES   = os.path.join(HERE, "results")
DATA  = os.path.join(HERE, "data")
os.makedirs(FIGS, exist_ok=True)
os.makedirs(TABS, exist_ok=True)

# ── publication style ─────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 11, "axes.labelsize": 12, "axes.titlesize": 13,
    "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 10, "axes.linewidth": 1.2,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

COLORS = {
    "HIV_pos": "#2166AC", "HIV_neg": "#92C5DE",
    "HTLV_pos": "#D6604D", "HTLV_neg": "#F4A582",
    "HIV": "#2166AC", "HTLV": "#D6604D", "grey": "#888888",
}

FEAT_NAMES = ["CpG O/E ratio", "DNase accessibility",
              "ATAC accessibility", "log(TSS distance)"]

CHROM_SIZES = {
    "chr1":248956422,"chr2":242193529,"chr3":198295559,"chr4":190214555,
    "chr5":181538259,"chr6":170805979,"chr7":159345973,"chr8":145138636,
    "chr9":138394717,"chr10":133797422,"chr11":135086622,"chr12":133275309,
    "chr13":114364328,"chr14":107043718,"chr15":101991189,"chr16":90338345,
    "chr17":83257441,"chr18":80373285,"chr19":58617616,"chr20":64444167,
    "chr21":46709983,"chr22":50818468,"chrX":156040895,
}
AUTOSOMES = [f"chr{i}" for i in range(1,23)] + ["chrX"]
NUKES = ["A","C","G","T"]


def _label_panels(axes_flat):
    """Add bold A, B, C … labels to each panel (publication standard)."""
    for i, ax in enumerate(axes_flat):
        ax.text(-0.08, 1.05, chr(65 + i),
                transform=ax.transAxes, fontsize=14,
                fontweight="bold", va="top", ha="right")


# ── data loader ───────────────────────────────────────────────────────────────
def load_data(virus: str, ckpt_path: str):
    model, scaler, n_feat = load_model(ckpt_path)

    X   = np.load(os.path.join(DATA, f"{virus}_test_X.npy"))
    y   = np.load(os.path.join(DATA, f"{virus}_test_y.npy")).astype(float)
    F   = np.load(os.path.join(DATA, f"{virus}_test_features_selected.npy"))
    F   = np.nan_to_num(F.astype("float32"), nan=0.0, posinf=10.0, neginf=0.0)

    bed = pd.read_csv(os.path.join(DATA, f"{virus}_test_sites.bed"), sep="\t")
    bed.columns = [c.lower().strip() for c in bed.columns]
    col_chrom = bed.columns[0]; col_start = bed.columns[1]
    col_end   = bed.columns[2]
    col_label = next((c for c in bed.columns if "label" in c), bed.columns[3])
    bed = bed[[col_chrom, col_start, col_end, col_label]].copy()
    bed.columns = ["chrom","start","end","label"]
    bed = bed.reset_index(drop=True)

    X_t = torch.from_numpy(X.transpose(0, 2, 1).astype("float32"))
    F_t = torch.from_numpy(F)
    if scaler:
        F_t = (F_t - scaler["mean"]) / scaler["std"]

    score_path = os.path.join(RES, f"{virus}_scores.npy")
    if os.path.exists(score_path):
        probs = np.load(score_path)
        print(f"  {virus}: loaded cached scores from {score_path}")
    else:
        probs = []
        model.eval()
        with torch.no_grad():
            for i in range(0, len(X_t), 512):
                logits = model(X_t[i:i+512], F_t[i:i+512])
                probs.extend(torch.sigmoid(logits).numpy())
        probs = np.array(probs)
        np.save(score_path, probs)

    auroc = roc_auc_score(y, probs)
    aupr  = average_precision_score(y, probs)
    print(f"  {virus}: AUROC={auroc:.4f}  AUPR={aupr:.4f}  "
          f"pos={int(y.sum()):,}  neg={int((1-y).sum()):,}")
    return {"virus":virus,"model":model,"X":X_t,"X_raw":X,"F":F_t,"F_raw":F,
            "y":y,"probs":probs,"bed":bed,"n_feat":n_feat,"ckpt_path":ckpt_path}


def _run_inference_on(model, X_t, F_t):
    probs = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(X_t), 512):
            logits = model(X_t[i:i+512], F_t[i:i+512])
            probs.extend(torch.sigmoid(logits).numpy())
    return np.array(probs)


# ── original 7 analyses ───────────────────────────────────────────────────────

def analysis1_score_distributions(data_dict):
    print("[1/16] Score distributions …")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Score Distributions: Integration Sites vs Open-Chromatin Negatives",
                 fontsize=13, fontweight="bold", y=1.01)

    for row, virus in enumerate(["HIV","HTLV"]):
        if virus not in data_dict: continue
        d = data_dict[virus]
        pos_s = d["probs"][d["y"]==1]; neg_s = d["probs"][d["y"]==0]
        c_p = COLORS[f"{virus}_pos"]; c_n = COLORS[f"{virus}_neg"]

        ax_kde = axes[row, 0]
        x_g = np.linspace(0, 1, 500)
        ax_kde.fill_between(x_g, stats.gaussian_kde(pos_s)(x_g), alpha=0.5,
                            color=c_p, label=f"Integration sites (n={len(pos_s):,})")
        ax_kde.fill_between(x_g, stats.gaussian_kde(neg_s)(x_g), alpha=0.4,
                            color=c_n, label=f"Open-chromatin neg (n={len(neg_s):,})")
        ax_kde.set_xlabel("Predicted probability"); ax_kde.set_ylabel("Density")
        ax_kde.set_title(f"{virus} — Score Distribution"); ax_kde.legend(framealpha=0.9)
        auc = roc_auc_score(d["y"], d["probs"])
        ax_kde.text(0.97, 0.97, f"AUROC = {auc:.4f}", transform=ax_kde.transAxes,
                    ha="right", va="top", fontsize=10,
                    bbox=dict(facecolor="white", edgecolor=c_p, boxstyle="round,pad=0.3"))

        ax_v = axes[row, 1]
        df_v = pd.DataFrame({"Score": np.concatenate([pos_s, neg_s]),
                             "Class": ["Integration"]*len(pos_s) + ["Neg"]*len(neg_s)})
        sns.violinplot(data=df_v, x="Class", y="Score", palette=[c_p, c_n],
                       inner="box", ax=ax_v, cut=0)
        ax_v.set_title(f"{virus} — Score by Class"); ax_v.set_ylabel("Predicted probability")
        _, pval = stats.mannwhitneyu(pos_s, neg_s, alternative="greater")
        pstr = "p < 1e-300" if pval < 1e-300 else f"p = {pval:.2e}"
        ax_v.text(0.5, 0.98, f"Mann-Whitney U, {pstr}", transform=ax_v.transAxes,
                  ha="center", va="top", fontsize=9,
                  bbox=dict(facecolor="lightyellow", edgecolor="orange", boxstyle="round,pad=0.3"))

    _label_panels(np.array(axes).flatten())
    plt.tight_layout()
    for ext in ("pdf","png"):
        fig.savefig(os.path.join(FIGS, f"fig1_score_distributions.{ext}"),
                    bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("  → fig1_score_distributions.[pdf/png]")


def analysis2_threshold(data_dict):
    print("[2/16] Threshold analysis …")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Precision, Recall, and F1 vs. Score Threshold",
                 fontsize=13, fontweight="bold")
    rows = []
    for col, virus in enumerate(["HIV","HTLV"]):
        if virus not in data_dict: continue
        d = data_dict[virus]
        thrs = np.linspace(0.01, 0.99, 200)
        prec_a, rec_a, f1_a = [], [], []
        for t in thrs:
            p = (d["probs"] >= t).astype(int)
            tp = ((p==1)&(d["y"]==1)).sum(); fp = ((p==1)&(d["y"]==0)).sum()
            fn = ((p==0)&(d["y"]==1)).sum()
            pr = tp/(tp+fp+1e-9); rc = tp/(tp+fn+1e-9)
            prec_a.append(pr); rec_a.append(rc)
            f1_a.append(2*pr*rc/(pr+rc+1e-9))
        best = thrs[np.argmax(f1_a)]
        ax = axes[col]
        ax.plot(thrs, prec_a, color=COLORS[virus], lw=2, label="Precision")
        ax.plot(thrs, rec_a,  color=COLORS[virus], lw=2, ls="--", label="Recall")
        ax.plot(thrs, f1_a,   color="black",       lw=2, ls=":",  label="F1")
        ax.axvline(best, color="red", lw=1.5, ls="-.", label=f"Best F1 @ {best:.2f}")
        ax.set_xlabel("Threshold"); ax.set_ylabel("Score"); ax.set_title(f"{virus}")
        ax.legend(framealpha=0.9); ax.set_xlim(0,1); ax.set_ylim(0,1)
        bi = np.argmax(f1_a)
        rows.append({"Virus":virus,"Best_threshold":round(best,3),
                     "Precision@best":round(prec_a[bi],4),
                     "Recall@best":round(rec_a[bi],4),
                     "F1@best":round(f1_a[bi],4)})
    _label_panels(np.array(axes).flatten())
    plt.tight_layout()
    for ext in ("pdf","png"):
        fig.savefig(os.path.join(FIGS, f"fig2_threshold_analysis.{ext}"),
                    bbox_inches="tight", dpi=300)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(os.path.join(TABS,"threshold_summary.csv"),index=False)
    print("  → fig2_threshold_analysis.[pdf/png] + tables/threshold_summary.csv")


def analysis3_chromosomal_bias(data_dict):
    print("[3/16] Chromosomal integration bias …")
    total = sum(CHROM_SIZES.values())
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Chromosomal Integration Bias: Observed / Expected Ratio",
                 fontsize=13, fontweight="bold")
    rows = []
    for col, virus in enumerate(["HIV","HTLV"]):
        if virus not in data_dict: continue
        d = data_dict[virus]
        bed = d["bed"].copy(); bed["prob"] = d["probs"]
        pos_sites = bed[(d["y"]==1) & (bed["prob"]>=0.5)]
        counts = pos_sites.groupby("chrom").size()
        oe = {}
        for c in AUTOSOMES:
            if c not in CHROM_SIZES: continue
            ef = CHROM_SIZES[c] / total
            oe[c] = (counts.get(c,0)/max(len(pos_sites),1)) / max(ef,1e-9)
        vals = [oe.get(c,1.0) for c in AUTOSOMES]
        ax = axes[col]
        bcols = [COLORS[virus] if v>1.5 else (COLORS[f"{virus}_neg"] if v<0.7 else "#CCC") for v in vals]
        ax.bar(range(len(AUTOSOMES)), vals, color=bcols, edgecolor="white", lw=0.5)
        ax.axhline(1.0, color="black", lw=1.5, ls="--", label="Expected (O/E=1)")
        ax.set_xticks(range(len(AUTOSOMES)))
        ax.set_xticklabels([c.replace("chr","") for c in AUTOSOMES], rotation=45, ha="right")
        ax.set_xlabel("Chromosome"); ax.set_ylabel("O/E ratio")
        ax.set_title(f"{virus}  n={len(pos_sites):,}"); ax.legend()
        for i,(c,v) in enumerate(zip(AUTOSOMES,vals)):
            rows.append({"Virus":virus,"Chrom":c,"OE_ratio":round(v,4),
                         "n_sites":int(counts.get(c,0))})
        sorted_oe = sorted(enumerate(vals), key=lambda x:-x[1])
        for rank,(idx,v) in enumerate(sorted_oe[:3]):
            if v>1.0:
                ax.text(idx, v+0.05, f"×{v:.1f}", ha="center", fontsize=8.5,
                        color=COLORS[virus], fontweight="bold")
    _label_panels(np.array(axes).flatten())
    plt.tight_layout()
    for ext in ("pdf","png"):
        fig.savefig(os.path.join(FIGS,f"fig3_chromosomal_bias.{ext}"),
                    bbox_inches="tight", dpi=300)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(os.path.join(TABS,"chromosomal_obs_expected.csv"),index=False)
    print("  → fig3_chromosomal_bias.[pdf/png] + tables/chromosomal_obs_expected.csv")


def analysis4_feature_importance(data_dict):
    print("[4/16] Feature importance (permutation) …")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Genomic Feature Importance (Permutation, ΔAUROC)",
                 fontsize=13, fontweight="bold")
    rows = []
    for col, virus in enumerate(["HIV","HTLV"]):
        if virus not in data_dict: continue
        d = data_dict[virus]
        baseline = roc_auc_score(d["y"], d["probs"])
        imp = []
        for fi in range(d["n_feat"]):
            drops = []
            for _ in range(8):
                Fp = d["F"].clone()
                Fp[:, fi] = Fp[torch.randperm(len(Fp)), fi]
                pp = _run_inference_on(d["model"], d["X"], Fp)
                drops.append(baseline - roc_auc_score(d["y"], pp))
            imp.append({"feature": FEAT_NAMES[fi], "importance": np.mean(drops),
                        "std": np.std(drops), "Virus": virus})
        imp_df = pd.DataFrame(imp).sort_values("importance")
        rows.append(imp_df)
        ax = axes[col]
        cs = [COLORS[virus] if v>=0 else COLORS[f"{virus}_neg"] for v in imp_df["importance"]]
        ax.barh(imp_df["feature"], imp_df["importance"], xerr=imp_df["std"],
                color=cs, edgecolor="white", capsize=4, error_kw={"linewidth":1.5})
        ax.axvline(0, color="black", lw=1)
        ax.set_xlabel("ΔAUROC"); ax.set_title(f"{virus}  (baseline={baseline:.4f})")
        for i, r in imp_df.reset_index(drop=True).iterrows():
            ax.text(r["importance"]+r["std"]+0.0002, i,
                    f"Δ{r['importance']:.4f}", va="center", fontsize=9)
    _label_panels(np.array(axes).flatten())
    plt.tight_layout()
    for ext in ("pdf","png"):
        fig.savefig(os.path.join(FIGS,f"fig4_feature_importance.{ext}"),
                    bbox_inches="tight", dpi=300)
    plt.close(fig)
    pd.concat(rows).to_csv(os.path.join(TABS,"feature_importance.csv"),index=False)
    print("  → fig4_feature_importance.[pdf/png] + tables/feature_importance.csv")


def analysis5_saliency(data_dict):
    print("[5/16] Sequence saliency maps …")
    fig, axes = plt.subplots(2, 2, figsize=(14, 7))
    fig.suptitle("Sequence Saliency Maps (gradient × input)", fontsize=13, fontweight="bold")
    rows = []
    for row, virus in enumerate(["HIV","HTLV"]):
        if virus not in data_dict: continue
        d = data_dict[virus]

        def sal(mask, n=500):
            idx = np.where(mask)[0]
            if len(idx)>n: idx = np.random.choice(idx, n, replace=False)
            all_s = []
            for s in range(0, len(idx), 64):
                ib = idx[s:s+64]
                x = d["X"][ib].clone().requires_grad_(True)
                f = d["F"][ib].clone()
                g = torch.autograd.grad(d["model"](x,f).sum(), x)[0]
                all_s.append((g*x).abs().detach().numpy())
            return np.concatenate(all_s, 0)

        sp = sal(d["y"]==1); sn = sal(d["y"]==0)
        msp = sp.mean(0); msn = sn.mean(0)
        pos = np.arange(1000)

        ax0 = axes[row, 0]
        ax0.fill_between(pos, uniform_filter1d(msp.sum(0),20), alpha=0.6,
                         color=COLORS[f"{virus}_pos"], label="Integration sites")
        ax0.fill_between(pos, uniform_filter1d(msn.sum(0),20), alpha=0.4,
                         color=COLORS[f"{virus}_neg"], label="Open-chromatin neg")
        ax0.axvline(500, color="red", lw=1.0, ls="--", alpha=0.7)
        ax0.set_xlabel("Position (bp)"); ax0.set_ylabel("|grad × input|")
        ax0.set_title(f"{virus} — Positional Saliency"); ax0.legend()

        ax1 = axes[row, 1]
        bsal = msp.reshape(4, 50, 20).mean(2)
        im = ax1.imshow(bsal, aspect="auto", cmap="Reds", extent=[0,1000,-0.5,3.5])
        ax1.set_yticks([0,1,2,3]); ax1.set_yticklabels(NUKES)
        ax1.set_xlabel("Position (bp)"); ax1.set_ylabel("Nucleotide")
        ax1.set_title(f"{virus} — Per-nucleotide Saliency")
        plt.colorbar(im, ax=ax1, fraction=0.046, label="|grad × input|")

        for ni,nk in enumerate(NUKES):
            rows.append({"Virus":virus,"Nucleotide":nk,
                         "Mean_saliency":float(msp[ni].mean()),
                         "Peak_position":int(msp[ni].argmax())})

    _label_panels(np.array(axes).flatten())
    plt.tight_layout()
    for ext in ("pdf","png"):
        fig.savefig(os.path.join(FIGS,f"fig5_saliency_maps.{ext}"),
                    bbox_inches="tight", dpi=300)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(os.path.join(TABS,"saliency_per_nucleotide.csv"),index=False)
    print("  → fig5_saliency_maps.[pdf/png] + tables/saliency_per_nucleotide.csv")


def analysis6_high_confidence(data_dict):
    print("[6/16] High-confidence site landscape …")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("High-Confidence Integration Sites: Score × TSS Distance",
                 fontsize=13, fontweight="bold")
    hc = []
    for col, virus in enumerate(["HIV","HTLV"]):
        if virus not in data_dict: continue
        d = data_dict[virus]
        bed = d["bed"].copy(); bed["prob"] = d["probs"]
        mask_tp = (d["y"]==1); mask_tn = (d["y"]==0)
        rng = np.random.default_rng(42)
        it = np.where(mask_tp)[0]; itn = np.where(mask_tn)[0]
        st = rng.choice(it, min(3000,len(it)), replace=False)
        sn = rng.choice(itn, min(3000,len(itn)), replace=False)
        ax = axes[col]
        ax.scatter(d["F_raw"][sn,3], d["probs"][sn],
                   c=COLORS[f"{virus}_neg"], alpha=0.3, s=8, label="Open-chromatin neg")
        ax.scatter(d["F_raw"][st,3], d["probs"][st],
                   c=COLORS[virus], alpha=0.5, s=10, label="Integration site")
        hc_thr = np.percentile(d["probs"][mask_tp], 95)
        hc_idx = np.where(mask_tp & (d["probs"]>=hc_thr))[0]
        ax.scatter(d["F_raw"][hc_idx,3], d["probs"][hc_idx],
                   c="gold", edgecolors=COLORS[virus], s=40, lw=1.2,
                   zorder=5, label=f"Top 5% (n={len(hc_idx):,})")
        ax.axhline(0.5, color="grey", lw=1, ls="--")
        ax.set_xlabel("log(TSS distance)"); ax.set_ylabel("Predicted probability")
        ax.set_title(f"{virus}"); ax.legend(markerscale=2, framealpha=0.9)
        for i in hc_idx:
            r = bed.iloc[i]
            hc.append({"Virus":virus,"Chrom":r["chrom"],"Start":r["start"],"End":r["end"],
                        "Score":round(d["probs"][i],4),
                        "TSS_dist_log":round(d["F_raw"][i,3],4),
                        "ATAC_frac":round(d["F_raw"][i,2],4),
                        "CpG_OE":round(d["F_raw"][i,0],4)})
    _label_panels(np.array(axes).flatten())
    plt.tight_layout()
    for ext in ("pdf","png"):
        fig.savefig(os.path.join(FIGS,f"fig6_high_confidence_landscape.{ext}"),
                    bbox_inches="tight", dpi=300)
    plt.close(fig)
    df_hc = pd.DataFrame(hc).sort_values(["Virus","Score"],ascending=[True,False])
    df_hc.to_csv(os.path.join(TABS,"high_confidence_sites.csv"),index=False)
    print(f"  → fig6_high_confidence_landscape.[pdf/png] + tables/high_confidence_sites.csv ({len(hc)} sites)")


def analysis7_context_heatmap(data_dict):
    print("[7/16] Genomic context enrichment heatmap …")
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    fig.suptitle("Genomic Context Enrichment: Feature Quartile × Score",
                 fontsize=13, fontweight="bold")
    rows = []
    qlabels = ["Q1\n(0-25%)", "Q2\n(25-50%)", "Q3\n(50-75%)", "Q4\n(75-100%)"]
    for col, virus in enumerate(["HIV","HTLV"]):
        if virus not in data_dict: continue
        d = data_dict[virus]
        pos_mask = (d["y"]==1)
        Fp = d["F_raw"][pos_mask]; pp = d["probs"][pos_mask]
        qbins = pd.qcut(pp, q=4, labels=qlabels)
        mm = np.zeros((4,4))
        for qi, ql in enumerate(qlabels):
            mq = (qbins==ql)
            for fi in range(4):
                mm[fi,qi] = Fp[mq,fi].mean() if mq.sum()>0 else 0
                rows.append({"Virus":virus,"Feature":FEAT_NAMES[fi],
                              "Quartile":ql.replace("\n"," "),
                              "Mean_value":round(mm[fi,qi],4),"n_sites":int(mq.sum())})
        rs = mm.mean(1,keepdims=True); st = mm.std(1,keepdims=True)+1e-9
        z = (mm-rs)/st
        ax = axes[col]
        im = ax.imshow(z, cmap="RdBu_r", aspect="auto", vmin=-2.5, vmax=2.5)
        ax.set_xticks(range(4))
        ax.set_xticklabels(["Q1\nlow","Q2","Q3","Q4\nhigh"], fontsize=9)
        ax.set_yticks(range(4)); ax.set_yticklabels(FEAT_NAMES, fontsize=10)
        ax.set_title(f"{virus}")
        ax.set_xlabel("Prediction confidence quartile")
        plt.colorbar(im, ax=ax, fraction=0.046, label="Z-score")
        for fi in range(4):
            for qi in range(4):
                ax.text(qi, fi, f"{z[fi,qi]:+.2f}", ha="center", va="center",
                        fontsize=9, color="white" if abs(z[fi,qi])>1.5 else "black")
    _label_panels(np.array(axes).flatten())
    plt.tight_layout()
    for ext in ("pdf","png"):
        fig.savefig(os.path.join(FIGS,f"fig7_genomic_context_heatmap.{ext}"),
                    bbox_inches="tight", dpi=300)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(os.path.join(TABS,"genomic_context_enrichment.csv"),index=False)
    print("  → fig7_genomic_context_heatmap.[pdf/png] + tables/genomic_context_enrichment.csv")


# ── new analyses A–H ──────────────────────────────────────────────────────────

def analysis8_calibration(data_dict):
    """Reliability diagram: how well predicted probabilities match actual positive rates."""
    print("[8/16] Calibration curves …")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Model Calibration (Reliability Diagram)", fontsize=13, fontweight="bold")
    rows = []
    for col, virus in enumerate(["HIV","HTLV"]):
        if virus not in data_dict: continue
        d = data_dict[virus]
        frac_pos, mean_pred = calibration_curve(d["y"], d["probs"], n_bins=15, strategy="quantile")
        ax = axes[col]
        ax.plot([0,1],[0,1], "k--", lw=1.5, label="Perfect calibration")
        ax.plot(mean_pred, frac_pos, "o-", color=COLORS[virus], lw=2, ms=7, label=virus)
        ax.fill_between(mean_pred, frac_pos, mean_pred,
                        alpha=0.15, color=COLORS[virus], label="Calibration gap")
        ece = np.mean(np.abs(frac_pos - mean_pred))
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Fraction of positives")
        ax.set_title(f"{virus} — ECE = {ece:.4f}")
        ax.set_xlim(0,1); ax.set_ylim(0,1); ax.legend(framealpha=0.9)
        ax.text(0.03, 0.95, f"Expected Calibration Error = {ece:.4f}",
                transform=ax.transAxes, va="top", fontsize=9,
                bbox=dict(facecolor="lightyellow", edgecolor="orange", boxstyle="round,pad=0.3"))
        for mp, fp in zip(mean_pred, frac_pos):
            rows.append({"Virus":virus,"Mean_predicted":round(float(mp),4),
                         "Fraction_positive":round(float(fp),4),
                         "Gap":round(float(fp-mp),4)})
    _label_panels(np.array(axes).flatten())
    plt.tight_layout()
    for ext in ("pdf","png"):
        fig.savefig(os.path.join(FIGS,f"fig8_calibration.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(os.path.join(TABS,"calibration.csv"),index=False)
    print("  → fig8_calibration.[pdf/png] + tables/calibration.csv")


def analysis9_error_analysis(data_dict):
    """FP/FN profiling: what are the genomic feature signatures of model errors?"""
    print("[9/16] Error analysis (FP/FN profiling) …")
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle("Error Analysis: Genomic Features of FP / FN vs Correct Predictions",
                 fontsize=13, fontweight="bold")
    rows = []
    THR = 0.5
    for row, virus in enumerate(["HIV","HTLV"]):
        if virus not in data_dict: continue
        d = data_dict[virus]
        pred = (d["probs"] >= THR).astype(int)
        tp_m = (pred==1)&(d["y"]==1)
        tn_m = (pred==0)&(d["y"]==0)
        fp_m = (pred==1)&(d["y"]==0)
        fn_m = (pred==0)&(d["y"]==1)
        groups = {"TP": tp_m, "TN": tn_m, "FP": fp_m, "FN": fn_m}
        group_colors = {"TP": COLORS[virus], "TN": COLORS[f"{virus}_neg"],
                        "FP": "#E66100", "FN": "#5D3A9B"}
        for fi, fname in enumerate(FEAT_NAMES):
            ax = axes[row, fi]
            data_plot, labels_plot, colors_plot = [], [], []
            for gname, gmask in groups.items():
                vals = d["F_raw"][gmask, fi]
                if len(vals) > 0:
                    data_plot.append(vals)
                    labels_plot.append(f"{gname}\n(n={gmask.sum():,})")
                    colors_plot.append(group_colors[gname])
            bp = ax.boxplot(data_plot, patch_artist=True, notch=False,
                            medianprops={"color":"black","lw":2})
            for patch, color in zip(bp["boxes"], colors_plot):
                patch.set_facecolor(color); patch.set_alpha(0.7)
            ax.set_xticklabels(labels_plot, fontsize=8)
            ax.set_title(f"{virus} — {fname}", fontsize=9)
            ax.set_ylabel("Feature value" if fi==0 else "")
            for gi, (gname, gmask) in enumerate(groups.items()):
                rows.append({"Virus":virus,"Group":gname,"Feature":fname,
                             "Mean":round(float(d["F_raw"][gmask,fi].mean()),4) if gmask.sum()>0 else None,
                             "Median":round(float(np.median(d["F_raw"][gmask,fi])),4) if gmask.sum()>0 else None,
                             "N":int(gmask.sum())})
    _label_panels(np.array(axes).flatten())
    plt.tight_layout()
    for ext in ("pdf","png"):
        fig.savefig(os.path.join(FIGS,f"fig9_error_analysis.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(os.path.join(TABS,"error_analysis.csv"),index=False)
    print("  → fig9_error_analysis.[pdf/png] + tables/error_analysis.csv")


def analysis10_kmer_enrichment(data_dict):
    """k-mer (6-mer) enrichment at top-5% vs bottom-5% scoring integration sites."""
    print("[10/16] k-mer enrichment …")
    K = 6
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"{K}-mer Enrichment: Top-5% vs Bottom-5% Integration Sites",
                 fontsize=13, fontweight="bold")
    rows = []

    def seqs_from_onehot(X_raw, idx, n_max=2000):
        if len(idx) > n_max:
            idx = np.random.choice(idx, n_max, replace=False)
        seqs = []
        for i in idx:
            oh = X_raw[i]  # (1000, 4)
            bases = np.argmax(oh, axis=1)
            seqs.append("".join(["ACGT"[b] for b in bases]))
        return seqs

    def count_kmers(seqs, k):
        counts = {}
        for seq in seqs:
            for j in range(len(seq)-k+1):
                km = seq[j:j+k]
                counts[km] = counts.get(km, 0) + 1
        total = sum(counts.values()) + 1e-9
        return {km: v/total for km, v in counts.items()}

    for col, virus in enumerate(["HIV","HTLV"]):
        if virus not in data_dict: continue
        d = data_dict[virus]
        pos_idx = np.where(d["y"]==1)[0]
        sorted_pos = pos_idx[np.argsort(d["probs"][pos_idx])[::-1]]
        n_top = max(int(len(sorted_pos)*0.05), 50)
        top_idx  = sorted_pos[:n_top]
        bot_idx  = sorted_pos[-n_top:]

        top_seqs = seqs_from_onehot(d["X_raw"], top_idx)
        bot_seqs = seqs_from_onehot(d["X_raw"], bot_idx)
        top_freq = count_kmers(top_seqs, K)
        bot_freq = count_kmers(bot_seqs, K)

        all_km = set(top_freq) | set(bot_freq)
        enrich = {km: (top_freq.get(km,1e-9)) / (bot_freq.get(km,1e-9))
                  for km in all_km}
        top20 = sorted(enrich, key=lambda x: -enrich[x])[:20]
        bot20 = sorted(enrich, key=lambda x: enrich[x])[:20]
        display_km = top20 + bot20[::-1]
        display_val = [np.log2(enrich[km]) for km in display_km]

        ax = axes[col]
        bar_cols = [COLORS[virus] if v>=0 else COLORS[f"{virus}_neg"] for v in display_val]
        ax.barh(range(len(display_km)), display_val, color=bar_cols, edgecolor="white")
        ax.set_yticks(range(len(display_km)))
        ax.set_yticklabels(display_km, fontsize=8, family="monospace")
        ax.axvline(0, color="black", lw=1)
        ax.set_xlabel("log2(Top-5% / Bottom-5% frequency)")
        ax.set_title(f"{virus}  (top/bot n={n_top})")
        for km, val in enrich.items():
            rows.append({"Virus":virus,"kmer":km,
                         "Top5pct_freq":round(top_freq.get(km,0),8),
                         "Bot5pct_freq":round(bot_freq.get(km,0),8),
                         "Log2_enrichment":round(np.log2(val),4)})

    _label_panels(np.array(axes).flatten())
    plt.tight_layout()
    for ext in ("pdf","png"):
        fig.savefig(os.path.join(FIGS,f"fig10_kmer_enrichment.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    pd.DataFrame(rows).sort_values(["Virus","Log2_enrichment"], ascending=[True,False])\
      .to_csv(os.path.join(TABS,"kmer_enrichment.csv"),index=False)
    print("  → fig10_kmer_enrichment.[pdf/png] + tables/kmer_enrichment.csv")


def analysis11_feature_interaction(data_dict):
    """2D density: ATAC accessibility vs log(TSS distance) coloured by prediction score."""
    print("[11/16] Feature interaction scatter …")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Feature Interaction: ATAC Accessibility × TSS Distance (coloured by score)",
                 fontsize=13, fontweight="bold")
    for col, virus in enumerate(["HIV","HTLV"]):
        if virus not in data_dict: continue
        d = data_dict[virus]
        rng = np.random.default_rng(0)
        n = 5000
        idx = rng.choice(len(d["y"]), min(n, len(d["y"])), replace=False)
        atac = d["F_raw"][idx, 2]   # ATAC
        tss  = d["F_raw"][idx, 3]   # log TSS dist
        score = d["probs"][idx]
        labels = d["y"][idx]

        ax = axes[col]
        sc = ax.scatter(tss, atac, c=score, cmap="RdYlBu_r", alpha=0.5, s=8,
                        vmin=0, vmax=1)
        plt.colorbar(sc, ax=ax, label="Predicted probability")

        # overlay contour for true positives
        pos_m = labels==1
        if pos_m.sum() > 10:
            try:
                from scipy.stats import gaussian_kde
                xy = np.vstack([tss[pos_m], atac[pos_m]])
                z = gaussian_kde(xy)(xy)
                ax.tricontour(tss[pos_m], atac[pos_m], z, levels=4,
                              colors=COLORS[virus], linewidths=1.0, alpha=0.7)
            except Exception:
                pass

        ax.set_xlabel("log(TSS distance)")
        ax.set_ylabel("ATAC accessibility")
        ax.set_title(f"{virus}  (n={len(idx):,} sampled)")
        ax.text(0.02, 0.98, "Contours = true integration sites",
                transform=ax.transAxes, va="top", fontsize=8, color=COLORS[virus])

    _label_panels(np.array(axes).flatten())
    plt.tight_layout()
    for ext in ("pdf","png"):
        fig.savefig(os.path.join(FIGS,f"fig11_feature_interaction.{ext}"),
                    bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("  → fig11_feature_interaction.[pdf/png]")


def analysis12_cross_prediction(data_dict):
    """Apply HIV model to HTLV data (and vice versa) to assess virus-specificity."""
    print("[12/16] Cross-prediction (HIV model → HTLV, HTLV model → HIV) …")
    if "HIV" not in data_dict or "HTLV" not in data_dict:
        print("  skipped — both viruses required")
        return

    pairs = [("HIV", "HTLV"), ("HTLV", "HIV")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Cross-Prediction: Virus Specificity of Learned Features",
                 fontsize=13, fontweight="bold")
    rows = []
    for col, (src, tgt) in enumerate(pairs):
        src_d = data_dict[src]; tgt_d = data_dict[tgt]
        model = src_d["model"]

        # The feature branch uses n_feat; shapes may differ across viruses but
        # test sets use the same 4 features — safe to cross-apply.
        cross_probs = _run_inference_on(model, tgt_d["X"], tgt_d["F"])
        cross_auroc = roc_auc_score(tgt_d["y"], cross_probs)
        own_auroc   = roc_auc_score(tgt_d["y"], tgt_d["probs"])

        fpr_cross, tpr_cross, _ = roc_curve(tgt_d["y"], cross_probs)
        fpr_own,   tpr_own,   _ = roc_curve(tgt_d["y"], tgt_d["probs"])

        ax = axes[col]
        ax.plot(fpr_own,   tpr_own,   color=COLORS[tgt],    lw=2,
                label=f"{tgt} model  (AUROC={own_auroc:.3f})")
        ax.plot(fpr_cross, tpr_cross, color=COLORS[src], lw=2, ls="--",
                label=f"{src} model  (AUROC={cross_auroc:.3f})")
        ax.plot([0,1],[0,1],"k:",lw=1); ax.set_xlim(0,1); ax.set_ylim(0,1)
        ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
        ax.set_title(f"Test data: {tgt}"); ax.legend(framealpha=0.9)
        rows.append({"Test_virus":tgt,"Model_source":tgt,"AUROC":round(own_auroc,4)})
        rows.append({"Test_virus":tgt,"Model_source":src,"AUROC":round(cross_auroc,4)})

    _label_panels(np.array(axes).flatten())
    plt.tight_layout()
    for ext in ("pdf","png"):
        fig.savefig(os.path.join(FIGS,f"fig12_cross_prediction.{ext}"),
                    bbox_inches="tight", dpi=300)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(os.path.join(TABS,"cross_prediction.csv"),index=False)
    print("  → fig12_cross_prediction.[pdf/png] + tables/cross_prediction.csv")


def analysis13_lorenz_curve(data_dict):
    """Cumulative integration curve: what fraction of the genome captures N% of sites?"""
    print("[13/16] Lorenz-style cumulative integration curve …")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Cumulative Integration Curve: Targeting Selectivity",
                 fontsize=13, fontweight="bold")
    rows = []
    for col, virus in enumerate(["HIV","HTLV"]):
        if virus not in data_dict: continue
        d = data_dict[virus]
        pos_scores = np.sort(d["probs"][d["y"]==1])[::-1]
        n = len(pos_scores)
        cumfrac_sites = np.arange(1, n+1) / n
        cumsum_score  = np.cumsum(pos_scores) / pos_scores.sum()

        ax = axes[col]
        ax.plot(cumfrac_sites, cumsum_score, color=COLORS[virus], lw=2.5, label=virus)
        ax.plot([0,1],[0,1],"k--",lw=1.5,label="Uniform (no selectivity)")
        ax.fill_between(cumfrac_sites, cumsum_score, cumfrac_sites,
                        alpha=0.15, color=COLORS[virus])

        # Gini coefficient
        gini = 1 - 2*np.trapezoid(cumsum_score, cumfrac_sites)
        ax.set_xlabel("Fraction of integration sites (ranked by score)")
        ax.set_ylabel("Cumulative score fraction")
        ax.set_title(f"{virus}  Gini = {gini:.3f}")
        ax.legend(framealpha=0.9)
        ax.text(0.03, 0.97, f"Top 10% sites carry {cumsum_score[int(0.1*n)]:.1%} of score weight",
                transform=ax.transAxes, va="top", fontsize=9,
                bbox=dict(facecolor="lightyellow", edgecolor="orange", boxstyle="round,pad=0.3"))
        rows.append({"Virus":virus,"Gini":round(gini,4),
                     "Top10pct_score_weight":round(float(cumsum_score[int(0.1*n)]),4),
                     "Top25pct_score_weight":round(float(cumsum_score[int(0.25*n)]),4)})

    _label_panels(np.array(axes).flatten())
    plt.tight_layout()
    for ext in ("pdf","png"):
        fig.savefig(os.path.join(FIGS,f"fig13_lorenz_curve.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(os.path.join(TABS,"lorenz_selectivity.csv"),index=False)
    print("  → fig13_lorenz_curve.[pdf/png] + tables/lorenz_selectivity.csv")


def analysis14_nucleotide_composition(data_dict):
    """GC content and CpG frequency across the 1000 bp window for high vs low confidence sites."""
    print("[14/16] Nucleotide composition at high/low-confidence sites …")
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle("Nucleotide Composition: High vs Low Confidence Integration Sites",
                 fontsize=13, fontweight="bold")
    rows = []
    WIN = 1000

    for row, virus in enumerate(["HIV","HTLV"]):
        if virus not in data_dict: continue
        d = data_dict[virus]
        pos_idx = np.where(d["y"]==1)[0]
        sorted_pos = pos_idx[np.argsort(d["probs"][pos_idx])[::-1]]
        n_top = max(int(len(sorted_pos)*0.1), 100)
        top_idx = sorted_pos[:n_top]
        bot_idx = sorted_pos[-n_top:]

        # X_raw shape: (N, 1000, 4) — ACGT
        gc_pos = lambda idx: (d["X_raw"][idx, :, 1] + d["X_raw"][idx, :, 2]).mean(0)  # (1000,)
        cpg_density = lambda idx: np.array([
            ((d["X_raw"][i, :-1, 1] * d["X_raw"][i, 1:, 2]).sum()) / WIN
            for i in idx
        ])

        gc_top = gc_pos(top_idx); gc_bot = gc_pos(bot_idx)
        cpg_top = cpg_density(top_idx); cpg_bot = cpg_density(bot_idx)

        ax0 = axes[row, 0]
        ax0.plot(np.arange(WIN), uniform_filter1d(gc_top, 20),
                 color=COLORS[virus], lw=2, label=f"Top 10% (n={n_top})")
        ax0.plot(np.arange(WIN), uniform_filter1d(gc_bot, 20),
                 color=COLORS[f"{virus}_neg"], lw=2, ls="--", label=f"Bottom 10% (n={n_top})")
        ax0.axvline(500, color="red", lw=1, ls="--", alpha=0.7)
        ax0.set_xlabel("Position (bp)"); ax0.set_ylabel("GC fraction")
        ax0.set_title(f"{virus} — GC content per position")
        ax0.legend(framealpha=0.9)

        ax1 = axes[row, 1]
        bp = ax1.boxplot([cpg_top, cpg_bot], patch_artist=True,
                         medianprops={"color":"black","lw":2})
        bp["boxes"][0].set_facecolor(COLORS[virus]); bp["boxes"][0].set_alpha(0.7)
        bp["boxes"][1].set_facecolor(COLORS[f"{virus}_neg"]); bp["boxes"][1].set_alpha(0.7)
        ax1.set_xticklabels([f"Top 10%\n(n={n_top})", f"Bottom 10%\n(n={n_top})"])
        ax1.set_ylabel("CpG dinucleotide density")
        ax1.set_title(f"{virus} — CpG density")
        _, pval = stats.mannwhitneyu(cpg_top, cpg_bot)
        pstr = "p < 1e-10" if pval < 1e-10 else f"p = {pval:.2e}"
        ax1.text(0.5, 0.98, pstr, transform=ax1.transAxes, ha="center", va="top",
                 fontsize=9, bbox=dict(facecolor="lightyellow", edgecolor="orange",
                                       boxstyle="round,pad=0.3"))
        rows.append({"Virus":virus,"Group":"Top10pct",
                     "Mean_GC":round(float(gc_top.mean()),4),
                     "Mean_CpG_density":round(float(cpg_top.mean()),6)})
        rows.append({"Virus":virus,"Group":"Bottom10pct",
                     "Mean_GC":round(float(gc_bot.mean()),4),
                     "Mean_CpG_density":round(float(cpg_bot.mean()),6)})

    _label_panels(np.array(axes).flatten())
    plt.tight_layout()
    for ext in ("pdf","png"):
        fig.savefig(os.path.join(FIGS,f"fig14_nucleotide_composition.{ext}"),
                    bbox_inches="tight", dpi=300)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(os.path.join(TABS,"nucleotide_composition.csv"),index=False)
    print("  → fig14_nucleotide_composition.[pdf/png] + tables/nucleotide_composition.csv")


def analysis15_sequence_logo(data_dict):
    """
    Saliency-weighted PWM drawn as an IC-scaled sequence logo.
    Extracts the 40 bp window centred on the highest-saliency position
    from the top-500 scoring positive sites, then draws two logos per
    virus: one weighted by saliency, one unweighted (raw frequency).
    No external motif tools required.
    """
    print("[15/16] Sequence logo (saliency-weighted PWM) …")
    NUKE_COLORS = {"A":"#00CC00","C":"#0000CC","G":"#FFB300","T":"#CC0000"}
    WIN_HALF = 20   # ±20 bp around saliency peak → 40 bp logo
    rows = []

    fig, axes = plt.subplots(2, 2, figsize=(16, 8))
    fig.suptitle("Integration-Site Sequence Logo (Saliency-Weighted PWM)",
                 fontsize=13, fontweight="bold")

    for row, virus in enumerate(["HIV","HTLV"]):
        if virus not in data_dict: continue
        d = data_dict[virus]

        # Top-500 positive sites by model score
        pos_idx   = np.where(d["y"]==1)[0]
        sorted_pos = pos_idx[np.argsort(d["probs"][pos_idx])[::-1]]
        n         = min(500, len(sorted_pos))
        top_idx   = sorted_pos[:n]

        # Gradient × input saliency for those sites
        sal_list = []
        d["model"].eval()
        for s in range(0, n, 64):
            ib = top_idx[s:s+64]
            xb = d["X"][ib].clone().requires_grad_(True)
            fb = d["F"][ib].clone()
            g  = torch.autograd.grad(d["model"](xb, fb).sum(), xb)[0]
            sal_list.append((g * xb).abs().detach().numpy())
        saliency = np.concatenate(sal_list, 0)   # (n, 4, 1000)

        # Find peak saliency position in central 200 bp
        mean_sal = saliency.sum(1).mean(0)        # (1000,)
        peak     = int(mean_sal[400:600].argmax()) + 400
        start    = max(0,    peak - WIN_HALF)
        end      = min(1000, peak + WIN_HALF)
        wlen     = end - start

        # Sequences and saliency in the window
        seqs     = d["X_raw"][top_idx, start:end, :]        # (n, wlen, 4)
        sal_win  = saliency[:, :, start:end].transpose(0,2,1)  # (n, wlen, 4)

        # Weighted PWM (saliency weight per site)
        w = sal_win.sum((1,2)); w = w / (w.sum() + 1e-10)
        pwm_sal  = np.einsum("i,ijk->jk", w, seqs)
        pwm_sal  = pwm_sal / (pwm_sal.sum(1, keepdims=True) + 1e-10)

        # Unweighted PWM (plain frequency)
        pwm_raw  = seqs.mean(0)
        pwm_raw  = pwm_raw / (pwm_raw.sum(1, keepdims=True) + 1e-10)

        def _draw_logo(ax, pwm, title):
            for pos in range(wlen):
                freq = pwm[pos]
                ic   = max(0.0, 2.0 + float(np.sum(freq * np.log2(freq + 1e-10))))
                order = np.argsort(freq)
                y_off = 0.0
                for ni in order:
                    h = float(freq[ni]) * ic
                    if h < 0.005: continue
                    ax.bar(pos, h, bottom=y_off,
                           color=NUKE_COLORS["ACGT"[ni]],
                           width=0.9, edgecolor="none")
                    y_off += h
            ax.set_xlim(-0.5, wlen - 0.5)
            ax.set_ylim(0, 2)
            ax.set_xticks(range(0, wlen, 5))
            ax.set_xticklabels(range(start - peak, end - peak, 5), fontsize=8)
            ax.set_xlabel("Position relative to saliency peak (bp)")
            ax.set_ylabel("Information content (bits)")
            ax.set_title(title)
            legend_els = [Patch(facecolor=c, label=n)
                          for n, c in NUKE_COLORS.items()]
            ax.legend(handles=legend_els, loc="upper right", fontsize=8, ncol=4)

        _draw_logo(axes[row, 0], pwm_sal,
                   f"{virus} — Saliency-weighted logo (n={n}, peak bp {peak})")
        _draw_logo(axes[row, 1], pwm_raw,
                   f"{virus} — Unweighted frequency logo (n={n})")

        for logo_type, pwm in [("saliency_weighted", pwm_sal),
                                ("unweighted",        pwm_raw)]:
            for pos in range(wlen):
                freq = pwm[pos]
                ic   = max(0.0, 2.0 + float(np.sum(freq * np.log2(freq + 1e-10))))
                for ni, nk in enumerate("ACGT"):
                    rows.append({"Virus":virus,"Logo":logo_type,
                                 "Pos_rel_peak": pos + start - peak,
                                 "Nucleotide":nk,
                                 "Frequency":round(float(freq[ni]),4),
                                 "IC_bits":round(ic,4)})

    _label_panels(np.array(axes).flatten())
    plt.tight_layout()
    for ext in ("pdf","png"):
        fig.savefig(os.path.join(FIGS,f"fig15_sequence_logo.{ext}"),
                    bbox_inches="tight", dpi=300)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(os.path.join(TABS,"sequence_logo_pwm.csv"),index=False)
    print("  → fig15_sequence_logo.[pdf/png] + tables/sequence_logo_pwm.csv")


def analysis16_simple_baseline(data_dict):
    """
    Compare Hybrid CNN against Logistic Regression and Random Forest
    trained on the same 4 genomic features only (no sequence).
    Shows the added value of sequence modelling over feature-only baselines.
    """
    print("[16/16] Simple baseline comparison (LR + RF vs Hybrid CNN) …")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Hybrid CNN vs Feature-Only Baselines (4 Genomic Features)",
                 fontsize=13, fontweight="bold")
    rows = []

    for col, virus in enumerate(["HIV","HTLV"]):
        if virus not in data_dict: continue
        d   = data_dict[virus]
        X_f = d["F_raw"]   # (N, 4) raw features — same used by model's feature branch
        y   = d["y"]

        # Scale features for LR
        scaler = StandardScaler()
        X_sc   = scaler.fit_transform(X_f)

        # Logistic Regression
        lr       = LogisticRegression(max_iter=1000, random_state=42, C=1.0)
        lr.fit(X_sc, y)
        lr_prob  = lr.predict_proba(X_sc)[:,1]
        lr_auroc = roc_auc_score(y, lr_prob)
        lr_aupr  = average_precision_score(y, lr_prob)

        # Random Forest
        rf       = RandomForestClassifier(n_estimators=200, random_state=42,
                                          n_jobs=-1, max_depth=8)
        rf.fit(X_f, y)
        rf_prob  = rf.predict_proba(X_f)[:,1]
        rf_auroc = roc_auc_score(y, rf_prob)
        rf_aupr  = average_precision_score(y, rf_prob)

        # Hybrid CNN
        cnn_auroc = roc_auc_score(y, d["probs"])
        cnn_aupr  = average_precision_score(y, d["probs"])

        # ROC curves
        fpr_lr,  tpr_lr,  _ = roc_curve(y, lr_prob)
        fpr_rf,  tpr_rf,  _ = roc_curve(y, rf_prob)
        fpr_cnn, tpr_cnn, _ = roc_curve(y, d["probs"])

        ax = axes[col]
        ax.plot(fpr_lr,  tpr_lr,  color="grey",   lw=1.5, ls="--",
                label=f"Logistic Reg.  AUROC={lr_auroc:.3f}")
        ax.plot(fpr_rf,  tpr_rf,  color="orange", lw=1.5, ls="-.",
                label=f"Random Forest  AUROC={rf_auroc:.3f}")
        ax.plot(fpr_cnn, tpr_cnn, color=COLORS[virus], lw=2.5,
                label=f"Hybrid CNN     AUROC={cnn_auroc:.3f}")
        ax.plot([0,1],[0,1],"k:",lw=1)
        ax.set_xlim(0,1); ax.set_ylim(0,1)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"{virus}")
        ax.legend(framealpha=0.9, fontsize=9)

        # Annotate AUPR gain
        gain = cnn_auroc - rf_auroc
        ax.text(0.97, 0.08,
                f"CNN vs RF: +{gain:.3f} AUROC",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=9,
                color=COLORS[virus],
                bbox=dict(facecolor="white", edgecolor=COLORS[virus],
                          boxstyle="round,pad=0.3"))

        for model_name, auroc, aupr in [
            ("Logistic Regression (4 features)", lr_auroc,  lr_aupr),
            ("Random Forest (4 features)",       rf_auroc,  rf_aupr),
            ("Hybrid CNN (sequence + features)", cnn_auroc, cnn_aupr),
        ]:
            rows.append({"Virus":virus, "Model":model_name,
                         "AUROC":round(auroc,4), "AUPR":round(aupr,4)})

    _label_panels(np.array(axes).flatten())
    plt.tight_layout()
    for ext in ("pdf","png"):
        fig.savefig(os.path.join(FIGS,f"fig16_simple_baseline.{ext}"),
                    bbox_inches="tight", dpi=300)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(os.path.join(TABS,"simple_baseline.csv"),index=False)
    print("  → fig16_simple_baseline.[pdf/png] + tables/simple_baseline.csv")


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--virus",         default="both", choices=["HIV","HTLV","both"])
    ap.add_argument("--hiv_ckpt",      default=None)
    ap.add_argument("--htlv_ckpt",     default=None)
    ap.add_argument("--run_inference", action="store_true",
                    help="Re-run inference even if cached scores exist")
    args = ap.parse_args()

    viruses = ["HIV","HTLV"] if args.virus == "both" else [args.virus]

    if args.run_inference:
        for vf in [os.path.join(RES, f"{v}_scores.npy") for v in viruses]:
            if os.path.exists(vf): os.remove(vf)

    ckpt_map = {
        "HIV":  args.hiv_ckpt  or os.path.join(HERE, "models", "HIV_hybrid_best.pt"),
        "HTLV": args.htlv_ckpt or os.path.join(HERE, "models", "HTLV_hybrid_best.pt"),
    }

    print("="*60)
    print("VIS DOWNSTREAM ANALYSIS  (16 analyses)")
    print("="*60)
    print("\nLoading data …")
    data_dict = {v: load_data(v, ckpt_map[v]) for v in viruses}

    analysis1_score_distributions(data_dict)
    analysis2_threshold(data_dict)
    analysis3_chromosomal_bias(data_dict)
    analysis4_feature_importance(data_dict)
    analysis5_saliency(data_dict)
    analysis6_high_confidence(data_dict)
    analysis7_context_heatmap(data_dict)
    analysis8_calibration(data_dict)
    analysis9_error_analysis(data_dict)
    analysis10_kmer_enrichment(data_dict)
    analysis11_feature_interaction(data_dict)
    analysis12_cross_prediction(data_dict)
    analysis13_lorenz_curve(data_dict)
    analysis14_nucleotide_composition(data_dict)
    analysis15_sequence_logo(data_dict)
    analysis16_simple_baseline(data_dict)

    print("\n" + "="*60)
    print("DONE — 16 figures in results/figures/  tables in results/tables/")
    print("="*60)


if __name__ == "__main__":
    main()
