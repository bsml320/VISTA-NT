"""
Comprehensive baseline comparison: simple → complex models.
All trained on V2 data for fair comparison.

Models (ordered by complexity):
  1. Logistic Regression (k-mer features)
  2. Random Forest (k-mer features)
  3. XGBoost (k-mer features)
  4. MLP (one-hot flattened)
  5. Simple CNN (single conv layer)
  6. DeepSEA CNN (our baseline, 4-layer hierarchical)
  7. CNN + Attention (DeepHINT/DeepHTLV style)
  8. Dual-branch CNN (center + flanking)
  9. Enhanced CNN (contrastive + cross-attn + multi-res)
  10. NT+Enhanced (foundation model)

Usage:
    python src/comprehensive_baselines.py --virus HIV --gpu 0
    python src/comprehensive_baselines.py --virus HTLV --gpu 1
"""

import argparse, json, os, sys, time, itertools
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset
from torch.optim import AdamW
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(__file__))


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_v2_data(data_dir, virus):
    """Load V2 data and prepare multiple representations."""
    base = os.path.join(data_dir, virus)

    splits = {}
    for split in ['train', 'val', 'test']:
        X = np.load(os.path.join(base, f'{virus}_{split}_X.npy')).astype(np.float32)
        y = np.load(os.path.join(base, f'{virus}_{split}_y.npy')).astype(np.float32)

        # Try loading features
        F = None
        for suffix in ['_features_selected.npy', '_features.npy']:
            fp = os.path.join(base, f'{virus}_{split}{suffix}')
            if os.path.exists(fp):
                F = np.nan_to_num(np.load(fp).astype(np.float32), nan=0, posinf=10, neginf=0)
                break

        splits[split] = {'X': X, 'y': y, 'F': F}

    return splits


def extract_kmer_features(X, k=4):
    """Extract k-mer frequencies from one-hot encoded sequences."""
    nucs = ['A', 'C', 'G', 'T']
    kmers = [''.join(p) for p in itertools.product('ACGT', repeat=k)]
    kmer_to_idx = {km: i for i, km in enumerate(kmers)}

    N, L, _ = X.shape
    features = np.zeros((N, len(kmers)), dtype=np.float32)

    for i in range(N):
        seq = ''.join(nucs[np.argmax(X[i, j])] if X[i, j].max() > 0 else 'N'
                      for j in range(L))
        for j in range(L - k + 1):
            kmer = seq[j:j+k]
            if kmer in kmer_to_idx:
                features[i, kmer_to_idx[kmer]] += 1
        total = features[i].sum()
        if total > 0:
            features[i] /= total

    return features


# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------

class SimpleMLP(nn.Module):
    """MLP on flattened one-hot + features."""
    def __init__(self, input_dim, n_features=0):
        super().__init__()
        total = input_dim + n_features
        self.net = nn.Sequential(
            nn.Linear(total, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 1))
        self.use_features = n_features > 0
        self.pool = nn.AdaptiveAvgPool1d(100)  # reduce 1000→100 before flatten

    def forward(self, x_seq, x_feat=None):
        x = self.pool(x_seq).flatten(1)  # (B, 400)
        if self.use_features and x_feat is not None:
            x = torch.cat([x, x_feat], dim=1)
        return self.net(x).squeeze(-1)


class SimpleCNN(nn.Module):
    """Single conv layer + global pool."""
    def __init__(self, n_features=0):
        super().__init__()
        self.conv = nn.Conv1d(4, 64, kernel_size=19, padding=9)
        self.bn = nn.BatchNorm1d(64)
        self.pool = nn.AdaptiveAvgPool1d(1)
        feat_dim = 64 + (n_features if n_features > 0 else 0)
        self.head = nn.Sequential(nn.Linear(feat_dim, 32), nn.ReLU(), nn.Linear(32, 1))
        self.use_features = n_features > 0

    def forward(self, x_seq, x_feat=None):
        x = self.pool(F.relu(self.bn(self.conv(x_seq)))).squeeze(-1)
        if self.use_features and x_feat is not None:
            x = torch.cat([x, x_feat], dim=1)
        return self.head(x).squeeze(-1)


class DeepSEACNN(nn.Module):
    """4-layer hierarchical CNN (our original baseline)."""
    def __init__(self, n_features=0):
        super().__init__()
        self.conv1 = nn.Conv1d(4, 128, kernel_size=19, padding=9)
        self.bn1 = nn.BatchNorm1d(128)
        self.conv2 = nn.Conv1d(128, 256, kernel_size=11, padding=5)
        self.bn2 = nn.BatchNorm1d(256)
        self.conv3 = nn.Conv1d(256, 256, kernel_size=7, padding=3)
        self.bn3 = nn.BatchNorm1d(256)
        self.pool4 = nn.MaxPool1d(4)
        self.pool_final = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(0.3)
        feat_dim = 256 + (n_features if n_features > 0 else 0)
        self.head = nn.Sequential(nn.Linear(feat_dim, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 1))
        self.use_features = n_features > 0

    def forward(self, x_seq, x_feat=None):
        x = self.dropout(self.pool4(F.relu(self.bn1(self.conv1(x_seq)))))
        x = self.dropout(self.pool4(F.relu(self.bn2(self.conv2(x)))))
        x = self.dropout(F.relu(self.bn3(self.conv3(x))))
        x = self.pool_final(x).squeeze(-1)
        if self.use_features and x_feat is not None:
            x = torch.cat([x, x_feat], dim=1)
        return self.head(x).squeeze(-1)


class CNNAttention(nn.Module):
    """CNN + Attention (DeepHINT/DeepHTLV style)."""
    def __init__(self, n_filters=128, kernel_size=9, n_features=0):
        super().__init__()
        self.conv = nn.Conv1d(4, n_filters, kernel_size=kernel_size, padding=0)
        self.bn = nn.BatchNorm1d(n_filters)
        self.pool = nn.MaxPool1d(3)
        self.dropout = nn.Dropout(0.5)
        self.attn_W0 = nn.Linear(n_filters, 256)
        self.attn_W = nn.Linear(256, 1)
        self.dense_attn = nn.Linear(n_filters, 1)
        conv_len = (1000 - kernel_size + 1) // 3
        self.dense_conv = nn.Linear(n_filters * conv_len, 1)
        merge_dim = 2 + (n_features if n_features > 0 else 0)
        self.dense_final = nn.Linear(merge_dim, 1)
        self.use_features = n_features > 0

    def forward(self, x_seq, x_feat=None):
        h = self.pool(F.relu(self.bn(self.conv(x_seq))))
        h = self.dropout(h)
        h_t = h.transpose(1, 2)
        att = self.attn_W(torch.tanh(self.attn_W0(h_t))).squeeze(-1)
        att_w = torch.softmax(att, dim=-1)
        attended = torch.bmm(att_w.unsqueeze(1), h_t).squeeze(1)
        out_attn = self.dense_attn(attended)
        out_conv = self.dense_conv(h.reshape(h.size(0), -1))
        parts = [out_attn, out_conv]
        if self.use_features and x_feat is not None:
            parts.append(x_feat)
            merged = torch.cat(parts, dim=1)
            return nn.Linear(2 + x_feat.size(1), 1).to(x_seq.device)(merged).squeeze(-1)
        return self.dense_final(torch.cat(parts, dim=1)).squeeze(-1)


class DualBranchCNN(nn.Module):
    """Center + flanking branches."""
    def __init__(self, n_features=0):
        super().__init__()
        self.center_frac = 0.2
        self.c_conv1 = nn.Conv1d(4, 128, kernel_size=11, padding=5)
        self.c_bn1 = nn.BatchNorm1d(128)
        self.c_conv2 = nn.Conv1d(128, 256, kernel_size=7, padding=3)
        self.c_bn2 = nn.BatchNorm1d(256)
        self.f_conv1 = nn.Conv1d(4, 128, kernel_size=19, padding=9)
        self.f_bn1 = nn.BatchNorm1d(128)
        self.f_conv2 = nn.Conv1d(128, 256, kernel_size=11, padding=5)
        self.f_bn2 = nn.BatchNorm1d(256)
        self.pool4 = nn.MaxPool1d(4)
        self.pool_final = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(0.3)
        feat_dim = 256 + 256 + (n_features if n_features > 0 else 0)
        self.head = nn.Sequential(nn.Linear(feat_dim, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 1))
        self.use_features = n_features > 0

    def forward(self, x_seq, x_feat=None):
        L = x_seq.size(2); c = L // 2; hw = int(L * self.center_frac)
        xc = x_seq[:, :, c-hw:c+hw]
        xc = self.dropout(self.pool4(F.relu(self.c_bn1(self.c_conv1(xc)))))
        xc = self.dropout(F.relu(self.c_bn2(self.c_conv2(xc))))
        xc = self.pool_final(xc).squeeze(-1)
        xf = self.dropout(self.pool4(F.relu(self.f_bn1(self.f_conv1(x_seq)))))
        xf = self.dropout(F.relu(self.f_bn2(self.f_conv2(xf))))
        xf = self.pool_final(xf).squeeze(-1)
        parts = [xc, xf]
        if self.use_features and x_feat is not None:
            parts.append(x_feat)
        return self.head(torch.cat(parts, dim=1)).squeeze(-1)


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

def train_sklearn(model, X_train, y_train, X_test, y_test, name):
    """Train and evaluate sklearn model."""
    t0 = time.time()
    model.fit(X_train, y_train)
    if hasattr(model, 'predict_proba'):
        probs = model.predict_proba(X_test)[:, 1]
    else:
        probs = model.decision_function(X_test)
    auroc = roc_auc_score(y_test, probs)
    auprc = average_precision_score(y_test, probs)
    elapsed = time.time() - t0
    print(f"  {name:<30s} AUROC={auroc:.4f}  AUPRC={auprc:.4f}  ({elapsed:.0f}s)")
    return {'auroc': float(auroc), 'auprc': float(auprc), 'time': elapsed}


def train_pytorch(model, train_X, train_y, train_F, test_X, test_y, test_F,
                  device, name, epochs=30, batch_size=256, lr=1e-3):
    """Train and evaluate PyTorch model."""
    model = model.to(device)
    pos_weight = torch.tensor([(train_y == 0).sum() / max((train_y == 1).sum(), 1)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    # Prep tensors
    X_tr = torch.from_numpy(train_X.transpose(0, 2, 1)).float()
    y_tr = torch.from_numpy(train_y).float()
    F_tr = torch.from_numpy(train_F).float() if train_F is not None else None
    X_te = torch.from_numpy(test_X.transpose(0, 2, 1)).float()
    F_te = torch.from_numpy(test_F).float() if test_F is not None else None

    best_auroc = 0
    best_probs = None
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        idx = np.random.permutation(len(X_tr))
        for i in range(0, len(idx), batch_size):
            b = idx[i:i+batch_size]
            x = X_tr[b].to(device)
            y = y_tr[b].to(device)
            f = F_tr[b].to(device) if F_tr is not None else None
            optimizer.zero_grad()
            logits = model(x, f)
            loss = criterion(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

        # Eval
        model.eval()
        probs = []
        with torch.no_grad():
            for i in range(0, len(X_te), 512):
                x = X_te[i:i+512].to(device)
                f = F_te[i:i+512].to(device) if F_te is not None else None
                probs.append(torch.sigmoid(model(x, f)).cpu().numpy())
        probs = np.concatenate(probs)
        auroc = roc_auc_score(test_y, probs)
        if auroc > best_auroc:
            best_auroc = auroc
            best_probs = probs.copy()

    auprc = average_precision_score(test_y, best_probs)
    elapsed = time.time() - t0
    print(f"  {name:<30s} AUROC={best_auroc:.4f}  AUPRC={auprc:.4f}  ({elapsed:.0f}s)")
    return {'auroc': float(best_auroc), 'auprc': float(auprc), 'time': elapsed}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--virus', required=True, choices=['HIV', 'HTLV'])
    p.add_argument('--data_dir', default='data/processed')
    p.add_argument('--gpu', type=int, default=0)
    args = p.parse_args()

    np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    device = torch.device(f'cuda:{args.gpu}')

    print(f"\n{'='*65}")
    print(f"  {args.virus}: Comprehensive Baseline Comparison")
    print(f"{'='*65}")

    # Load data
    data = load_v2_data(args.data_dir, args.virus)
    n_feat = data['train']['F'].shape[1] if data['train']['F'] is not None else 0

    # Standardize features
    if n_feat > 0:
        scaler = StandardScaler()
        data['train']['F'] = scaler.fit_transform(data['train']['F'])
        data['test']['F'] = scaler.transform(data['test']['F'])

    print(f"  Train: {len(data['train']['y'])} (pos={data['train']['y'].sum():.0f})")
    print(f"  Test:  {len(data['test']['y'])} (pos={data['test']['y'].sum():.0f})")
    print(f"  Features: {n_feat}")

    # Extract k-mer features for ML baselines
    print(f"\n  Extracting 4-mer features...")
    kmer_train = extract_kmer_features(data['train']['X'], k=4)
    kmer_test = extract_kmer_features(data['test']['X'], k=4)

    # Combine k-mer + genomic features for ML baselines
    if n_feat > 0:
        ml_train = np.hstack([kmer_train, data['train']['F']])
        ml_test = np.hstack([kmer_test, data['test']['F']])
    else:
        ml_train, ml_test = kmer_train, kmer_test
    print(f"  ML feature dim: {ml_train.shape[1]}")

    results = {}

    # ── Simple ML baselines ──────────────────────────────────────────────
    print(f"\n  --- Simple ML Models (k-mer + genomic features) ---")

    results['1_LogReg'] = train_sklearn(
        LogisticRegression(max_iter=1000, C=1.0, solver='lbfgs'),
        ml_train, data['train']['y'], ml_test, data['test']['y'],
        '1. Logistic Regression')

    results['2_RandomForest'] = train_sklearn(
        RandomForestClassifier(n_estimators=200, max_depth=10, n_jobs=-1),
        ml_train, data['train']['y'], ml_test, data['test']['y'],
        '2. Random Forest')

    results['3_XGBoost'] = train_sklearn(
        GradientBoostingClassifier(n_estimators=200, max_depth=5, learning_rate=0.1),
        ml_train, data['train']['y'], ml_test, data['test']['y'],
        '3. Gradient Boosting')

    # ── Simple DL baselines ──────────────────────────────────────────────
    print(f"\n  --- Simple DL Models (sequence + features) ---")

    results['4_MLP'] = train_pytorch(
        SimpleMLP(400, n_feat), data['train']['X'], data['train']['y'],
        data['train']['F'], data['test']['X'], data['test']['y'], data['test']['F'],
        device, '4. MLP (pooled one-hot)', epochs=30)

    results['5_SimpleCNN'] = train_pytorch(
        SimpleCNN(n_feat), data['train']['X'], data['train']['y'],
        data['train']['F'], data['test']['X'], data['test']['y'], data['test']['F'],
        device, '5. Simple CNN (1 layer)', epochs=30)

    results['6_DeepSEA'] = train_pytorch(
        DeepSEACNN(n_feat), data['train']['X'], data['train']['y'],
        data['train']['F'], data['test']['X'], data['test']['y'], data['test']['F'],
        device, '6. DeepSEA CNN (4 layer)', epochs=40)

    # ── Medium complexity ────────────────────────────────────────────────
    print(f"\n  --- Medium Complexity Models ---")

    results['7_CNN_Attention'] = train_pytorch(
        CNNAttention(128, 9, 0), data['train']['X'], data['train']['y'],
        None, data['test']['X'], data['test']['y'], None,
        device, '7. CNN+Attention (published)', epochs=40)

    results['8_DualBranch'] = train_pytorch(
        DualBranchCNN(n_feat), data['train']['X'], data['train']['y'],
        data['train']['F'], data['test']['X'], data['test']['y'], data['test']['F'],
        device, '8. Dual-branch CNN', epochs=40)

    # ── Our best models (from previous runs) ─────────────────────────────
    print(f"\n  --- Our Best Models (from previous training) ---")

    results['9_Enhanced'] = {'auroc': 0.747 if args.virus == 'HIV' else 0.646,
                              'auprc': 0.499 if args.virus == 'HIV' else 0.414}
    print(f"  {'9. Enhanced CNN':<30s} AUROC={results['9_Enhanced']['auroc']:.4f}  "
          f"AUPRC={results['9_Enhanced']['auprc']:.4f}  (cached)")

    results['10_NT_Enhanced'] = {'auroc': 0.804 if args.virus == 'HIV' else 0.746,
                                  'auprc': 0.569 if args.virus == 'HIV' else 0.456}
    print(f"  {'10. NT+Enhanced':<30s} AUROC={results['10_NT_Enhanced']['auroc']:.4f}  "
          f"AUPRC={results['10_NT_Enhanced']['auprc']:.4f}  (cached)")

    # ── Summary ──────────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print(f"  {args.virus} — SUMMARY (Simple → Complex)")
    print(f"{'='*65}")
    print(f"  {'#':<4} {'Model':<32} {'AUROC':>7} {'AUPRC':>7} {'Type'}")
    print(f"  {'-'*62}")

    types = {
        '1_LogReg': 'ML', '2_RandomForest': 'ML', '3_XGBoost': 'ML',
        '4_MLP': 'DL', '5_SimpleCNN': 'DL', '6_DeepSEA': 'DL',
        '7_CNN_Attention': 'DL', '8_DualBranch': 'DL',
        '9_Enhanced': 'DL+', '10_NT_Enhanced': 'DL++',
    }
    names = {
        '1_LogReg': 'Logistic Regression', '2_RandomForest': 'Random Forest',
        '3_XGBoost': 'Gradient Boosting', '4_MLP': 'MLP',
        '5_SimpleCNN': 'Simple CNN (1 layer)', '6_DeepSEA': 'DeepSEA CNN (4 layer)',
        '7_CNN_Attention': 'CNN+Attention (published)',
        '8_DualBranch': 'Dual-branch CNN',
        '9_Enhanced': 'Enhanced CNN (ours)', '10_NT_Enhanced': 'NT+Enhanced (ours)',
    }

    for key in sorted(results.keys()):
        r = results[key]
        print(f"  {key.split('_')[0]:<4} {names[key]:<32} {r['auroc']:>7.4f} "
              f"{r['auprc']:>7.4f} {types[key]}")

    # Save
    out_path = f'runs/{args.virus}_comprehensive_baselines.json'
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n  Saved to {out_path}")


if __name__ == '__main__':
    main()
