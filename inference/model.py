"""
VIS NT+Enhanced Model — architecture definition.
Wraps NT backbone + center branch + features into the same
model(x_seq, x_feat) interface as the original HybridVISModel.

Internally tokenizes the one-hot sequence for the NT backbone
and passes raw one-hot to the center branch.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForMaskedLM


NT_MODEL_NAME = "InstaDeepAI/nucleotide-transformer-v2-50m-multi-species"
NUCS = ['A', 'C', 'G', 'T']


class MultiResCenterBranch(nn.Module):
    def __init__(self, embed_dim=96, dropout=0.3):
        super().__init__()
        self.tight_conv = nn.Sequential(
            nn.Conv1d(4, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64), nn.GELU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.med_conv = nn.Sequential(
            nn.Conv1d(4, 64, kernel_size=11, padding=5),
            nn.BatchNorm1d(64), nn.GELU(), nn.MaxPool1d(4),
            nn.Conv1d(64, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64), nn.GELU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.proj = nn.Sequential(
            nn.Linear(128, embed_dim), nn.GELU(), nn.Dropout(dropout))

    def forward(self, x):
        L = x.size(2); center = L // 2
        t = self.tight_conv(x[:, :, center-50:center+50])
        m = self.med_conv(x[:, :, center-200:center+200])
        return self.proj(torch.cat([t, m], dim=1))


class EnhancedNTModel(nn.Module):
    """NT backbone + center branch + features. Matches trained checkpoint keys."""

    def __init__(self, nt_encoder, nt_hidden=512, n_features=4, dropout=0.3):
        super().__init__()
        self.nt_encoder = nt_encoder
        self.nt_proj = nn.Linear(nt_hidden, 256)
        self.center_branch = MultiResCenterBranch(embed_dim=96, dropout=dropout)

        self.use_features = n_features > 0
        feat_dim = 0
        if self.use_features:
            self.feat_encoder = nn.Sequential(
                nn.Linear(n_features, 64), nn.BatchNorm1d(64), nn.GELU(),
                nn.Linear(64, 32), nn.BatchNorm1d(32), nn.GELU())
            feat_dim = 32

        fusion_dim = 256 + 96 + feat_dim
        self.head = nn.Sequential(
            nn.Linear(fusion_dim, 192), nn.BatchNorm1d(192), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(192, 64), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(64, 1))
        self.con_proj = nn.Sequential(
            nn.Linear(fusion_dim, 128), nn.GELU(), nn.Linear(128, 64))

    def encode(self, input_ids, attention_mask, one_hot, features=None):
        nt_out = self.nt_encoder(input_ids=input_ids, attention_mask=attention_mask)
        h = nt_out.last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        nt_emb = self.nt_proj((h * mask).sum(1) / mask.sum(1).clamp(min=1))
        center_emb = self.center_branch(one_hot)
        parts = [nt_emb, center_emb]
        if self.use_features and features is not None:
            parts.append(self.feat_encoder(features))
        return torch.cat(parts, dim=1)

    def forward_nt(self, input_ids, attention_mask, one_hot, features=None):
        return self.head(self.encode(input_ids, attention_mask, one_hot, features)).squeeze(-1)


class HybridVISModel(nn.Module):
    """
    Wrapper providing model(x_seq, x_feat) interface.
    Internally tokenizes one-hot sequences for the NT backbone.
    """

    def __init__(self, inner_model, tokenizer, max_length=512, device="cpu"):
        super().__init__()
        self.inner = inner_model
        self.tokenizer = tokenizer
        self.max_length = max_length
        self._device = device

    def _onehot_to_seqs(self, x_seq):
        x_np = x_seq.cpu().numpy()
        B, _, L = x_np.shape
        seqs = []
        for b in range(B):
            chars = []
            for i in range(L):
                idx = np.argmax(x_np[b, :, i])
                chars.append(NUCS[idx] if x_np[b, idx, i] > 0 else 'N')
            seqs.append(''.join(chars))
        return seqs

    def _tokenize_batch(self, seqs):
        tok = self.tokenizer(
            seqs, return_tensors='pt', padding='max_length',
            truncation=True, max_length=self.max_length)
        return tok['input_ids'].to(self._device), tok['attention_mask'].to(self._device)

    def forward(self, x_seq, x_feat=None):
        """Standard interface compatible with run_inference.py and run_downstream.py."""
        seqs = self._onehot_to_seqs(x_seq)
        input_ids, attention_mask = self._tokenize_batch(seqs)
        x_seq = x_seq.to(self._device)
        if x_feat is not None:
            x_feat = x_feat.to(self._device)
        return self.inner.forward_nt(input_ids, attention_mask, x_seq, x_feat)


def load_model(checkpoint_path: str, device: str = "cpu") -> tuple:
    """
    Load NT+Enhanced model. Downloads NT backbone from HuggingFace on first use.
    Returns: (model, scaler, n_feat)
    """
    print(f"  Loading NT backbone ({NT_MODEL_NAME})...")
    tokenizer = AutoTokenizer.from_pretrained(NT_MODEL_NAME, trust_remote_code=True)
    mlm = AutoModelForMaskedLM.from_pretrained(NT_MODEL_NAME, trust_remote_code=True)
    nt_encoder = mlm.esm if hasattr(mlm, 'esm') else mlm.base_model
    nt_hidden = mlm.config.hidden_size
    del mlm

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if "model" in ckpt:
        n_feat = ckpt["n_feat"]
        sd = ckpt["model"]
    elif "model_state_dict" in ckpt:
        sd = ckpt["model_state_dict"]
        n_feat = 0
        for k in sd:
            if 'feat_encoder.0.weight' in k:
                n_feat = sd[k].shape[1]
                break
    else:
        raise ValueError(f"Unknown checkpoint format: {list(ckpt.keys())}")

    inner = EnhancedNTModel(nt_encoder, nt_hidden, n_features=n_feat)
    inner.load_state_dict(sd)
    inner.to(device)
    inner.eval()

    model = HybridVISModel(inner, tokenizer, device=device)
    model.eval()

    scaler = None
    if ckpt.get("scaler_mean") is not None:
        scaler = {"mean": ckpt["scaler_mean"].to(device),
                  "std": ckpt["scaler_std"].clamp(min=1e-6).to(device)}

    return model, scaler, n_feat
