"""
Models for viral integration site prediction.
- CNN: DeepSEA-style hierarchical Conv1D with max pooling
- Transformer: Patch-based transformer encoder
- PositionCNN: Position-aware CNN with center-focused attention
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# CNN Baseline — DeepSEA-inspired architecture
# ---------------------------------------------------------------------------

class CNNBaseline(nn.Module):
    """
    DeepSEA-style CNN for DNA sequence classification.
    Supports variable input lengths (1000bp or 2000bp).
    Input: (batch, 4, seq_len)
    Output: (batch, 1) — logit for binary classification
    """

    def __init__(self, dropout=0.2, **kwargs):
        super().__init__()
        self.conv1 = nn.Conv1d(4, 128, kernel_size=19, padding=9)
        self.bn1 = nn.BatchNorm1d(128)
        self.conv2 = nn.Conv1d(128, 256, kernel_size=11, padding=5)
        self.bn2 = nn.BatchNorm1d(256)
        self.conv3 = nn.Conv1d(256, 256, kernel_size=7, padding=3)
        self.bn3 = nn.BatchNorm1d(256)
        self.conv4 = nn.Conv1d(256, 512, kernel_size=5, padding=2)
        self.bn4 = nn.BatchNorm1d(512)
        self.pool4 = nn.MaxPool1d(4)
        self.pool5 = nn.MaxPool1d(5)
        self.pool_final = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def forward(self, x):
        x = self.dropout(self.pool4(F.relu(self.bn1(self.conv1(x)))))
        x = self.dropout(self.pool4(F.relu(self.bn2(self.conv2(x)))))
        x = self.dropout(self.pool5(F.relu(self.bn3(self.conv3(x)))))
        x = self.dropout(F.relu(self.bn4(self.conv4(x))))
        x = self.pool_final(x).squeeze(-1)  # (B, 512)
        return self.head(x)


# ---------------------------------------------------------------------------
# Transformer Baseline
# ---------------------------------------------------------------------------

class TransformerBaseline(nn.Module):
    """Patch-based Transformer for DNA sequence classification."""

    def __init__(self, seq_len=2000, patch_size=20, embed_dim=256,
                 num_heads=8, num_layers=4, ff_dim=512, dropout=0.1):
        super().__init__()
        self.proj = nn.Conv1d(4, embed_dim, kernel_size=patch_size,
                              stride=patch_size)
        num_patches = seq_len // patch_size
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.pos_embed = nn.Parameter(
            torch.randn(1, num_patches + 1, embed_dim) * 0.02)
        self.pos_drop = nn.Dropout(dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=ff_dim,
            dropout=dropout, activation='gelu', batch_first=True,
            norm_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Sequential(
            nn.Linear(embed_dim, 128), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(128, 1))

    def forward(self, x):
        x = self.proj(x).transpose(1, 2)
        B = x.size(0)
        x = torch.cat([self.cls_token.expand(B, -1, -1), x], dim=1)
        x = self.pos_drop(x + self.pos_embed)
        x = self.encoder(x)
        return self.head(self.norm(x[:, 0]))


# ---------------------------------------------------------------------------
# Position-aware CNN with center-focused attention
# ---------------------------------------------------------------------------

class PositionalEncoding1D(nn.Module):
    """Concatenate distance-from-center features to input channels.
    Adds 2 channels: normalized distance and Gaussian center weight.
    No projection — let downstream conv layers handle the extra channels.
    """

    def __init__(self, seq_len=2000):
        super().__init__()
        center = seq_len / 2.0
        positions = torch.arange(seq_len, dtype=torch.float32)
        dist_from_center = (positions - center).abs() / center  # 0→1
        center_weight = torch.exp(-4.0 * (dist_from_center ** 2))  # Gaussian

        self.register_buffer('dist_feat', dist_from_center.unsqueeze(0).unsqueeze(0))
        self.register_buffer('center_feat', center_weight.unsqueeze(0).unsqueeze(0))

    def forward(self, x):
        """x: (B, 4, L) -> (B, 6, L) with positional channels appended."""
        B = x.size(0)
        dist = self.dist_feat.expand(B, -1, -1)
        center = self.center_feat.expand(B, -1, -1)
        return torch.cat([x, dist, center], dim=1)  # (B, 6, L)


class ChannelAttention(nn.Module):
    """Squeeze-and-excitation style channel attention."""

    def __init__(self, channels, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        """x: (B, C, L) -> (B, C, L)"""
        w = x.mean(dim=-1)  # (B, C)
        w = self.fc(w).unsqueeze(-1)  # (B, C, 1)
        return x * w


class SpatialAttention(nn.Module):
    """Position-wise attention that learns to focus on informative regions."""

    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(channels, 64, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.Conv1d(64, 1, kernel_size=7, padding=3),
        )

    def forward(self, x):
        """x: (B, C, L) -> (B, C, L) with spatial attention applied."""
        attn = torch.sigmoid(self.conv(x))  # (B, 1, L)
        return x * attn, attn


class MultiScaleConvBlock(nn.Module):
    """Parallel convolutions at multiple scales, then concatenate."""

    def __init__(self, in_channels, out_channels, kernels=(3, 7, 15), dropout=0.2):
        super().__init__()
        per_branch = out_channels // len(kernels)
        remainder = out_channels - per_branch * len(kernels)
        self.branches = nn.ModuleList()
        for i, k in enumerate(kernels):
            c = per_branch + (remainder if i == 0 else 0)
            self.branches.append(nn.Sequential(
                nn.Conv1d(in_channels, c, kernel_size=k, padding=k // 2),
                nn.BatchNorm1d(c),
                nn.ReLU(),
            ))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        outs = [branch(x) for branch in self.branches]
        return self.dropout(torch.cat(outs, dim=1))


class PositionCNN(nn.Module):
    """
    Multi-scale CNN for VIS prediction.

    Key ideas:
    1. Multi-scale first layer: parallel convolutions at 5, 11, 19, 31bp
       to capture motifs of different lengths (TF binding sites ~6-20bp)
    2. Wider network (2x filters) for more capacity
    3. Same proven DeepSEA-style pooling hierarchy

    Input: (batch, 4, 2000) — one-hot encoded DNA
    Output: (batch, 1) — logit for binary classification
    """

    def __init__(self, dropout=0.2, **kwargs):
        super().__init__()

        # Multi-scale first layer: different kernel sizes for different motif lengths
        self.conv1a = nn.Conv1d(4, 64, kernel_size=5, padding=2)
        self.conv1b = nn.Conv1d(4, 64, kernel_size=11, padding=5)
        self.conv1c = nn.Conv1d(4, 64, kernel_size=19, padding=9)
        self.conv1d = nn.Conv1d(4, 64, kernel_size=31, padding=15)
        # Concatenated: 256 channels
        self.bn1 = nn.BatchNorm1d(256)

        # Wider deeper backbone
        # 2000 -> pool(4) -> 500
        self.conv2 = nn.Conv1d(256, 384, kernel_size=11, padding=5)
        self.bn2 = nn.BatchNorm1d(384)
        # 500 -> pool(4) -> 125
        self.conv3 = nn.Conv1d(384, 384, kernel_size=7, padding=3)
        self.bn3 = nn.BatchNorm1d(384)
        # 125 -> pool(5) -> 25
        self.conv4 = nn.Conv1d(384, 512, kernel_size=7, padding=3)
        self.bn4 = nn.BatchNorm1d(512)
        # 25 -> pool(5) -> 5
        self.conv5 = nn.Conv1d(512, 512, kernel_size=5, padding=2)
        self.bn5 = nn.BatchNorm1d(512)

        self.pool4 = nn.MaxPool1d(4)
        self.pool5 = nn.MaxPool1d(5)
        self.dropout = nn.Dropout(dropout)

        # Classification head: 512 * 5 = 2560
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 5, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        """x: (batch, 4, 2000)"""
        # Multi-scale motif detection
        x = torch.cat([
            self.conv1a(x), self.conv1b(x),
            self.conv1c(x), self.conv1d(x),
        ], dim=1)                                                       # (B, 256, 2000)
        x = self.dropout(self.pool4(F.relu(self.bn1(x))))               # (B, 256, 500)
        x = self.dropout(self.pool4(F.relu(self.bn2(self.conv2(x)))))   # (B, 384, 125)
        x = self.dropout(self.pool5(F.relu(self.bn3(self.conv3(x)))))   # (B, 384, 25)
        x = self.dropout(self.pool5(F.relu(self.bn4(self.conv4(x)))))   # (B, 512, 5)
        x = F.relu(self.bn5(self.conv5(x)))                             # (B, 512, 5)
        return self.head(x)


# ---------------------------------------------------------------------------
# Dual-branch CNN: center + flanking
# ---------------------------------------------------------------------------

class DualBranchCNN(nn.Module):
    """
    Two-branch CNN for VIS prediction.
    - Center branch: focuses on ±200bp around VIS (integrase target preference)
    - Flanking branch: processes full 2000bp (chromatin context)
    Features are concatenated for final classification.

    Input: (batch, 4, 2000) — one-hot encoded DNA
    Output: (batch, 1) — logit for binary classification
    """

    def __init__(self, dropout=0.2, **kwargs):
        super().__init__()

        # Center branch: extract center 40% of sequence
        # For 2000bp: 800-1200 (400bp). For 1000bp: 300-700 (400bp).
        self.center_frac = 0.2  # ±20% from center

        # Center conv stack
        self.c_conv1 = nn.Conv1d(4, 128, kernel_size=11, padding=5)
        self.c_bn1 = nn.BatchNorm1d(128)
        self.c_conv2 = nn.Conv1d(128, 256, kernel_size=7, padding=3)
        self.c_bn2 = nn.BatchNorm1d(256)
        self.c_conv3 = nn.Conv1d(256, 256, kernel_size=5, padding=2)
        self.c_bn3 = nn.BatchNorm1d(256)

        # Flanking branch: full sequence
        self.f_conv1 = nn.Conv1d(4, 128, kernel_size=19, padding=9)
        self.f_bn1 = nn.BatchNorm1d(128)
        self.f_conv2 = nn.Conv1d(128, 256, kernel_size=11, padding=5)
        self.f_bn2 = nn.BatchNorm1d(256)
        self.f_conv3 = nn.Conv1d(256, 256, kernel_size=7, padding=3)
        self.f_bn3 = nn.BatchNorm1d(256)

        self.pool4 = nn.MaxPool1d(4)
        self.pool_final = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)

        # Fusion: center(256) + flanking(256) = 512
        self.head = nn.Sequential(
            nn.Linear(256 + 256, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def forward(self, x):
        """x: (batch, 4, seq_len) — supports 1000bp or 2000bp"""
        seq_len = x.size(2)
        center = seq_len // 2
        half_win = int(seq_len * self.center_frac)

        # Center branch
        xc = x[:, :, center - half_win:center + half_win]
        xc = self.dropout(self.pool4(F.relu(self.c_bn1(self.c_conv1(xc)))))
        xc = self.dropout(self.pool4(F.relu(self.c_bn2(self.c_conv2(xc)))))
        xc = self.dropout(F.relu(self.c_bn3(self.c_conv3(xc))))
        xc = self.pool_final(xc).squeeze(-1)  # (B, 256)

        # Flanking branch
        xf = self.dropout(self.pool4(F.relu(self.f_bn1(self.f_conv1(x)))))
        xf = self.dropout(self.pool4(F.relu(self.f_bn2(self.f_conv2(xf)))))
        xf = self.dropout(F.relu(self.f_bn3(self.f_conv3(xf))))
        xf = self.pool_final(xf).squeeze(-1)  # (B, 256)

        # Concatenate and classify
        return self.head(torch.cat([xc, xf], dim=1))


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

MODEL_REGISTRY = {
    'cnn': CNNBaseline,
    'transformer': TransformerBaseline,
    'position_cnn': PositionCNN,
    'dual_cnn': DualBranchCNN,
}


def build_model(model_name, **kwargs):
    """Build a model by name with given kwargs."""
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_name}. "
                         f"Available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[model_name](**kwargs)
