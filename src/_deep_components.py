"""Shared deep-learning building blocks used by the tabular baselines.

These components implement standard recipes from the literature and are reused
across FT-Transformer, SAINT-like, and the legacy CNN-LSTM temporal baseline.
None of them are model-specific to a particular architecture.

Components:
- ``FeatureTokenizer`` (Gorishniy et al. 2021, FT-Transformer): linear
  per-feature tokenization with a learnable [CLS] token prepended.
- ``TransformerBlock``: pre-norm self-attention block with GELU FFN.
- ``BahdanauAttention`` (Bahdanau et al. 2015): additive attention pooling.
- ``TemporalBranch``: Conv1d + BiLSTM + Bahdanau-attention pooling for a
  one-step "sequence" view of tabular features.
- ``FeatureBranch``: FeatureTokenizer + N TransformerBlocks + CLS pooling.
"""
from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureTokenizer(nn.Module):
    """Map a (B, n_features) numeric vector to (B, n_features+1, d_token)."""

    def __init__(self, n_features: int, d_token: int = 64):
        super().__init__()
        self.n_features = n_features
        self.d_token = d_token
        self.weight = nn.Parameter(torch.empty(n_features, d_token))
        self.bias = nn.Parameter(torch.zeros(n_features, d_token))
        self.cls = nn.Parameter(torch.empty(1, d_token))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.cls, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = x.unsqueeze(-1) * self.weight + self.bias
        cls = self.cls.unsqueeze(0).expand(x.size(0), -1, -1)
        return torch.cat([cls, tokens], dim=1)


class TransformerBlock(nn.Module):
    """Pre-norm transformer encoder block (MHA + GELU FFN, residual)."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.3):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.mha = nn.MultiheadAttention(d_model, n_heads,
                                          dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_ff, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        attn_out, _ = self.mha(h, h, h, need_weights=False)
        x = x + self.drop(attn_out)
        h = self.ln2(x)
        x = x + self.drop(self.ffn(h))
        return x


class BahdanauAttention(nn.Module):
    """Additive attention pooling over a sequence of hidden states."""

    def __init__(self, hidden_dim: int, attn_dim: int):
        super().__init__()
        self.W1 = nn.Linear(hidden_dim, attn_dim)
        self.W2 = nn.Linear(hidden_dim, attn_dim)
        self.V = nn.Linear(attn_dim, 1)

    def forward(self, enc_out: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        query = enc_out.mean(dim=1, keepdim=True)
        score = self.V(torch.tanh(self.W1(enc_out) + self.W2(query)))
        attn = F.softmax(score, dim=1)
        ctx = torch.sum(attn * enc_out, dim=1)
        return ctx, attn.squeeze(-1)


class TemporalBranch(nn.Module):
    """Conv1d -> Conv1d -> BiLSTM stack -> Bahdanau pooling."""

    def __init__(self, n_features: int, cnn_filters: int = 128,
                 lstm_units: int = 128, attn_units: int = 64,
                 dropout: float = 0.3):
        super().__init__()
        self.proj = nn.Linear(n_features, n_features)
        self.conv1 = nn.Conv1d(1, cnn_filters, kernel_size=1)
        self.bn1 = nn.BatchNorm1d(cnn_filters)
        self.conv2 = nn.Conv1d(cnn_filters, cnn_filters, kernel_size=2)
        self.bn2 = nn.BatchNorm1d(cnn_filters)
        self.drop = nn.Dropout(dropout)
        self.lstm1 = nn.LSTM(cnn_filters, lstm_units, batch_first=True)
        self.lstm2 = nn.LSTM(lstm_units, lstm_units, batch_first=True)
        self.attn = BahdanauAttention(lstm_units, attn_dim=attn_units)
        self.out_dim = lstm_units

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = F.relu(self.proj(x))
        h = h.unsqueeze(1)
        h = F.relu(self.bn1(self.conv1(h)))
        h = F.relu(self.bn2(self.conv2(h)))
        h = self.drop(h)
        h = h.transpose(1, 2)
        h, _ = self.lstm1(h)
        h, _ = self.lstm2(h)
        ctx, attn = self.attn(h)
        return ctx, attn


class FeatureBranch(nn.Module):
    """FT-Transformer-style branch: tokenize -> N transformer blocks -> CLS pool."""

    def __init__(self, n_features: int, d_token: int = 64,
                 n_heads: int = 4, n_blocks: int = 3,
                 d_ff_mult: int = 2, dropout: float = 0.3):
        super().__init__()
        self.tokenizer = FeatureTokenizer(n_features, d_token=d_token)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_token, n_heads, d_token * d_ff_mult, dropout)
            for _ in range(n_blocks)
        ])
        self.ln = nn.LayerNorm(d_token)
        self.out_dim = d_token

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tokenizer(x)
        for block in self.blocks:
            h = block(h)
        h = self.ln(h)
        return h[:, 0]
