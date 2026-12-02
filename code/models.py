"""
Model architectures - DeepMLP and TCN + Attention with FedProx loss wrapper.

Supports two backbones:
  1. DeepMLP  - improved paper NN (deeper, dropout, AdamW)
  2. TCN      - Temporal Conv Net + attention (superior for time-series)
Both output N_CLASSES logits for classification.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm
import config

# Improved MLP (direct upgrade of the base paper model)
class DeepMLP (nn.Module):
    """
    Deeper, regularised MLP over mean-pooled window features.
    Replaces the paper's 2-layer sigmoid binary NN with a 3-layer
    ReLU network + dropout + weight decay for N_CLASSES softmax output.
    """
    def __init__ (self, input_dim: int,
                 hidden_dims = None,
                 n_classes: int = config.N_CLASSES,
                 dropout: float = config.DROPOUT):
        super ().__init__ ()
        if hidden_dims is None:
            hidden_dims = config.HIDDEN_DIMS

        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers +=  [
                nn.Linear (prev, h),
                nn.BatchNorm1d (h),
                nn.ReLU (),
                nn.Dropout (dropout),
            ]
            prev = h
        layers.append (nn.Linear (prev, n_classes))
        self.net = nn.Sequential (*layers)

    def forward (self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F) → mean-pool → (B, F)
        if x.dim () ==  3:
            x = x.mean (dim = 1)
        return self.net (x)

# TCN building block
class CausalConvBlock (nn.Module):
    def __init__ (self, in_ch: int, out_ch: int,
                 kernel: int, dilation: int, dropout: float):
        super ().__init__ ()
        pad = (kernel - 1) * dilation
        self.conv1 = weight_norm (
            nn.Conv1d (in_ch, out_ch, kernel, dilation = dilation, padding = pad))
        self.conv2 = weight_norm (
            nn.Conv1d (out_ch, out_ch, kernel, dilation = dilation, padding = pad))
        self.bn1   = nn.BatchNorm1d (out_ch)
        self.bn2   = nn.BatchNorm1d (out_ch)
        self.drop  = nn.Dropout (dropout)
        self.chomp = lambda t, p: t [:, :, :-p] if p > 0 else t
        self._pad  = pad
        self.res   = (nn.Conv1d (in_ch, out_ch, 1)
                      if in_ch !=  out_ch else nn.Identity ())

    def forward (self, x):
        out = self.conv1 (x)
        out = self.chomp (out, self._pad)
        out = F.relu (self.bn1 (out))
        out = self.drop (out)
        out = self.conv2 (out)
        out = self.chomp (out, self._pad)
        out = F.relu (self.bn2 (out))
        out = self.drop (out)
        return F.relu (out + self.res (x))

class TemporalAttention (nn.Module):
    def __init__ (self, channels: int):
        super ().__init__ ()
        self.attn = nn.Linear (channels, 1)

    def forward (self, x):
        # x: (B, C, T) → (B, T, C) → scores (B, T, 1)
        xt = x.permute (0, 2, 1)
        scores = torch.softmax (self.attn (xt), dim = 1)   # (B, T, 1)
        out = (xt * scores).sum (dim = 1)                 # (B, C)
        return out

class TCNClassifier (nn.Module):
    """
    Temporal Convolutional Network with self-attention.
    Captures temporal dynamics of UAV sensor streams for attack detection.
    """
    def __init__ (self, input_dim: int,
                 n_classes: int = config.N_CLASSES,
                 channels = None,
                 kernel_size: int = config.TCN_KERNEL_SIZE,
                 dilations = None,
                 dropout: float = config.DROPOUT):
        super ().__init__ ()
        if channels is None:
            channels = config.TCN_CHANNELS
        if dilations is None:
            dilations = config.TCN_DILATIONS

        # Input projection
        self.proj = nn.Linear (input_dim, channels [0])

        # TCN stack
        blocks = []
        ch_in = channels [0]
        for i, d in enumerate (dilations):
            ch_out = channels [min (i, len (channels)-1)]
            blocks.append (CausalConvBlock (ch_in, ch_out, kernel_size, d, dropout))
            ch_in = ch_out
        self.tcn = nn.Sequential (*blocks)

        self.attn = TemporalAttention (ch_in)

        # Classifier head
        self.head = nn.Sequential (
            nn.Linear (ch_in * 2, 128),
            nn.BatchNorm1d (128),
            nn.ReLU (),
            nn.Dropout (dropout),
            nn.Linear (128, n_classes),
        )
        self._ch_out = ch_in

    def forward (self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        B, T, F = x.shape
        xp = self.proj (x)          # (B, T, C)
        xp = xp.permute (0, 2, 1)  # (B, C, T)
        xp = self.tcn (xp)          # (B, C', T)
        attn_out = self.attn (xp)   # (B, C')
        pool_out = xp.mean (dim = 2)  # (B, C')
        combined = torch.cat ([attn_out, pool_out], dim = 1)  # (B, 2C')
        return self.head (combined)

# Factory
def build_model (input_dim: int, use_tcn: bool = config.USE_TCN) -> nn.Module:
    if use_tcn:
        return TCNClassifier (input_dim)
    return DeepMLP (input_dim)

# FedProx proximal loss wrapper
class FedProxLoss (nn.Module):
    """
    Adds FedProx proximal regularisation term to standard CE loss.
    L_fedprox = CE (logits, y) + (mu/2) * ||w - w_global||^2
    This reduces client drift caused by heterogeneous data distributions,
    directly improving VTOL accuracy over vanilla FedAvg.
    """
    def __init__ (self, mu: float = config.FEDPROX_MU):
        super ().__init__ ()
        self.mu = mu
        self.ce = nn.CrossEntropyLoss ()

    def forward (self, logits: torch.Tensor, targets: torch.Tensor,
                local_params, global_params) -> torch.Tensor:
        ce_loss = self.ce (logits, targets)
        prox    = sum ((lp - gp).norm (2) ** 2
                      for lp, gp in zip (local_params, global_params))
        return ce_loss + (self.mu / 2.0) * prox