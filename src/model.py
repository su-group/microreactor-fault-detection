"""
Hybrid Transformer model for reconstruction-based fault detection.

Follows the architecture in:
  Chen et al., "A Transformer-based fault detection method built on
  real-time data from microreactors", Chemical Eng. Science 312 (2025) 121712.

Key design (Section 2.1-2.4):
  - Input is a multivariate time-series window  x in R^{n x m}
    (n = temporal length / window, m = number of variables).
  - Cross-time attention: vanilla self-attention over the time axis
    (attention score is an n x n matrix; relationships across timestamps).
  - Cross-variate attention: the sequence is transposed so variables become
    the major dimension; self-attention then yields an m x m score matrix
    capturing relationships across variables (inverted-Transformer idea,
    Liu et al. 2024 iTransformer).
  - Our model = 3 cross-time layers followed by 3 cross-variate layers,
    latent dim = 2*l, heads = 4, Mish activation.
  - Output is projected back to the original (n x m) shape -> reconstruction.
"""

import math
import torch
import torch.nn as nn


def positional_encoding(length: int, d_model: int) -> torch.Tensor:
    """Standard sinusoidal positional encoding, shape (length, d_model)."""
    pe = torch.zeros(length, d_model)
    pos = torch.arange(0, length, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32)
                    * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(pos * div)
    if d_model % 2 == 0:
        pe[:, 1::2] = torch.cos(pos * div)
    else:
        pe[:, 1::2] = torch.cos(pos * div)[:, :pe[:, 1::2].shape[1]]
    return pe


class EncoderLayer(nn.Module):
    """A single Transformer encoder layer: MHA + FFN, both with residual + norm.

    This is the vanilla building block (Section 2.1). It is reused for both the
    cross-time and cross-variate stages; only the axis over which attention is
    applied differs, which is handled by transposing the input before the
    cross-variate stage (Section 2.2/2.4).
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout,
                                          batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.Mish(),                       # Mish activation (paper, Misra 2019)
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (batch, seq, d_model)
        a, _ = self.attn(x, x, x, need_weights=False)
        x = self.norm1(x + self.dropout(a))           # residual around MHA
        f = self.ffn(x)
        x = self.norm2(x + self.dropout(f))           # residual around FFN
        return x


class HybridTransformer(nn.Module):
    """Hybrid cross-time / cross-variate Transformer auto-encoder.

    Parameters
    ----------
    n_vars : int      number of input variables (m)
    seq_len : int     window length (n / l)
    d_model : int     latent dimension (paper: 2*l)
    n_heads : int     attention heads (paper: 4)
    n_time_layers, n_var_layers : int   (paper: 3 and 3)
    variable_first : bool
        Layer-order ablation switch. False (default, paper) runs the
        cross-time stage first, then cross-variate. True reverses the
        order (cross-variate first, then cross-time) with the same two
        stages and layer counts, to test whether stage order matters.
    """

    def __init__(self, n_vars: int, seq_len: int, d_model: int = None,
                 n_heads: int = 4, n_time_layers: int = 3, n_var_layers: int = 3,
                 dropout: float = 0.1, variable_first: bool = False):
        super().__init__()
        self.variable_first = variable_first
        if d_model is None:
            d_model = 2 * seq_len            # latent dim = 2*l (paper)
        # make d_model divisible by n_heads
        if d_model % n_heads != 0:
            d_model = (d_model // n_heads + 1) * n_heads
        self.n_vars = n_vars
        self.seq_len = seq_len
        self.d_model = d_model

        d_ff = 2 * d_model

        # ---- Cross-time stage ----------------------------------------
        # embed each timestamp's variable-vector (m) -> d_model, add pos enc
        self.time_embed = nn.Linear(n_vars, d_model)
        self.register_buffer("time_pos", positional_encoding(seq_len, d_model))
        self.time_layers = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_time_layers)]
        )
        # project cross-time output back to variable space so it can be transposed
        self.time_proj = nn.Linear(d_model, n_vars)

        # ---- Cross-variate stage -------------------------------------
        # after transpose, each variable is a token; embed its time-series (n) -> d_model
        self.var_embed = nn.Linear(seq_len, d_model)
        self.register_buffer("var_pos", positional_encoding(n_vars, d_model))
        self.var_layers = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_var_layers)]
        )
        # project back to the time dimension -> reconstruction (m x n) -> transpose
        self.var_proj = nn.Linear(d_model, seq_len)

    def forward(self, x):
        # x: (batch, seq_len, n_vars)
        if self.variable_first:
            return self._forward_variable_first(x)
        return self._forward_time_first(x)

    def _forward_time_first(self, x):
        # ---- cross-time attention (relations across timestamps) ----
        h = self.time_embed(x) + self.time_pos.unsqueeze(0)    # (b, seq, d)
        for layer in self.time_layers:
            h = layer(h)
        h = self.time_proj(h)                                  # (b, seq, n_vars)

        # ---- cross-variate attention (relations across variables) ----
        v = h.transpose(1, 2)                                  # (b, n_vars, seq)
        v = self.var_embed(v) + self.var_pos.unsqueeze(0)      # (b, n_vars, d)
        for layer in self.var_layers:
            v = layer(v)
        v = self.var_proj(v)                                   # (b, n_vars, seq)

        recon = v.transpose(1, 2)                              # (b, seq, n_vars)
        return recon

    def _forward_variable_first(self, x):
        # Layer-order ablation: same two stages, reversed. Cross-variate first.
        # x: (batch, seq_len, n_vars)
        v = x.transpose(1, 2)                                  # (b, n_vars, seq)
        v = self.var_embed(v) + self.var_pos.unsqueeze(0)      # (b, n_vars, d)
        for layer in self.var_layers:
            v = layer(v)
        v = self.var_proj(v)                                   # (b, n_vars, seq)

        h = v.transpose(1, 2)                                  # (b, seq, n_vars)
        h = self.time_embed(h) + self.time_pos.unsqueeze(0)    # (b, seq, d)
        for layer in self.time_layers:
            h = layer(h)
        recon = self.time_proj(h)                               # (b, seq, n_vars)
        return recon


class VanillaTransformer(nn.Module):
    """Fully flattened Transformer encoder (ablation baseline, not the paper's
    proposed model). Every (timestamp, variable) scalar is its own token, so
    self-attention is computed over all seq_len*n_vars positions jointly with
    a single, shared positional encoding. Unlike T-Transformer (tokens =
    timestamps, each embedding an m-dim vector) or V-Transformer (tokens =
    variables, each embedding an n-dim series), this model makes no axis
    distinction anywhere: attention scores can relate any timestamp-variable
    pair to any other. Included to test whether the Hybrid Transformer's
    explicit temporal/variable decomposition outperforms an undifferentiated
    attention baseline with a comparable layer count.
    """

    is_vae = False

    def __init__(self, n_vars: int, seq_len: int, d_model: int = None,
                 n_heads: int = 4, n_layers: int = 6, dropout: float = 0.1):
        super().__init__()
        if d_model is None:
            d_model = 2 * seq_len
        if d_model % n_heads != 0:
            d_model = (d_model // n_heads + 1) * n_heads
        self.n_vars = n_vars
        self.seq_len = seq_len
        self.d_model = d_model
        n_tokens = seq_len * n_vars

        d_ff = 2 * d_model
        self.embed = nn.Linear(1, d_model)
        self.register_buffer("pos", positional_encoding(n_tokens, d_model))
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.proj = nn.Linear(d_model, 1)

    def forward(self, x):
        # x: (batch, seq_len, n_vars) -> (batch, seq_len*n_vars, 1) scalar tokens
        b = x.shape[0]
        tokens = x.reshape(b, self.seq_len * self.n_vars, 1)
        h = self.embed(tokens) + self.pos.unsqueeze(0)
        for layer in self.layers:
            h = layer(h)
        out = self.proj(h)                                      # (b, n_tokens, 1)
        return out.reshape(b, self.seq_len, self.n_vars)
