"""
Comparison models for reconstruction-based fault detection.

All models share the same I/O contract used by the hybrid Transformer:
    input  x : (batch, seq_len, n_vars)
    output   : reconstruction of the same shape
so they can be trained, thresholded, and evaluated by one common engine.

Variational models (VAE / CNN-VAE / LSTM-VAE) additionally expose
`last_kl` after a forward pass and set `is_vae = True`, so the training
loop can add the KL term (reconstruction MSE + beta * KL).

Models implemented (paper Section 2.4):
    AE, VAE                      classical (variational) auto-encoders
    CNN-AE, CNN-VAE              1-D convolutional (variational) auto-encoders
    LSTM-AE, LSTM-VAE            LSTM encoder-decoder (variational) models
    T-Transformer               vanilla Transformer, cross-time attention only
    V-Transformer               inverted Transformer, cross-variate attention only
The hybrid "Our model" lives in model.py (HybridTransformer).
"""

import torch
import torch.nn as nn

from .model import EncoderLayer, positional_encoding


# --------------------------------------------------------------------------
# Fully-connected auto-encoders (operate on the flattened window)
# --------------------------------------------------------------------------
class AE(nn.Module):
    """Dense auto-encoder over the flattened (seq*vars) window.

    Paper: 6 layers, latent dims 2l, l, l/2 with a mirrored decoder.
    """

    is_vae = False

    def __init__(self, n_vars, seq_len):
        super().__init__()
        self.seq_len, self.n_vars = seq_len, n_vars
        d_in = seq_len * n_vars
        l = seq_len
        self.encoder = nn.Sequential(
            nn.Linear(d_in, 2 * l), nn.Mish(),
            nn.Linear(2 * l, l), nn.Mish(),
            nn.Linear(l, l // 2), nn.Mish(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(l // 2, l), nn.Mish(),
            nn.Linear(l, 2 * l), nn.Mish(),
            nn.Linear(2 * l, d_in),
        )

    def forward(self, x):
        b = x.size(0)
        z = self.encoder(x.reshape(b, -1))
        out = self.decoder(z)
        return out.reshape(b, self.seq_len, self.n_vars)


class VAE(nn.Module):
    """Variational auto-encoder over the flattened window."""

    is_vae = True

    def __init__(self, n_vars, seq_len):
        super().__init__()
        self.seq_len, self.n_vars = seq_len, n_vars
        d_in = seq_len * n_vars
        l = seq_len
        self.latent = l // 2
        self.enc = nn.Sequential(
            nn.Linear(d_in, 2 * l), nn.Mish(),
            nn.Linear(2 * l, l), nn.Mish(),
        )
        self.fc_mu = nn.Linear(l, self.latent)
        self.fc_logvar = nn.Linear(l, self.latent)
        self.dec = nn.Sequential(
            nn.Linear(self.latent, l), nn.Mish(),
            nn.Linear(l, 2 * l), nn.Mish(),
            nn.Linear(2 * l, d_in),
        )
        self.last_kl = None

    def reparam(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std) if self.training else mu

    def forward(self, x):
        b = x.size(0)
        h = self.enc(x.reshape(b, -1))
        mu, logvar = self.fc_mu(h), self.fc_logvar(h)
        z = self.reparam(mu, logvar)
        out = self.dec(z).reshape(b, self.seq_len, self.n_vars)
        self.last_kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        return out


# --------------------------------------------------------------------------
# 1-D convolutional auto-encoders (conv over the time axis, channels = vars)
# --------------------------------------------------------------------------
class CNN_AE(nn.Module):
    is_vae = False

    def __init__(self, n_vars, seq_len, base=32):
        super().__init__()
        self.seq_len, self.n_vars = seq_len, n_vars
        self.encoder = nn.Sequential(
            nn.Conv1d(n_vars, base, 3, stride=2, padding=1), nn.Mish(),
            nn.Conv1d(base, 2 * base, 3, stride=2, padding=1), nn.Mish(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(2 * base, base, 3, stride=2, padding=1,
                               output_padding=1), nn.Mish(),
            nn.ConvTranspose1d(base, n_vars, 3, stride=2, padding=1,
                               output_padding=1),
        )

    def forward(self, x):
        # (b, seq, vars) -> (b, vars, seq)
        z = self.encoder(x.transpose(1, 2))
        out = self.decoder(z)
        out = out[:, :, :self.seq_len]            # crop any length mismatch
        return out.transpose(1, 2)


class CNN_VAE(nn.Module):
    is_vae = True

    def __init__(self, n_vars, seq_len, base=32):
        super().__init__()
        self.seq_len, self.n_vars = seq_len, n_vars
        self.base = base
        self.enc = nn.Sequential(
            nn.Conv1d(n_vars, base, 3, stride=2, padding=1), nn.Mish(),
            nn.Conv1d(base, 2 * base, 3, stride=2, padding=1), nn.Mish(),
        )
        # length after two stride-2 convs
        self.clen = (seq_len + 1) // 2
        self.clen = (self.clen + 1) // 2
        flat = 2 * base * self.clen
        self.latent = seq_len // 2
        self.fc_mu = nn.Linear(flat, self.latent)
        self.fc_logvar = nn.Linear(flat, self.latent)
        self.fc_dec = nn.Linear(self.latent, flat)
        self.dec = nn.Sequential(
            nn.ConvTranspose1d(2 * base, base, 3, stride=2, padding=1,
                               output_padding=1), nn.Mish(),
            nn.ConvTranspose1d(base, n_vars, 3, stride=2, padding=1,
                               output_padding=1),
        )
        self.last_kl = None

    def reparam(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std) if self.training else mu

    def forward(self, x):
        b = x.size(0)
        h = self.enc(x.transpose(1, 2))
        h_flat = h.reshape(b, -1)
        mu, logvar = self.fc_mu(h_flat), self.fc_logvar(h_flat)
        z = self.reparam(mu, logvar)
        d = self.fc_dec(z).reshape(b, 2 * self.base, self.clen)
        out = self.dec(d)[:, :, :self.seq_len]
        self.last_kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        return out.transpose(1, 2)


# --------------------------------------------------------------------------
# LSTM encoder-decoder models
# --------------------------------------------------------------------------
class LSTM_AE(nn.Module):
    """LSTM auto-encoder: encode the sequence to a context vector, then
    decode it back over the full window length."""

    is_vae = False

    def __init__(self, n_vars, seq_len, hidden=64, layers=2):
        super().__init__()
        self.seq_len, self.n_vars, self.hidden = seq_len, n_vars, hidden
        self.encoder = nn.LSTM(n_vars, hidden, layers, batch_first=True)
        self.decoder = nn.LSTM(hidden, hidden, layers, batch_first=True)
        self.out = nn.Linear(hidden, n_vars)

    def forward(self, x):
        _, (h, _) = self.encoder(x)
        ctx = h[-1]                                   # (b, hidden)
        rep = ctx.unsqueeze(1).repeat(1, self.seq_len, 1)
        dec, _ = self.decoder(rep)
        return self.out(dec)


class LSTM_VAE(nn.Module):
    """Variational LSTM encoder-decoder (VAE-LSTM, Lin et al. 2020)."""

    is_vae = True

    def __init__(self, n_vars, seq_len, hidden=64, layers=2):
        super().__init__()
        self.seq_len, self.n_vars, self.hidden = seq_len, n_vars, hidden
        self.latent = hidden
        self.encoder = nn.LSTM(n_vars, hidden, layers, batch_first=True)
        self.fc_mu = nn.Linear(hidden, self.latent)
        self.fc_logvar = nn.Linear(hidden, self.latent)
        self.decoder = nn.LSTM(self.latent, hidden, layers, batch_first=True)
        self.out = nn.Linear(hidden, n_vars)
        self.last_kl = None

    def reparam(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std) if self.training else mu

    def forward(self, x):
        _, (h, _) = self.encoder(x)
        ctx = h[-1]
        mu, logvar = self.fc_mu(ctx), self.fc_logvar(ctx)
        z = self.reparam(mu, logvar)
        rep = z.unsqueeze(1).repeat(1, self.seq_len, 1)
        dec, _ = self.decoder(rep)
        self.last_kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        return self.out(dec)


# --------------------------------------------------------------------------
# Single-attention Transformers (ablations of the hybrid model)
# --------------------------------------------------------------------------
class TTransformer(nn.Module):
    """Vanilla Transformer encoder with cross-TIME attention only
    (paper: T-Transformer). 6 encoder layers over the time axis."""

    is_vae = False

    def __init__(self, n_vars, seq_len, n_heads=4, n_layers=6, dropout=0.1):
        super().__init__()
        d_model = 2 * seq_len
        if d_model % n_heads:
            d_model = (d_model // n_heads + 1) * n_heads
        self.d_model = d_model
        self.embed = nn.Linear(n_vars, d_model)
        self.register_buffer("pos", positional_encoding(seq_len, d_model))
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, 2 * d_model, dropout)
             for _ in range(n_layers)])
        self.proj = nn.Linear(d_model, n_vars)

    def forward(self, x):
        h = self.embed(x) + self.pos.unsqueeze(0)
        for layer in self.layers:
            h = layer(h)
        return self.proj(h)


class VTransformer(nn.Module):
    """Inverted Transformer encoder with cross-VARIATE attention only
    (paper: V-Transformer). Variables are tokens; attention is m x m."""

    is_vae = False

    def __init__(self, n_vars, seq_len, n_heads=4, n_layers=6, dropout=0.1):
        super().__init__()
        d_model = 2 * seq_len
        if d_model % n_heads:
            d_model = (d_model // n_heads + 1) * n_heads
        self.d_model = d_model
        self.embed = nn.Linear(seq_len, d_model)      # embed each variable's series
        self.register_buffer("pos", positional_encoding(n_vars, d_model))
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, 2 * d_model, dropout)
             for _ in range(n_layers)])
        self.proj = nn.Linear(d_model, seq_len)

    def forward(self, x):
        v = x.transpose(1, 2)                          # (b, vars, seq)
        v = self.embed(v) + self.pos.unsqueeze(0)
        for layer in self.layers:
            v = layer(v)
        v = self.proj(v)                               # (b, vars, seq)
        return v.transpose(1, 2)


# --------------------------------------------------------------------------
# Registry: name -> constructor(n_vars, seq_len)
# --------------------------------------------------------------------------
from .model import HybridTransformer

MODELS = {
    "AE": AE,
    "VAE": VAE,
    "CNN-AE": CNN_AE,
    "CNN-VAE": CNN_VAE,
    "LSTM-AE": LSTM_AE,
    "LSTM-VAE": LSTM_VAE,
    "T-Transformer": TTransformer,
    "V-Transformer": VTransformer,
    "HybridTransformer": HybridTransformer,
}
