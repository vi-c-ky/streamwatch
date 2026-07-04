"""Anomaly Transformer (Xu et al., ICLR 2022).

Key idea: normal points form strong local attention associations; anomalous
points disrupt this pattern, creating a measurable "association discrepancy"
between the learned Gaussian prior and the actual series attention weights.
"""

from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from streamwatch.detectors.statistical import AnomalyScore


class _GaussianPriorAttention(nn.Module):
    """Learnable Gaussian kernel prior over positions."""

    def __init__(self, window_size: int) -> None:
        super().__init__()
        self.window_size = window_size
        # Learnable log-sigma; initialised so sigma ~ window_size/4
        self.log_sigma = nn.Parameter(torch.tensor(math.log(window_size / 4.0)))

    def forward(self, seq_len: int, device: torch.device) -> torch.Tensor:
        sigma = self.log_sigma.exp()
        positions = torch.arange(seq_len, device=device, dtype=torch.float32)
        dist = (positions.unsqueeze(0) - positions.unsqueeze(1)) ** 2
        prior = torch.exp(-dist / (2.0 * sigma ** 2))
        # Row-normalise to get valid attention weights
        return prior / (prior.sum(dim=-1, keepdim=True) + 1e-8)


class _MultiHeadSeriesAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scale = math.sqrt(self.head_dim)
        attn = (q @ k.transpose(-2, -1)) / scale
        attn = F.softmax(attn, dim=-1)

        out = (attn @ v).transpose(1, 2).reshape(B, T, self.d_model)
        # Average attention across heads: (B, T, T)
        attn_avg = attn.mean(dim=1)
        return self.proj(out), attn_avg


class _TransformerLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.attn = _MultiHeadSeriesAttention(d_model, n_heads)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        attn_out, attn_weights = self.attn(self.norm1(x))
        x = x + self.dropout(attn_out)
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x, attn_weights


class AnomalyTransformer(nn.Module):
    """Anomaly Transformer with association discrepancy scoring.

    Combines reconstruction error with KL divergence between the Gaussian
    prior attention (what normal data should look like) and the series
    attention (what the model actually attends to).
    """

    def __init__(
        self,
        input_dim: int,
        d_model: int = 64,
        n_heads: int = 8,
        n_layers: int = 3,
        window_size: int = 100,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.window_size = window_size

        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_emb = nn.Embedding(window_size, d_model)

        self.layers = nn.ModuleList(
            [_TransformerLayer(d_model, n_heads, d_model * 4, dropout) for _ in range(n_layers)]
        )
        self.prior = _GaussianPriorAttention(window_size)
        self.output_proj = nn.Linear(d_model, input_dim)

        self._threshold: float = float("inf")
        self._fitted = False
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self._device)

    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        """Return (reconstruction, prior_attn, list_of_series_attn)."""
        B, T, _ = x.shape
        positions = torch.arange(T, device=x.device)
        h = self.input_proj(x) + self.pos_emb(positions).unsqueeze(0)

        prior_attn = self.prior(T, x.device)  # (T, T)

        series_attns: list[torch.Tensor] = []
        for layer in self.layers:
            h, series_attn = layer(h)
            series_attns.append(series_attn)

        recon = self.output_proj(h)
        return recon, prior_attn, series_attns

    def _association_discrepancy(
        self, prior: torch.Tensor, series_list: list[torch.Tensor]
    ) -> torch.Tensor:
        """Per-timestep association discrepancy (KL symmetric)."""
        eps = 1e-8
        # Average series attention across layers: (B, T, T)
        series = torch.stack(series_list, dim=0).mean(dim=0)
        # Expand prior to batch: (1, T, T)
        p = prior.unsqueeze(0).clamp(min=eps)
        s = series.clamp(min=eps)

        kl_ps = (p * (p / s).log()).sum(dim=-1)  # (B, T)
        kl_sp = (s * (s / p).log()).sum(dim=-1)  # (B, T)
        return (kl_ps + kl_sp) / 2.0

    def anomaly_score(self, x: torch.Tensor) -> np.ndarray:
        """Per-timestep anomaly score for a single window tensor (1, T, D)."""
        self.eval()
        with torch.no_grad():
            recon, prior, series_list = self(x)
            recon_err = ((x - recon) ** 2).mean(dim=-1)  # (B, T)
            discrepancy = self._association_discrepancy(prior, series_list)  # (B, T)
            score = (recon_err + discrepancy).squeeze(0)  # (T,)
        return score.cpu().numpy()

    # ------------------------------------------------------------------

    def _make_windows(self, data: np.ndarray) -> np.ndarray:
        if data.ndim == 1:
            data = data.reshape(-1, 1)
        n = len(data)
        return np.stack([data[i : i + self.window_size] for i in range(n - self.window_size)], axis=0)

    def fit(
        self,
        train_data: np.ndarray,
        n_epochs: int = 30,
        lr: float = 1e-3,
        batch_size: int = 32,
        verbose: bool = False,
    ) -> "AnomalyTransformer":
        windows = self._make_windows(train_data)
        tensor = torch.tensor(windows, dtype=torch.float32)
        loader = DataLoader(TensorDataset(tensor), batch_size=batch_size, shuffle=True)

        optimiser = torch.optim.Adam(self.parameters(), lr=lr)
        self.train()

        for epoch in range(n_epochs):
            total = 0.0
            for (batch,) in loader:
                batch = batch.to(self._device)
                optimiser.zero_grad()
                recon, prior, series_list = self(batch)
                recon_loss = F.mse_loss(recon, batch)
                disc = self._association_discrepancy(prior, series_list).mean()
                loss = recon_loss + 0.1 * disc
                loss.backward()
                optimiser.step()
                total += loss.item()
            if verbose and (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch+1}/{n_epochs}  loss={total/len(loader):.4f}")

        # Calibrate threshold
        self.eval()
        scores: list[float] = []
        with torch.no_grad():
            for (batch,) in DataLoader(TensorDataset(tensor), batch_size=batch_size):
                batch = batch.to(self._device)
                recon, prior, series_list = self(batch)
                recon_err = ((batch - recon) ** 2).mean(dim=-1)
                disc = self._association_discrepancy(prior, series_list)
                window_scores = (recon_err + disc).mean(dim=-1)
                scores.extend(window_scores.cpu().numpy().tolist())

        arr = np.array(scores)
        self._threshold = float(arr.mean() + 3.0 * arr.std())
        self._fitted = True
        return self

    def score(self, window: np.ndarray) -> AnomalyScore:
        if window.ndim == 1:
            window = window.reshape(-1, 1)
        t = torch.tensor(window[np.newaxis], dtype=torch.float32).to(self._device)
        per_step = self.anomaly_score(t)
        raw = float(per_step.mean())
        return AnomalyScore(
            score=raw,
            is_anomaly=raw > self._threshold,
            direction=None,
            detector="AnomalyTransformer",
        )

    def update(self, window: np.ndarray) -> AnomalyScore:
        return self.score(window)

    @property
    def fitted(self) -> bool:
        return self._fitted

    def __repr__(self) -> str:
        return (
            f"AnomalyTransformer(input_dim={self.input_dim}, d_model={self.d_model}, "
            f"n_heads={self.n_heads}, n_layers={self.n_layers}, window_size={self.window_size})"
        )
