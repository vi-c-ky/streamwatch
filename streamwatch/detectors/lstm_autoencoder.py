"""LSTM Autoencoder for temporal anomaly detection via reconstruction error."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from streamwatch.detectors.statistical import AnomalyScore


class _Encoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, n_layers: int, latent_dim: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, n_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h, _) = self.lstm(x)
        return self.fc(h[-1])


class _Decoder(nn.Module):
    def __init__(self, latent_dim: int, hidden_dim: int, n_layers: int, input_dim: int, window_size: int) -> None:
        super().__init__()
        self.window_size = window_size
        self.fc = nn.Linear(latent_dim, hidden_dim)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, n_layers, batch_first=True)
        self.out = nn.Linear(hidden_dim, input_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # Repeat latent vector across time dimension
        h0 = self.fc(z).unsqueeze(1).repeat(1, self.window_size, 1)
        out, _ = self.lstm(h0)
        return self.out(out)


class LSTMAutoencoder(nn.Module):
    """Encode time series window, decode it; reconstruction error = anomaly score.

    High reconstruction error means the model cannot explain the window using
    patterns learned from normal data.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        n_layers: int = 2,
        window_size: int = 60,
        latent_dim: int = 16,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.window_size = window_size
        self.latent_dim = latent_dim

        self.encoder = _Encoder(input_dim, hidden_dim, n_layers, latent_dim)
        self.decoder = _Decoder(latent_dim, hidden_dim, n_layers, input_dim, window_size)

        self._threshold: float = float("inf")
        self._fitted = False
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self._device)

    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (reconstruction, per-sample reconstruction MSE)."""
        z = self.encoder(x)
        x_hat = self.decoder(z)
        mse = ((x - x_hat) ** 2).mean(dim=(1, 2))
        return x_hat, mse

    # ------------------------------------------------------------------

    def _make_windows(self, data: np.ndarray) -> np.ndarray:
        n = len(data)
        if data.ndim == 1:
            data = data.reshape(-1, 1)
        return np.stack([data[i : i + self.window_size] for i in range(n - self.window_size)], axis=0)

    def fit(
        self,
        train_data: np.ndarray,
        n_epochs: int = 50,
        lr: float = 1e-3,
        batch_size: int = 64,
        verbose: bool = False,
    ) -> "LSTMAutoencoder":
        windows = self._make_windows(train_data)
        tensor = torch.tensor(windows, dtype=torch.float32)
        loader = DataLoader(TensorDataset(tensor), batch_size=batch_size, shuffle=True)

        optimiser = torch.optim.Adam(self.parameters(), lr=lr)
        criterion = nn.MSELoss()
        self.train()

        for epoch in range(n_epochs):
            total_loss = 0.0
            for (batch,) in loader:
                batch = batch.to(self._device)
                optimiser.zero_grad()
                recon, _ = self(batch)
                loss = criterion(recon, batch)
                loss.backward()
                optimiser.step()
                total_loss += loss.item()
            if verbose and (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch+1}/{n_epochs}  loss={total_loss/len(loader):.4f}")

        # Compute threshold from training reconstruction errors
        self.eval()
        errors: list[float] = []
        with torch.no_grad():
            for (batch,) in DataLoader(TensorDataset(tensor), batch_size=batch_size):
                batch = batch.to(self._device)
                _, mse = self(batch)
                errors.extend(mse.cpu().numpy().tolist())

        arr = np.array(errors)
        self._threshold = float(arr.mean() + 3.0 * arr.std())
        self._fitted = True
        return self

    def score(self, window: np.ndarray) -> AnomalyScore:
        """Score a single window of shape (window_size, input_dim) or (window_size,)."""
        if window.ndim == 1:
            window = window.reshape(-1, 1)
        t = torch.tensor(window[np.newaxis], dtype=torch.float32).to(self._device)
        self.eval()
        with torch.no_grad():
            _, mse = self(t)
        raw = float(mse.item())
        return AnomalyScore(
            score=raw,
            is_anomaly=raw > self._threshold,
            direction=None,
            detector="LSTMAutoencoder",
        )

    def update(self, window: np.ndarray) -> AnomalyScore:
        return self.score(window)

    @property
    def fitted(self) -> bool:
        return self._fitted

    def __repr__(self) -> str:
        return (
            f"LSTMAutoencoder(input_dim={self.input_dim}, hidden_dim={self.hidden_dim}, "
            f"n_layers={self.n_layers}, window_size={self.window_size})"
        )
