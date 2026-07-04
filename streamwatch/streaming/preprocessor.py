"""Online normalisation and feature engineering for streaming data."""

from __future__ import annotations

import numpy as np


class OnlinePreprocessor:
    """Online z-score normalisation using Welford's algorithm.

    Optionally appends lag features and rolling statistics to each observation
    so downstream detectors see a richer feature representation without
    requiring a full window upfront.
    """

    def __init__(
        self,
        n_features: int = 1,
        add_lags: int = 0,
        add_rolling_stats: bool = False,
        rolling_window: int = 10,
        clip_zscore: float = 10.0,
    ) -> None:
        self.n_features = n_features
        self.add_lags = add_lags
        self.add_rolling_stats = add_rolling_stats
        self.rolling_window = rolling_window
        self.clip_zscore = clip_zscore

        self._n = np.zeros(n_features, dtype=np.float64)
        self._mean = np.zeros(n_features, dtype=np.float64)
        self._M2 = np.zeros(n_features, dtype=np.float64)

        self._lag_buf: list[np.ndarray] = []
        self._roll_buf: list[np.ndarray] = []

    # ------------------------------------------------------------------
    # Welford online statistics per feature
    # ------------------------------------------------------------------

    def _update_stats(self, x: np.ndarray) -> None:
        self._n += 1
        delta = x - self._mean
        self._mean += delta / self._n
        self._M2 += delta * (x - self._mean)

    def _std(self) -> np.ndarray:
        var = np.where(self._n > 1, self._M2 / (self._n - 1), np.ones(self.n_features))
        return np.sqrt(np.maximum(var, 1e-10))

    def _normalise(self, x: np.ndarray) -> np.ndarray:
        z = (x - self._mean) / self._std()
        return np.clip(z, -self.clip_zscore, self.clip_zscore)

    # ------------------------------------------------------------------

    def transform(self, values: np.ndarray) -> np.ndarray:
        """Normalise a single observation and optionally augment features.

        values: (n_features,) raw sensor reading
        Returns: normalised (and possibly augmented) feature vector
        """
        if values.ndim == 0:
            values = values.reshape(1)
        values = values.astype(np.float64)

        self._update_stats(values)
        normed = self._normalise(values).astype(np.float32)

        parts = [normed]

        if self.add_lags > 0:
            self._lag_buf.append(normed.copy())
            for lag in range(1, self.add_lags + 1):
                if len(self._lag_buf) > lag:
                    parts.append(self._lag_buf[-1 - lag])
                else:
                    parts.append(np.zeros_like(normed))

        if self.add_rolling_stats:
            self._roll_buf.append(normed.copy())
            if len(self._roll_buf) > self.rolling_window:
                self._roll_buf.pop(0)
            window_arr = np.stack(self._roll_buf, axis=0)
            parts.append(window_arr.mean(axis=0))
            parts.append(window_arr.std(axis=0))

        return np.concatenate(parts)

    @property
    def output_dim(self) -> int:
        base = self.n_features
        if self.add_lags > 0:
            base += self.n_features * self.add_lags
        if self.add_rolling_stats:
            base += self.n_features * 2
        return base

    def reset(self) -> None:
        self._n[:] = 0
        self._mean[:] = 0
        self._M2[:] = 0
        self._lag_buf.clear()
        self._roll_buf.clear()

    def __repr__(self) -> str:
        return (
            f"OnlinePreprocessor(n_features={self.n_features}, "
            f"add_lags={self.add_lags}, output_dim={self.output_dim})"
        )
