"""Synthetic time series generator with controllable anomaly injection."""

from __future__ import annotations

import numpy as np


class SyntheticAnomalyGenerator:
    """Generate synthetic time series with labelled anomaly intervals.

    Supports five anomaly types standard in the literature:
    - point: single outlier value
    - contextual: value normal in isolation but anomalous given context
    - seasonal: missing seasonal pattern
    - trend: unexpected trend change
    - collective: subsequence anomalous as a whole
    """

    def __init__(self, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------

    def generate_normal(
        self,
        n_timesteps: int = 1000,
        n_features: int = 1,
        seasonality_period: int = 24,
        noise_level: float = 0.1,
        trend_slope: float = 0.0,
    ) -> np.ndarray:
        """Stationary seasonal time series with optional linear trend."""
        t = np.arange(n_timesteps)
        seasonal = np.sin(2 * np.pi * t / seasonality_period)

        if n_features == 1:
            noise = self.rng.normal(0, noise_level, n_timesteps)
            return (seasonal + trend_slope * t + noise).reshape(-1, 1)

        data = np.zeros((n_timesteps, n_features))
        for f in range(n_features):
            phase = self.rng.uniform(0, 2 * np.pi)
            amp = self.rng.uniform(0.5, 1.5)
            noise = self.rng.normal(0, noise_level, n_timesteps)
            data[:, f] = amp * np.sin(2 * np.pi * t / seasonality_period + phase) + noise
        return data

    # ------------------------------------------------------------------

    def inject_anomalies(
        self,
        data: np.ndarray,
        anomaly_type: str,
        n_anomalies: int = 10,
        duration: int = 10,
        magnitude: float = 4.0,
        features: list[int] | None = None,
    ) -> tuple[np.ndarray, list[tuple[int, int]]]:
        """Inject anomalies of a specific type into data.

        Returns (modified_data, anomaly_intervals) where intervals are
        (start_inclusive, end_exclusive) index pairs.
        """
        data = data.copy()
        if data.ndim == 1:
            data = data.reshape(-1, 1)
        n, n_feat = data.shape
        feat_idx = features if features is not None else list(range(n_feat))

        injectors = {
            "point": self._inject_point,
            "contextual": self._inject_contextual,
            "seasonal": self._inject_seasonal,
            "trend": self._inject_trend,
            "collective": self._inject_collective,
        }
        if anomaly_type not in injectors:
            raise ValueError(f"Unknown anomaly type '{anomaly_type}'. Choose from {list(injectors)}")

        intervals: list[tuple[int, int]] = []
        min_gap = duration * 2
        placement_duration = 1 if anomaly_type == "point" else duration

        for _ in range(n_anomalies):
            # Find a gap far enough from existing intervals
            candidates = list(range(50, n - placement_duration - 50))
            self.rng.shuffle(candidates)
            placed = False
            for start in candidates:
                end = start + placement_duration
                overlap = any(not (end <= s or start >= e) for s, e in intervals)
                if not overlap:
                    data, interval = injectors[anomaly_type](
                        data, start, end, feat_idx, magnitude
                    )
                    intervals.append(interval)
                    placed = True
                    break
            if not placed:
                break  # No room left

        intervals.sort()
        return data, intervals

    # ------------------------------------------------------------------

    def _inject_point(self, data, start, end, feat_idx, magnitude):
        for f in feat_idx:
            sign = self.rng.choice([-1, 1])
            data[start, f] += sign * magnitude * data[:, f].std()
        return data, (start, start + 1)

    def _inject_contextual(self, data, start, end, feat_idx, magnitude):
        # Within a downswing in the seasonal pattern, inject an upswing
        for f in feat_idx:
            local_mean = data[max(0, start - 20) : start, f].mean()
            data[start : end, f] = local_mean + magnitude * data[:, f].std()
        return data, (start, end)

    def _inject_seasonal(self, data, start, end, feat_idx, magnitude):
        # Flatten out the seasonal pattern (replace with local mean)
        for f in feat_idx:
            local_mean = data[max(0, start - 50) : start, f].mean()
            data[start : end, f] = local_mean + self.rng.normal(0, 0.05, end - start)
        return data, (start, end)

    def _inject_trend(self, data, start, end, feat_idx, magnitude):
        # Linear ramp upward
        ramp = np.linspace(0, magnitude * data[:, feat_idx[0]].std(), end - start)
        for f in feat_idx:
            data[start : end, f] += ramp
        return data, (start, end)

    def _inject_collective(self, data, start, end, feat_idx, magnitude):
        # Correlated shift across all features simultaneously
        shift = self.rng.normal(0, magnitude * 0.5, (end - start, len(feat_idx)))
        for i, f in enumerate(feat_idx):
            data[start : end, f] += shift[:, i]
        return data, (start, end)

    # ------------------------------------------------------------------

    def generate_with_anomalies(
        self,
        anomaly_type: str = "point",
        n_timesteps: int = 1000,
        n_features: int = 1,
        n_anomalies: int = 5,
        duration: int = 10,
        **kwargs,
    ) -> tuple[np.ndarray, list[tuple[int, int]]]:
        """Convenience: generate normal data then inject anomalies."""
        normal = self.generate_normal(n_timesteps, n_features, **kwargs)
        return self.inject_anomalies(normal, anomaly_type, n_anomalies, duration)
