"""Isolation Forest detector for multivariate point anomalies."""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from sklearn.ensemble import IsolationForest

from streamwatch.detectors.statistical import AnomalyScore


class IsolationForestDetector:
    """Isolation Forest for multivariate anomaly detection.

    Fits on a training window, then scores each new window by average anomaly
    score. Threshold is set at the 95th percentile of training scores.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        contamination: float = 0.05,
        window_size: int = 60,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.contamination = contamination
        self.window_size = window_size
        self.random_state = random_state

        self._model: IsolationForest | None = None
        self._threshold: float = 0.0
        self._fitted = False

    # ------------------------------------------------------------------

    def fit(self, train_data: np.ndarray) -> "IsolationForestDetector":
        """Fit on normal training data and learn anomaly threshold."""
        self._model = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=self.random_state,
        )
        if train_data.ndim == 1:
            train_data = train_data.reshape(-1, 1)

        # Extract rolling windows as samples
        n = len(train_data)
        if n < self.window_size:
            self._model.fit(train_data)
            scores = -self._model.score_samples(train_data)
        else:
            windows = np.stack(
                [train_data[i : i + self.window_size].flatten() for i in range(n - self.window_size)],
                axis=0,
            )
            self._model = IsolationForest(
                n_estimators=self.n_estimators,
                contamination=self.contamination,
                random_state=self.random_state,
            )
            self._model.fit(windows)
            scores = -self._model.score_samples(windows)

        self._threshold = float(np.percentile(scores, 95))
        self._fitted = True
        return self

    def score(self, window: np.ndarray) -> AnomalyScore:
        """Score a single window."""
        if not self._fitted or self._model is None:
            return AnomalyScore(score=0.0, is_anomaly=False, detector="IsolationForest")

        flat = window.flatten().reshape(1, -1)
        raw_score = float(-self._model.score_samples(flat)[0])
        is_anomaly = raw_score > self._threshold

        return AnomalyScore(
            score=raw_score,
            is_anomaly=is_anomaly,
            direction=None,
            detector="IsolationForest",
        )

    def update(self, window: np.ndarray) -> AnomalyScore:
        """Convenience alias — score the current window."""
        return self.score(window)

    @property
    def fitted(self) -> bool:
        return self._fitted

    def __repr__(self) -> str:
        return (
            f"IsolationForestDetector(n_estimators={self.n_estimators}, "
            f"contamination={self.contamination}, window_size={self.window_size})"
        )
