"""Severity scoring for detected anomalies."""

from __future__ import annotations

import numpy as np


class SeverityScorer:
    """Composite severity score combining anomaly score magnitude and context.

    The final severity combines:
    - Raw anomaly score (normalised)
    - Duration: how many consecutive anomalous steps
    - Spread: fraction of features contributing to anomaly
    """

    def __init__(
        self,
        score_weight: float = 0.5,
        duration_weight: float = 0.3,
        spread_weight: float = 0.2,
    ) -> None:
        self.score_weight = score_weight
        self.duration_weight = duration_weight
        self.spread_weight = spread_weight

        self._consecutive: int = 0
        self._max_consecutive: int = 0

    def update(
        self,
        score: float,
        is_anomaly: bool,
        n_features: int,
        n_anomalous_features: int,
    ) -> float:
        """Return a 0-1 severity score."""
        if is_anomaly:
            self._consecutive += 1
            self._max_consecutive = max(self._max_consecutive, self._consecutive)
        else:
            self._consecutive = 0

        # Duration factor: saturates at 20 consecutive anomalies
        duration_factor = min(self._consecutive / 20.0, 1.0)
        # Spread factor
        spread_factor = n_anomalous_features / max(n_features, 1)

        composite = (
            self.score_weight * min(score, 1.0)
            + self.duration_weight * duration_factor
            + self.spread_weight * spread_factor
        )
        return float(np.clip(composite, 0.0, 1.0))

    def severity_label(self, composite: float) -> str:
        if composite >= 0.8:
            return "critical"
        if composite >= 0.6:
            return "high"
        if composite >= 0.4:
            return "medium"
        return "low"
