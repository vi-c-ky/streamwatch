"""Ensemble detector combining multiple anomaly detectors for robustness."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from streamwatch.detectors.statistical import AnomalyScore


@dataclass
class EnsembleScore:
    score: float
    is_anomaly: bool
    individual: list[AnomalyScore]
    direction: Literal["up", "down"] | None = None
    detector: str = "Ensemble"


class EnsembleDetector:
    """Combine multiple detectors via weighted score fusion.

    Supports three combination strategies:
    - weighted_average: weighted mean of min-max normalised scores
    - majority_vote: flag if >50% of detectors flag
    - max_score: use the maximum normalised score across all detectors
    """

    def __init__(
        self,
        detectors: list,
        weights: list[float] | None = None,
        method: Literal["weighted_average", "majority_vote", "max_score"] = "weighted_average",
        threshold: float = 0.5,
    ) -> None:
        self.detectors = detectors
        self.method = method
        self.threshold = threshold

        if weights is None:
            self.weights = [1.0 / len(detectors)] * len(detectors)
        else:
            total = sum(weights)
            self.weights = [w / total for w in weights]

        # Running min/max for online normalisation per detector
        self._score_min: list[float] = [float("inf")] * len(detectors)
        self._score_max: list[float] = [float("-inf")] * len(detectors)
        self._n_seen: int = 0

    # ------------------------------------------------------------------

    def _normalise(self, idx: int, raw: float) -> float:
        self._score_min[idx] = min(self._score_min[idx], raw)
        self._score_max[idx] = max(self._score_max[idx], raw)
        span = self._score_max[idx] - self._score_min[idx]
        if span < 1e-10:
            return 0.0
        return (raw - self._score_min[idx]) / span

    def _combine(self, raw_scores: list[AnomalyScore]) -> float:
        norms = [self._normalise(i, s.score) for i, s in enumerate(raw_scores)]

        if self.method == "majority_vote":
            votes = sum(1 for s in raw_scores if s.is_anomaly)
            return 1.0 if votes > len(raw_scores) / 2 else 0.0

        if self.method == "max_score":
            return max(norms)

        # weighted_average (default)
        return sum(w * n for w, n in zip(self.weights, norms))

    # ------------------------------------------------------------------

    def update(self, values: np.ndarray) -> EnsembleScore:
        """Process a new window/value and return combined anomaly score.

        Each detector's .update() is called; detectors that operate on
        scalar values receive the first feature by convention (CUSUM/EWMA),
        while window-based detectors receive the full array.
        """
        individual: list[AnomalyScore] = []
        for det in self.detectors:
            if hasattr(det, "update"):
                # Univariate statistical detectors expect a scalar
                if values.ndim == 0 or (values.ndim == 1 and values.shape[0] == 1):
                    s = det.update(float(values.flat[0]))
                elif hasattr(det, "window_size"):
                    s = det.update(values)
                else:
                    # Fallback: pass first channel as scalar
                    scalar = float(values.flat[0]) if values.ndim > 0 else float(values)
                    s = det.update(scalar)
            else:
                s = AnomalyScore(score=0.0, is_anomaly=False, detector="unknown")
            individual.append(s)

        combined = self._combine(individual)
        is_anomaly = combined > self.threshold
        self._n_seen += 1

        # Propagate direction from any detector that fired
        direction = None
        for s in individual:
            if s.is_anomaly and s.direction is not None:
                direction = s.direction
                break

        return EnsembleScore(
            score=combined,
            is_anomaly=is_anomaly,
            individual=individual,
            direction=direction,
        )

    # ------------------------------------------------------------------

    def calibrate(
        self,
        val_windows: list[np.ndarray],
        val_labels: list[bool],
        n_grid: int = 20,
    ) -> None:
        """Grid-search weights to maximise F1 on a validation set.

        Collects raw scores from all detectors across the validation set,
        then searches over weight vectors to find the one with the highest F1.
        """
        n_det = len(self.detectors)
        all_scores: list[list[float]] = [[] for _ in range(n_det)]

        for window in val_windows:
            for i, det in enumerate(self.detectors):
                if hasattr(det, "update"):
                    s = det.update(window if hasattr(det, "window_size") else float(window.flat[0]))
                else:
                    s = AnomalyScore(score=0.0, is_anomaly=False, detector="unknown")
                all_scores[i].append(s.score)

        # Normalise each detector's scores
        normed = []
        for scores in all_scores:
            arr = np.array(scores)
            span = arr.max() - arr.min()
            normed.append((arr - arr.min()) / (span + 1e-10))

        best_f1 = -1.0
        best_weights = self.weights[:]

        # Random search over weight vectors
        rng = np.random.default_rng(42)
        for _ in range(n_grid * n_grid):
            w = rng.dirichlet(np.ones(n_det))
            combined = sum(w[i] * normed[i] for i in range(n_det))
            threshold = np.percentile(combined, 90)
            preds = combined > threshold
            tp = np.sum(preds & np.array(val_labels))
            fp = np.sum(preds & ~np.array(val_labels))
            fn = np.sum(~preds & np.array(val_labels))
            prec = tp / (tp + fp + 1e-10)
            rec = tp / (tp + fn + 1e-10)
            f1 = 2 * prec * rec / (prec + rec + 1e-10)
            if f1 > best_f1:
                best_f1 = f1
                best_weights = w.tolist()

        self.weights = best_weights

    def __repr__(self) -> str:
        names = [type(d).__name__ for d in self.detectors]
        return f"EnsembleDetector(detectors={names}, method='{self.method}')"
