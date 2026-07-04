"""CUSUM and EWMA control chart detectors for univariate streaming anomaly detection."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal


@dataclass
class AnomalyScore:
    score: float
    is_anomaly: bool
    direction: Literal["up", "down"] | None = None
    detector: str = ""


class CUSUMDetector:
    """CUSUM (CUmulative SUM) detects persistent shifts from mean.

    Used in network monitoring for latency/packet loss changes.
    Resets accumulators after each detection event.
    """

    def __init__(self, k: float = 0.5, h: float = 5.0, warmup: int = 100) -> None:
        self.k = k
        self.h = h
        self.warmup = warmup

        self._n = 0
        self._mean = 0.0
        self._M2 = 0.0  # Welford online variance
        self._c_plus = 0.0
        self._c_minus = 0.0
        self._warmup_buf: list[float] = []

    # ------------------------------------------------------------------
    # Welford online mean/variance
    # ------------------------------------------------------------------

    def _update_stats(self, value: float) -> None:
        self._n += 1
        delta = value - self._mean
        self._mean += delta / self._n
        delta2 = value - self._mean
        self._M2 += delta * delta2

    @property
    def _std(self) -> float:
        if self._n < 2:
            return 1.0
        return math.sqrt(self._M2 / (self._n - 1))

    # ------------------------------------------------------------------

    def update(self, value: float) -> AnomalyScore:
        if len(self._warmup_buf) < self.warmup:
            self._warmup_buf.append(value)
            self._update_stats(value)
            return AnomalyScore(score=0.0, is_anomaly=False, detector="CUSUM")

        std = self._std or 1.0
        z = (value - self._mean) / std

        self._c_plus = max(0.0, self._c_plus + z - self.k)
        self._c_minus = max(0.0, self._c_minus - z - self.k)

        score = max(self._c_plus, self._c_minus)
        is_anomaly = score > self.h

        direction: Literal["up", "down"] | None = None
        if is_anomaly:
            direction = "up" if self._c_plus > self._c_minus else "down"
            self._c_plus = 0.0
            self._c_minus = 0.0

        self._update_stats(value)
        return AnomalyScore(score=score, is_anomaly=is_anomaly, direction=direction, detector="CUSUM")

    def reset(self) -> None:
        self._c_plus = 0.0
        self._c_minus = 0.0

    def __repr__(self) -> str:
        return f"CUSUMDetector(k={self.k}, h={self.h}, warmup={self.warmup})"


class EWMADetector:
    """Exponentially Weighted Moving Average control chart.

    More sensitive to small persistent shifts than CUSUM because the EWMA
    statistic accumulates evidence across many points rather than resetting.
    """

    def __init__(self, alpha: float = 0.2, k_sigma: float = 3.0, warmup: int = 50) -> None:
        self.alpha = alpha
        self.k_sigma = k_sigma
        self.warmup = warmup

        self._n = 0
        self._mean = 0.0
        self._var = 1.0
        self._ewma = 0.0
        self._ewma_var = 0.0
        self._initialised = False
        self._warmup_vals: list[float] = []

    def _control_width(self) -> float:
        sigma = math.sqrt(self._var) if self._var > 0 else 1.0
        # Exact EWMA control limit formula
        factor = math.sqrt(self.alpha / (2.0 - self.alpha))
        return self.k_sigma * factor * sigma

    def update(self, value: float) -> AnomalyScore:
        if len(self._warmup_vals) < self.warmup:
            self._warmup_vals.append(value)
            if len(self._warmup_vals) == self.warmup:
                self._mean = sum(self._warmup_vals) / self.warmup
                self._var = sum((v - self._mean) ** 2 for v in self._warmup_vals) / max(self.warmup - 1, 1)
                self._ewma = self._mean
                self._ewma_var = self._var
                self._initialised = True
            return AnomalyScore(score=0.0, is_anomaly=False, detector="EWMA")

        # Update EWMA
        prev_ewma = self._ewma
        self._ewma = self.alpha * value + (1.0 - self.alpha) * self._ewma
        # Update EWMA variance (online estimate of process variance)
        self._ewma_var = self.alpha * (value - prev_ewma) ** 2 + (1.0 - self.alpha) * self._ewma_var
        self._var = self._ewma_var

        width = self._control_width()
        ucl = self._mean + width
        lcl = self._mean - width

        is_anomaly = self._ewma > ucl or self._ewma < lcl
        if is_anomaly:
            score = max(
                abs(self._ewma - ucl) / (width or 1.0),
                abs(lcl - self._ewma) / (width or 1.0),
            ) + 1.0
            direction: Literal["up", "down"] | None = "up" if self._ewma > ucl else "down"
        else:
            score = abs(self._ewma - self._mean) / (width or 1.0)
            direction = None

        return AnomalyScore(score=score, is_anomaly=is_anomaly, direction=direction, detector="EWMA")

    def __repr__(self) -> str:
        return f"EWMADetector(alpha={self.alpha}, k_sigma={self.k_sigma}, warmup={self.warmup})"
