"""Streaming anomaly detection engine — processes data point by point."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from streamwatch.streaming.buffer import SlidingWindowBuffer
from streamwatch.streaming.preprocessor import OnlinePreprocessor


@dataclass
class SimulationResults:
    timestamps: list[datetime]
    scores: list[float]
    is_anomaly: list[bool]
    alerts: list[Any]
    true_anomalies: list[bool] | None = None

    def _tp_fp_fn(self) -> tuple[int, int, int]:
        if self.true_anomalies is None:
            return 0, 0, 0
        pred = np.array(self.is_anomaly)
        true = np.array(self.true_anomalies)
        tp = int(np.sum(pred & true))
        fp = int(np.sum(pred & ~true))
        fn = int(np.sum(~pred & true))
        return tp, fp, fn

    def precision(self) -> float:
        tp, fp, _ = self._tp_fp_fn()
        return tp / (tp + fp + 1e-10)

    def recall(self) -> float:
        tp, _, fn = self._tp_fp_fn()
        return tp / (tp + fn + 1e-10)

    def f1(self) -> float:
        p, r = self.precision(), self.recall()
        return 2 * p * r / (p + r + 1e-10)

    def detection_lag(self) -> float | None:
        """Mean steps between true anomaly onset and first detection."""
        if self.true_anomalies is None:
            return None
        lags: list[int] = []
        true = np.array(self.true_anomalies)
        pred = np.array(self.is_anomaly)
        i = 0
        while i < len(true):
            if true[i] and not (i > 0 and true[i - 1]):
                # Start of anomaly interval
                for j in range(i, len(true)):
                    if pred[j]:
                        lags.append(j - i)
                        break
            i += 1
        return float(np.mean(lags)) if lags else None

    def summary(self) -> str:
        lines = [
            f"StreamWatch Simulation Results",
            f"  Timesteps : {len(self.timestamps)}",
            f"  Alerts    : {sum(self.is_anomaly)}",
        ]
        if self.true_anomalies is not None:
            lines += [
                f"  Precision : {self.precision():.3f}",
                f"  Recall    : {self.recall():.3f}",
                f"  F1        : {self.f1():.3f}",
                f"  Det. lag  : {self.detection_lag():.1f} steps",
            ]
        return "\n".join(lines)


class StreamingAnomalyEngine:
    """Process a streaming time series data point by point.

    The engine maintains a sliding window buffer, passes each new window
    through the ensemble detector, and routes anomalies through the alert
    manager for deduplication and severity scoring.
    """

    def __init__(
        self,
        detector,
        preprocessor: OnlinePreprocessor,
        alert_manager,
        window_size: int = 100,
        min_buffer_fill: float = 0.5,
    ) -> None:
        self.detector = detector
        self.preprocessor = preprocessor
        self.alert_manager = alert_manager
        self.window_size = window_size
        self.min_buffer_fill = min_buffer_fill

        n_feat = preprocessor.output_dim
        self._buffer = SlidingWindowBuffer(window_size, n_feat)
        self._step = 0

    # ------------------------------------------------------------------

    def process(
        self,
        timestamp: datetime,
        values: dict[str, float],
    ) -> list | None:
        """Process a single incoming observation.

        Returns a list of Alert objects if anomalies are detected, else None.
        """
        raw = np.array(list(values.values()), dtype=np.float64)
        normed = self.preprocessor.transform(raw)
        self._buffer.push(timestamp, normed)
        self._step += 1

        min_steps = int(self.window_size * self.min_buffer_fill)
        if len(self._buffer) < min_steps:
            return None

        window = self._buffer.get_window()

        # Univariate detectors get only first feature; window-based get full array
        try:
            result = self.detector.update(window)
        except Exception:
            result = self.detector.update(window[:, 0] if window.ndim > 1 else window)

        if result.is_anomaly:
            alert = self.alert_manager.process(
                timestamp=timestamp,
                score=result.score,
                direction=getattr(result, "direction", None),
                feature_names=list(values.keys()),
                window=window,
            )
            if alert is not None:
                return [alert]
        return None

    # ------------------------------------------------------------------

    def run_simulation(
        self,
        data: pd.DataFrame,
        true_anomalies: pd.Series | None = None,
    ) -> SimulationResults:
        """Replay historical data through the engine.

        data: DataFrame with one column per sensor, datetime index
        true_anomalies: boolean Series aligned with data index
        """
        timestamps: list[datetime] = []
        scores: list[float] = []
        flags: list[bool] = []
        all_alerts: list = []

        for ts, row in data.iterrows():
            alerts = self.process(
                timestamp=ts if isinstance(ts, datetime) else pd.Timestamp(ts).to_pydatetime(),
                values=row.to_dict(),
            )
            timestamps.append(ts)

            # Retrieve score from last ensemble result — peek at alert manager's last score
            last_score = getattr(self.alert_manager, "_last_score", 0.0)
            scores.append(last_score)
            flags.append(alerts is not None and len(alerts) > 0)
            if alerts:
                all_alerts.extend(alerts)

        true_list: list[bool] | None = None
        if true_anomalies is not None:
            true_list = true_anomalies.reindex(data.index).fillna(False).tolist()

        return SimulationResults(
            timestamps=timestamps,
            scores=scores,
            is_anomaly=flags,
            alerts=all_alerts,
            true_anomalies=true_list,
        )
