"""Alert deduplication and management."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Literal
import uuid

import numpy as np


@dataclass
class Alert:
    id: str
    timestamp: datetime
    score: float
    severity: str
    direction: Literal["up", "down"] | None
    feature_names: list[str]
    message: str
    root_cause: list[tuple[str, float]] = field(default_factory=list)

    def __str__(self) -> str:
        rc = ""
        if self.root_cause:
            top = self.root_cause[0]
            rc = f"  root_cause={top[0]} ({top[1]:.1%})"
        return (
            f"[{self.severity}] {self.timestamp.isoformat()} "
            f"score={self.score:.3f}{rc}"
        )


class AlertManager:
    """Generate, deduplicate, and manage alerts from the streaming engine.

    Deduplication: suppresses new alerts within a cooldown window after
    each firing to avoid alert storms during sustained anomalies.
    """

    def __init__(
        self,
        cooldown_seconds: float = 60.0,
        severity_thresholds: dict[str, float] | None = None,
    ) -> None:
        self.cooldown = timedelta(seconds=cooldown_seconds)
        self.severity_thresholds = severity_thresholds or {
            "critical": 0.9,
            "high": 0.7,
            "medium": 0.5,
            "low": 0.0,
        }
        self._last_alert_time: datetime | None = None
        self._alerts: list[Alert] = []
        self._last_score: float = 0.0

    # ------------------------------------------------------------------

    def _score_to_severity(self, score: float) -> str:
        for level, threshold in sorted(self.severity_thresholds.items(), key=lambda x: -x[1]):
            if score >= threshold:
                return level
        return "low"

    def process(
        self,
        timestamp: datetime,
        score: float,
        direction: Literal["up", "down"] | None,
        feature_names: list[str],
        window: np.ndarray | None = None,
    ) -> Alert | None:
        self._last_score = score

        # Deduplication: suppress within cooldown
        if self._last_alert_time is not None:
            if timestamp - self._last_alert_time < self.cooldown:
                return None

        severity = self._score_to_severity(score)
        dir_str = f" ({direction})" if direction else ""
        msg = f"Anomaly detected{dir_str} in {', '.join(feature_names[:3])}"

        alert = Alert(
            id=str(uuid.uuid4())[:8],
            timestamp=timestamp,
            score=score,
            severity=severity,
            direction=direction,
            feature_names=feature_names,
            message=msg,
        )
        self._last_alert_time = timestamp
        self._alerts.append(alert)
        return alert

    @property
    def alerts(self) -> list[Alert]:
        return self._alerts

    def clear(self) -> None:
        self._alerts.clear()
        self._last_alert_time = None
