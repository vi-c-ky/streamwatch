"""Alert correlation across sensors and time windows."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta

import numpy as np

from streamwatch.alerting.deduplicator import Alert


class AlertCorrelator:
    """Group temporally close alerts into correlated incident groups.

    Two alerts are correlated if they share feature overlap and fire within
    a configurable time window, suggesting a common underlying root cause.
    """

    def __init__(self, correlation_window_seconds: float = 300.0, feature_overlap: float = 0.3) -> None:
        self.correlation_window = timedelta(seconds=correlation_window_seconds)
        self.feature_overlap = feature_overlap
        self._incidents: list[list[Alert]] = []

    def add(self, alert: Alert) -> int:
        """Add alert to an existing incident or create a new one. Returns incident id."""
        for i, incident in enumerate(self._incidents):
            last = incident[-1]
            # Time proximity
            if alert.timestamp - last.timestamp > self.correlation_window:
                continue
            # Feature overlap
            a_set = set(alert.feature_names)
            b_set = set(last.feature_names)
            if not a_set or not b_set:
                continue
            overlap = len(a_set & b_set) / len(a_set | b_set)
            if overlap >= self.feature_overlap:
                incident.append(alert)
                return i
        # New incident
        self._incidents.append([alert])
        return len(self._incidents) - 1

    def summary(self) -> list[dict]:
        out = []
        for i, incident in enumerate(self._incidents):
            out.append(
                {
                    "incident_id": i,
                    "n_alerts": len(incident),
                    "start": incident[0].timestamp,
                    "end": incident[-1].timestamp,
                    "duration_s": (incident[-1].timestamp - incident[0].timestamp).total_seconds(),
                    "max_severity": max(a.severity for a in incident),
                    "features": list({f for a in incident for f in a.feature_names}),
                }
            )
        return out
