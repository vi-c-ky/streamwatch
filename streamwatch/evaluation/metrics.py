"""Precision, recall, F1, and detection lag for anomaly detection."""

from __future__ import annotations

import numpy as np


class AnomalyMetrics:
    """Point-adjusted and range-based metrics for time series anomaly detection.

    Point-adjusted: if any point in an anomaly interval is detected, the
    whole interval is credited (standard in the TODS / SMAP literature).
    """

    @staticmethod
    def point_adjust(y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        """Apply point-adjustment: credit detection for any hit in an anomaly run."""
        adjusted = y_pred.copy()
        in_anomaly = False
        detected = False
        start = 0

        for i in range(len(y_true)):
            if y_true[i] and not in_anomaly:
                in_anomaly = True
                detected = False
                start = i
            if in_anomaly and y_pred[i]:
                detected = True
            if (not y_true[i] or i == len(y_true) - 1) and in_anomaly:
                if detected:
                    adjusted[start : i + 1] = 1
                in_anomaly = False

        return adjusted

    @staticmethod
    def precision_recall_f1(
        y_pred: np.ndarray,
        y_true: np.ndarray,
        point_adjust: bool = True,
    ) -> dict[str, float]:
        y_pred = np.asarray(y_pred, dtype=bool)
        y_true = np.asarray(y_true, dtype=bool)

        if point_adjust:
            y_pred = AnomalyMetrics.point_adjust(y_pred, y_true)

        tp = int(np.sum(y_pred & y_true))
        fp = int(np.sum(y_pred & ~y_true))
        fn = int(np.sum(~y_pred & y_true))

        prec = tp / (tp + fp + 1e-10)
        rec = tp / (tp + fn + 1e-10)
        f1 = 2 * prec * rec / (prec + rec + 1e-10)

        return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}

    @staticmethod
    def detection_lag(y_pred: np.ndarray, y_true: np.ndarray) -> float | None:
        """Mean steps between anomaly interval start and first detection."""
        lags: list[int] = []
        in_anomaly = False
        interval_start = 0
        found = False

        for i in range(len(y_true)):
            if y_true[i] and not in_anomaly:
                in_anomaly = True
                interval_start = i
                found = False
            if in_anomaly and y_pred[i] and not found:
                lags.append(i - interval_start)
                found = True
            if not y_true[i] and in_anomaly:
                in_anomaly = False

        return float(np.mean(lags)) if lags else None

    @staticmethod
    def auc_roc(scores: np.ndarray, y_true: np.ndarray) -> float:
        from sklearn.metrics import roc_auc_score

        try:
            return float(roc_auc_score(y_true.astype(int), scores))
        except ValueError:
            return 0.5

    @staticmethod
    def best_f1_threshold(
        scores: np.ndarray, y_true: np.ndarray, n_thresholds: int = 100
    ) -> tuple[float, float]:
        """Find threshold that maximises F1. Returns (threshold, f1)."""
        thresholds = np.linspace(scores.min(), scores.max(), n_thresholds)
        best_f1 = 0.0
        best_thresh = float(thresholds[0])
        for thresh in thresholds:
            pred = scores > thresh
            m = AnomalyMetrics.precision_recall_f1(pred, y_true, point_adjust=False)
            if m["f1"] > best_f1:
                best_f1 = m["f1"]
                best_thresh = float(thresh)
        return best_thresh, best_f1
