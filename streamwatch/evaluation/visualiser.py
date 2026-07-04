"""Anomaly detection result visualisation."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


class AnomalyVisualiser:
    """Publication-quality plots for anomaly detection results.

    Style matches a telecoms NOC dashboard: dark background optional,
    clear anomaly shading, aligned panels for sensor data and scores.
    """

    def __init__(self, figsize: tuple[float, float] = (14, 8), style: str = "seaborn-v0_8-darkgrid") -> None:
        self.figsize = figsize
        try:
            plt.style.use(style)
        except Exception:
            pass

    # ------------------------------------------------------------------

    def plot_streaming_demo(
        self,
        timestamps,
        sensor_data: np.ndarray,
        anomaly_scores: np.ndarray,
        alerts: list[Any],
        true_anomaly_intervals: list[tuple[int, int]] | None = None,
        feature_names: list[str] | None = None,
        title: str = "StreamWatch — Streaming Anomaly Detection Demo",
    ) -> plt.Figure:
        """Three-panel plot: sensor data, anomaly score, alert markers."""
        n_sensors = sensor_data.shape[1] if sensor_data.ndim > 1 else 1
        names = feature_names or [f"sensor_{i}" for i in range(n_sensors)]
        x = np.arange(len(timestamps))

        fig, axes = plt.subplots(3, 1, figsize=self.figsize, sharex=True)
        fig.suptitle(title, fontsize=14, fontweight="bold")

        # Panel 1: sensor data
        ax1 = axes[0]
        for i in range(n_sensors):
            col = sensor_data[:, i] if sensor_data.ndim > 1 else sensor_data
            ax1.plot(x, col, lw=1.0, label=names[i], alpha=0.85)
        ax1.set_ylabel("Sensor value (normalised)")
        ax1.legend(loc="upper left", fontsize=8, ncol=min(n_sensors, 4))

        # Panel 2: anomaly score
        ax2 = axes[1]
        ax2.plot(x, anomaly_scores, color="darkorange", lw=1.5, label="Anomaly score")
        ax2.axhline(anomaly_scores.mean() + 2 * anomaly_scores.std(), color="red", ls="--", lw=1, label="Threshold")
        ax2.set_ylabel("Anomaly score")
        ax2.legend(loc="upper left", fontsize=8)

        # Panel 3: alert timeline
        ax3 = axes[2]
        ax3.set_yticks([])
        ax3.set_ylabel("Alerts")
        ax3.set_xlabel("Timestep")

        # Shade true anomaly intervals
        if true_anomaly_intervals:
            for start, end in true_anomaly_intervals:
                for ax in axes:
                    ax.axvspan(start, end, alpha=0.15, color="red", label="_nolegend_")

        # Mark alert timestamps
        alert_xs = []
        for alert in alerts:
            # Find index closest to alert timestamp
            if hasattr(alert, "timestamp"):
                try:
                    idx = list(timestamps).index(alert.timestamp)
                except ValueError:
                    import bisect
                    idx = bisect.bisect_left(list(timestamps), alert.timestamp)
                alert_xs.append(idx)

        if alert_xs:
            ax3.vlines(alert_xs, 0, 1, colors="red", lw=2, label="Alert fired")
            ax3.legend(loc="upper left", fontsize=8)

        # Shared anomaly shading on score panel
        for ax in [ax1, ax2]:
            for ax_x in alert_xs:
                ax.axvline(ax_x, color="red", ls=":", lw=0.8, alpha=0.5)

        patches = [
            mpatches.Patch(color="red", alpha=0.3, label="True anomaly"),
            mpatches.Patch(color="red", label="Detected"),
        ]
        if true_anomaly_intervals:
            fig.legend(handles=patches, loc="lower right", fontsize=9)

        plt.tight_layout()
        return fig

    # ------------------------------------------------------------------

    def plot_detector_comparison(
        self,
        results: dict[str, dict[str, float]],
        title: str = "Detector Comparison",
    ) -> plt.Figure:
        """Bar chart comparing P/R/F1 across detectors."""
        detectors = list(results.keys())
        metrics = ["precision", "recall", "f1"]
        x = np.arange(len(detectors))
        width = 0.25

        fig, ax = plt.subplots(figsize=(10, 5))
        colors = ["#4C72B0", "#DD8452", "#55A868"]
        for i, metric in enumerate(metrics):
            vals = [results[d].get(metric, 0.0) for d in detectors]
            ax.bar(x + i * width, vals, width, label=metric.capitalize(), color=colors[i], alpha=0.85)

        ax.set_xticks(x + width)
        ax.set_xticklabels(detectors, rotation=15, ha="right")
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1.05)
        ax.set_title(title, fontweight="bold")
        ax.legend()
        ax.axhline(1.0, color="gray", ls="--", lw=0.5)
        plt.tight_layout()
        return fig

    # ------------------------------------------------------------------

    def plot_root_cause(
        self,
        feature_names: list[str],
        contributions: list[float],
        title: str = "Root Cause Contribution Analysis",
    ) -> plt.Figure:
        """Horizontal bar chart of feature contributions."""
        fig, ax = plt.subplots(figsize=(8, max(3, len(feature_names) * 0.5)))
        y = np.arange(len(feature_names))
        colors = ["#d73027" if c > 0.3 else "#fc8d59" if c > 0.15 else "#4575b4" for c in contributions]
        bars = ax.barh(y, contributions, color=colors, alpha=0.85)
        ax.set_yticks(y)
        ax.set_yticklabels(feature_names)
        ax.set_xlabel("Contribution to anomaly score")
        ax.set_title(title, fontweight="bold")
        ax.axvline(1.0 / len(feature_names), color="gray", ls="--", lw=0.8, label="Uniform baseline")
        ax.legend(fontsize=8)
        for bar, val in zip(bars, contributions):
            ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2, f"{val:.1%}", va="center", fontsize=8)
        plt.tight_layout()
        return fig

    # ------------------------------------------------------------------

    def plot_anomaly_types(
        self,
        data_dict: dict[str, tuple[np.ndarray, list[tuple[int, int]]]],
        title: str = "Anomaly Types",
    ) -> plt.Figure:
        """Grid plot showing different anomaly types side by side."""
        n = len(data_dict)
        fig, axes = plt.subplots(n, 1, figsize=(12, 2.5 * n), sharex=False)
        if n == 1:
            axes = [axes]
        for ax, (anom_type, (series, intervals)) in zip(axes, data_dict.items()):
            ax.plot(series, lw=1.0, color="#4C72B0")
            for start, end in intervals:
                ax.axvspan(start, end, alpha=0.3, color="red", label="Anomaly" if start == intervals[0][0] else "_")
            ax.set_title(anom_type.replace("_", " ").title(), fontsize=10, fontweight="bold")
            ax.set_ylabel("Value")
        fig.suptitle(title, fontsize=13, fontweight="bold")
        plt.tight_layout()
        return fig

    # ------------------------------------------------------------------

    @staticmethod
    def save(fig: plt.Figure, path: str, dpi: int = 150) -> None:
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
