"""Root cause feature localisation for multivariate anomalies."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RootCauseResult:
    top_features: list[tuple[str, float]]
    explanation: str
    method: str

    def __str__(self) -> str:
        lines = [f"Root Cause ({self.method}):"]
        for feat, score in self.top_features[:5]:
            lines.append(f"  {feat}: {score:.3f}")
        lines.append(f"  {self.explanation}")
        return "\n".join(lines)


class RootCauseLocaliser:
    """Identify which sensors/features caused a detected anomaly.

    Three methods:
    - contribution: leave-one-out feature contribution
    - statistical: z-score in anomalous window vs normal baseline
    - shap: placeholder for SHAP-based attribution
    """

    def __init__(self, method: str = "contribution") -> None:
        if method not in ("contribution", "statistical", "shap"):
            raise ValueError(f"Unknown method: {method}")
        self.method = method

    # ------------------------------------------------------------------

    def _contribution(
        self,
        normal_window: np.ndarray,
        anomalous_window: np.ndarray,
        feature_names: list[str],
        score_fn,
    ) -> list[tuple[str, float]]:
        """Leave-one-out contribution: score drop when feature is masked."""
        baseline = score_fn(anomalous_window)
        contributions: list[tuple[str, float]] = []

        for i, name in enumerate(feature_names):
            masked = anomalous_window.copy()
            # Replace feature with its normal mean
            masked[:, i] = normal_window[:, i].mean()
            drop = baseline - score_fn(masked)
            contributions.append((name, max(drop, 0.0)))

        total = sum(c for _, c in contributions) or 1.0
        return sorted([(n, c / total) for n, c in contributions], key=lambda x: -x[1])

    def _statistical(
        self,
        normal_window: np.ndarray,
        anomalous_window: np.ndarray,
        feature_names: list[str],
    ) -> list[tuple[str, float]]:
        """Per-feature z-score of anomalous window mean vs normal distribution."""
        normal_mean = normal_window.mean(axis=0)
        normal_std = normal_window.std(axis=0) + 1e-8
        anomalous_mean = anomalous_window.mean(axis=0)
        z_scores = np.abs((anomalous_mean - normal_mean) / normal_std)

        total = z_scores.sum() or 1.0
        ranked = sorted(
            [(feature_names[i], float(z_scores[i] / total)) for i in range(len(feature_names))],
            key=lambda x: -x[1],
        )
        return ranked

    def _default_score_fn(self, window: np.ndarray) -> float:
        """Simple reconstruction score: mean squared deviation from column means."""
        return float(((window - window.mean(axis=0)) ** 2).mean())

    # ------------------------------------------------------------------

    def localise(
        self,
        normal_window: np.ndarray,
        anomalous_window: np.ndarray,
        feature_names: list[str],
        score_fn=None,
    ) -> RootCauseResult:
        """Identify the features most responsible for the anomaly.

        normal_window: (T, n_features) — recent normal data
        anomalous_window: (T, n_features) — window flagged as anomalous
        """
        if normal_window.ndim == 1:
            normal_window = normal_window.reshape(-1, 1)
        if anomalous_window.ndim == 1:
            anomalous_window = anomalous_window.reshape(-1, 1)

        # Pad feature_names if necessary
        n_feat = anomalous_window.shape[1]
        while len(feature_names) < n_feat:
            feature_names.append(f"feature_{len(feature_names)}")
        feature_names = feature_names[:n_feat]

        if self.method == "statistical":
            ranked = self._statistical(normal_window, anomalous_window, feature_names)
        elif self.method == "contribution":
            fn = score_fn or self._default_score_fn
            ranked = self._contribution(normal_window, anomalous_window, feature_names, fn)
        else:
            # SHAP placeholder: fall back to statistical
            ranked = self._statistical(normal_window, anomalous_window, feature_names)

        top = ranked[0] if ranked else ("unknown", 1.0)
        pct = top[1] * 100
        explanation = (
            f"Primary root cause: '{top[0]}' accounts for {pct:.0f}% of the anomaly signal."
        )

        return RootCauseResult(
            top_features=ranked,
            explanation=explanation,
            method=self.method,
        )
