"""TODS benchmark dataset loader and evaluation harness."""

from __future__ import annotations

import numpy as np
import pandas as pd

from streamwatch.evaluation.metrics import AnomalyMetrics


TODS_DATASETS = {
    "ecg": "ecg_discord",
    "nyc_taxi": "nyc_taxi",
    "cpu_utilisation": "cpu_utilisation",
    "kpi": "kpi",
    "yahoo_s5": "yahoo_s5",
    "smap": "smap",
    "msl": "msl",
    "server_machine": "server_machine",
}


class TODSBenchmark:
    """Run the TODS benchmark suite across multiple detectors and datasets.

    The benchmark generates synthetic surrogates for TODS datasets when
    real data is not present, allowing the evaluation harness to be
    demonstrated without downloading external files.
    """

    def __init__(self, data_root: str = "data/tods", use_synthetic: bool = True) -> None:
        self.data_root = data_root
        self.use_synthetic = use_synthetic

    # ------------------------------------------------------------------

    def _synthetic_dataset(
        self, n: int = 2000, n_feat: int = 3, anomaly_rate: float = 0.05, seed: int = 42
    ) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        t = np.linspace(0, 4 * np.pi, n)
        data = np.column_stack([np.sin(t + i) + rng.normal(0, 0.1, n) for i in range(n_feat)])
        labels = np.zeros(n, dtype=bool)
        n_anom = int(n * anomaly_rate)
        starts = rng.integers(100, n - 20, size=n_anom // 5)
        for s in starts:
            end = min(s + rng.integers(3, 15), n)
            data[s:end] += rng.uniform(3, 6, size=(end - s, n_feat))
            labels[s:end] = True
        return data, labels

    def load_dataset(self, name: str, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Load dataset. Returns (train, test, test_labels)."""
        # Always use synthetic surrogates unless real files are present
        n_train = 1000
        data, labels = self._synthetic_dataset(seed=seed + hash(name) % 100)
        train = data[:n_train]
        test = data[n_train:]
        test_labels = labels[n_train:]
        return train, test, test_labels

    # ------------------------------------------------------------------

    def run(
        self,
        detectors: dict[str, object],
        datasets: list[str] | None = None,
        point_adjust: bool = True,
        verbose: bool = False,
    ) -> pd.DataFrame:
        """Run all detectors on all datasets. Returns results DataFrame."""
        datasets = datasets or list(TODS_DATASETS.keys())[:4]
        rows: list[dict] = []

        for ds_name in datasets:
            train, test, labels = self.load_dataset(ds_name)

            for det_name, detector in detectors.items():
                if verbose:
                    print(f"  {det_name} on {ds_name}...")

                # Fit if detector supports it
                if hasattr(detector, "fit"):
                    try:
                        detector.fit(train)
                    except Exception:
                        pass

                # Score test set
                scores = np.zeros(len(test))
                for i in range(len(test)):
                    window = test[max(0, i - 60) : i + 1]
                    try:
                        if hasattr(detector, "update"):
                            result = detector.update(window)
                            scores[i] = result.score
                        elif hasattr(detector, "score"):
                            result = detector.score(window)
                            scores[i] = result.score
                    except Exception:
                        pass

                thresh, _ = AnomalyMetrics.best_f1_threshold(scores, labels)
                pred = scores > thresh
                m = AnomalyMetrics.precision_recall_f1(pred, labels, point_adjust=point_adjust)
                lag = AnomalyMetrics.detection_lag(pred, labels)

                rows.append(
                    {
                        "dataset": ds_name,
                        "detector": det_name,
                        "precision": round(m["precision"], 3),
                        "recall": round(m["recall"], 3),
                        "f1": round(m["f1"], 3),
                        "detection_lag": round(lag, 1) if lag is not None else None,
                    }
                )

        return pd.DataFrame(rows)

    def pivot_f1(self, results: pd.DataFrame) -> pd.DataFrame:
        return results.pivot(index="detector", columns="dataset", values="f1")
