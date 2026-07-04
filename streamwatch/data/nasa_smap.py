"""NASA SMAP / MSL satellite telemetry dataset loader.

Data: https://s3-us-west-2.amazonaws.com/telemanom/data.zip
Labels: https://raw.githubusercontent.com/khundman/telemanom/master/labeled_anomalies.csv
"""

from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


_DATA_URL = "https://s3-us-west-2.amazonaws.com/telemanom/data.zip"
_LABELS_URL = (
    "https://raw.githubusercontent.com/khundman/telemanom/master/labeled_anomalies.csv"
)

_SMAP_CHANNELS = [
    "A-1", "A-2", "A-3", "A-4", "A-5", "A-6", "A-7", "A-8", "A-9",
    "B-1", "C-1", "C-2", "D-1", "D-2", "D-3", "D-4", "D-5", "D-6",
    "D-7", "D-8", "D-9", "D-11", "D-12", "D-13", "D-14", "D-15",
    "D-16", "E-1", "E-2", "E-3", "E-4", "E-5", "E-6", "E-7", "E-8",
    "E-9", "E-10", "E-11", "E-12", "E-13", "F-1", "F-2", "F-3",
    "G-1", "G-2", "G-3", "G-4", "G-6", "G-7",
]

_MSL_CHANNELS = [
    "C-1", "C-2", "D-14", "D-15", "D-16", "F-4", "F-5", "F-7",
    "F-8", "M-1", "M-2", "M-3", "M-4", "M-5", "M-6", "M-7",
    "P-10", "P-11", "P-14", "P-15", "S-2", "T-4", "T-5", "T-8",
    "T-9", "T-10", "T-12", "T-13",
]


class NASASMAPLoader:
    """Load NASA SMAP/MSL telemetry anomaly benchmark dataset.

    Data is downloaded on first use and cached to data_root.
    Each channel provides train/test splits with labeled anomaly intervals.
    """

    def __init__(self, data_root: str = "data/nasa") -> None:
        self.data_root = Path(data_root)
        self._labels: pd.DataFrame | None = None

    # ------------------------------------------------------------------

    def download(self) -> None:
        """Download and extract dataset to data_root."""
        import requests

        self.data_root.mkdir(parents=True, exist_ok=True)
        labels_path = self.data_root / "labeled_anomalies.csv"

        print("Downloading NASA SMAP/MSL labels...")
        resp = requests.get(_LABELS_URL, timeout=30)
        resp.raise_for_status()
        labels_path.write_bytes(resp.content)

        print("Downloading SMAP/MSL data (~200 MB)...")
        resp = requests.get(_DATA_URL, timeout=120, stream=True)
        resp.raise_for_status()

        zip_path = self.data_root / "data.zip"
        with open(zip_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)

        print("Extracting...")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(self.data_root)

        zip_path.unlink()
        print("Download complete.")

    def _load_labels(self) -> pd.DataFrame:
        if self._labels is None:
            labels_path = self.data_root / "labeled_anomalies.csv"
            if not labels_path.exists():
                raise FileNotFoundError(
                    "Labels not found. Run NASASMAPLoader().download() first."
                )
            self._labels = pd.read_csv(labels_path)
        return self._labels

    def load(self, channel: str = "A-1") -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
        """Load a single channel.

        Returns:
            train_data: (n_train, n_features)
            test_data: (n_test, n_features)
            anomaly_labels: list of (start, end) index pairs in test_data
        """
        train_path = self.data_root / "data" / "train" / f"{channel}.npy"
        test_path = self.data_root / "data" / "test" / f"{channel}.npy"

        if not train_path.exists():
            raise FileNotFoundError(
                f"Channel {channel} not found at {train_path}. "
                "Run NASASMAPLoader().download() first."
            )

        train_data = np.load(str(train_path))
        test_data = np.load(str(test_path))

        # Parse anomaly intervals from labels CSV
        labels_df = self._load_labels()
        row = labels_df[labels_df["chan_id"] == channel]
        intervals: list[tuple[int, int]] = []
        if not row.empty:
            import ast
            raw = row.iloc[0]["anomaly_sequences"]
            seq = ast.literal_eval(raw) if isinstance(raw, str) else raw
            intervals = [(int(s), int(e)) for s, e in seq]

        return train_data, test_data, intervals

    def load_labels_array(self, channel: str, test_length: int) -> np.ndarray:
        """Return boolean array of length test_length with anomaly positions True."""
        _, _, intervals = self.load(channel)
        arr = np.zeros(test_length, dtype=bool)
        for start, end in intervals:
            arr[start : end + 1] = True
        return arr

    def available_channels(self) -> list[str]:
        return _SMAP_CHANNELS + _MSL_CHANNELS
