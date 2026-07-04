"""ServerMachineDataset (SMD) loader.

38 server machines, 38 sensors each, 28-day windows.
Paper: Su et al. "Robust Anomaly Detection for Multivariate Time Series through
Stochastic Recurrent Neural Network", KDD 2019.
Download: https://github.com/NetManAIOps/OmniAnomaly
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


_MACHINES = [f"machine-{g}-{i}" for g in range(1, 4) for i in range(1, 9)]


class ServerMachineLoader:
    """Load SMD server machine dataset.

    Expects the following directory layout under data_root::

        train/
            machine-1-1.txt
            ...
        test/
            machine-1-1.txt
            ...
        test_label/
            machine-1-1.txt
            ...
    """

    def __init__(self, data_root: str = "data/smd") -> None:
        self.data_root = Path(data_root)

    def load(
        self, machine: str = "machine-1-1"
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Load a single machine. Returns (train, test, test_labels)."""
        train_path = self.data_root / "train" / f"{machine}.txt"
        test_path = self.data_root / "test" / f"{machine}.txt"
        label_path = self.data_root / "test_label" / f"{machine}.txt"

        if not train_path.exists():
            raise FileNotFoundError(
                f"SMD file not found: {train_path}. "
                "Download from https://github.com/NetManAIOps/OmniAnomaly"
            )

        train = np.loadtxt(str(train_path), delimiter=",")
        test = np.loadtxt(str(test_path), delimiter=",")
        labels = np.loadtxt(str(label_path), delimiter=",").astype(bool)
        return train, test, labels

    def available_machines(self) -> list[str]:
        existing = [
            p.stem for p in (self.data_root / "train").glob("*.txt")
            if p.is_file()
        ]
        return sorted(existing) if existing else _MACHINES
