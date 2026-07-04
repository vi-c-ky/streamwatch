"""Sliding window buffer for streaming time series data."""

from __future__ import annotations

from collections import deque
from datetime import datetime

import numpy as np


class SlidingWindowBuffer:
    """Fixed-size FIFO buffer of (timestamp, feature_vector) pairs.

    Maintains a rolling window of recent observations; oldest entry is
    automatically discarded when capacity is reached.
    """

    def __init__(self, window_size: int, n_features: int) -> None:
        self.window_size = window_size
        self.n_features = n_features
        self._data: deque[np.ndarray] = deque(maxlen=window_size)
        self._timestamps: deque[datetime] = deque(maxlen=window_size)

    def push(self, timestamp: datetime, values: np.ndarray) -> None:
        self._timestamps.append(timestamp)
        self._data.append(values.astype(np.float32))

    @property
    def full(self) -> bool:
        return len(self._data) == self.window_size

    @property
    def size(self) -> int:
        return len(self._data)

    def get_window(self) -> np.ndarray:
        """Return current window as (window_size, n_features) array."""
        if not self._data:
            return np.zeros((0, self.n_features), dtype=np.float32)
        return np.stack(list(self._data), axis=0)

    def get_timestamps(self) -> list[datetime]:
        return list(self._timestamps)

    def latest(self) -> np.ndarray | None:
        if self._data:
            return self._data[-1]
        return None

    def clear(self) -> None:
        self._data.clear()
        self._timestamps.clear()

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"SlidingWindowBuffer(window_size={self.window_size}, n_features={self.n_features}, size={self.size})"
