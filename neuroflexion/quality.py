"""
Signal-quality gate. Every window is checked before the model sees it.

level     typical cleaned amplitude of the session: the median channel RMS, tracked
          over the last minute. An EPOC X with good contact sits near 10 µV. Windows
          are divided by it, so the model sees the same scale on every day, head
          and amplifier while the drop in rhythm within a window is preserved.
artifact  any sample beyond 10 × the level (±100 µV at the usual 10 µV): a blink,
          jaw clench or movement.
weak      median channel RMS below 3 µV: the sensors are dry or not touching.
"""

from __future__ import annotations

from collections import deque

import numpy as np

PEAK_LIMIT = 10.0       # × level
WEAK_UV = 3.0
TRACK_WINDOWS = 120     # one minute of decisions


def level_of(window: np.ndarray) -> float:
    return float(np.median(window.std(axis=-1)))


class QualityGate:
    def __init__(self):
        self._levels: deque[float] = deque(maxlen=TRACK_WINDOWS)

    @property
    def level(self) -> float | None:
        return float(np.median(self._levels)) if self._levels else None

    def check(self, window: np.ndarray) -> tuple[str, float]:
        """Returns ("ok" | "weak" | "artifact", peak in µV)."""
        rms, peak = level_of(window), float(np.abs(window).max())
        if rms < WEAK_UV:
            return "weak", peak
        self._levels.append(rms)
        return ("artifact" if peak > PEAK_LIMIT * self.level else "ok"), peak

    def reset(self):
        self._levels.clear()
