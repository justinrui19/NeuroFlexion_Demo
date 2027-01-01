"""
Signal cleaning: 1-40 Hz band-pass, 60 Hz notch, common average reference.

The same filters run in two modes:

* `clean`            zero-phase (forward, then backward) on a buffered window.
                     Used for training and for every live decision. No phase
                     distortion, and it still works live because the buffer only
                     holds past samples.
* `StreamingCleaner` causal, with state carried between blocks. Used only to
                     draw the live traces.

Filters are stored as second-order sections. A band-pass this close to 0 Hz is
numerically fragile in (b, a) form.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as sps

from . import FS, WIN

BAND = (1.0, 40.0)      # keeps mu (8-12 Hz) and beta (13-30 Hz) well inside the edges
ORDER = 4               # flat pass-band; settles within the 2 s that are discarded
NOTCH_HZ, NOTCH_Q = 60.0, 30.0

_BANDPASS = sps.butter(ORDER, BAND, btype="bandpass", fs=FS, output="sos")
_NOTCH = sps.tf2sos(*sps.iirnotch(NOTCH_HZ, NOTCH_Q, fs=FS))
_MU_BETA = sps.butter(ORDER, (8.0, 30.0), btype="bandpass", fs=FS, output="sos")


def car(x: np.ndarray) -> np.ndarray:
    """Common average reference: remove what all sensors share at each instant."""
    return x - x.mean(axis=-2, keepdims=True)


def clean(x: np.ndarray) -> np.ndarray:
    """Zero-phase band-pass, notch and CAR. x: (..., channels, samples) in µV, offset included."""
    y = sps.sosfiltfilt(_BANDPASS, x, axis=-1)
    return car(sps.sosfiltfilt(_NOTCH, y, axis=-1))


def decision_window(context: np.ndarray) -> np.ndarray:
    """5 s of raw EEG in, the last 3 s cleaned out. Filter edge effects stay in the discarded part."""
    return clean(context)[..., -WIN:]


def mu_beta(x: np.ndarray) -> np.ndarray:
    """Zero-phase 8-30 Hz band-pass."""
    return sps.sosfiltfilt(_MU_BETA, x, axis=-1)


class _Section:
    def __init__(self, sos):
        self.sos, self.state = sos, None

    def __call__(self, x):
        if self.state is None:
            # Start from the steady state of the first sample, otherwise the
            # ~4000 µV electrode offset rings for seconds.
            self.state = sps.sosfilt_zi(self.sos)[:, None, :] * x[None, :, :1]
        y, self.state = sps.sosfilt(self.sos, x, axis=-1, zi=self.state)
        return y


class StreamingCleaner:
    """Block-by-block version of `clean` that returns every stage for the display."""

    def __init__(self):
        self._bandpass, self._notch = _Section(_BANDPASS), _Section(_NOTCH)

    def push(self, block: np.ndarray) -> dict[str, np.ndarray]:
        bp = self._bandpass(block)
        nt = self._notch(bp)
        return {"raw": block, "bandpass": bp, "notch": nt, "car": car(nt)}
