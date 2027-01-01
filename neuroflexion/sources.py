"""
Where the EEG comes from. Both sources share one interface:

    available()   samples ready to read now
    read(n)       (14, n) µV, electrode offset included
    cues()        instructions that were just passed, as [(sample, label)]
    contact()     contact quality per channel, 0-100 %, or None when unknown

Headset   the EPOC X, live. EmotivPRO publishes it over Lab Streaming Layer as
          "EmotivDataStream-EEG". Channels are matched by name, so the order or
          number of extra columns in the stream does not matter.
Replay    a recording played back at 256 Hz through the same path.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

from . import CHANNELS, FS, N_CH
from .recordings import load

os.environ.setdefault("LSLAPICFG", str(Path(__file__).with_name("lsl.cfg")))   # read when pylsl loads

EEG_STREAM = "EmotivDataStream-EEG"
CONTACT_STREAM = "EmotivDataStream-Contact-Quality"
GAP_S = 0.25          # a hole this long in the sample clock restarts the filters
SILENCE_S = 1.0       # nothing received for this long counts as a lost headset


class SignalLost(Exception):
    """The stream stopped or skipped; buffered signal can no longer be trusted."""


def _labels(info) -> list[str]:
    channel, out = info.desc().child("channels").child("channel"), []
    for _ in range(info.channel_count()):
        out.append(channel.child_value("label").strip().upper())
        channel = channel.next_sibling("channel")
    return out


def _columns(labels: list[str]) -> list[int]:
    missing = [c for c in CHANNELS if labels.count(c) != 1]
    if missing:
        raise RuntimeError(f"EEG stream has no single channel named {', '.join(missing)}. It offers: {labels}")
    return [labels.index(c) for c in CHANNELS]


class Headset:
    name = "live"
    live = True

    def __init__(self, stream: str = EEG_STREAM):
        self.stream = stream
        self._inlet = self._contact_inlet = None
        self._buf = np.empty((N_CH, 0))
        self._contact: list[float] | None = None
        self._last_stamp: float | None = None
        self._last_rx = 0.0

    @property
    def connected(self) -> bool:
        return self._inlet is not None

    def connect(self, timeout: float = 2.0) -> bool:
        """Look for the EmotivPRO outlet. Blocking, so the server calls it from a worker thread."""
        from pylsl import StreamInlet, resolve_byprop

        found = resolve_byprop("name", self.stream, timeout=timeout)
        if not found:
            return False
        inlet = StreamInlet(found[0], max_buflen=10, recover=False)
        info = inlet.info(timeout=5)
        if round(info.nominal_srate()) != FS:
            raise RuntimeError(f"EmotivPRO is sending {info.nominal_srate():g} Hz. Set the EPOC X to 256 Hz.")
        self._pick = _columns(_labels(info))
        inlet.open_stream(timeout=5)
        contact = resolve_byprop("name", CONTACT_STREAM, timeout=0.5)
        if contact:
            self._contact_inlet = StreamInlet(contact[0], max_buflen=2)
            self._contact_pick = _columns(_labels(self._contact_inlet.info(timeout=5)))
        self._buf, self._last_stamp, self._last_rx = np.empty((N_CH, 0)), None, time.monotonic()
        self._inlet = inlet
        return True

    def _lost(self, why: str):
        self._inlet = self._contact_inlet = self._contact = None
        self._buf = np.empty((N_CH, 0))
        raise SignalLost(why)

    def available(self) -> int:
        try:
            chunk, stamps = self._inlet.pull_chunk(timeout=0.0, max_samples=FS)
        except Exception as e:   # pylsl raises LostError when EmotivPRO stops the outlet
            self._lost(str(e) or "stream closed")
        now = time.monotonic()
        if chunk:
            x = np.asarray(chunk, float)[:, self._pick].T
            t = np.asarray(stamps if self._last_stamp is None else [self._last_stamp, *stamps])
            self._last_stamp, self._last_rx = stamps[-1], now
            if not np.isfinite(x).all():
                raise SignalLost("invalid samples")
            if np.diff(t).max(initial=0) > GAP_S:
                self._buf = x
                raise SignalLost(f"{np.diff(t).max():.2f} s missing from the stream")
            self._buf = np.c_[self._buf, x]
        elif now - self._last_rx > SILENCE_S:
            self._lost("no data from the headset")
        return self._buf.shape[1]

    def read(self, n: int) -> np.ndarray:
        out, self._buf = self._buf[:, :n], self._buf[:, n:]
        return out

    def cues(self):
        return []

    def contact(self) -> list[float] | None:
        if self._contact_inlet is not None:
            try:
                row, _ = self._contact_inlet.pull_chunk(timeout=0.0, max_samples=8)
            except Exception:
                self._contact_inlet = self._contact = None
                return None
            if row:      # EMOTIV reports 0 (no contact) to 4 (good)
                self._contact = [round(25 * float(row[-1][i])) for i in self._contact_pick]
        return self._contact


class Replay:
    name = "replay"
    live = False
    connected = True

    def __init__(self, path: str | Path, speed: float = 1.0):
        self.rec = load(path)
        self.title = self.rec.source or Path(path).stem
        self.speed = speed
        self._pos, self._cue, self._start = 0, 0, None

    def connect(self, timeout: float = 0) -> bool:
        return True

    def available(self) -> int:
        if self._start is None:
            self._start = time.perf_counter()
        due = int((time.perf_counter() - self._start) * FS * self.speed)
        return max(0, min(due, self.rec.eeg.shape[1]) - self._pos)

    @property
    def finished(self) -> bool:
        return self._pos >= self.rec.eeg.shape[1]

    def read(self, n: int) -> np.ndarray:
        out = self.rec.eeg[:, self._pos:self._pos + n]
        self._pos += out.shape[1]
        return out

    def cues(self):
        out = []
        while self._cue < len(self.rec.cues) and self.rec.cues[self._cue] < self._pos:
            out.append((int(self.rec.cues[self._cue]), str(self.rec.labels[self._cue])))
            self._cue += 1
        return out

    def contact(self):
        return None
