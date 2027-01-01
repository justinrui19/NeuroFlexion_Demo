"""Recordings on disk. Headset sessions and public recordings share one .npz layout.

    eeg          (14, samples) int16, multiply by `scale` for µV, electrode offset included
    cue_sample   sample index at which each instruction appeared
    label        "flex" (imagine closing the hand) or "rest", one per cue
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import CHANNELS, FS


@dataclass
class Recording:
    eeg: np.ndarray                       # (14, samples) float µV
    cues: np.ndarray = field(default_factory=lambda: np.array([], int))
    labels: np.ndarray = field(default_factory=lambda: np.array([], str))
    blocks: np.ndarray | None = None      # which block each cue belongs to
    source: str = ""

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        scale = 0.15                      # covers ±4,900 µV around the channel offset
        offset = np.round(self.eeg.mean(axis=1))
        np.savez_compressed(
            path, eeg=np.clip(np.round((self.eeg - offset[:, None]) / scale), -32768, 32767).astype(np.int16),
            scale=scale, offset=offset, fs=FS, channels=CHANNELS, cue_sample=self.cues, label=self.labels,
            block=self.blocks if self.blocks is not None else np.zeros(len(self.cues), int), source=self.source)


def load(path: str | Path) -> Recording:
    path = Path(path)
    if path.suffix == ".csv":             # timestamp, 14 channels, interpolated flag
        rows = np.loadtxt(path, delimiter=",", skiprows=1)
        return Recording(rows[:, 1:15].T, source=path.stem)
    d = np.load(path)
    if int(d["fs"]) != FS or list(d["channels"]) != CHANNELS:
        raise ValueError(f"{path.name}: expected {FS} Hz and channels {CHANNELS}")
    eeg = d["eeg"] * float(d["scale"])
    if "offset" in d:
        eeg = eeg + d["offset"][:, None]
    return Recording(eeg, d["cue_sample"], d["label"], d["block"] if "block" in d else None, str(d["source"]))
