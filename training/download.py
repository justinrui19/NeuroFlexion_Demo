"""
Download the motor-imagery recordings the base model is trained on.

Dataset: EEG Motor Movement/Imagery Dataset v1.0.0 (PhysioNet, ODC-By 1.0).
109 volunteers, 64 electrodes at 160 Hz, real recordings of people imagining
opening and closing a fist. The 64-electrode cap contains all 14 EPOC X
positions, so each run is reduced to those 14 channels, resampled to 256 Hz and
stored in the same format the headset recorder writes.

    python -m training.download            # about 1.8 GB over the network, 0.5 GB kept

Runs used per person
    R01            eyes open, no task         (false grasps per minute)
    R04 R08 R12    imagined left / right fist (T1, T2) and rest (T0)
    R06 R10 R14    imagined both fists (T1) and rest (T0); feet trials (T2) are dropped
"""

from __future__ import annotations

import argparse
import re
import sys
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy import signal as sps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neuroflexion import CHANNELS, DATA, FS  # noqa: E402

URL = "https://physionet-open.s3.amazonaws.com/eegmmidb/1.0.0/S{s:03d}/S{s:03d}R{r:02d}.edf"
OUT = DATA / "physionet"
RUNS = (1, 4, 6, 8, 10, 12, 14)
# These five were recorded with different timing or sampling rates.
EXCLUDED = {88, 89, 92, 100, 104}
SUBJECTS = [s for s in range(1, 110) if s not in EXCLUDED]
LR_RUNS, BOTH_RUNS = {4, 8, 12}, {6, 10, 14}


def read_edf(raw: bytes):
    """Minimal EDF+ reader: returns {label: microvolts}, sampling rate, [(onset_s, text)]."""
    ns = int(raw[252:256])
    n_rec, rec_s = int(raw[236:244]), float(raw[244:252])
    head = raw[256:256 + 256 * ns].decode("latin-1")

    def column(offset, width):
        return [head[offset * ns + i * width:offset * ns + (i + 1) * width].strip() for i in range(ns)]

    labels = column(0, 16)
    pmin, pmax = np.array(column(104, 8), float), np.array(column(112, 8), float)
    dmin, dmax = np.array(column(120, 8), float), np.array(column(128, 8), float)
    spr = np.array(column(216, 8), int)
    data = np.frombuffer(raw, "<i2", offset=256 * (ns + 1)).reshape(n_rec, spr.sum())
    edges = np.r_[0, np.cumsum(spr)]
    signals, events = {}, []
    for i, label in enumerate(labels):
        block = data[:, edges[i]:edges[i + 1]]
        if "Annotations" in label:
            for rec in block:
                for onset, text in re.findall(r"\+([\d.]+)(?:\x15[\d.]+)?\x14([^\x14\x00]+)\x14", rec.tobytes().decode("latin-1")):
                    events.append((float(onset), text))
        else:
            gain = (pmax[i] - pmin[i]) / (dmax[i] - dmin[i])
            signals[label.strip(". ").upper()] = (block.reshape(-1) - dmin[i]) * gain + pmin[i]
            fs = spr[i] / rec_s
    return signals, fs, events


def label_of(run: int, code: str):
    if code == "T0":
        return "rest"
    if run in LR_RUNS or (run in BOTH_RUNS and code == "T1"):
        return "flex"
    return None


def fetch(subject: int, run: int) -> str:
    path = OUT / f"S{subject:03d}R{run:02d}.npz"
    if path.exists():
        return "kept"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(URL.format(s=subject, r=run), timeout=60) as r:
                raw = r.read()
            break
        except OSError:
            if attempt == 3:
                raise
    signals, fs, events = read_edf(raw)
    if fs != 160:
        return f"skipped ({fs} Hz)"
    x = np.stack([signals[c] for c in CHANNELS])
    x = sps.resample_poly(x, 8, 5, axis=-1)  # 160 → 256 Hz
    marks = [(int(round(t * FS)), lab) for t, code in events if run != 1 and (lab := label_of(run, code))]
    np.savez_compressed(path, eeg=np.round(x * 10).astype(np.int16), scale=0.1, fs=FS, channels=CHANNELS,
                        cue_sample=np.array([m[0] for m in marks], int), label=np.array([m[1] for m in marks], str),
                        source=f"PhysioNet EEGMMIDB S{subject:03d}R{run:02d}")
    return "saved"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subjects", type=int, nargs="*", default=SUBJECTS)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(s, r) for s in a.subjects for r in RUNS]
    with ProcessPoolExecutor(a.workers) as pool:
        futures = {pool.submit(fetch, *j): j for j in jobs}
        for k, f in enumerate(as_completed(futures), 1):
            s, r = futures[f]
            result = f.result()
            if k % 50 == 0 or "skipped" in result:
                print(f"{k}/{len(jobs)}  S{s:03d}R{r:02d} {result}", flush=True)
    print(f"{len(list(OUT.glob('*.npz')))} runs in {OUT}")


if __name__ == "__main__":
    main()
