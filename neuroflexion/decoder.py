"""
The live decoder: raw EEG blocks in, grasp decisions out.

Decision path, every 0.5 s
    last 5 s raw → zero-phase 1-40 Hz, 60 Hz notch, CAR → last 3 s (14 × 768)
    → quality gate → EEGNet → prior adjustment → two votes at 0.65

Display path, every block
    the same filters run causally so the screen can show every stage live, plus
    8-30 Hz power against rest (head map), the FC5 spectrum and a deviation-from-
    rest trace (Mahalanobis distance of CSP features)

Resting references only adapt while the hand is open and no instruction or
grasp happened in the last 6 s, so imagery never becomes its own baseline.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy import signal as sps
from scipy.stats import chi2

from . import CTX, FS, HOP, N_CH, WEIGHTS, ch, csp
from .decision import TwoVote, adjust_prior
from .filters import StreamingCleaner, decision_window, mu_beta
from .quality import QualityGate

MONITOR = FS // 8              # head map and deviation trace at 8 Hz
RING = 12 * FS
SHOW_AFTER = 4 * FS            # hide the display filters' start-up transient
DECIDE_AFTER = 10 * FS         # let the session level settle before the first decision
MAX_BAD_HOPS = 4               # 2 s without a usable window opens the hand


class Classifier:
    """EEGNet through ONNX Runtime."""

    def __init__(self, folder: Path | None = None):
        personal = WEIGHTS / "personal"
        self.folder = folder or (personal if (personal / "eegnet.onnx").exists() else WEIGHTS / "base")
        self.meta = json.loads((self.folder / "eegnet.json").read_text())
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self._session = ort.InferenceSession(str(self.folder / "eegnet.onnx"), options, providers=["CPUExecutionProvider"])
        self.name = f"EEGNet · {self.meta['name']}"

    def raw_score(self, window: np.ndarray) -> float:
        """Grasp probability as trained. `window` is in session levels."""
        z = self._session.run(None, {"eeg": window[None].astype(np.float32)})[0][0]
        return float(1 / (1 + np.exp(z[0] - z[1])))

    def score(self, window: np.ndarray) -> float:
        return adjust_prior(self.raw_score(window), self.meta["train_prior"], self.meta["deploy_prior"])


class Decoder:
    def __init__(self, classifier: Classifier, tau: float = 0.65, votes: int = 2):
        self.clf = classifier
        self.rule = TwoVote(tau, votes)
        meta = classifier.meta
        self._W = np.asarray(meta["csp"])
        self._rest0 = np.asarray(meta["rest_mean"]), np.asarray(meta["rest_cov"])
        self.deviation_limit = float(np.sqrt(chi2.ppf(0.997, len(self._W))))
        self.sample = 0
        self.timing = {"preprocess": 0.0, "inference": 0.0}
        self.restart()

    def restart(self):
        """Forget all buffered signal, e.g. after the headset dropped out."""
        self._raw = np.zeros((N_CH, RING))
        self._clean = np.zeros((N_CH, RING))
        self._display = StreamingCleaner()
        self.gate = QualityGate()
        self.rule.reset()
        self._origin = self.sample
        self._since_hop = self._since_monitor = self._monitors = self._bad = 0
        self._active_at = -10 ** 9
        self._power_mean = self._psd_rest = None
        self._quiet = 0
        self._rest_mean, self._rest_cov = self._rest0[0].copy(), self._rest0[1].copy()

    @property
    def age(self) -> int:
        return self.sample - self._origin

    @property
    def ready(self) -> bool:
        return self.age >= DECIDE_AFTER

    def mark_active(self):
        """A grasp instruction just appeared: freeze the resting references."""
        self._active_at = self.sample

    def push(self, block: np.ndarray) -> list[dict]:
        """Feed (14, n) µV, n ≤ 32. Returns display and decision messages."""
        stages = self._display.push(block)
        n = block.shape[1]
        for ring, new in ((self._raw, block), (self._clean, stages["car"])):
            ring[:, :-n] = ring[:, n:]
            ring[:, -n:] = new
        self.sample += n
        out = []
        if self.age > SHOW_AFTER:
            out.append({"type": "samples", "sample": self.sample - n,
                        **{name: np.round(x, 2).tolist() for name, x in stages.items()}})
        self._since_monitor += n
        self._since_hop += n
        if self._since_monitor >= MONITOR:
            self._since_monitor -= MONITOR
            if self.age > SHOW_AFTER + 2 * FS:
                out += self._monitor()
        if self._since_hop >= HOP:
            self._since_hop -= HOP
            if self.age >= CTX:
                out.append(self._decide())
        return out

    # ------------------------------------------------------------ decisions --
    def _decide(self) -> dict:
        t0 = time.perf_counter()
        window = decision_window(self._raw[:, -CTX:])
        quality, peak = self.gate.check(window)
        t1 = time.perf_counter()
        before = self.rule.state
        msg = {"type": "hop", "sample": self.sample, "p_flex": None, "quality": quality, "peak_uv": round(peak, 1),
               "level_uv": round(self.gate.level, 2) if self.gate.level else None,
               "run": 0, "pred": 0, "above": False}
        if quality != "ok" or not self.ready:
            # No decision on bad signal. A hand that is closed opens again if it lasts.
            self.rule.clear()
            self._bad = self._bad + 1 if quality != "ok" else 0
            if self._bad >= MAX_BAD_HOPS and self.rule.state == "flex":
                self.rule.reset()
                msg["reason"] = "no usable signal"
        else:
            self._bad = 0
            p = self.clf.score(window / self.gate.level)
            t2 = time.perf_counter()
            self.rule.update(p)
            self.timing = {"preprocess": (t1 - t0) * 1e3, "inference": (t2 - t1) * 1e3}
            msg.update(p_flex=round(p, 4), run=self.rule.run, pred=int(p >= 0.5), above=self.rule.vote(p) is not None)
        if self.rule.state != before:
            msg["transition"] = self.rule.state
        if self.rule.state == "flex":
            self._active_at = self.sample
        return {**msg, "state": self.rule.state, "lat": dict(self.timing)}

    # -------------------------------------------------------------- display --
    def _monitor(self) -> list[dict]:
        self._monitors += 1
        band = mu_beta(self._clean[:, -3 * FS:])[:, -int(1.5 * FS):]
        power = np.log(np.mean(band ** 2, axis=-1) + 1e-9)
        if self._power_mean is None:
            self._power_mean = power.copy()
        change = (np.exp(power - self._power_mean) - 1) * 100
        f = csp.features(band[None], self._W)[0]
        d = f - self._rest_mean
        distance = float(np.sqrt(d @ np.linalg.solve(self._rest_cov, d)))
        quiet = self.sample - self._active_at > 6 * FS
        if quiet:
            self._quiet += 1                          # average the first readings, then follow slowly
            self._power_mean += max(0.02, 1 / (self._quiet + 1)) * (power - self._power_mean)
            self._rest_mean = self._rest_mean + 0.01 * d
            self._rest_cov = 0.99 * self._rest_cov + 0.01 * np.outer(d, d) + 1e-6 * np.eye(len(d))
        out = [{"type": "monitor", "sample": self.sample, "dev": round(distance, 3), "dev_crit": self.deviation_limit,
                "erd_pct": np.round(change, 1).tolist()}]
        if self._monitors % 2 == 0:
            fr, pw = sps.welch(self._clean[ch("FC5"), -2 * FS:], FS, nperseg=FS)
            keep = (fr >= 1) & (fr <= 40)
            pw = pw[keep]
            if self._psd_rest is None:
                self._psd_rest = pw.copy()
            elif quiet:
                self._psd_rest += max(0.03, 2 / (self._quiet + 2)) * (pw - self._psd_rest)
            out.append({"type": "psd", "f": fr[keep].tolist(), "p": np.round(pw, 4).tolist(),
                        "base": np.round(self._psd_rest, 4).tolist()})
        return out
