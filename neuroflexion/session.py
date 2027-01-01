"""
Guided sessions. Instructions appear in the console while the EEG is recorded.

    check    60 s: eyes open, eyes closed, imagine a grasp, relax. Confirms the
             headset picks up a real brain rhythm before anything else is trusted.
    record   4 blocks of 60 shuffled trials, half grasp and half rest. Training
             data for personal calibration. The glove stays open.
    test     64 shuffled trials, 32 grasp and 32 rest, with the full system live.
             Every trial is scored and the result is saved.

One trial: 1 s get ready, 4 s instruction, 2 s relax.

All timing runs on the EEG sample clock, so an instruction and the samples it
belongs to cannot drift apart.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import signal as sps

from . import CHANNELS, DATA, FS, N_CH, ROOT, ch
from .decoder import Decoder
from .filters import decision_window
from .quality import WEAK_UV, level_of
from .recordings import Recording
from .scoring import Score

READY_S, CUE_S, RELAX_S = 1.0, 4.0, 2.0
BREAK_S = 30.0
ALPHA_PASS = 1.2          # closing the eyes must raise 8-12 Hz power at O1/O2 by at least this much

SESSIONS = DATA / "sessions"
RESULTS = ROOT / "results"


@dataclass(frozen=True)
class Step:
    kind: str              # settle ready flex rest relax break open closed imagine
    seconds: float
    trial: int = 0
    block: int = 0


def shuffled_trials(n: int, rng) -> list[str]:
    labels = ["flex"] * (n // 2) + ["rest"] * (n - n // 2)
    rng.shuffle(labels)
    return labels


def plan(mode: str, trials: int, blocks: int, seed: int | None = None) -> list[Step]:
    rng = np.random.default_rng(seed)
    if mode == "check":
        return [Step(k, 15.0) for k in ("open", "closed", "imagine", "relax")]
    steps, k = [], 0
    for b in range(blocks):
        if b:
            steps.append(Step("break", BREAK_S, k, b))
        for label in shuffled_trials(trials, rng):
            k += 1
            steps += [Step("ready", READY_S, k, b), Step(label, CUE_S, k, b), Step("relax", RELAX_S, k, b)]
    return steps


class Session:
    """Drives one guided session. The server calls `advance` after every block of samples."""

    def __init__(self, mode: str, decoder: Decoder, emit, glove, trials: int, blocks: int, seed: int | None = None):
        self.mode, self.decoder, self.emit, self.glove = mode, decoder, emit, glove
        self.steps = plan(mode, trials, blocks, seed)
        self.total = trials * blocks if mode != "check" else len(self.steps)
        self.score = Score()
        self.state = "waiting"             # waiting for Space → settling → running → done
        self._i = -1
        self._ends = 0
        self._chunks: list[np.ndarray] = []
        self._kept = 0                      # samples recorded so far
        self._cues: list[tuple[int, str, int]] = []
        self._levels: list[float] = []
        self._stamp = time.strftime("%Y-%m-%d_%H%M")
        self.result: dict | None = None

    @property
    def active(self) -> bool:
        return self.state in ("settling", "running")

    @property
    def step(self) -> Step | None:
        return self.steps[self._i] if self.state == "running" else None

    def describe(self) -> dict:
        s = self.step
        return {"type": "session", "mode": self.mode, "state": self.state, "total": self.total,
                "step": s.kind if s else None, "seconds": s.seconds if s else None,
                "trial": s.trial if s else 0, "block": s.block + 1 if s else 0, "result": self.result}

    def begin(self):
        if self.state == "waiting":
            self.state = "settling"
            self.emit(self.describe())

    def abort(self):
        if self.active:
            self._finish(aborted=True)

    # ------------------------------------------------------------------ flow --
    def advance(self, block: np.ndarray):
        if not self.active:
            return
        self._chunks.append(np.array(block))
        self._kept += block.shape[1]
        now = self.decoder.sample
        if self.state == "settling":
            if self.decoder.ready:
                self.state = "running"
                self._enter(self._i + 1)
        elif now >= self._ends:
            self._enter(self._i + 1)

    def _enter(self, i: int):
        if i >= len(self.steps):
            self._finish()
            return
        now = self.decoder.sample
        self._i, step = i, self.steps[i]
        self._ends = now + int(step.seconds * FS)
        if step.kind in ("flex", "rest") and self.mode == "test":
            # Every instruction starts from an open hand, so one grasp cannot count twice.
            if self.decoder.rule.state == "flex":
                self.glove.open_hand()
                self.emit({"type": "event", "kind": "command", "cmd": "0", "sample": now})
            self.decoder.rule.reset()
        if step.kind in ("flex", "rest"):
            self._cues.append((self._kept, step.kind, step.block))
            if step.kind == "flex":
                self.decoder.mark_active()
            if self.mode == "test":
                self.score.cue(step.kind, now, step.seconds)
            self.emit({"type": "event", "kind": "cue", "label": step.kind, "sample": now})
        elif self.mode == "check":
            self._cues.append((self._kept, step.kind, 0))
            if step.kind == "imagine":
                self.decoder.mark_active()
        elif step.kind == "break" and self.mode == "record":
            self._save()                    # a finished block is never lost
        self.emit(self.describe())

    def signal_lost(self):
        """Headset dropped out: throw away the current trial and redo it once the signal is back."""
        if self.state != "running":
            return
        if self.mode == "check":
            self._i, self._cues, self._chunks, self._kept = -1, [], [], 0
        else:
            step = self.steps[self._i]
            while self._i > 0 and self.steps[self._i].kind != "ready":
                self._i -= 1
            if step.kind in ("flex", "rest", "relax") and self._cues:
                self._cues.pop()
                if self.mode == "test" and self.score.trials:
                    self.score.trials.pop()
            self._i -= 1
        self.state = "settling"
        self.emit(self.describe())

    def hop(self, msg: dict, hop_samples: int) -> dict | None:
        return self.score.hop(msg, hop_samples) if self.mode == "test" and self.state == "running" else None

    # --------------------------------------------------------------- results --
    def recording(self) -> Recording:
        eeg = np.concatenate(self._chunks, axis=1) if self._chunks else np.empty((N_CH, 0))
        return Recording(eeg, np.array([c[0] for c in self._cues], int), np.array([c[1] for c in self._cues], str),
                         np.array([c[2] for c in self._cues], int), source=f"{self.mode} {self._stamp}")

    def _save(self) -> Path:
        path = SESSIONS / f"{self._stamp}_{self.mode}.npz"
        self.recording().save(path)
        return path

    def _finish(self, aborted: bool = False):
        self.state = "done"
        self.glove.open_hand()
        self.result = {"aborted": aborted}
        if self._cues:
            path = self._save()
            self.result["recording"] = str(path.relative_to(ROOT))
            if self.mode == "check" and not aborted:
                self.result.update(check_report(self.recording()))
            elif self.mode == "test":
                self.result.update(self.score.summary())
            elif self.mode == "record":
                self.result["trials"] = len(self._cues)
            if self.mode in ("check", "test"):
                RESULTS.mkdir(exist_ok=True)
                report = {"mode": self.mode, "date": self._stamp, "model": self.decoder.clf.meta["name"],
                          "tau": self.decoder.rule.tau, "votes": self.decoder.rule.votes, "glove": self.glove.state,
                          **self.result, "trial_table": self.score.table()}
                (RESULTS / f"{self._stamp}_{self.mode}.json").write_text(json.dumps(report, indent=1))
        self.emit(self.describe())


def check_report(rec: Recording) -> dict:
    """Alpha ratio at O1/O2, sensor strength and the mu/beta change at FC5/FC6."""
    n = 15 * FS
    part = {label: rec.eeg[:, c:c + n] for c, label in zip(rec.cues, rec.labels)}

    def power(x, lo, hi, channels):
        x = x[[ch(c) for c in channels]]
        f, p = sps.welch(x - x.mean(axis=1, keepdims=True), FS, nperseg=FS)
        return float(p[:, (f >= lo) & (f <= hi)].mean())

    alpha = power(part["closed"], 8, 12, ("O1", "O2")) / power(part["open"], 8, 12, ("O1", "O2"))
    change = {c: round(100 * (power(part["imagine"], 8, 30, (c,)) / power(part["relax"], 8, 30, (c,)) - 1), 1)
              for c in ("FC5", "FC6")}
    windows = [decision_window(rec.eeg[:, e - 5 * FS:e]) for e in range(5 * FS, rec.eeg.shape[1], FS)]
    rms = np.median([w.std(axis=1) for w in windows], axis=0)
    level = float(np.median([level_of(w) for w in windows]))
    weak = [c for c, r in zip(CHANNELS, rms) if r < WEAK_UV]
    return {"alpha_ratio": round(alpha, 2), "level_uv": round(level, 1), "weak_channels": weak,
            "mu_beta_change_pct": change, "passed": bool(alpha >= ALPHA_PASS and level >= WEAK_UV)}
