"""
Score decisions against instructions.

    grasp trial   success when the decoder closes the hand while the instruction is shown
    rest trial    success when no grasp starts and the hand is open when it ends

The decoder looks back three seconds, so a grasp that lands within one second of
the instruction ending still belongs to that instruction.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from . import FS

GRACE = FS


@dataclass
class Trial:
    label: str
    start: int
    end: int
    closed_at: int | None = None    # when a grasp started during this trial
    closed: bool = False            # hand state at the latest decision
    scored: int = 0            # windows the model scored during the trial
    rejected: int = 0          # windows the quality gate refused

    @property
    def correct(self) -> bool:
        if self.label == "flex":
            return self.closed_at is not None
        return self.closed_at is None and not self.closed


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % confidence interval for k successes out of n."""
    if n == 0:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


class Score:
    def __init__(self):
        self.trials: list[Trial] = []
        self.idle_samples = 0      # open-hand time outside grasp instructions
        self.false_grasps = 0

    def cue(self, label: str, start: int, seconds: float):
        self.trials.append(Trial(label, start, start + int(seconds * FS)))

    def _trial_at(self, sample: int) -> Trial | None:
        recent = self.trials[-2:]
        for t in recent:           # a grasp trial that just ended without a decision keeps its grace second
            if t.label == "flex" and t.closed_at is None and t.end < sample <= t.end + GRACE:
                return t
        return next((t for t in reversed(recent) if t.start < sample <= t.end), None)

    def hop(self, msg: dict, hop_samples: int) -> dict | None:
        """Feed every decision message. Returns how a new grasp was scored, if there was one."""
        sample = msg["sample"]
        trial = self._trial_at(sample)
        if trial is None or trial.label == "rest":
            self.idle_samples += hop_samples
        if trial is not None:
            trial.closed = msg["state"] == "flex"
            if msg["p_flex"] is None:
                trial.rejected += 1
            else:
                trial.scored += 1
        if msg.get("transition") != "flex":
            return None
        if trial is not None and trial.closed_at is None:
            trial.closed_at = sample
            if trial.label == "flex":
                return {"kind": "hit", "latency_ms": round((sample - trial.start) / FS * 1e3)}
        if trial is not None and trial.label == "flex":
            return {"kind": "repeat"}
        self.false_grasps += 1
        return {"kind": "false grasp"}

    def summary(self, now: int | None = None) -> dict:
        done = [t for t in self.trials if now is None or now > t.end + (GRACE if t.label == "flex" else 0) or
                (t.closed_at is not None)]
        grasp, rest = [t for t in done if t.label == "flex"], [t for t in done if t.label == "rest"]
        tp, tn = sum(t.correct for t in grasp), sum(t.correct for t in rest)
        out = {"trials": len(done), "grasps": len(grasp), "grasps_detected": tp, "rests": len(rest), "rests_kept": tn,
               "false_grasps": self.false_grasps, "fa_per_min": None, "accuracy": None}
        minutes = self.idle_samples / FS / 60
        if minutes >= 0.5:
            out["fa_per_min"] = self.false_grasps / minutes
        if grasp and rest:
            n = len(done)
            acc = (tp + tn) / n
            lo, hi = wilson(tp + tn, n)
            fp, fn = len(rest) - tn, len(grasp) - tp
            chance = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / n ** 2
            out.update(accuracy=acc, ci95=[round(lo, 4), round(hi, 4)], balanced=(tp / len(grasp) + tn / len(rest)) / 2,
                       kappa=(acc - chance) / (1 - chance) if chance < 1 else 0.0, itr=itr(acc, self._period()))
        delays = [(t.closed_at - t.start) / FS for t in grasp if t.closed_at]
        out["latency_s"] = round(sum(delays) / len(delays), 2) if delays else None
        return out

    def _period(self) -> float:
        starts = [t.start for t in self.trials]
        return (starts[-1] - starts[0]) / (len(starts) - 1) / FS if len(starts) > 1 else 7.0

    def table(self) -> list[dict]:
        return [{**asdict(t), "correct": t.correct} for t in self.trials]


def itr(p: float, seconds: float) -> float:
    """Wolpaw information transfer rate for two choices, bits per minute."""
    if p <= 0.5:
        return 0.0
    bits = 1.0 if p >= 1 else 1 + p * math.log2(p) + (1 - p) * math.log2(1 - p)
    return bits * 60 / seconds
