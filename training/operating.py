"""
Choose how readily the glove closes.

The live rule is fixed: two scores in a row of at least 0.65. What is fitted is
the prior adjustment in front of it, the share of windows assumed to hold a
grasp. Assume too few and the glove never closes. Assume too many and it closes
at rest. It is chosen on trials the model did not learn from: the setting with
the best balanced accuracy among those that keep the hand open in at least 85 %
of rest trials.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from neuroflexion import CTX, FS, HOP
from neuroflexion.decision import TwoVote, adjust_prior
from neuroflexion.filters import decision_window
from neuroflexion.quality import QualityGate
from neuroflexion.recordings import Recording

REST_FLOOR = 0.85
FIRST_VOTE_S, LAST_VOTE_S = 2.5, 4.25   # votes whose window mostly belongs to the instruction
SETTLE = 10 * FS                        # the live system makes no decision before this
GRID = np.round(np.arange(0.10, 0.91, 0.02), 2)


@dataclass
class Trial:
    label: str
    windows: list            # (14, 768) per vote, None where the quality gate refused
    index: int               # position among the recording's instructions


def trials_of(rec: Recording) -> list[Trial]:
    """The windows behind each instruction's votes, on the live half-second grid."""
    gate, hops = QualityGate(), {}
    for end in range(CTX, rec.eeg.shape[1] + 1, HOP):
        w = decision_window(rec.eeg[:, end - CTX:end])
        hops[end] = (w / gate.level).astype(np.float32) if gate.check(w)[0] == "ok" else None
    return [Trial(str(label), [w for end, w in hops.items() if cue + FIRST_VOTE_S * FS <= end <= cue + LAST_VOTE_S * FS], i)
            for i, (cue, label) in enumerate(zip(rec.cues, rec.labels)) if cue >= SETTLE]


def score(trials: list[Trial], scores) -> list[tuple[str, list[float]]]:
    """`scores` maps a batch of windows to grasp probabilities. Refused windows become NaN."""
    flat = [w for t in trials for w in t.windows if w is not None]
    p = iter(scores(np.stack(flat)) if flat else [])
    return [(t.label, [float("nan") if w is None else float(next(p)) for w in t.windows]) for t in trials]


def closes(raw: list[float], trained: float, deployed: float, tau: float = 0.65, votes: int = 2) -> bool:
    """Does the live rule close the hand on these scores?"""
    rule = TwoVote(tau, votes)
    for p in raw:
        if np.isnan(p):
            rule.clear()
        elif rule.update(adjust_prior(p, trained, deployed)) == "flex":
            return True
    return False


def outcome(trials, trained: float, deployed: float, votes: int = 2) -> dict:
    """Grasp trials without a usable window count as misses. Rest trials without one are left out."""
    grasp = [closes(p, trained, deployed, votes=votes) for label, p in trials if label == "flex"]
    rest = [not closes(p, trained, deployed, votes=votes) for label, p in trials if label == "rest" and not np.all(np.isnan(p))]
    g, r = float(np.mean(grasp)), float(np.mean(rest))
    return {"grasps_detected": g, "rests_kept": r, "balanced": (g + r) / 2}


def choose(trials, trained: float) -> tuple[float, dict]:
    table = {float(d): outcome(trials, trained, d) for d in GRID}
    allowed = {d: o for d, o in table.items() if o["rests_kept"] >= REST_FLOOR} or {float(GRID[0]): table[float(GRID[0])]}
    best = max(allowed, key=lambda d: allowed[d]["balanced"])
    return best, table[best]
