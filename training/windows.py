"""Cut recordings into the exact windows the live decoder sees."""

from __future__ import annotations

import numpy as np

from neuroflexion import CTX, FS
from neuroflexion.filters import decision_window
from neuroflexion.quality import PEAK_LIMIT, level_of
from neuroflexion.recordings import Recording

# Decision times, in seconds after the instruction. A flex window ending at 2.5 s
# holds 2.5 s of imagery; one ending at 4 s is imagery from edge to edge.
FLEX_ENDS = (2.5, 3.25, 4.0)
REST_ENDS = (3.0, 3.5, 4.0)
IDLE_STEP_S = 4.0       # uncued recordings (eyes open, no task) become rest windows


def cut(rec: Recording):
    """Returns windows (n, 14, 768) in units of the session level, labels, trial index."""
    ends, y, trial = [], [], []
    for i, (cue, label) in enumerate(zip(rec.cues, rec.labels)):
        for e in FLEX_ENDS if label == "flex" else REST_ENDS:
            ends.append(int(cue + e * FS)), y.append(int(label == "flex")), trial.append(i)
    if len(rec.cues) == 0:
        for k, end in enumerate(range(CTX, rec.eeg.shape[1], int(IDLE_STEP_S * FS))):
            ends.append(end), y.append(0), trial.append(k)
    ends, y, trial = map(np.asarray, (ends, y, trial))
    ok = (ends >= CTX) & (ends <= rec.eeg.shape[1])
    ends, y, trial = ends[ok], y[ok], trial[ok]
    W = np.stack([decision_window(rec.eeg[:, e - CTX:e]) for e in ends])
    W /= np.median([level_of(w) for w in W])
    keep = np.abs(W).max(axis=(1, 2)) <= PEAK_LIMIT
    return W[keep].astype(np.float32), y[keep], trial[keep]
