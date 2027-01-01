"""Who the model learns from, who selects the checkpoint, and who it is tested on.

The split is by person. Nobody in the test group contributes a single sample to
training, checkpoint selection or any design choice.
"""

import numpy as np

from training.download import SUBJECTS

_order = np.random.default_rng(2026).permutation(SUBJECTS)
TEST = sorted(int(s) for s in _order[:16])
VAL = sorted(int(s) for s in _order[16:30])
TRAIN = sorted(int(s) for s in _order[30:])
