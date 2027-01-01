"""
Fit the decoder to one person: fine-tune the base EEGNet on their own recordings.

    python -m neuroflexion record        # 4 blocks, about 30 minutes, headset on
    python -m neuroflexion calibrate

Everything is split by block, never by window. Neighbouring windows share most of
their samples, so a random split would test on near copies of the training data.

1  Each block is scored once by a model that never saw it. Those scores give the
   accuracy that is printed and set how readily the glove closes.
2  The final model is fitted on all blocks but the last, which picks the
   checkpoint, and saved to neuroflexion/weights/personal/. `run` and `test` use
   it from then on. If step 1 shows no gain, nothing is saved.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from neuroflexion import DATA, WEIGHTS
from neuroflexion.model import EEGNet
from neuroflexion.recordings import load
from training.fit import Config, balanced, export, scores, train
from training.operating import Trial, choose, outcome, score, trials_of
from training.windows import cut

TUNE = Config(epochs=60, patience=12, lr=5e-4)


@dataclass
class Block:
    X: np.ndarray                # training windows
    y: np.ndarray
    trials: list[Trial]          # the same instructions as the live rule sees them


def base_model() -> EEGNet:
    model = EEGNet()
    model.load_state_dict(torch.load(WEIGHTS / "base" / "eegnet.pt", map_location="cpu", weights_only=True))
    return model.eval()


def fine_tune(fit: list[Block], val: Block) -> EEGNet:
    X, y = np.concatenate([b.X for b in fit]), np.concatenate([b.y for b in fit])
    return train(base_model(), X, y, val.X, val.y, TUNE, log=lambda *a, **k: None)[0]


def personalise(blocks: list[Block], log=lambda text: None) -> tuple[EEGNet, float, dict]:
    """Returns the fitted model, its prior adjustment and the block-wise held-out scores."""
    y, before, after, trials = [], [], [], []
    for k, held in enumerate(blocks):
        val = blocks[(k + 1) % len(blocks)]
        model = fine_tune([b for b in blocks if b is not held and b is not val], val)
        y.append(held.y), before.append(scores(base_model(), held.X)), after.append(scores(model, held.X))
        trials += score(held.trials, lambda W: scores(model, W))
        log(f"  block {k + 1} of {len(blocks)}: {balanced(y[-1], before[-1] >= 0.5):.0%} → {balanced(y[-1], after[-1] >= 0.5):.0%}")
    y, before, after = map(np.concatenate, (y, before, after))
    trained = float(np.mean(np.concatenate([b.y for b in blocks])))
    prior, _ = choose(trials, trained)
    report = {"windows": len(y), "balanced_before": round(balanced(y, before >= 0.5), 4),
              "balanced_after": round(balanced(y, after >= 0.5), 4),
              "trials": {"n": len(trials), **{n: round(v, 4) for n, v in outcome(trials, trained, prior).items()}}}
    return fine_tune(blocks[:-1], blocks[-1]), prior, report


def calibrate(paths: list[str] | None = None):
    files = [Path(p) for p in paths] if paths else sorted((DATA / "sessions").glob("*_record.npz"))
    if not files:
        raise SystemExit("No recordings yet. Put the headset on and run: python -m neuroflexion record")
    blocks = []
    for f in files:
        rec = load(f)
        X, y, trial = cut(rec)
        trials = trials_of(rec)
        for b in np.unique(rec.blocks):
            mine = rec.blocks[trial] == b
            if len(np.unique(y[mine])) == 2:
                blocks.append(Block(X[mine], y[mine], [t for t in trials if rec.blocks[t.index] == b]))
    print(f"{len(files)} recording(s), {len(blocks)} usable blocks, {sum(len(b.y) for b in blocks)} windows")
    if len(blocks) < 3:
        raise SystemExit("At least three blocks are needed: to learn from, to choose the checkpoint, and to test on.")
    print("Held-out accuracy per block, before → after calibration")
    model, prior, report = personalise(blocks, print)
    t = report["trials"]
    print(f"Overall {report['balanced_before']:.0%} → {report['balanced_after']:.0%} balanced. "
          f"With two votes: {t['grasps_detected']:.0%} of grasps detected, {t['rests_kept']:.0%} of rests kept open.")
    if report["balanced_after"] < report["balanced_before"]:
        raise SystemExit("Calibration did not help on held-out blocks, so nothing was changed. "
                         "Check contact with `check` and record another session.")
    if report["balanced_after"] < 0.6:
        print("Below 60 %, so the glove will be unreliable. Check contact with `check` and record another session.")
    X, y = np.concatenate([b.X for b in blocks]), np.concatenate([b.y for b in blocks])
    export(model, WEIGHTS / "personal", X, y, {"name": "personal", "deploy_prior": prior, "held_out": report,
                                               "data": [f.name for f in files]})
    print("Saved. Next: python -m neuroflexion test")
