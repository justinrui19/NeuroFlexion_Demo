"""
Train the base EEGNet on imagined-fist recordings from 74 people.

    python -m training.download      # once
    python -m training.prepare       # once
    python -m training.train_base    # about 30-60 min on an M2

Fourteen other people choose the checkpoint and sixteen more stay untouched for
`training.evaluate`. Writes neuroflexion/weights/base/.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from neuroflexion import WEIGHTS
from neuroflexion.decoder import Classifier
from neuroflexion.model import EEGNet
from neuroflexion.recordings import load
from training.fit import Config, export, train
from training.download import OUT
from training.operating import choose, score, trials_of
from training.prepare import CACHE
from training.split import TRAIN, VAL


def people(ids):
    parts = [np.load(CACHE / f"S{s:03d}.npz") for s in ids]
    return np.concatenate([p["X"] for p in parts]), np.concatenate([p["y"] for p in parts])


def set_operating_point():
    """Pick the prior adjustment on the validation people and store it with the model."""
    clf = Classifier(WEIGHTS / "base")
    trials = [t for s in VAL for r in (4, 6, 8, 10, 12, 14)
              for t in score(trials_of(load(OUT / f"S{s:03d}R{r:02d}.npz")), lambda W: [clf.raw_score(w) for w in W])]
    prior, result = choose(trials, clf.meta["train_prior"])
    clf.meta.update(deploy_prior=prior, operating_point={"trials": len(trials), **{k: round(v, 4) for k, v in result.items()}})
    (WEIGHTS / "base" / "eegnet.json").write_text(json.dumps(clf.meta, indent=1))
    print(f"prior adjustment {prior}: {result['grasps_detected']:.0%} of grasps, {result['rests_kept']:.0%} of rests kept open")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=Config.epochs)
    a = ap.parse_args()
    X, y = people(TRAIN)
    Xv, yv = people(VAL)
    print(f"train {len(y)} windows / {len(TRAIN)} people   val {len(yv)} windows / {len(VAL)} people", flush=True)
    model, hist = train(EEGNet(), X, y, Xv, yv, Config(epochs=a.epochs))
    k = hist["best_epoch"] - 1
    export(model, WEIGHTS / "base", X, y, {
        "name": "base", "data": "PhysioNet EEG Motor Movement/Imagery Dataset v1.0.0 (imagined fist vs rest)",
        "people": {"train": len(TRAIN), "val": len(VAL)}, "windows": {"train": len(y), "val": len(yv)},
        "best_epoch": hist["best_epoch"], "val_loss": hist["val_loss"][k], "val_balanced": hist["val_balanced"][k],
        "history": {n: np.round(hist[n], 4).tolist() for n in ("train_loss", "val_loss", "val_balanced")}})
    set_operating_point()
    print(f"best epoch {hist['best_epoch']}: val loss {hist['val_loss'][k]:.4f}, balanced {hist['val_balanced'][k]:.3f}")


if __name__ == "__main__":
    main()
