"""
What `--votes` trades: fewer false grasps against fewer detected ones, measured
on the validation people with the base model. Writes results/strictness.json.

    python -m training.strictness
"""

from __future__ import annotations

import json

from neuroflexion import FS, HOP, ROOT, WEIGHTS
from neuroflexion.decoder import Classifier, Decoder
from neuroflexion.recordings import load
from training.download import OUT
from training.operating import outcome, score, trials_of
from training.split import VAL


def main():
    clf = Classifier(WEIGHTS / "base")
    trials = [t for s in VAL for r in (4, 6, 8, 10, 12, 14)
              for t in score(trials_of(load(OUT / f"S{s:03d}R{r:02d}.npz")), lambda W: [clf.raw_score(w) for w in W])]
    table = {}
    for votes in (2, 3, 4):
        grasps, minutes = 0, 0.0
        for s in VAL:
            decoder, eeg = Decoder(clf, votes=votes), load(OUT / f"S{s:03d}R01.npz").eeg
            for a in range(0, eeg.shape[1] - 7, 8):
                for m in decoder.push(eeg[:, a:a + 8]):
                    if m["type"] == "hop" and decoder.ready:
                        grasps += m.get("transition") == "flex"
                        minutes += HOP / FS / 60
        row = outcome(trials, clf.meta["train_prior"], clf.meta["deploy_prior"], votes)
        table[votes] = {**{k: round(v, 3) for k, v in row.items()}, "false_grasps_per_min": round(grasps / minutes, 2)}
        print(votes, table[votes])
    (ROOT / "results" / "strictness.json").write_text(json.dumps({"people": len(VAL), "trials": len(trials), "votes": table}, indent=1))


if __name__ == "__main__":
    main()
