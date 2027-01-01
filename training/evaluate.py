"""
Measure the decoder on sixteen people it has never seen. Writes results/evaluation.json.

    python -m training.evaluate

windows        every 3 s window scored on its own, EEGNet and the CSP + LDA baseline
instructions   the live rule (quality gate, prior adjustment, two votes at 0.65)
               applied to each instruction
idle           a minute of eyes-open rest per person streamed through the live
               decoder: false grasps per minute
calibrated     the same people after fine-tuning on their first four task runs
               (about 8 minutes of EEG), tested on their last two
channels       how much AUC is lost when one sensor is scrambled
"""

from __future__ import annotations

import json

import numpy as np
from scipy.stats import rankdata

from neuroflexion import CHANNELS, FS, HOP, ROOT, WEIGHTS, csp
from neuroflexion.decoder import Classifier, Decoder
from neuroflexion.filters import mu_beta
from neuroflexion.recordings import load
from training.calibrate import Block, base_model, personalise
from training.download import OUT
from training.fit import balanced, export, scores
from training.operating import outcome, score, trials_of
from training.prepare import CACHE
from training.split import TEST, TRAIN

TASK_RUNS = (4, 6, 8, 10, 12, 14)
TUNE_RUNS, LAST_RUNS = (4, 6, 8, 10), (12, 14)


def recording(person: int, run: int):
    return load(OUT / f"S{person:03d}R{run:02d}.npz")


def auc(y, p):
    r, n1 = rankdata(p), int((y == 1).sum())
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def spread(values) -> dict:
    """Mean over people with a bootstrap 95 % interval, plus the range."""
    v = np.asarray(values, float)
    boot = np.random.default_rng(0).choice(v, (10_000, len(v))).mean(1)
    return {"mean": round(float(v.mean()), 4), "ci95": np.round(np.percentile(boot, [2.5, 97.5]), 4).tolist(),
            "min": round(float(v.min()), 4), "max": round(float(v.max()), 4), "people": np.round(v, 4).tolist()}


def window_scores(y, p):
    return {"balanced": balanced(y, p >= 0.5), "sensitivity": float((p[y == 1] >= 0.5).mean()),
            "specificity": float((p[y == 0] < 0.5).mean()), "auc": auc(y, p)}


def collect(rows: list[dict]) -> dict:
    return {k: spread([r[k] for r in rows]) for k in rows[0]}


class CspLda:
    def fit(self, X, y):
        Z = mu_beta(X.astype(np.float64))
        self.W = csp.fit(Z[y == 1], Z[y == 0])
        f = csp.features(Z, self.W)
        m1, m0 = f[y == 1].mean(0), f[y == 0].mean(0)
        pooled = (np.cov(f[y == 1].T) + np.cov(f[y == 0].T)) / 2
        self.w = np.linalg.solve(pooled + 1e-6 * np.eye(6), m1 - m0)
        self.b = -self.w @ (m1 + m0) / 2
        return self

    def score(self, X):
        return 1 / (1 + np.exp(-(csp.features(mu_beta(X.astype(np.float64)), self.W) @ self.w + self.b)))


def instructions(people, runs, scorer, meta) -> dict:
    """`scorer(person)` scores windows, `meta(person)` gives (training prior, prior adjustment)."""
    rows = []
    for s in people:
        trials = [t for r in runs for t in score(trials_of(recording(s, r)), scorer(s))]
        rows.append(outcome(trials, *meta(s)))
    return collect(rows)


def idle(people, classifier_for) -> dict:
    grasps = quiet = 0
    minutes = 0.0
    for s in people:
        decoder, eeg, n = Decoder(classifier_for(s)), recording(s, 1).eeg, 0
        for a in range(0, eeg.shape[1] - 7, 8):
            for m in decoder.push(eeg[:, a:a + 8]):
                if m["type"] == "hop" and decoder.ready:
                    n += m.get("transition") == "flex"
                    minutes += HOP / FS / 60
        grasps, quiet = grasps + n, quiet + (n == 0)
    return {"false_grasps": grasps, "minutes": round(minutes, 1), "per_minute": round(grasps / minutes, 2),
            "people_with_none": quiet, "people": len(people)}


def main():
    data = {s: np.load(CACHE / f"S{s:03d}.npz") for s in TEST}
    data = {s: {k: d[k] for k in ("X", "y", "run")} for s, d in data.items()}
    base = base_model().eval()
    out = {"people": len(TEST), "subjects": TEST}

    task = {s: d["run"] != 1 for s, d in data.items()}
    out["windows"] = {"n": int(sum(t.sum() for t in task.values())),
                      "eegnet": collect([window_scores(d["y"][task[s]], scores(base, d["X"][task[s]])) for s, d in data.items()])}
    print("EEGNet", {k: v["mean"] for k, v in out["windows"]["eegnet"].items()}, flush=True)

    Xb, yb = [], []
    for s in TRAIN:
        d = np.load(CACHE / f"S{s:03d}.npz")
        pick = np.random.default_rng(s).permutation(len(d["y"]))[:160]
        Xb.append(d["X"][pick]), yb.append(d["y"][pick])
    lda = CspLda().fit(np.concatenate(Xb), np.concatenate(yb))
    out["windows"]["csp_lda"] = collect([window_scores(d["y"][task[s]], lda.score(d["X"][task[s]])) for s, d in data.items()])
    print("CSP+LDA", {k: v["mean"] for k, v in out["windows"]["csp_lda"].items()}, flush=True)

    clf = Classifier(WEIGHTS / "base")
    base_scores, base_rule = (lambda W: scores(base, W)), (clf.meta["train_prior"], clf.meta["deploy_prior"])
    out["instructions"] = instructions(TEST, TASK_RUNS, lambda s: base_scores, lambda s: base_rule)
    out["idle"] = idle(TEST, lambda s: clf)
    print("instructions", {k: v["mean"] for k, v in out["instructions"].items()}, out["idle"], flush=True)

    rng = np.random.default_rng(1)
    X = np.concatenate([d["X"][task[s]] for s, d in data.items()]).astype(np.float32)
    y = np.concatenate([d["y"][task[s]] for s, d in data.items()])
    whole, out["channels"] = auc(y, scores(base, X)), {}
    for c, name in enumerate(CHANNELS):
        Z = X.copy()
        Z[:, c] = Z[rng.permutation(len(Z)), c]
        out["channels"][name] = round(whole - auc(y, scores(base, Z)), 4)
    print("channels", out["channels"], flush=True)

    before, after, tuned = [], [], {}
    for s, d in data.items():
        blocks = [Block(d["X"][d["run"] == r], d["y"][d["run"] == r], trials_of(recording(s, r))) for r in TUNE_RUNS]
        model, prior, _ = personalise([b for b in blocks if len(np.unique(b.y)) == 2])
        last = np.isin(d["run"], LAST_RUNS)
        before.append(window_scores(d["y"][last], scores(base, d["X"][last])))
        after.append(window_scores(d["y"][last], scores(model, d["X"][last])))
        seen = np.isin(d["run"], TUNE_RUNS)
        export(model, CACHE / "tuned" / f"S{s:03d}", d["X"][seen], d["y"][seen], {"name": f"S{s:03d}", "deploy_prior": prior})
        tuned[s] = model, Classifier(CACHE / "tuned" / f"S{s:03d}")
        print(f"S{s:03d}  {before[-1]['balanced']:.3f} → {after[-1]['balanced']:.3f}", flush=True)
    out["calibrated"] = {
        "windows_before": collect(before), "windows_after": collect(after),
        "instructions_before": instructions(TEST, LAST_RUNS, lambda s: base_scores, lambda s: base_rule),
        "instructions_after": instructions(TEST, LAST_RUNS, lambda s: lambda W: scores(tuned[s][0], W),
                                           lambda s: (tuned[s][1].meta["train_prior"], tuned[s][1].meta["deploy_prior"])),
        "idle_after": idle(TEST, lambda s: tuned[s][1])}
    for k, v in out["calibrated"].items():
        print(k, {n: m["mean"] if isinstance(m, dict) else m for n, m in v.items()}, flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "evaluation.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
