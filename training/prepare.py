"""Cut every public recording into windows and cache them (data/cache, about 1 GB).

    python -m training.prepare
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from neuroflexion import DATA
from neuroflexion.recordings import load
from training.download import OUT, RUNS, SUBJECTS
from training.windows import cut

CACHE = DATA / "cache"


def person(s: int) -> tuple[int, int, float]:
    X, y, run = [], [], []
    for r in RUNS:
        w, lab, _ = cut(load(OUT / f"S{s:03d}R{r:02d}.npz"))
        X.append(w.astype(np.float16)), y.append(lab), run.append(np.full(len(lab), r))
    X, y, run = map(np.concatenate, (X, y, run))
    np.savez(CACHE / f"S{s:03d}.npz", X=X, y=y.astype(np.int8), run=run.astype(np.int8))
    return s, len(y), float(y.mean())


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(person, SUBJECTS))
    n = sum(r[1] for r in rows)
    print(f"{n} windows from {len(rows)} people, {sum(r[1] * r[2] for r in rows) / n:.0%} flex")


if __name__ == "__main__":
    main()
