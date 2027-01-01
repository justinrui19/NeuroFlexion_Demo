"""Common spatial patterns: sensor mixtures whose power differs most between grasp and rest."""

from __future__ import annotations

import numpy as np
from scipy import linalg


def covariances(X: np.ndarray) -> np.ndarray:
    """Per-trial covariance, divided by its trace so loud trials do not dominate."""
    C = np.einsum("nct,ndt->ncd", X, X, optimize=True)
    return C / np.trace(C, axis1=1, axis2=2)[:, None, None]


def fit(X_grasp: np.ndarray, X_rest: np.ndarray, k: int = 6) -> np.ndarray:
    """Solve C_grasp w = λ (C_grasp + C_rest) w and keep k/2 filters from each extreme."""
    Cg, Cr = covariances(X_grasp).mean(0), covariances(X_rest).mean(0)
    # CAR leaves rank 13 of 14; a small ridge keeps the problem well posed.
    ridge = 1e-4 * np.trace(Cg + Cr) / len(Cg) * np.eye(len(Cg))
    values, vectors = linalg.eigh(Cg + ridge / 2, Cg + Cr + ridge)
    order = np.argsort(values)
    return vectors[:, np.r_[order[:k // 2], order[-k // 2:]]].T


def features(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Log of each filter's share of the total power."""
    v = np.einsum("kc,nct->nkt", W, X, optimize=True).var(axis=-1)
    return np.log(v / v.sum(axis=1, keepdims=True))
