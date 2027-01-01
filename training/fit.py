"""The training loop shared by the base model and personal calibration."""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from neuroflexion import CTX, N_CH, WIN, csp
from neuroflexion.filters import mu_beta
from neuroflexion.model import EEGNet, n_params


@dataclass
class Config:
    epochs: int = 120
    patience: int = 25        # epochs without a lower validation loss before stopping
    batch: int = 32
    lr: float = 1e-3
    noise: float = 0.05       # Gaussian noise added to each input, in session levels
    seed: int = 7


def device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def scores(model: EEGNet, X: np.ndarray, batch: int = 512) -> np.ndarray:
    """Grasp probability for each window."""
    model.eval()
    dev = next(model.parameters()).device
    return np.concatenate([model(torch.from_numpy(X[i:i + batch].astype(np.float32)).to(dev)).softmax(1)[:, 1].cpu().numpy()
                           for i in range(0, len(X), batch)])


def _loss(model, X, y):
    p = np.clip(scores(model, X), 1e-6, 1 - 1e-6)
    return float(-np.mean(np.where(y == 1, np.log(p), np.log(1 - p)))), balanced(y, p >= 0.5)


def balanced(y, pred) -> float:
    y, pred = np.asarray(y) == 1, np.asarray(pred) == 1
    return float((pred[y].mean() + (~pred[~y]).mean()) / 2)


def train(model: EEGNet, X, y, X_val, y_val, cfg: Config, log=print) -> tuple[EEGNet, dict]:
    """Adam on cross-entropy; returns the weights from the epoch with the lowest validation loss."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    dev = device()
    model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    target = torch.from_numpy(np.asarray(y, np.int64))
    hist = {"train_loss": [], "val_loss": [], "val_balanced": []}
    best, best_state, best_epoch, t0 = np.inf, None, 0, time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        order, total = rng.permutation(len(X)), 0.0
        for i in range(0, len(order) - 1, cfg.batch):
            idx = np.sort(order[i:i + cfg.batch])
            xb = torch.from_numpy(X[idx].astype(np.float32)).to(dev)
            loss = F.cross_entropy(model(xb + cfg.noise * torch.randn_like(xb)), target[idx].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            model.limit_weights()
            total += loss.detach() * len(idx)
        vl, va = _loss(model, X_val, y_val)
        hist["train_loss"].append(float(total) / len(order))
        hist["val_loss"].append(vl)
        hist["val_balanced"].append(va)
        if vl < best - 1e-4:
            best, best_epoch, best_state = vl, epoch, copy.deepcopy(model.state_dict())
        log(f"epoch {epoch:3d}  train {hist['train_loss'][-1]:.4f}  val {vl:.4f}  balanced {va:.3f}"
            f"{'  *' if epoch == best_epoch else ''}  {time.time() - t0:5.0f} s", flush=True)
        if epoch - best_epoch >= cfg.patience:
            break
    model.load_state_dict(best_state)
    return model.cpu().eval(), {**hist, "best_epoch": best_epoch}


def export(model: EEGNet, folder: Path, X, y, meta: dict):
    """Write eegnet.onnx (live inference), eegnet.pt (to fine-tune later) and eegnet.json."""
    folder.mkdir(parents=True, exist_ok=True)
    model = model.cpu().eval()
    torch.save(model.state_dict(), folder / "eegnet.pt")
    torch.onnx.export(model, torch.zeros(1, N_CH, WIN), str(folder / "eegnet.onnx"), input_names=["eeg"],
                      output_names=["logits"], dynamic_axes={"eeg": {0: "n"}, "logits": {0: "n"}}, dynamo=False)
    # Spatial filters and resting statistics for the "deviation from rest" trace.
    pick = np.random.default_rng(0).permutation(len(X))[:6000]
    Z, t = mu_beta(X[pick].astype(np.float64)), np.asarray(y)[pick]
    W = csp.fit(Z[t == 1], Z[t == 0])
    f = np.concatenate([csp.features(Z[t == 0][:, :, a:a + 384], W) for a in (0, 192, 384)])
    meta = {"architecture": "EEGNet-8,2", "parameters": n_params(model), "window": WIN, "context": CTX,
            "train_prior": float(np.mean(y)), "csp": W.tolist(), "rest_mean": f.mean(0).tolist(),
            "rest_cov": (np.cov(f.T) + 1e-6 * np.eye(len(W))).tolist(), "trained": time.strftime("%Y-%m-%d"), **meta}
    (folder / "eegnet.json").write_text(json.dumps(meta, indent=1))
