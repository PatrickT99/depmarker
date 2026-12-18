"""The predictors. Each one is fitted on a training fold and returns test-fold predictions.

All of them predict CRISPR gene effect for every target gene from the same omics features:

lineage mean   mean gene effect of the training lines of the same tissue (no omics at all)
ridge          one linear model per gene on every feature, penalty chosen by leave-one-out
gbm            LightGBM per gene on a shortlist of the features most correlated with that
               gene in the training fold
mlp            one multitask network on every feature
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from joblib import Parallel, delayed
from lightgbm import LGBMRegressor
from sklearn.linear_model import RidgeCV
from torch import nn


def standardise(x_tr: np.ndarray, x_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = x_tr.mean(axis=0)
    sd = x_tr.std(axis=0)
    sd[sd < 1e-6] = 1.0
    return (x_tr - mu) / sd, (x_te - mu) / sd


def predict_lineage_mean(y_tr: np.ndarray, lin_tr: np.ndarray, lin_te: np.ndarray) -> np.ndarray:
    """Falls back to the overall training mean for a lineage that is not in the training fold."""
    pred = np.tile(y_tr.mean(axis=0), (len(lin_te), 1))
    for g in np.unique(lin_te):
        rows = lin_tr == g
        if rows.any():
            pred[lin_te == g] = y_tr[rows].mean(axis=0)
    return pred


def predict_ridge(
    xs_tr: np.ndarray, y_tr: np.ndarray, xs_te: np.ndarray, alphas: list[float]
) -> tuple[np.ndarray, np.ndarray]:
    model = RidgeCV(alphas=alphas, alpha_per_target=True).fit(xs_tr, y_tr)
    return model.predict(xs_te), np.asarray(model.alpha_)


def correlation_shortlist(
    xs_tr: np.ndarray,
    y_tr: np.ndarray,
    type_columns: dict[str, np.ndarray],
    quota: dict[str, int],
    chunk: int = 256,
) -> dict[str, np.ndarray]:
    """For each target, the columns of each feature type with the largest |Pearson r|.

    xs_tr must already be standardised on the training fold. Returns, per feature type,
    an array of shape (n_targets, quota[type]) holding column indices into xs_tr.
    Only training rows are passed in, so the shortlist never sees test lines.
    """
    n, n_targets = y_tr.shape
    ys = (y_tr - y_tr.mean(axis=0)) / np.maximum(y_tr.std(axis=0), 1e-6)
    ys = ys.astype(np.float32)
    out = {
        t: np.empty((n_targets, min(quota[t], len(cols))), dtype=np.int64)
        for t, cols in type_columns.items()
    }
    for start in range(0, n_targets, chunk):
        stop = min(start + chunk, n_targets)
        for t, cols in type_columns.items():
            k = out[t].shape[1]
            corr = np.abs(xs_tr[:, cols].T @ ys[:, start:stop]) / n
            top = np.argpartition(-corr, k - 1, axis=0)[:k]
            # strongest first, so column 0 of the shortlist is the best single feature
            order = np.argsort(-np.take_along_axis(corr, top, axis=0), axis=0)
            out[t][start:stop] = cols[np.take_along_axis(top, order, axis=0)].T
    return out


def _fit_gbm(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, params: dict):
    model = LGBMRegressor(**params).fit(x_tr, y_tr)
    return model.predict(x_te), model.booster_.feature_importance(importance_type="gain")


def predict_gbm(
    xs_tr: np.ndarray,
    y_tr: np.ndarray,
    xs_te: np.ndarray,
    shortlist: np.ndarray,
    params: dict,
    n_jobs: int,
) -> tuple[np.ndarray, np.ndarray]:
    """One model per target on that target's shortlisted columns.

    Returns predictions (n_test, n_targets) and split gain per shortlisted column
    (n_targets, shortlist width).
    """
    fits = Parallel(n_jobs=n_jobs)(
        delayed(_fit_gbm)(xs_tr[:, cols], y_tr[:, j], xs_te[:, cols], params)
        for j, cols in enumerate(shortlist)
    )
    pred = np.column_stack([f[0] for f in fits])
    gain = np.vstack([f[1] for f in fits])
    return pred, gain


@dataclass
class MLPConfig:
    hidden: tuple[int, ...] = (512, 256)
    input_dropout: float = 0.5
    dropout: float = 0.3
    # 1e-3 makes the network collapse to a constant output with ~35,000 input features
    lr: float = 1e-4
    weight_decay: float = 1e-2
    batch_size: int = 64
    max_epochs: int = 200
    patience: int = 15
    val_fraction: float = 0.1


def _build_mlp(n_in: int, n_out: int, cfg: MLPConfig) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Dropout(cfg.input_dropout)]
    width = n_in
    for h in cfg.hidden:
        layers += [nn.Linear(width, h), nn.ReLU(), nn.Dropout(cfg.dropout)]
        width = h
    layers.append(nn.Linear(width, n_out))
    return nn.Sequential(*layers)


def predict_mlp(
    xs_tr: np.ndarray, y_tr: np.ndarray, xs_te: np.ndarray, cfg: MLPConfig, seed: int
) -> tuple[np.ndarray, int]:
    """Multitask MLP with early stopping on a random slice of the training fold.

    Targets are z-scored so that every gene carries the same weight in the loss.
    Returns predictions on the original scale and the number of epochs kept.
    """
    torch.manual_seed(seed)
    order = np.random.default_rng(seed).permutation(len(xs_tr))
    n_val = max(1, int(round(cfg.val_fraction * len(order))))
    val, fit = order[:n_val], order[n_val:]

    mu, sd = y_tr[fit].mean(axis=0), np.maximum(y_tr[fit].std(axis=0), 1e-6)
    x_fit = torch.from_numpy(xs_tr[fit].astype(np.float32))
    y_fit = torch.from_numpy(((y_tr[fit] - mu) / sd).astype(np.float32))
    x_val = torch.from_numpy(xs_tr[val].astype(np.float32))
    y_val = torch.from_numpy(((y_tr[val] - mu) / sd).astype(np.float32))

    model = _build_mlp(xs_tr.shape[1], y_tr.shape[1], cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.MSELoss()
    gen = torch.Generator().manual_seed(seed)

    best_loss, best_state, best_epoch, stale = float("inf"), None, 0, 0
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        for batch in torch.randperm(len(x_fit), generator=gen).split(cfg.batch_size):
            opt.zero_grad()
            loss_fn(model(x_fit[batch]), y_fit[batch]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(x_val), y_val).item()
        if val_loss < best_loss - 1e-4:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= cfg.patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(xs_te.astype(np.float32))).numpy()
    return pred * sd + mu, best_epoch
