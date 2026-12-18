"""Per-gene scoring of out-of-fold predictions."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def columnwise_pearson(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson r between matching columns of a and b. Constant columns give NaN."""
    a = a - a.mean(axis=0)
    b = b - b.mean(axis=0)
    denom = np.sqrt((a**2).sum(axis=0) * (b**2).sum(axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (a * b).sum(axis=0) / denom
    r[denom < 1e-12] = np.nan
    return r


def centre_by_group(m: np.ndarray, groups: np.ndarray) -> np.ndarray:
    out = m.astype(np.float64, copy=True)
    for g in np.unique(groups):
        rows = groups == g
        out[rows] -= out[rows].mean(axis=0)
    return out


def pearson_pvalue(r: np.ndarray, n: int) -> np.ndarray:
    """One-sided p-value for r > 0."""
    r = np.clip(r, -0.999999, 0.999999)
    t = r * np.sqrt((n - 2) / (1 - r**2))
    return stats.t.sf(t, df=n - 2)


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    m = ok.sum()
    if m == 0:
        return q
    order = np.argsort(p[ok])
    ranked = p[ok][order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted = np.empty(m)
    adjusted[order] = np.clip(ranked, 0, 1)
    q[ok] = adjusted
    return q


def gene_metrics(
    y: np.ndarray, pred: np.ndarray, lineage: np.ndarray, genes: list[str]
) -> pd.DataFrame:
    """One row per gene.

    r         correlation of predicted and observed gene effect across all lines
    r_within  the same after removing each lineage's mean from both, i.e. how well the
              model ranks lines of the same tissue against each other
    q         Benjamini-Hochberg q-value for r > 0
    """
    n = y.shape[0]
    r = columnwise_pearson(y, pred)
    r_within = columnwise_pearson(centre_by_group(y, lineage), centre_by_group(pred, lineage))
    rmse = np.sqrt(((y - pred) ** 2).mean(axis=0))
    q = benjamini_hochberg(pearson_pvalue(r, n))
    return pd.DataFrame({"gene": genes, "r": r, "r_within": r_within, "rmse": rmse, "q": q})


def summarise(metrics: pd.DataFrame, thresholds: tuple[float, ...] = (0.2, 0.4, 0.6)) -> dict:
    r = metrics["r"].fillna(0.0)
    out = {
        "n_genes": len(metrics),
        "median_r": float(r.median()),
        "mean_r": float(r.mean()),
        "median_r_within": float(metrics["r_within"].fillna(0.0).median()),
    }
    for t in thresholds:
        out[f"n_r_ge_{t}"] = int((r >= t).sum())
    return out
