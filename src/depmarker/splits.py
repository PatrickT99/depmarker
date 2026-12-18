"""Cross-validation folds: random, and with whole cancer lineages held out."""

from __future__ import annotations

import numpy as np


def random_folds(n: int, k: int, seed: int) -> list[np.ndarray]:
    order = np.random.default_rng(seed).permutation(n)
    return [np.sort(part) for part in np.array_split(order, k)]


def lineage_folds(lineage: np.ndarray, k: int, seed: int) -> list[np.ndarray]:
    """Assign each lineage to one fold, so test lines come from tissues never seen in training.

    Lineages are shuffled, then placed largest-first into whichever fold is currently
    smallest, which keeps the fold sizes roughly equal.
    """
    names, counts = np.unique(lineage, return_counts=True)
    shuffled = np.random.default_rng(seed).permutation(len(names))
    by_size = shuffled[np.argsort(-counts[shuffled], kind="stable")]

    sizes = np.zeros(k, dtype=int)
    fold_of = {}
    for i in by_size:
        f = int(np.argmin(sizes))
        fold_of[names[i]] = f
        sizes[f] += counts[i]

    assignment = np.array([fold_of[name] for name in lineage])
    return [np.flatnonzero(assignment == f) for f in range(k)]


def train_index(n: int, test: np.ndarray) -> np.ndarray:
    mask = np.ones(n, dtype=bool)
    mask[test] = False
    return np.flatnonzero(mask)
