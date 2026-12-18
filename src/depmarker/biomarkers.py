"""Which features drive each prediction, and whether the known biology comes back."""

from __future__ import annotations

import numpy as np
import pandas as pd

from depmarker.config import FEATURE_TYPES
from depmarker.models import correlation_shortlist, predict_gbm

# (target, genes whose expression / mutation / copy number should explain it, why).
# Textbook relationships, used only as a sanity check on the pipeline.
KNOWN_CONTROLS = [
    ("KRAS", {"KRAS"}, "KRAS-mutant lines are addicted to KRAS"),
    ("NRAS", {"NRAS"}, "NRAS-mutant lines are addicted to NRAS"),
    ("BRAF", {"BRAF"}, "BRAF V600E"),
    ("PIK3CA", {"PIK3CA"}, "PIK3CA hotspot mutations"),
    ("CTNNB1", {"APC", "CTNNB1"}, "WNT pathway activated by APC loss or CTNNB1 mutation"),
    ("ERBB2", {"ERBB2"}, "HER2 amplification"),
    ("EGFR", {"EGFR"}, "EGFR mutation or amplification"),
    ("ESR1", {"ESR1"}, "ER-positive breast cancer"),
    ("SOX10", {"SOX10"}, "melanoma lineage transcription factor"),
    ("IRF4", {"IRF4"}, "myeloma lineage transcription factor"),
    ("MYCN", {"MYCN"}, "MYCN-amplified neuroblastoma"),
    ("MDM2", {"TP53"}, "MDM2 is only needed where p53 is intact"),
    ("WRN", {"MLH1"}, "microsatellite-unstable lines, often through MLH1 silencing"),
    ("SMARCA2", {"SMARCA4"}, "paralog lost"),
    ("ARID1B", {"ARID1A"}, "paralog lost"),
    ("VPS4A", {"VPS4B"}, "paralog lost"),
    ("STAG1", {"STAG2"}, "paralog lost"),
    ("PRMT5", {"MTAP"}, "MTAP deletion"),
]


def final_importance(
    xs: np.ndarray,
    y: np.ndarray,
    type_columns: dict[str, np.ndarray],
    quota: dict[str, int],
    gbm_params: dict,
    n_jobs: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit the tree model on every line. Returns shortlisted columns and their gain."""
    short = correlation_shortlist(xs, y, type_columns, quota)
    cols = np.hstack([short[t] for t in FEATURE_TYPES])
    _, gain = predict_gbm(xs, y, xs[:1], cols, gbm_params, n_jobs)
    return cols, gain


def biomarker_table(
    genes: list[str],
    features: pd.DataFrame,
    cols: np.ndarray,
    gain: np.ndarray,
    xs: np.ndarray,
    y: np.ndarray,
    cv_top: np.ndarray,
    top_n: int = 10,
) -> pd.DataFrame:
    """Top features per target gene.

    gain_share  fraction of the model's total split gain
    corr        Pearson r between the feature and gene effect (negative = more of the
                feature goes with stronger dependency)
    cv_support  fraction of the cross-validation fits that also ranked this feature in
                their top five. cv_top has shape (n_fits, n_targets, 5).
    """
    ys = (y - y.mean(axis=0)) / np.maximum(y.std(axis=0), 1e-6)
    name = features["name"].to_numpy()
    fgene = features["gene"].to_numpy()
    ftype = features["type"].to_numpy()
    rows = []
    for j, gene in enumerate(genes):
        total = gain[j].sum()
        if total <= 0:
            continue
        for rank, k in enumerate(np.argsort(-gain[j])[:top_n], start=1):
            if gain[j, k] <= 0:
                break
            col = cols[j, k]
            rows.append(
                {
                    "gene": gene,
                    "rank": rank,
                    "feature": name[col],
                    "feature_gene": fgene[col],
                    "type": ftype[col],
                    "self": fgene[col] == gene,
                    "gain_share": gain[j, k] / total,
                    "corr": float((xs[:, col] * ys[:, j]).mean()),
                    "cv_support": float((cv_top[:, j, :] == col).any(axis=1).mean()),
                }
            )
    return pd.DataFrame(rows)


def controls_table(
    genes: list[str],
    features: pd.DataFrame,
    cols: np.ndarray,
    gain: np.ndarray,
    r_random: pd.Series,
    r_lineage: pd.Series,
    excluded: dict[str, str],
) -> pd.DataFrame:
    """Where the expected gene lands in each control target's importance ranking."""
    index = {g: j for j, g in enumerate(genes)}
    name = features["name"].to_numpy()
    fgene = features["gene"].to_numpy()
    rows = []
    for target, expected, why in KNOWN_CONTROLS:
        row = {"target": target, "expected": "/".join(sorted(expected)), "why": why}
        if target not in index:
            row["status"] = excluded.get(target, "not a target")
            rows.append(row)
            continue
        j = index[target]
        order = np.argsort(-gain[j])
        ranked = [cols[j, k] for k in order if gain[j, k] > 0]
        hits = [i for i, col in enumerate(ranked, start=1) if fgene[col] in expected]
        row |= {
            "status": "target",
            "r_random": r_random.get(target, np.nan),
            "r_lineage": r_lineage.get(target, np.nan),
            "top_feature": name[ranked[0]] if ranked else "",
            "expected_rank": hits[0] if hits else np.nan,
            "expected_feature": name[ranked[hits[0] - 1]] if hits else "",
        }
        rows.append(row)
    return pd.DataFrame(rows)
