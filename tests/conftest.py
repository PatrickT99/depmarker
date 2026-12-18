"""A miniature set of DepMap-style raw files, small enough to reason about by hand."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from depmarker.config import RAW_FILES

N_LINES = 60
LINEAGES = ["Lung"] * 25 + ["Skin"] * 20 + ["Bowel"] * 12 + ["Eye"] * 3

CONFIG = {
    "targets": {
        "dependency_threshold": -0.5,
        "min_dependent_lines": 10,
        "min_independent_lines": 20,
    },
    "features": {
        "expression_min_std": 0.5,
        "damaging_min_lines": 5,
        "hotspot_min_lines": 3,
        "copy_number_min_std": 0.1,
    },
    "lineage": {"min_lines": 10},
}


@pytest.fixture
def raw_dir(tmp_path):
    rng = np.random.default_rng(0)
    ids = [f"ACH-{i:06d}" for i in range(N_LINES)]
    extra = ["ACH-900001", "ACH-900002"]  # screened, but no expression / not a tumour

    def table(columns: dict, index=ids) -> pd.DataFrame:
        return pd.DataFrame(columns, index=index)

    effect = table(
        {
            "TARGET (1)": np.r_[np.full(20, -1.0), np.zeros(N_LINES + 2 - 20)],
            "ESSENTIAL (2)": -1.0,
            "RARE (3)": np.r_[np.full(2, -1.0), np.zeros(N_LINES + 2 - 2)],
            "PANDEP (4)": np.r_[np.zeros(5), np.full(N_LINES + 2 - 5, -1.0)],
            "GAPPY (5)": np.r_[np.nan, np.full(30, -1.0), np.zeros(N_LINES + 2 - 31)],
        },
        index=ids + extra,
    )
    expression = table({"VARIED (10)": rng.normal(3, 1, N_LINES), "FLAT (11)": 2.0})
    expression.loc["ACH-900002"] = [3.0, 2.0]
    damaging = table(
        {
            "MUTATED (12)": np.r_[np.ones(4), np.full(4, 2.0), np.zeros(N_LINES - 8)],
            "SELDOM (13)": np.r_[1.0, np.zeros(N_LINES - 1)],
        }
    )
    hotspot = table({"HOT (14)": np.r_[np.ones(4), np.zeros(N_LINES - 4)]})
    cn_varied = rng.normal(1, 0.3, N_LINES)
    cn_varied[5] = np.nan
    copy_number = table(
        {"VARIED (10)": cn_varied, "FLAT (11)": 1.0, "NONCODING (99)": rng.normal(1, 0.3, N_LINES)}
    )
    for frame in (damaging, hotspot, copy_number):
        frame.loc["ACH-900002"] = 0.0
    model = pd.DataFrame(
        {
            "ModelID": ids + extra,
            "StrippedCellLineName": [f"LINE{i}" for i in range(N_LINES + 2)],
            "OncotreeLineage": LINEAGES + ["Lung", "Fibroblast"],
            "OncotreePrimaryDisease": ["Some Carcinoma"] * (N_LINES + 1) + ["Non-Cancerous"],
        }
    )

    effect.to_csv(tmp_path / RAW_FILES["gene_effect"])
    expression.to_csv(tmp_path / RAW_FILES["expression"])
    damaging.to_csv(tmp_path / RAW_FILES["damaging"])
    hotspot.to_csv(tmp_path / RAW_FILES["hotspot"])
    copy_number.to_csv(tmp_path / RAW_FILES["copy_number"])
    model.to_csv(tmp_path / RAW_FILES["model"], index=False)
    pd.DataFrame({"Essentials": ["ESSENTIAL (2)"]}).to_csv(
        tmp_path / RAW_FILES["common_essentials"], index=False
    )
    return tmp_path
