"""Paths and the pinned DepMap release."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"

# DepMap 24Q4 Public, doi:10.25452/figshare.plus.27993248.v1 (CC BY 4.0)
DEPMAP_RELEASE = "DepMap 24Q4 Public"
FIGSHARE_ARTICLE_ID = 27993248
FIGSHARE_API = "https://api.figshare.com/v2/articles/{article_id}"

RAW_FILES = {
    "gene_effect": "CRISPRGeneEffect.csv",
    "common_essentials": "CRISPRInferredCommonEssentials.csv",
    "expression": "OmicsExpressionProteinCodingGenesTPMLogp1.csv",
    "damaging": "OmicsSomaticMutationsMatrixDamaging.csv",
    "hotspot": "OmicsSomaticMutationsMatrixHotspot.csv",
    "copy_number": "OmicsCNGene.csv",
    "model": "Model.csv",
}

FEATURE_TYPES = ("expression", "mutation", "copy_number")
