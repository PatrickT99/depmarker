"""Build the modelling tables from the raw DepMap files.

x  one row per cell line, one column per omics feature (expression, mutation, copy number)
y  one row per cell line, one column per target gene (Chronos gene effect)
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from depmarker.config import FEATURE_TYPES, PROCESSED_DIR, RAW_FILES

# Model.csv label for fibroblasts, immortalised normal tissue and similar
NON_CANCEROUS = "Non-Cancerous"


@dataclass
class Dataset:
    x: np.ndarray  # (lines, features) float32
    y: np.ndarray  # (lines, targets) float32
    lines: pd.DataFrame  # model_id, name, lineage, oncotree_lineage, disease
    features: pd.DataFrame  # name, gene, type
    genes: list[str]  # target gene symbols, in the column order of y

    def type_columns(self) -> dict[str, np.ndarray]:
        kind = self.features["type"].to_numpy()
        return {t: np.flatnonzero(kind == t) for t in FEATURE_TYPES}

    def subset_targets(self, keep: np.ndarray) -> Dataset:
        return replace(self, y=self.y[:, keep], genes=[self.genes[i] for i in keep])


def gene_symbol(column: str) -> str:
    """'KRAS (3845)' -> 'KRAS'."""
    return column.split(" (")[0]


def read_matrix(path: Path, genes: set[str] | None = None) -> pd.DataFrame:
    """Read a DepMap lines x genes table, indexed by ModelID with gene symbols as columns.

    genes restricts the columns that are parsed, which matters for the copy-number file
    (1.3 GB, mostly non-coding genes that are not used).
    """
    header = pd.read_csv(path, nrows=0).columns
    usecols = None
    if genes is not None:
        usecols = [header[0], *[c for c in header[1:] if gene_symbol(c) in genes]]
    table = pd.read_csv(path, index_col=0, usecols=usecols)
    table.columns = [gene_symbol(c) for c in table.columns]
    return table.loc[:, ~table.columns.duplicated()]


def pool_small_lineages(lineage: pd.Series, min_lines: int) -> pd.Series:
    counts = lineage.value_counts()
    small = counts.index[counts < min_lines]
    return lineage.where(~lineage.isin(small), "Other")


def screen_genes(effect: pd.DataFrame, common_essential: set[str], cfg: dict) -> pd.DataFrame:
    """One row per screened gene, with the reason it is or is not used as a target.

    A target has to be a dependency in some lines and not in others, otherwise there is
    nothing for a biomarker to separate.
    """
    n_dependent = (effect < cfg["dependency_threshold"]).sum(axis=0).to_numpy()
    n_missing = effect.isna().sum(axis=0).to_numpy()
    status = np.full(effect.shape[1], "target", dtype=object)
    status[len(effect) - n_dependent < cfg["min_independent_lines"]] = "needed by almost every line"
    status[n_dependent < cfg["min_dependent_lines"]] = "dependency in too few lines"
    status[effect.columns.isin(common_essential)] = "common essential"
    status[n_missing > 0] = "not screened in every line"
    return pd.DataFrame(
        {
            "gene": effect.columns,
            "n_dependent": n_dependent,
            "n_missing": n_missing,
            "status": status,
        }
    )


def _block(values: pd.DataFrame, label: str, kind: str) -> tuple[np.ndarray, pd.DataFrame]:
    meta = pd.DataFrame(
        {
            "name": [f"{g} {label}" for g in values.columns],
            "gene": values.columns,
            "type": kind,
        }
    )
    return values.to_numpy(np.float32), meta


def build_dataset(raw_dir: Path, cfg: dict) -> tuple[Dataset, pd.DataFrame]:
    """Returns the dataset and the table from screen_genes."""
    effect = read_matrix(raw_dir / RAW_FILES["gene_effect"])
    expression = read_matrix(raw_dir / RAW_FILES["expression"])
    damaging = read_matrix(raw_dir / RAW_FILES["damaging"]) > 0
    hotspot = read_matrix(raw_dir / RAW_FILES["hotspot"]) > 0
    copy_number = read_matrix(raw_dir / RAW_FILES["copy_number"], genes=set(expression.columns))
    essentials = pd.read_csv(raw_dir / RAW_FILES["common_essentials"]).iloc[:, 0]
    model = pd.read_csv(raw_dir / RAW_FILES["model"], index_col="ModelID")
    model = model[
        model["OncotreeLineage"].notna() & (model["OncotreePrimaryDisease"] != NON_CANCEROUS)
    ]

    # keep the tumour lines that have a screen, all three data types and a lineage
    ids = effect.index
    for other in (expression, damaging, hotspot, copy_number, model):
        ids = ids.intersection(other.index)
    ids = ids.sort_values()
    effect, expression = effect.loc[ids], expression.loc[ids]
    damaging, hotspot, copy_number = damaging.loc[ids], hotspot.loc[ids], copy_number.loc[ids]
    model = model.loc[ids]

    screened = screen_genes(effect, {gene_symbol(g) for g in essentials}, cfg["targets"])
    genes = screened.loc[screened["status"] == "target", "gene"].tolist()

    f = cfg["features"]
    copy_number = copy_number.fillna(copy_number.median())
    blocks = [
        _block(
            expression.loc[:, expression.std() >= f["expression_min_std"]],
            "expression",
            "expression",
        ),
        _block(
            damaging.loc[:, damaging.sum() >= f["damaging_min_lines"]],
            "damaging mutation",
            "mutation",
        ),
        _block(
            hotspot.loc[:, hotspot.sum() >= f["hotspot_min_lines"]], "hotspot mutation", "mutation"
        ),
        _block(
            copy_number.loc[:, copy_number.std() >= f["copy_number_min_std"]],
            "copy number",
            "copy_number",
        ),
    ]

    lines = pd.DataFrame(
        {
            "model_id": ids,
            "name": model["StrippedCellLineName"].to_numpy(),
            "lineage": pool_small_lineages(
                model["OncotreeLineage"], cfg["lineage"]["min_lines"]
            ).to_numpy(),
            "oncotree_lineage": model["OncotreeLineage"].to_numpy(),
            "disease": model["OncotreePrimaryDisease"].to_numpy(),
        }
    )
    data = Dataset(
        x=np.hstack([b[0] for b in blocks]),
        y=effect[genes].to_numpy(np.float32),
        lines=lines,
        features=pd.concat([b[1] for b in blocks], ignore_index=True),
        genes=genes,
    )
    return data, screened


def save_dataset(data: Dataset, screened: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "x.npy", data.x)
    np.save(out_dir / "y.npy", data.y)
    data.lines.to_csv(out_dir / "lines.csv", index=False)
    data.features.to_csv(out_dir / "features.csv", index=False)
    screened.to_csv(out_dir / "screened_genes.csv", index=False)


def load_screened(processed_dir: Path = PROCESSED_DIR) -> pd.DataFrame:
    return pd.read_csv(processed_dir / "screened_genes.csv")


def load_dataset(processed_dir: Path = PROCESSED_DIR, mmap: bool = False) -> Dataset:
    screened = load_screened(processed_dir)
    data = Dataset(
        x=np.load(processed_dir / "x.npy", mmap_mode="r" if mmap else None),
        y=np.load(processed_dir / "y.npy"),
        lines=pd.read_csv(processed_dir / "lines.csv"),
        features=pd.read_csv(processed_dir / "features.csv"),
        genes=screened.loc[screened["status"] == "target", "gene"].tolist(),
    )
    if data.y.shape[1] != len(data.genes) or data.x.shape[1] != len(data.features):
        raise ValueError(
            f"the files in {processed_dir} do not belong together; re-run prepare_data"
        )
    return data
