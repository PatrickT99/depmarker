"""Turn the benchmark output into the tables and figures shown in the README.

Also fits the tree model once on every line, which is where the feature rankings in
results/biomarkers.csv come from.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.transforms import Bbox

from depmarker.biomarkers import KNOWN_CONTROLS, biomarker_table, controls_table, final_importance
from depmarker.config import PROCESSED_DIR, RESULTS_DIR
from depmarker.data import Dataset, load_dataset, load_screened
from depmarker.models import standardise

matplotlib.use("Agg")
log = logging.getLogger("make_report")

MODEL_LABEL = {
    "lineage_mean": "Lineage mean",
    "ridge": "Ridge",
    "mlp": "Multitask MLP",
    "gbm": "Boosted trees",
    "gbm_expression": "Trees, expression only",
    "gbm_mutation": "Trees, mutation only",
    "gbm_copy_number": "Trees, copy number only",
}
MAIN_MODELS = ["lineage_mean", "ridge", "mlp", "gbm"]
FEATURE_MODELS = ["gbm_expression", "gbm_mutation", "gbm_copy_number", "gbm"]
SCHEME_LABEL = {"random": "random folds", "lineage": "lineage held out"}
SCHEME_COLOUR = {"random": "#4c72b0", "lineage": "#dd8452"}
GOOD_R = 0.4


def md_table(df: pd.DataFrame, digits: int = 2) -> str:
    def cell(v) -> str:
        if pd.isna(v):
            return ""
        if isinstance(v, (float, np.floating)):
            return f"{v:.{digits}f}"
        return str(v)

    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * df.shape[1]]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.to_numpy(dtype=object)]
    return "\n".join(lines) + "\n"


def summary_table(summary: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    rows = summary.set_index(["model", "scheme"])
    out = []
    for model in models:
        for scheme in SCHEME_LABEL:
            s = rows.loc[(model, scheme)]
            # the lineage mean is constant within a lineage, so it cannot rank lines inside one
            within = np.nan if model == "lineage_mean" else s["median_r_within"]
            out.append(
                {
                    "Model": MODEL_LABEL[model],
                    "Split": SCHEME_LABEL[scheme],
                    "Median r": s["median_r"],
                    "Median r within lineage": within,
                    "Genes r ≥ 0.2": int(s["n_r_ge_0.2"]),
                    "Genes r ≥ 0.4": int(s["n_r_ge_0.4"]),
                    "Genes r ≥ 0.6": int(s["n_r_ge_0.6"]),
                }
            )
    return pd.DataFrame(out)


def candidate_table(metrics: pd.DataFrame, biomarkers: pd.DataFrame, rule: dict) -> pd.DataFrame:
    """Targets that stay predictable in unseen lineages and have one stable top feature."""
    gbm = metrics[metrics["model"] == "gbm"]
    wide = gbm.pivot(index="gene", columns="scheme", values=["r", "r_within", "q"])
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    top = biomarkers[biomarkers["rank"] == 1].set_index("gene")
    table = wide.join(top[["feature", "self", "corr", "gain_share", "cv_support"]], how="inner")
    keep = (
        (table["r_lineage"] >= rule["min_r"])
        & (table["q_lineage"] <= rule["max_q"])
        & (table["q_random"] <= rule["max_q"])
        & (table["cv_support"] >= rule["min_cv_support"])
    )
    return table[keep].sort_values("r_lineage", ascending=False).reset_index()


def r_of(metrics: pd.DataFrame, model: str, scheme: str) -> pd.Series:
    rows = metrics[(metrics["model"] == model) & (metrics["scheme"] == scheme)]
    return rows.set_index("gene")["r"].fillna(0.0)


def fig_predictability(metrics: pd.DataFrame, path: Path) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(len(MAIN_MODELS))
    for k, scheme in enumerate(SCHEME_LABEL):
        shift = (k - 0.5) * 0.36
        rs = [r_of(metrics, m, scheme) for m in MAIN_MODELS]
        left.boxplot(
            rs,
            positions=x + shift,
            widths=0.3,
            patch_artist=True,
            showfliers=False,
            boxprops={"facecolor": SCHEME_COLOUR[scheme]},
            medianprops={"color": "black"},
        )
        right.bar(
            x + shift,
            [(r >= GOOD_R).sum() for r in rs],
            width=0.34,
            color=SCHEME_COLOUR[scheme],
            label=SCHEME_LABEL[scheme],
        )
    left.axhline(0, color="grey", lw=0.8)
    left.set_ylabel("per-gene r, predicted vs observed")
    right.set_ylabel(f"genes with r ≥ {GOOD_R}")
    right.legend(frameon=False)
    for ax in (left, right):
        ax.set_xticks(x, [MODEL_LABEL[m] for m in MAIN_MODELS])
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def label_points(ax, points: dict[str, tuple[float, float]], fontsize: float = 7) -> None:
    """Label each point, trying a few positions so labels stay clear of each other.

    Call after the axis limits and layout are final, because the test is done in pixels.
    """
    renderer = ax.figure.canvas.get_renderer()
    pixels = {name: ax.transData.transform(xy) for name, xy in points.items()}
    markers = {
        name: Bbox.from_extents(x - 4, y - 4, x + 4, y + 4) for name, (x, y) in pixels.items()
    }
    positions = [
        (4, 3, "left", "bottom"),
        (-4, 3, "right", "bottom"),
        (4, -3, "left", "top"),
        (-4, -3, "right", "top"),
        (4, 12, "left", "bottom"),
        (-4, -12, "right", "top"),
        (-4, 12, "right", "bottom"),
        (4, -12, "left", "top"),
    ]
    taken: list[Bbox] = []
    for name, xy in points.items():
        others = [box for other, box in markers.items() if other != name]
        for i, (dx, dy, ha, va) in enumerate(positions):
            text = ax.annotate(
                name,
                xy,
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va=va,
                fontsize=fontsize,
            )
            box = text.get_window_extent(renderer)
            if i == len(positions) - 1 or not any(box.overlaps(b) for b in taken + others):
                break
            text.remove()
        taken.append(box)


def fig_random_vs_lineage(metrics: pd.DataFrame, path: Path) -> None:
    a, b = r_of(metrics, "gbm", "random"), r_of(metrics, "gbm", "lineage")
    fig, ax = plt.subplots(figsize=(6.4, 6.2))
    ax.scatter(a, b, s=5, color="grey", alpha=0.35, linewidths=0)
    lo = min(a.min(), b.min(), 0) - 0.03
    ax.plot([lo, 1], [lo, 1], color="black", lw=0.8)
    controls = {c[0]: (a[c[0]], b[c[0]]) for c in KNOWN_CONTROLS if c[0] in a.index}
    ax.scatter(*zip(*controls.values(), strict=True), s=18, color="#c44e52", zorder=3)
    ax.set_xlabel("r, random folds")
    ax.set_ylabel("r, lineage held out")
    ax.set_xlim(lo, 1)
    ax.set_ylim(lo, 1)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    label_points(ax, controls)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_feature_types(metrics: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    x = np.arange(len(FEATURE_MODELS))
    for k, scheme in enumerate(SCHEME_LABEL):
        counts = [(r_of(metrics, m, scheme) >= GOOD_R).sum() for m in FEATURE_MODELS]
        ax.bar(
            x + (k - 0.5) * 0.36,
            counts,
            width=0.34,
            color=SCHEME_COLOUR[scheme],
            label=SCHEME_LABEL[scheme],
        )
    ax.set_xticks(x, ["expression", "mutation", "copy number", "all three"])
    ax.set_ylabel(f"genes with r ≥ {GOOD_R}")
    ax.set_xlabel("features given to the tree model")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_controls(data: Dataset, controls: pd.DataFrame, path: Path, n_panels: int = 6) -> None:
    """Observed gene effect against the expected biomarker, for the controls that came back."""
    found = controls[controls["status"] == "target"].dropna(subset=["expected_rank"])
    found = found.sort_values(["expected_rank", "r_random"], ascending=[True, False]).head(n_panels)
    if found.empty:
        return
    column = {name: i for i, name in enumerate(data.features["name"])}
    target = {g: j for j, g in enumerate(data.genes)}
    rng = np.random.default_rng(0)

    n_cols = min(3, len(found))
    n_rows = int(np.ceil(len(found) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.7 * n_cols, 3.3 * n_rows), squeeze=False)
    for ax, row in zip(axes.ravel(), found.itertuples(), strict=False):
        feature = np.asarray(data.x[:, column[row.expected_feature]])
        effect = data.y[:, target[row.target]]
        if "mutation" in row.expected_feature:
            groups = [effect[feature == 0], effect[feature > 0]]
            for pos, values in enumerate(groups):
                jitter = rng.uniform(-0.15, 0.15, len(values))
                ax.scatter(pos + jitter, values, s=5, color="grey", alpha=0.4, linewidths=0)
            ax.boxplot(groups, positions=[0, 1], widths=0.5, showfliers=False)
            ax.set_xticks([0, 1], [f"no (n={len(groups[0])})", f"yes (n={len(groups[1])})"])
        else:
            ax.scatter(feature, effect, s=5, color="grey", alpha=0.5, linewidths=0)
        ax.set_xlabel(row.expected_feature)
        ax.set_ylabel(f"{row.target} gene effect")
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes.ravel()[len(found) :]:
        ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", type=Path, default=RESULTS_DIR)
    parser.add_argument("--data", type=Path, default=PROCESSED_DIR)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    results = args.results
    tables, figures = results / "tables", results / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((results / "config_used.yaml").read_text(encoding="utf-8"))
    metrics = pd.read_csv(results / "gene_metrics.csv")
    summary = pd.read_csv(results / "summary.csv")

    data = load_dataset(args.data)
    run_genes = metrics["gene"].drop_duplicates().tolist()
    if run_genes != data.genes:  # a --quick run only covers some of the targets
        position = {g: i for i, g in enumerate(data.genes)}
        data = data.subset_targets(np.array([position[g] for g in run_genes]))
    with np.load(results / "cv_top_features.npz") as saved:
        cv_top = np.concatenate([saved["random"], saved["lineage"]])

    xs, _ = standardise(data.x, data.x[:1])
    cols, gain = final_importance(
        xs, data.y, data.type_columns(), cfg["shortlist"], cfg["gbm"], cfg["n_jobs"]
    )
    biomarkers = biomarker_table(data.genes, data.features, cols, gain, xs, data.y, cv_top)
    biomarkers.to_csv(results / "biomarkers.csv", index=False, float_format="%.4f")

    screened = load_screened(args.data)
    excluded = dict(zip(screened["gene"], screened["status"], strict=True))
    controls = controls_table(
        data.genes,
        data.features,
        cols,
        gain,
        r_of(metrics, "gbm", "random"),
        r_of(metrics, "gbm", "lineage"),
        excluded,
    )
    controls["expected_rank"] = controls["expected_rank"].astype("Int64")
    candidates = candidate_table(metrics, biomarkers, cfg["report"])
    candidates.to_csv(results / "candidates.csv", index=False, float_format="%.4f")

    (tables / "headline.md").write_text(
        md_table(summary_table(summary, MAIN_MODELS)), encoding="utf-8"
    )
    (tables / "feature_types.md").write_text(
        md_table(summary_table(summary, FEATURE_MODELS)), encoding="utf-8"
    )
    (tables / "controls.md").write_text(md_table(controls), encoding="utf-8")
    (tables / "candidates.md").write_text(md_table(candidates.head(40)), encoding="utf-8")

    fig_predictability(metrics, figures / "fig1_predictability.png")
    fig_random_vs_lineage(metrics, figures / "fig2_random_vs_lineage.png")
    fig_feature_types(metrics, figures / "fig3_feature_types.png")
    fig_controls(data, controls, figures / "fig4_controls.png")

    log.info(
        "%d candidates, %d shown in tables/candidates.md", len(candidates), min(40, len(candidates))
    )
    log.info("\n%s", controls.drop(columns="why").to_string(index=False))


if __name__ == "__main__":
    main()
