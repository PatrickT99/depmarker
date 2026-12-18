"""Look up one gene: how well its dependency is predicted, and from which features.

Needs the output of run_benchmark.py and make_report.py.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from depmarker.config import PREDICTIONS_DIR, PROCESSED_DIR, RESULTS_DIR
from depmarker.data import load_dataset

MODELS = {
    "gbm": "Boosted trees",
    "ridge": "Ridge",
    "mlp": "Multitask MLP",
    "lineage_mean": "Lineage mean",
}
SCHEMES = {"lineage": "Lineage held out", "random": "Random folds"}

st.set_page_config(page_title="depmarker", layout="wide")


@st.cache_resource
def load():
    data = load_dataset(PROCESSED_DIR, mmap=True)
    metrics = pd.read_csv(RESULTS_DIR / "gene_metrics.csv")
    biomarkers = pd.read_csv(RESULTS_DIR / "biomarkers.csv")
    return data, metrics, biomarkers


@st.cache_resource
def predictions(scheme: str, model: str) -> np.ndarray:
    return np.load(PREDICTIONS_DIR / f"{scheme}_{model}.npy", mmap_mode="r")


if not (RESULTS_DIR / "biomarkers.csv").exists():
    st.error("No results yet. Run scripts/run_benchmark.py and scripts/make_report.py first.")
    st.stop()

data, metrics, biomarkers = load()
genes = sorted(data.genes)
column = {g: j for j, g in enumerate(data.genes)}

with st.sidebar:
    gene = st.selectbox("Gene", genes, index=genes.index("KRAS") if "KRAS" in genes else 0)
    scheme = st.radio("Split", list(SCHEMES), format_func=SCHEMES.get)
    model = st.selectbox("Model", list(MODELS), format_func=MODELS.get)

j = column[gene]
effect = data.y[:, j]
st.title(gene)
st.caption(
    f"Dependency (gene effect below -0.5) in {(effect < -0.5).sum()} of {len(effect)} cell lines. "
    "More negative gene effect means the line grows worse when the gene is knocked out."
)

scores = metrics[metrics["gene"] == gene].pivot(
    index="model", columns="scheme", values=["r", "r_within"]
)
scores = scores.loc[[m for m in MODELS if m in scores.index]].rename(index=MODELS)
scores.columns = [
    f"{SCHEMES[s]}: {'r within lineage' if kind == 'r_within' else 'r'}"
    for kind, s in scores.columns
]
st.dataframe(scores.style.format("{:.2f}"), width="stretch")

left, right = st.columns(2)

with left:
    st.subheader("Predicted against observed")
    pred = predictions(scheme, model)[:, j]
    lineage = data.lines["lineage"]
    highlight = st.selectbox("Highlight lineage", ["(none)", *sorted(lineage.unique())])
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.scatter(effect, pred, s=8, color="grey", alpha=0.5, linewidths=0)
    if highlight != "(none)":
        rows = (lineage == highlight).to_numpy()
        ax.scatter(effect[rows], pred[rows], s=14, color="#c44e52", label=highlight)
        ax.legend(frameon=False)
    lim = [min(effect.min(), pred.min()) - 0.1, max(effect.max(), pred.max()) + 0.1]
    ax.plot(lim, lim, color="black", lw=0.8)
    ax.set_xlabel("observed gene effect")
    ax.set_ylabel(f"out-of-fold prediction ({MODELS[model]})")
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig)

with right:
    st.subheader("Top features")
    top = biomarkers[biomarkers["gene"] == gene]
    if top.empty:
        st.write("The tree model found no usable feature for this gene.")
        st.stop()
    st.dataframe(
        top[["rank", "feature", "gain_share", "corr", "cv_support"]].style.format(
            {"gain_share": "{:.2f}", "corr": "{:+.2f}", "cv_support": "{:.1f}"}
        ),
        hide_index=True,
        width="stretch",
    )
    feature = st.selectbox("Plot against", top["feature"].tolist())
    values = np.asarray(data.x[:, data.features["name"].tolist().index(feature)])
    fig, ax = plt.subplots(figsize=(5, 3.6))
    if "mutation" in feature:
        groups = [effect[values == 0], effect[values > 0]]
        ax.boxplot(groups, positions=[0, 1], widths=0.5, showfliers=True)
        ax.set_xticks([0, 1], [f"no (n={len(groups[0])})", f"yes (n={len(groups[1])})"])
    else:
        ax.scatter(values, effect, s=8, color="grey", alpha=0.5, linewidths=0)
    ax.set_xlabel(feature)
    ax.set_ylabel(f"{gene} gene effect")
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig)
