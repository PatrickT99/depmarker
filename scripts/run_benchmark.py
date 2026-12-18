"""Cross-validate every model under both split schemes.

Writes
------
results/predictions/{scheme}_{model}.npy   out-of-fold predictions (lines x target genes)
results/gene_metrics.csv                   one row per gene, scheme and model
results/summary.csv                        one row per scheme and model
results/cv_top_features.npz                top-5 tree features per gene from every fold
results/run_log.json                       fold sizes, chosen ridge penalties, MLP epochs, timings
results/config_used.yaml                   the configuration the numbers came from
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from depmarker.config import DEFAULT_CONFIG, FEATURE_TYPES, PROCESSED_DIR, RESULTS_DIR
from depmarker.data import Dataset, load_dataset
from depmarker.evaluation import gene_metrics, summarise
from depmarker.models import (
    MLPConfig,
    correlation_shortlist,
    predict_gbm,
    predict_lineage_mean,
    predict_mlp,
    predict_ridge,
    standardise,
)
from depmarker.splits import lineage_folds, random_folds, train_index

log = logging.getLogger("run_benchmark")

# the tree model on all three data types, then on each alone
GBM_SETS = {
    "gbm": FEATURE_TYPES,
    "gbm_expression": ("expression",),
    "gbm_mutation": ("mutation",),
    "gbm_copy_number": ("copy_number",),
}
MODELS = ["lineage_mean", "ridge", "mlp", *GBM_SETS]
TOP_KEPT = 5


def run_scheme(
    data: Dataset, folds: list[np.ndarray], cfg: dict, models: list[str]
) -> tuple[dict, np.ndarray | None, dict]:
    """Out-of-fold predictions for the requested models.

    Also returns the top tree features per fold (None unless "gbm" was requested).
    """
    n, n_targets = data.y.shape
    lineage = data.lines["lineage"].to_numpy()
    type_columns = data.type_columns()
    mlp_cfg = MLPConfig(**{**cfg["mlp"], "hidden": tuple(cfg["mlp"]["hidden"])})
    gbm_sets = {name: types for name, types in GBM_SETS.items() if name in models}

    preds = {m: np.zeros((n, n_targets), dtype=np.float32) for m in models}
    cv_top = (
        np.zeros((len(folds), n_targets, TOP_KEPT), dtype=np.int64) if "gbm" in models else None
    )
    info: dict = {"folds": []}

    for f, test in enumerate(folds):
        train = train_index(n, test)
        y_tr = data.y[train]
        xs_tr, xs_te = standardise(data.x[train], data.x[test])
        fold_info = {
            "n_train": len(train),
            "n_test": len(test),
            "test_lineages": sorted(set(lineage[test])),
        }

        if "lineage_mean" in models:
            preds["lineage_mean"][test] = predict_lineage_mean(y_tr, lineage[train], lineage[test])

        if "ridge" in models:
            t0 = time.time()
            preds["ridge"][test], alpha = predict_ridge(xs_tr, y_tr, xs_te, cfg["ridge"]["alphas"])
            fold_info["ridge_median_alpha"] = float(np.median(alpha))
            log.info("  fold %d ridge (%.0fs)", f, time.time() - t0)

        if "mlp" in models:
            t0 = time.time()
            pred, epochs = predict_mlp(xs_tr, y_tr, xs_te, mlp_cfg, seed=cfg["seed"] + f)
            preds["mlp"][test] = pred
            fold_info["mlp_epochs"] = epochs
            # a spread of zero means the network has collapsed to predicting the mean
            spread = float(np.median(pred.std(axis=0)))
            log.info(
                "  fold %d mlp, %d epochs, median prediction s.d. %.3f (%.0fs)",
                f,
                epochs,
                spread,
                time.time() - t0,
            )

        if gbm_sets:
            short = correlation_shortlist(xs_tr, y_tr, type_columns, cfg["shortlist"])
        for name, types in gbm_sets.items():
            t0 = time.time()
            cols = np.hstack([short[t] for t in types])
            preds[name][test], gain = predict_gbm(
                xs_tr, y_tr, xs_te, cols, cfg["gbm"], cfg["n_jobs"]
            )
            if name == "gbm":
                best = np.argsort(-gain, axis=1)[:, :TOP_KEPT]
                cv_top[f] = np.take_along_axis(cols, best, axis=1)
            log.info("  fold %d %s (%.0fs)", f, name, time.time() - t0)

        info["folds"].append(fold_info)
    return preds, cv_top, info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="smoke test: 60 target genes, small models, written to results/_quick",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODELS,
        default=MODELS,
        help="models to run. The others are scored from the predictions already saved in "
        "--out, so their settings in the config must not have changed since that run",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    data = load_dataset(args.data)
    out = args.out
    if args.quick:
        keep = np.linspace(0, data.y.shape[1] - 1, 60).astype(int)
        data = data.subset_targets(keep)
        cfg["gbm"]["n_estimators"] = 30
        cfg["mlp"]["max_epochs"] = 3
        out = args.out / "_quick"
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, out / "config_used.yaml")

    n = data.y.shape[0]
    lineage = data.lines["lineage"].to_numpy()
    schemes = {
        "random": random_folds(n, cfg["n_folds"], cfg["seed"]),
        "lineage": lineage_folds(lineage, cfg["n_folds"], cfg["seed"]),
    }
    log.info("%d lines, %d features, %d target genes", n, data.x.shape[1], data.y.shape[1])

    partial = set(args.models) != set(MODELS)
    run_log: dict = {"n_lines": n, "n_features": data.x.shape[1], "n_targets": data.y.shape[1]}
    if partial:  # keep what the earlier run recorded about the models that are not re-run
        run_log = json.loads((out / "run_log.json").read_text(encoding="utf-8"))

    metrics, summary, cv_tops = [], [], {}
    for scheme, folds in schemes.items():
        log.info("scheme: %s", scheme)
        t0 = time.time()
        preds, cv_top, info = run_scheme(data, folds, cfg, args.models)
        if partial:
            for old, new in zip(run_log[scheme]["folds"], info["folds"], strict=True):
                old.update(new)
        else:
            info["seconds"] = round(time.time() - t0)
            run_log[scheme] = info
        if cv_top is not None:
            cv_tops[scheme] = cv_top
        for model in MODELS:
            path = out / "predictions" / f"{scheme}_{model}.npy"
            if model in preds:
                np.save(path, preds[model])
            pred = np.load(path)
            m = gene_metrics(data.y, pred, lineage, data.genes)
            m.insert(0, "model", model)
            m.insert(0, "scheme", scheme)
            metrics.append(m)
            summary.append({"scheme": scheme, "model": model, **summarise(m)})

    pd.concat(metrics).to_csv(out / "gene_metrics.csv", index=False, float_format="%.4f")
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False, float_format="%.4f")
    if cv_tops:
        np.savez_compressed(out / "cv_top_features.npz", **cv_tops)
    (out / "run_log.json").write_text(json.dumps(run_log, indent=2), encoding="utf-8")
    log.info("\n%s", pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
