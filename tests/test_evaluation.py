import numpy as np
import pytest
from scipy import stats

from depmarker.evaluation import (
    benjamini_hochberg,
    centre_by_group,
    columnwise_pearson,
    gene_metrics,
    pearson_pvalue,
    summarise,
)


def test_columnwise_pearson_matches_numpy():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(50, 4)), rng.normal(size=(50, 4))
    b[:, 0] += 2 * a[:, 0]
    expected = [np.corrcoef(a[:, j], b[:, j])[0, 1] for j in range(4)]
    np.testing.assert_allclose(columnwise_pearson(a, b), expected)


def test_constant_predictions_score_nan_not_an_error():
    a = np.random.default_rng(0).normal(size=(20, 2))
    b = a.copy()
    b[:, 1] = 3.0
    r = columnwise_pearson(a, b)
    assert r[0] == pytest.approx(1.0)
    assert np.isnan(r[1])


def test_centre_by_group_removes_group_means():
    rng = np.random.default_rng(0)
    groups = np.array(["a"] * 10 + ["b"] * 15)
    m = rng.normal(size=(25, 3)) + np.where(groups == "a", 5.0, -5.0)[:, None]
    centred = centre_by_group(m, groups)
    np.testing.assert_allclose(centred[groups == "a"].mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(centred[groups == "b"].mean(axis=0), 0, atol=1e-12)


def test_pearson_pvalue_matches_scipy():
    rng = np.random.default_rng(0)
    x = rng.normal(size=80)
    y = 0.3 * x + rng.normal(size=80)
    res = stats.pearsonr(x, y, alternative="greater")
    assert pearson_pvalue(np.array([res.statistic]), 80)[0] == pytest.approx(res.pvalue)


def test_benjamini_hochberg_by_hand():
    # sorted p: .005 .01 .03 .04 -> p*m/rank: .02 .02 .04 .04
    q = benjamini_hochberg(np.array([0.01, 0.04, 0.03, 0.005, np.nan]))
    np.testing.assert_allclose(q[:4], [0.02, 0.04, 0.04, 0.02])
    assert np.isnan(q[4])


def test_r_within_ignores_what_lineage_alone_explains():
    rng = np.random.default_rng(0)
    lineage = np.repeat(["a", "b", "c", "d"], 50)
    offset = np.repeat([0.0, -1.0, -2.0, -3.0], 50)
    y = (offset + 0.3 * rng.normal(size=200))[:, None]
    # a prediction that knows the tissue and nothing else
    pred = (offset + 0.01 * rng.normal(size=200))[:, None]
    m = gene_metrics(y, pred, lineage, ["G"])
    assert m.loc[0, "r"] > 0.9
    assert abs(m.loc[0, "r_within"]) < 0.2


def test_summarise_counts_genes_over_each_threshold():
    rng = np.random.default_rng(0)
    y = rng.normal(size=(100, 3))
    pred = np.column_stack([y[:, 0], y[:, 1] + rng.normal(size=100), rng.normal(size=100)])
    s = summarise(gene_metrics(y, pred, np.repeat(["a", "b"], 50), ["A", "B", "C"]))
    assert s["n_genes"] == 3
    assert s["n_r_ge_0.6"] == 2
    assert s["n_r_ge_0.2"] == 2
