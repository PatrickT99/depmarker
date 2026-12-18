import numpy as np
import pytest

from depmarker.models import (
    MLPConfig,
    correlation_shortlist,
    predict_gbm,
    predict_lineage_mean,
    predict_mlp,
    predict_ridge,
    standardise,
)

GBM = {"n_estimators": 40, "num_leaves": 4, "min_child_samples": 5, "n_jobs": 1, "verbose": -1}


@pytest.fixture
def planted():
    """200 lines, 30 features, 2 targets. Target 0 follows feature 7, target 1 feature 22."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 30)).astype(np.float32)
    y = np.column_stack([x[:, 7], -x[:, 22]]) + 0.3 * rng.normal(size=(200, 2))
    xs_tr, xs_te = standardise(x[:150], x[150:])
    return xs_tr, y[:150].astype(np.float32), xs_te, y[150:].astype(np.float32)


def corr(a, b):
    return np.corrcoef(a, b)[0, 1]


def test_standardise_uses_training_statistics_only():
    rng = np.random.default_rng(0)
    tr, te = rng.normal(5, 2, size=(100, 3)), rng.normal(0, 1, size=(10, 3))
    tr[:, 2] = 1.0
    s_tr, s_te = standardise(tr, te)
    np.testing.assert_allclose(s_tr[:, :2].mean(axis=0), 0, atol=1e-9)
    np.testing.assert_allclose(s_tr[:, :2].std(axis=0), 1, atol=1e-9)
    np.testing.assert_allclose(s_te, (te - tr.mean(axis=0)) / np.array([*tr[:, :2].std(axis=0), 1]))
    assert np.isfinite(s_tr).all()


def test_lineage_mean_falls_back_to_the_overall_mean():
    y_tr = np.array([[0.0], [-1.0], [-3.0], [-4.0]])
    lin_tr = np.array(["a", "a", "b", "b"])
    pred = predict_lineage_mean(y_tr, lin_tr, np.array(["a", "b", "unseen"]))
    np.testing.assert_allclose(pred[:, 0], [-0.5, -3.5, -2.0])


def test_shortlist_finds_the_planted_features_within_each_type(planted):
    xs_tr, y_tr, _, _ = planted
    types = {"expression": np.arange(0, 15), "mutation": np.arange(15, 30)}
    short = correlation_shortlist(xs_tr, y_tr, types, {"expression": 5, "mutation": 20})

    assert short["expression"].shape == (2, 5)
    assert short["mutation"].shape == (2, 15)  # the quota is capped at what exists
    assert short["expression"][0, 0] == 7
    assert short["mutation"][1, 0] == 22
    assert set(short["expression"].ravel()) <= set(range(15))

    brute = np.abs([corr(xs_tr[:, c], y_tr[:, 0]) for c in range(15)])
    assert short["expression"][0].tolist() == np.argsort(-brute)[:5].tolist()


def test_ridge_recovers_a_linear_signal(planted):
    xs_tr, y_tr, xs_te, y_te = planted
    pred, alpha = predict_ridge(xs_tr, y_tr, xs_te, [0.1, 1, 10, 100])
    assert pred.shape == y_te.shape
    assert alpha.shape == (2,)
    assert corr(pred[:, 0], y_te[:, 0]) > 0.9
    assert corr(pred[:, 1], y_te[:, 1]) > 0.9


def test_gbm_ranks_the_planted_feature_first(planted):
    xs_tr, y_tr, xs_te, y_te = planted
    shortlist = np.array([[3, 7, 11, 19], [22, 1, 2, 4]])
    pred, gain = predict_gbm(xs_tr, y_tr, xs_te, shortlist, GBM, n_jobs=1)
    assert pred.shape == y_te.shape
    assert gain.shape == shortlist.shape
    assert shortlist[0, gain[0].argmax()] == 7
    assert shortlist[1, gain[1].argmax()] == 22
    assert corr(pred[:, 0], y_te[:, 0]) > 0.8


def test_mlp_learns_and_is_reproducible(planted):
    xs_tr, y_tr, xs_te, y_te = planted
    cfg = MLPConfig(
        hidden=(32,), input_dropout=0.0, dropout=0.0, lr=1e-3, max_epochs=60, patience=10
    )
    pred, epochs = predict_mlp(xs_tr, y_tr, xs_te, cfg, seed=0)
    again, _ = predict_mlp(xs_tr, y_tr, xs_te, cfg, seed=0)
    assert pred.shape == y_te.shape
    assert 1 <= epochs <= 60
    assert corr(pred[:, 0], y_te[:, 0]) > 0.7
    np.testing.assert_allclose(pred, again, rtol=1e-5)
