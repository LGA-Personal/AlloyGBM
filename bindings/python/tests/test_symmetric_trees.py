import pickle
import numpy as np
import pytest

from alloygbm import GBMClassifier, GBMRanker, GBMRegressor


def _make_regression_data(n: int = 240, seed: int = 7):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5)).astype(np.float32)
    y = (
        1.5 * (X[:, 0] > 0.0).astype(np.float32)
        - 1.2 * (X[:, 1] > 0.2).astype(np.float32)
        + 0.4 * X[:, 2]
        + 0.1 * rng.normal(size=n).astype(np.float32)
    )
    return X, y


def test_symmetric_regression_and_artifact_roundtrip_and_shap():
    X, y = _make_regression_data()
    model = GBMRegressor(
        n_estimators=12,
        max_depth=3,
        learning_rate=0.2,
        tree_growth="symmetric",
        training_policy="manual",
        min_data_in_leaf=5,
        lambda_l2=1.0,
        seed=42,
    )
    model.fit(X, y)
    preds = model.predict(X)
    assert preds.shape == (len(X),)
    assert np.all(np.isfinite(preds))
    base_mse = float(np.mean((y - np.mean(y)) ** 2))
    mse = float(np.mean((y - preds) ** 2))
    assert mse < base_mse

    # QuickScorer vs portable artifact prediction parity.
    artifact = model.artifact_bytes
    assert len(artifact) > 0
    reloaded_preds = np.asarray(model.predict_from_artifact(artifact, X))
    np.testing.assert_allclose(preds, reloaded_preds, rtol=1e-5, atol=1e-5)

    # Pickle roundtrip preserves predictions and param.
    restored = pickle.loads(pickle.dumps(model))
    assert restored.tree_growth == "symmetric"
    np.testing.assert_allclose(preds, restored.predict(X), rtol=1e-5, atol=1e-5)

    # TreeSHAP additivity: expected_value + sum(shap) == prediction.
    expected_value, shap_rows = model.shap_values(X[:40], include_expected_value=True)
    shap_vals = np.asarray(shap_rows, dtype=np.float64)
    assert shap_vals.shape == (40, X.shape[1])
    assert np.all(np.isfinite(shap_vals))
    np.testing.assert_allclose(
        expected_value + shap_vals.sum(axis=1),
        preds[:40],
        rtol=1e-4,
        atol=1e-5,
    )


def test_symmetric_nan_routing():
    rng = np.random.default_rng(13)
    X = rng.normal(size=(200, 4)).astype(np.float32)
    nan_mask = rng.random(200) < 0.2
    X[nan_mask, 0] = np.nan
    y = np.where(nan_mask, 4.0, np.where(X[:, 0] > 0.0, 1.0, -2.0)).astype(np.float32)

    model = GBMRegressor(
        n_estimators=10,
        max_depth=3,
        learning_rate=0.25,
        tree_growth="symmetric",
        training_policy="manual",
        min_data_in_leaf=4,
        seed=13,
    )
    model.fit(X, y)
    preds = model.predict(X)
    assert np.all(np.isfinite(preds))
    assert float(preds[nan_mask].mean()) > float(preds[~nan_mask].mean())


def test_symmetric_binary_multiclass_and_ranking():
    X, y_reg = _make_regression_data(240, seed=19)

    # Binary classification
    y_bin = (y_reg > np.median(y_reg)).astype(int)
    clf = GBMClassifier(
        n_estimators=10,
        max_depth=3,
        learning_rate=0.2,
        tree_growth="symmetric",
        training_policy="manual",
        min_data_in_leaf=4,
        seed=19,
    )
    clf.fit(X, y_bin)
    proba = clf.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert np.all(np.isfinite(proba))
    assert (clf.predict(X) == y_bin).mean() > 0.7

    # Multiclass classification
    rng = np.random.default_rng(23)
    y_mc = np.where(X[:, 0] < -0.4, 0, np.where(X[:, 1] > 0.3, 2, 1))
    mc = GBMClassifier(
        n_estimators=10,
        max_depth=3,
        learning_rate=0.25,
        tree_growth="symmetric",
        training_policy="manual",
        min_data_in_leaf=4,
        seed=23,
    )
    mc.fit(X, y_mc)
    mc_proba = mc.predict_proba(X)
    assert mc_proba.shape == (len(X), 3)
    np.testing.assert_allclose(mc_proba.sum(axis=1), 1.0, atol=1e-5)
    assert (mc.predict(X) == y_mc).mean() > 0.6

    # Ranking
    groups = np.repeat(np.arange(12), 20)
    y_rank = rng.integers(0, 4, size=240).astype(np.float32)
    ranker = GBMRanker(
        n_estimators=8,
        max_depth=3,
        learning_rate=0.2,
        tree_growth="symmetric",
        training_policy="manual",
        min_data_in_leaf=4,
        seed=29,
    )
    ranker.fit(X, y_rank, group=groups)
    scores = ranker.predict(X)
    assert scores.shape == (240,)
    assert np.all(np.isfinite(scores))


def test_symmetric_rejects_unsupported_combinations():
    X, y = _make_regression_data(60, seed=5)

    with pytest.raises(ValueError, match="monotone_constraints"):
        GBMRegressor(
            n_estimators=3,
            max_depth=2,
            tree_growth="symmetric",
            monotone_constraints=[1, 0, 0, 0, 0],
        ).fit(X, y)

    with pytest.raises(ValueError, match="interaction_constraints"):
        GBMRegressor(
            n_estimators=3,
            max_depth=2,
            tree_growth="symmetric",
            interaction_constraints=[[0, 1]],
        ).fit(X, y)

    with pytest.raises(ValueError, match="leaf_model"):
        GBMRegressor(
            n_estimators=3,
            max_depth=2,
            tree_growth="symmetric",
            leaf_model="linear",
        ).fit(X, y)

    with pytest.raises(ValueError, match="era_split_mode"):
        GBMRegressor(
            n_estimators=3,
            max_depth=2,
            tree_growth="symmetric",
            era_split_mode="mean",
        ).fit(X, y, time_index=np.repeat(np.arange(3), 20))

    with pytest.raises(ValueError, match="split_penalty"):
        GBMRegressor(
            n_estimators=3,
            max_depth=2,
            tree_growth="symmetric",
            neutralization="split_penalty",
            factor_penalty=1.0,
        ).fit(X, y, factor_exposures=np.ones((len(X), 1), dtype=np.float32))

    with pytest.raises(ValueError, match="benchmark_split_penalty"):
        GBMRegressor(
            n_estimators=3,
            max_depth=2,
            tree_growth="symmetric",
            benchmark_mode="split",
            benchmark_split_penalty=1.0,
        ).fit(X, y, benchmark=X[:, :1])


def test_unseen_missing_routes_to_larger_child_at_each_symmetric_node():
    X = np.array([[0, 0]] * 80 + [[0, 1]] * 20 + [[1, 0]] * 20 + [[1, 1]] * 80)
    y = 10 * X[:, 0] + 2 * X[:, 1]
    model = GBMRegressor(
        n_estimators=1,
        max_depth=2,
        min_data_in_leaf=5,
        tree_growth="symmetric",
        training_policy="manual",
    ).fit(X, y)
    probe = np.array([[0, 0], [0, 1], [0, np.nan], [1, 0], [1, 1], [1, np.nan]])
    left_low, left_high, left_missing, right_low, right_high, right_missing = model.predict(probe)
    assert left_low != left_high
    assert right_low != right_high
    assert left_missing == left_low
    assert right_missing == right_high
