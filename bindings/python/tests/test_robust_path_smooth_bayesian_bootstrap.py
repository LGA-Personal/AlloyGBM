"""Tests for robust objectives (huber, pseudo_huber, absolute_error), path_smooth, and bayesian_bootstrap."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

from alloygbm import GBMClassifier, GBMRegressor


def _outlier_regression_data(seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(240, 4)).astype(np.float32)
    y_clean = (2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.5 * X[:, 2]).astype(np.float32)
    y_noisy = y_clean.copy()
    y_noisy[:12] += 40.0  # 5% extreme outliers
    return X, y_clean, y_noisy


@pytest.mark.parametrize("objective", ["huber", "pseudo_huber", "absolute_error", "l1", "mae"])
def test_robust_objectives_fit_predict_pickle_and_beat_mse_on_outliers(objective: str) -> None:
    X, y_clean, y_noisy = _outlier_regression_data()
    X_tr, X_te = X[:180], X[180:]
    y_tr_noisy, y_te_clean = y_noisy[:180], y_clean[180:]

    mse_model = GBMRegressor(
        objective="squared_error", n_estimators=40, max_depth=4, learning_rate=0.1, seed=7
    ).fit(X_tr, y_tr_noisy)
    robust_model = GBMRegressor(
        objective=objective,
        huber_delta=1.0,
        n_estimators=40,
        max_depth=4,
        learning_rate=0.1,
        seed=7,
    ).fit(X_tr, y_tr_noisy)

    mse_mae = float(np.mean(np.abs(mse_model.predict(X_te) - y_te_clean)))
    robust_mae = float(np.mean(np.abs(robust_model.predict(X_te) - y_te_clean)))
    assert np.isfinite(robust_mae)
    assert robust_mae < mse_mae, f"{objective}: expected {robust_mae:.4f} < {mse_mae:.4f}"

    # Pickle roundtrip preserves predictions bit-for-bit.
    restored = pickle.loads(pickle.dumps(robust_model))
    np.testing.assert_array_equal(restored.predict(X_te), robust_model.predict(X_te))


def test_pseudo_huber_auto_rounds_works() -> None:
    X, _, y_noisy = _outlier_regression_data(seed=9)
    model = GBMRegressor(objective="pseudo_huber", huber_delta=1.5, n_estimators="auto", seed=3)
    model.fit(X, y_noisy)
    preds = model.predict(X[:10])
    assert preds.shape == (10,)
    assert np.all(np.isfinite(preds))


def test_path_smooth_shrinks_predictions_monotonically() -> None:
    rng = np.random.default_rng(11)
    X = rng.normal(size=(160, 4)).astype(np.float32)
    y = (1.5 * X[:, 0] + rng.normal(scale=0.5, size=160)).astype(np.float32)

    m0 = GBMRegressor(
        n_estimators=20, max_depth=4, path_smooth=0.0, training_policy="manual", seed=5
    ).fit(X, y)
    m_hi = GBMRegressor(
        n_estimators=20, max_depth=4, path_smooth=50.0, training_policy="manual", seed=5
    ).fit(X, y)

    p0 = m0.predict(X)
    p_hi = m_hi.predict(X)
    assert float(np.std(p_hi)) < float(np.std(p0))


def test_bayesian_bootstrap_deterministic_and_supports_classifier() -> None:
    rng = np.random.default_rng(21)
    X = rng.normal(size=(160, 4)).astype(np.float32)
    y = (X[:, 0] - 0.5 * X[:, 1] + rng.normal(scale=0.2, size=160)).astype(np.float32)

    m1 = GBMRegressor(
        n_estimators=15,
        max_depth=3,
        boosting_mode="bayesian_bootstrap",
        bagging_temperature=1.0,
        seed=42,
        deterministic=True,
    ).fit(X, y)
    m2 = GBMRegressor(
        n_estimators=15,
        max_depth=3,
        boosting_mode="bayesian_bootstrap",
        bagging_temperature=1.0,
        seed=42,
        deterministic=True,
    ).fit(X, y)
    np.testing.assert_array_equal(m1.predict(X), m2.predict(X))

    # temperature=0.0 reduces to uniform weights (1.0), matching standard boosting
    m_t0 = GBMRegressor(
        n_estimators=15,
        max_depth=3,
        boosting_mode="bayesian_bootstrap",
        bagging_temperature=0.0,
        training_policy="manual",
        seed=42,
        deterministic=True,
    ).fit(X, y)
    m_std = GBMRegressor(
        n_estimators=15,
        max_depth=3,
        boosting_mode="standard",
        training_policy="manual",
        seed=42,
        deterministic=True,
    ).fit(X, y)
    np.testing.assert_allclose(m_t0.predict(X), m_std.predict(X), atol=1e-5)

    # Works on binary & multiclass classification as well.
    y_mc = np.digitize(y, np.quantile(y, [0.33, 0.66])).astype(np.int64)
    clf = GBMClassifier(
        n_estimators=10,
        max_depth=3,
        boosting_mode="bayesian_bootstrap",
        bagging_temperature=1.0,
        seed=7,
    ).fit(X, y_mc)
    probs = clf.predict_proba(X[:5])
    assert probs.shape == (5, 3)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_invalid_huber_delta_path_smooth_and_bagging_temperature() -> None:
    with pytest.raises(ValueError, match="huber_delta"):
        GBMRegressor(objective="huber", huber_delta=0.0).fit([[0.0], [1.0]], [0.0, 1.0])
    with pytest.raises(ValueError, match="path_smooth"):
        GBMRegressor(path_smooth=-1.0).fit([[0.0], [1.0]], [0.0, 1.0])
    with pytest.raises(ValueError, match="bagging_temperature"):
        GBMRegressor(boosting_mode="bayesian_bootstrap", bagging_temperature=-0.5).fit(
            [[0.0], [1.0]], [0.0, 1.0]
        )
