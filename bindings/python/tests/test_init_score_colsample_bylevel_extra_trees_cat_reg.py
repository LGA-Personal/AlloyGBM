"""Tests for init_score / eval_init_score, colsample_bylevel, extra_trees, and
native categorical regularization (cat_l2, cat_smooth, min_data_per_group, max_cat_to_onehot).
"""

from __future__ import annotations

import pickle

import numpy as np
import pytest

from alloygbm import GBMClassifier, GBMRanker, GBMRegressor


def _make_regression_data(n: int = 240, d: int = 8, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    y = (
        2.5 * X[:, 0]
        - 1.8 * X[:, 1]
        + 1.2 * np.sin(X[:, 2])
        + 0.7 * X[:, 3] * X[:, 4]
        + rng.normal(scale=0.15, size=n)
    ).astype(np.float32)
    return X, y


def test_init_score_residual_boosting_regressor():
    X, y = _make_regression_data(n=200, d=6, seed=11)
    X_train, X_val = X[:150], X[150:]
    y_train, y_val = y[:150], y[150:]

    # Base model predicts a coarse linear approximation
    base_train = (2.0 * X_train[:, 0]).astype(np.float32)
    base_val = (2.0 * X_val[:, 0]).astype(np.float32)
    base_mse = float(np.mean((y_val - base_val) ** 2))

    model = GBMRegressor(
        n_estimators=25,
        learning_rate=0.1,
        max_depth=4,
        training_policy="manual",
        seed=7,
    )
    model.fit(
        X_train,
        y_train,
        init_score=base_train,
        eval_set=(X_val, y_val),
        eval_init_score=base_val,
    )
    combined_pred = base_val + model.predict(X_val)
    combined_mse = float(np.mean((y_val - combined_pred) ** 2))
    assert combined_mse < base_mse * 0.5
    assert model.evals_result_["validation"]["rmse"][-1] == pytest.approx(
        combined_mse**0.5, abs=1e-5
    )

    # Exact init_score == y_train leaves zero residuals -> near-zero predictions
    zero_res = GBMRegressor(
        n_estimators=10,
        learning_rate=0.1,
        max_depth=3,
        training_policy="manual",
        seed=7,
    )
    zero_res.fit(X_train, y_train, init_score=y_train)
    assert np.allclose(zero_res.predict(X_train), 0.0, atol=1e-5)


def test_init_score_binary_and_multiclass_classifier():
    rng = np.random.default_rng(19)
    X = rng.normal(size=(180, 5)).astype(np.float32)
    logits = 1.5 * X[:, 0] - 1.2 * X[:, 1]
    y_bin = (logits > 0).astype(np.int32)

    base_margin = (0.5 * X[:, 0]).astype(np.float32)
    clf = GBMClassifier(
        n_estimators=15,
        learning_rate=0.1,
        max_depth=3,
        training_policy="manual",
        seed=3,
    )
    clf.fit(
        X[:140],
        y_bin[:140],
        init_score=base_margin[:140],
        eval_set=(X[140:], y_bin[140:]),
        eval_init_score=base_margin[140:],
    )
    proba = clf.predict_proba(X[140:])
    assert proba.shape == (40, 2)
    assert np.all(np.isfinite(proba))

    # Multiclass (3 classes) with 2D (n, K) init_score
    y_mc = np.where(X[:, 0] < -0.4, 0, np.where(X[:, 0] < 0.4, 1, 2)).astype(np.int32)
    mc_init = np.zeros((180, 3), dtype=np.float32)
    mc_init[:, 0] = -0.5 * X[:, 0]
    mc_init[:, 2] = 0.5 * X[:, 0]
    mc = GBMClassifier(
        n_estimators=10,
        learning_rate=0.1,
        max_depth=3,
        training_policy="manual",
        seed=5,
    )
    mc.fit(
        X[:140],
        y_mc[:140],
        init_score=mc_init[:140],
        eval_set=(X[140:], y_mc[140:]),
        eval_init_score=mc_init[140:],
    )
    mc_proba = mc.predict_proba(X[140:])
    assert mc_proba.shape == (40, 3)
    assert np.allclose(mc_proba.sum(axis=1), 1.0, atol=1e-5)


def test_init_score_ranker_reorders_with_unsorted_groups():
    rng = np.random.default_rng(23)
    n = 60
    X = rng.normal(size=(n, 4)).astype(np.float32)
    # Deliberately interleaved group IDs
    group = np.tile(np.arange(6, dtype=np.int32), 10)
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(np.float32)
    init_score = (0.4 * X[:, 0]).astype(np.float32)

    ranker = GBMRanker(
        n_estimators=10,
        learning_rate=0.1,
        max_depth=3,
        training_policy="manual",
        seed=9,
    )
    ranker.fit(X, y, group=group, init_score=init_score)
    preds = ranker.predict(X)
    assert preds.shape == (n,)
    assert np.all(np.isfinite(preds))


def test_init_score_validation_errors():
    X, y = _make_regression_data(n=40, d=5, seed=1)
    m = GBMRegressor(n_estimators=3, training_policy="manual")
    with pytest.raises(ValueError, match="finite"):
        m.fit(X, y, init_score=np.array([np.nan] + [0.0] * 39, dtype=np.float32))
    with pytest.raises(ValueError, match="eval_set"):
        m.fit(X, y, eval_init_score=np.zeros(10, dtype=np.float32))
    with pytest.raises(ValueError, match="shape"):
        m.fit(X, y, init_score=np.zeros(10, dtype=np.float32))


def test_colsample_bylevel_deterministic_and_validated():
    X, y = _make_regression_data(n=180, d=12, seed=31)
    m1 = GBMRegressor(
        n_estimators=12,
        max_depth=4,
        colsample_bylevel=0.5,
        training_policy="manual",
        seed=17,
    ).fit(X, y)
    m2 = GBMRegressor(
        n_estimators=12,
        max_depth=4,
        colsample_bylevel=0.5,
        training_policy="manual",
        seed=17,
    ).fit(X, y)
    m_full = GBMRegressor(
        n_estimators=12,
        max_depth=4,
        colsample_bylevel=1.0,
        training_policy="manual",
        seed=17,
    ).fit(X, y)

    p1 = m1.predict(X)
    p2 = m2.predict(X)
    p_full = m_full.predict(X)
    assert np.array_equal(p1, p2)
    assert not np.allclose(p1, p_full)

    with pytest.raises(ValueError, match="colsample_bylevel"):
        GBMRegressor(n_estimators=3, colsample_bylevel=0.0).fit(X, y)
    with pytest.raises(ValueError, match="colsample_bylevel"):
        GBMRegressor(n_estimators=3, colsample_bylevel=1.5).fit(X, y)


def test_extra_trees_deterministic_and_distinct():
    X, y = _make_regression_data(n=200, d=6, seed=41)
    et1 = GBMRegressor(
        n_estimators=20,
        max_depth=4,
        extra_trees=True,
        training_policy="manual",
        seed=13,
    ).fit(X, y)
    et2 = GBMRegressor(
        n_estimators=20,
        max_depth=4,
        extra_trees=True,
        training_policy="manual",
        seed=13,
    ).fit(X, y)
    std = GBMRegressor(
        n_estimators=20,
        max_depth=4,
        extra_trees=False,
        training_policy="manual",
        seed=13,
    ).fit(X, y)

    p1 = et1.predict(X)
    p2 = et2.predict(X)
    p_std = std.predict(X)
    assert np.array_equal(p1, p2)
    assert not np.allclose(p1, p_std)
    # Extra trees should still fit the signal well
    assert float(np.corrcoef(y, p1)[0, 1]) > 0.85


def test_categorical_regularization_and_onehot():
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(53)
    n = 240
    cats = np.array(["A", "B", "C", "D", "E", "RARE"])
    probs = np.array([0.24, 0.24, 0.24, 0.14, 0.12, 0.02])
    cat_vals = rng.choice(cats, size=n, p=probs)
    X_num = rng.normal(size=(n, 2)).astype(np.float32)
    df = pd.DataFrame(
        {
            "cat": pd.Categorical(cat_vals),
            "x1": X_num[:, 0],
            "x2": X_num[:, 1],
        }
    )
    cat_effect = {"A": -2.0, "B": -1.0, "C": 0.5, "D": 2.0, "E": 3.0, "RARE": 8.0}
    y = np.array([cat_effect[c] for c in cat_vals], dtype=np.float32) + 0.2 * X_num[:, 0]

    base = GBMRegressor(
        n_estimators=10,
        max_depth=3,
        max_cat_threshold=16,
        training_policy="manual",
        seed=7,
    ).fit(df, y)

    reg = GBMRegressor(
        n_estimators=10,
        max_depth=3,
        max_cat_threshold=16,
        cat_l2=25.0,
        cat_smooth=20.0,
        min_data_per_group=10,
        max_cat_to_onehot=8,
        training_policy="manual",
        seed=7,
    ).fit(df, y)

    p_base = base.predict(df)
    p_reg = reg.predict(df)
    assert np.all(np.isfinite(p_reg))
    assert not np.allclose(p_base, p_reg)

    # Pickle round-trip preserves new parameters
    restored = pickle.loads(pickle.dumps(reg))
    assert restored.cat_l2 == 25.0
    assert restored.cat_smooth == 20.0
    assert restored.min_data_per_group == 10
    assert restored.max_cat_to_onehot == 8
    assert np.allclose(restored.predict(df), p_reg)


def test_init_score_requires_matching_validation_offsets_and_input_shape():
    X = np.arange(60, dtype=np.float32).reshape(30, 2)
    y = X[:, 0]
    with pytest.raises(ValueError, match="both be supplied"):
        GBMRegressor(n_estimators=1).fit(X, y, init_score=y, eval_set=(X, y))
    labels = np.arange(len(X)) % 3
    with pytest.raises(ValueError, match="must have shape"):
        GBMClassifier(n_estimators=1).fit(X, labels, init_score=np.zeros((3, len(X))))


def test_warm_start_rejects_previous_offset_model_after_round_trip():
    X = np.arange(60, dtype=np.float32).reshape(30, 2)
    y = X[:, 0]
    prior = GBMRegressor(n_estimators=2).fit(X, y, init_score=y / 2)
    restored = pickle.loads(pickle.dumps(prior))
    with pytest.raises(ValueError, match="offset-trained model"):
        GBMRegressor(n_estimators=2).fit(X, y, init_model=restored)
