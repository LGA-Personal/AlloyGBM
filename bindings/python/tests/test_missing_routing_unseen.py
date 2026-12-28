"""Missing values that a node never saw in training go to its larger child.

When no training row of a node is missing in the split feature, the split
scan has nothing to learn a direction from. Such values used to follow the
left child whatever its size; they now follow the child that holds more of
the node's rows, which is closer to the node's own average. Rows the node
was fitted on are never missing there, so the trees themselves are
unchanged; only rows that arrive with a missing value are routed
differently.
"""

from __future__ import annotations

import numpy as np

from alloygbm import GBMClassifier, GBMRegressor


def _step_data(threshold: float, n: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    y = np.where(X[:, 0] > threshold, 5.0, -5.0) + 0.01 * rng.normal(size=n)
    return X, y


def test_missing_follows_the_larger_child_when_it_is_on_the_right():
    # 84% of rows lie above -1, so the right child is the larger one.
    X, y = _step_data(-1.0)
    model = GBMRegressor(n_estimators=1, max_depth=1, learning_rate=1.0, lambda_l2=0.0)
    model.fit(X, y)
    probe = np.array([[np.nan, 0.0], [3.0, 0.0], [-3.0, 0.0]])
    nan_pred, right_pred, left_pred = model.predict(probe)
    assert right_pred > left_pred
    assert nan_pred == right_pred


def test_missing_follows_the_larger_child_when_it_is_on_the_left():
    # 84% of rows lie below 1, so the left child is the larger one.
    X, y = _step_data(1.0)
    model = GBMRegressor(n_estimators=1, max_depth=1, learning_rate=1.0, lambda_l2=0.0)
    model.fit(X, y)
    nan_pred, left_pred = model.predict(np.array([[np.nan, 0.0], [-3.0, 0.0]]))
    assert nan_pred == left_pred


def test_learned_missing_direction_is_kept():
    # With missing rows in training the scan learns their direction, and
    # here they behave like the smaller (left) side.
    X, y = _step_data(-1.0)
    rng = np.random.default_rng(1)
    missing = rng.random(len(y)) < 0.1
    X[missing, 0] = np.nan
    y[missing] = -5.0
    model = GBMRegressor(n_estimators=1, max_depth=1, learning_rate=1.0, lambda_l2=0.0)
    model.fit(X, y)
    nan_pred, left_pred = model.predict(np.array([[np.nan, 0.0], [-3.0, 0.0]]))
    assert abs(nan_pred - left_pred) < 1e-3


def test_prediction_time_missing_values_hurt_less():
    from sklearn.datasets import make_friedman1

    X, y = make_friedman1(n_samples=6000, n_features=10, noise=1.0, random_state=0)
    X_train, y_train, X_test, y_test = X[:4000], y[:4000], X[4000:].copy(), y[4000:]
    X_test[np.random.default_rng(2).random(X_test.shape) < 0.1] = np.nan
    model = GBMRegressor(seed=0).fit(X_train, y_train)
    rmse = float(np.sqrt(np.mean((model.predict(X_test) - y_test) ** 2)))
    # Missing values sent to the left child gave about 3.7 here; the larger
    # child gives about 2.1 (a constant mean prediction scores about 4.9).
    assert rmse < 2.6


def test_classifier_routes_unseen_missing_to_larger_child():
    X, y = _step_data(-1.0)
    labels = (y > 0).astype(int)
    model = GBMClassifier(n_estimators=1, max_depth=1, learning_rate=1.0)
    model.fit(X, labels)
    proba = model.predict_proba(np.array([[np.nan, 0.0], [3.0, 0.0]]))[:, 1]
    assert proba[0] == proba[1]


def test_ranker_routes_unseen_missing_to_larger_child():
    from alloygbm import GBMRanker

    X, y = _step_data(-1.0)
    relevance = (y > 0).astype(int)
    group = np.repeat(np.arange(len(y) // 20), 20)
    model = GBMRanker(n_estimators=1, max_depth=1, learning_rate=1.0)
    model.fit(X, relevance, group=group)
    nan_score, right_score = model.predict(np.array([[np.nan, 0.0], [3.0, 0.0]]))
    assert nan_score == right_score


def test_vector_leaf_multiclass_routes_unseen_missing_to_larger_child():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(3000, 2))
    # Class 0 below -1 (about 16% of rows), classes 1 and 2 mixed above it, so
    # the one split is on feature 0 and its right child is the larger one.
    labels = np.where(X[:, 0] <= -1.0, 0, 1 + (rng.random(len(X)) < 0.3))
    model = GBMClassifier(
        n_estimators=1,
        max_depth=1,
        learning_rate=1.0,
        multiclass_strategy="vector_leaves",
    )
    model.fit(X, labels)
    proba = model.predict_proba(np.array([[np.nan, 0.0], [3.0, 0.0], [-3.0, 0.0]]))
    assert not np.allclose(proba[1], proba[2])
    np.testing.assert_array_equal(proba[0], proba[1])
