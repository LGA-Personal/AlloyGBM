"""Trees deeper than the node-id scheme allows stop growing instead of failing.

Node ids are heap-indexed, so a tree holds splits down to depth 16
(``alloygbm_core::MAX_TREE_DEPTH``). A larger ``max_depth`` used to fail the
fit partway through once a leaf-wise branch got that deep ("local node_id ...
exceeds supported tree-node slot limit 65536"). Builders now cap the depth at
16, so ``max_depth=64`` (LightGBM-style "unlimited") trains the same model as
``max_depth=16``.
"""

from __future__ import annotations

import numpy as np
import pytest

from alloygbm import GBMClassifier, GBMRanker, GBMRegressor, MultiLabelGBMRanker

DEPTH_CAP = 16


def _data(n: int = 20000, seed: int = 0):
    # Leaf-wise growth on this target builds long single-branch chains, which
    # reached past depth 16 within a few rounds before the cap existed.
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 20)).astype(np.float32)
    y = (
        X[:, 0]
        + np.sin(2 * X[:, 1])
        + X[:, 2] * X[:, 3]
        + 0.5 * (X[:, 4] > 0.5)
        + 0.3 * X[:, 5:15].sum(1)
        + 0.5 * rng.normal(size=n)
    )
    return X, y


LEAF_WISE = dict(
    n_estimators=60,
    learning_rate=0.1,
    tree_growth="leaf",
    max_leaves=63,
    min_data_in_leaf=1,
    lambda_l2=1.0,
    training_policy="manual",
)


def test_leaf_wise_regressor_with_unlimited_depth_trains_like_the_cap():
    X, y = _data()
    deep = GBMRegressor(max_depth=64, **LEAF_WISE).fit(X, y)
    capped = GBMRegressor(max_depth=DEPTH_CAP, **LEAF_WISE).fit(X, y)
    np.testing.assert_array_equal(deep.predict(X), capped.predict(X))
    assert np.isfinite(deep.predict(X)).all()


def test_max_depth_attribute_reports_the_depth_used():
    X, y = _data(n=2000)
    params = dict(LEAF_WISE, n_estimators=3)
    assert GBMRegressor(max_depth=64, **params).fit(X, y).max_depth_ == DEPTH_CAP
    assert GBMRegressor(max_depth=DEPTH_CAP, **params).fit(X, y).max_depth_ == DEPTH_CAP
    assert GBMRegressor(max_depth=7, **params).fit(X, y).max_depth_ == 7
    labels = (y > 0).astype(int)
    assert GBMClassifier(max_depth=40, **params).fit(X, labels).max_depth_ == DEPTH_CAP


def test_leaf_wise_classifier_with_unlimited_depth_trains_like_the_cap():
    X, y = _data()
    labels = (y > 0).astype(int)
    deep = GBMClassifier(max_depth=64, **LEAF_WISE).fit(X, labels)
    capped = GBMClassifier(max_depth=DEPTH_CAP, **LEAF_WISE).fit(X, labels)
    np.testing.assert_array_equal(deep.predict_proba(X), capped.predict_proba(X))


@pytest.mark.parametrize(
    ("strategy", "max_leaves", "rounds"),
    [("per_class_trees", 63, 15), ("vector_leaves", 255, 10)],
)
def test_leaf_wise_multiclass_with_unlimited_depth_trains(strategy, max_leaves, rounds):
    X, y = _data()
    labels = np.digitize(y, np.quantile(y, np.linspace(0, 1, 11)[1:-1]))
    params = dict(
        LEAF_WISE, n_estimators=rounds, max_leaves=max_leaves, multiclass_strategy=strategy
    )
    deep = GBMClassifier(max_depth=64, **params).fit(X, labels)
    capped = GBMClassifier(max_depth=DEPTH_CAP, **params).fit(X, labels)
    np.testing.assert_array_equal(deep.predict_proba(X), capped.predict_proba(X))


def test_leaf_wise_ranker_with_unlimited_depth_trains():
    X, y = _data()
    relevance = np.digitize(y, [-1.0, 0.0, 1.0])
    group = np.repeat(np.arange(len(y) // 50), 50)
    deep = GBMRanker(max_depth=64, **LEAF_WISE).fit(X, relevance, group=group)
    capped = GBMRanker(max_depth=DEPTH_CAP, **LEAF_WISE).fit(X, relevance, group=group)
    np.testing.assert_array_equal(deep.predict(X), capped.predict(X))


def test_level_wise_depth_above_the_cap_trains():
    X, y = _data(n=4000)
    params = dict(n_estimators=5, learning_rate=0.3, min_data_in_leaf=1, training_policy="manual")
    deep = GBMRegressor(max_depth=40, **params).fit(X, y)
    capped = GBMRegressor(max_depth=DEPTH_CAP, **params).fit(X, y)
    np.testing.assert_array_equal(deep.predict(X), capped.predict(X))


@pytest.mark.parametrize("growth", ["level", "leaf"])
def test_joint_multi_label_ranker_with_unlimited_depth_trains(growth):
    # With one row per leaf allowed, the joint trees reach past depth 16 here;
    # on the old code this fit failed with the same slot-limit error.
    rng = np.random.default_rng(0)
    n = 3000
    X = rng.normal(size=(n, 8)).astype(np.float32)
    y = X[:, 0] + np.sin(2 * X[:, 1]) + X[:, 2] * X[:, 3] + 0.5 * rng.normal(size=n)
    Y = np.column_stack(
        [
            np.digitize(y, np.quantile(y, [0.25, 0.5, 0.75])),
            np.digitize(-y, np.quantile(-y, [0.25, 0.5, 0.75])),
        ]
    )
    group = np.repeat(np.arange(n // 30), 30)
    params = dict(
        n_estimators=2,
        learning_rate=0.3,
        min_data_in_leaf=1,
        multi_label_mode="joint",
        tree_growth=growth,
    )
    if growth == "leaf":
        params["max_leaves"] = 1000
    deep = MultiLabelGBMRanker(max_depth=64, **params).fit(X, Y, group=group)
    capped = MultiLabelGBMRanker(max_depth=DEPTH_CAP, **params).fit(X, Y, group=group)
    np.testing.assert_array_equal(deep.predict(X), capped.predict(X))
