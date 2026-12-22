"""``max_depth="auto"``: depth 4 for regression under the auto policy, 6 elsewhere."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
from alloygbm import GBMClassifier, GBMRanker, GBMRegressor


def _regression(n=500, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    y = X[:, 0] * X[:, 1] + np.sin(X[:, 2]) + rng.normal(0, 0.3, n)
    return X, y


def test_default_is_auto_and_round_trips():
    model = GBMRegressor()
    assert model.get_params()["max_depth"] == "auto"
    assert "max_depth='auto'" in repr(model)
    assert "max_depth='auto'" in repr(GBMClassifier())
    model.set_params(max_depth=5)
    assert model.get_params()["max_depth"] == 5
    model.set_params(max_depth="auto")
    assert model.get_params()["max_depth"] == "auto"


@pytest.mark.parametrize("value", [0, -3, 2.5, True, "deep", None])
def test_invalid_values_rejected_at_fit(value):
    # Like the other parameters, values are checked when the model is fitted.
    X, y = _regression(n=100)
    with pytest.raises(ValueError, match="max_depth"):
        GBMRegressor(n_estimators=2, max_depth=value).fit(X, y)
    with pytest.raises(ValueError, match="max_depth"):
        GBMRegressor(n_estimators=2).set_params(max_depth=value).fit(X, y)


@pytest.mark.parametrize(
    ("estimator", "expected"),
    [
        (GBMRegressor(), 4),
        (GBMRegressor(objective="poisson"), 4),
        (GBMRegressor(objective="quantile"), 4),
        (GBMRegressor(training_policy="manual"), 6),
        (GBMRegressor(training_mode="morph"), 6),
        (GBMRegressor(leaf_model="linear"), 6),
        (GBMRegressor(max_depth=7), 7),
        (GBMRegressor(max_depth=6), 6),
        (GBMClassifier(), 6),
        (GBMClassifier(max_depth=4), 4),
        (GBMRanker(), 6),
    ],
)
def test_resolved_depth(estimator, expected):
    assert estimator._resolved_max_depth() == expected


def test_auto_regressor_fits_like_explicit_depth_four():
    X, y = _regression()
    auto = GBMRegressor(seed=0).fit(X, y)
    four = GBMRegressor(seed=0, max_depth=4).fit(X, y)
    assert auto.max_depth_ == 4
    np.testing.assert_array_equal(auto.predict(X), four.predict(X))
    assert auto.get_params()["max_depth"] == "auto"


def test_auto_classifier_fits_like_explicit_depth_six():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(400, 5))
    y = (X[:, 0] + X[:, 1] * X[:, 2] > 0).astype(int)
    auto = GBMClassifier(seed=0, n_estimators=20).fit(X, y)
    six = GBMClassifier(seed=0, n_estimators=20, max_depth=6).fit(X, y)
    assert auto.max_depth_ == 6
    np.testing.assert_array_equal(auto.predict_proba(X), six.predict_proba(X))


def test_pickle_and_save_load_keep_auto(tmp_path):
    X, y = _regression(n=200)
    model = GBMRegressor(seed=0, n_estimators=20).fit(X, y)
    restored = pickle.loads(pickle.dumps(model))
    assert restored.max_depth == "auto"
    np.testing.assert_array_equal(restored.predict(X), model.predict(X))
    path = tmp_path / "model.alloy"
    model.save_model(path)
    loaded = GBMRegressor.load_model(path)
    assert loaded.get_params()["max_depth"] == "auto"
    np.testing.assert_array_equal(loaded.predict(X), model.predict(X))
