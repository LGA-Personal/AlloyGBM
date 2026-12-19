"""Public ``leaf_newton_steps``: extra Newton steps per binary log-loss leaf."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
from alloygbm import GBMClassifier, GBMRegressor
from sklearn.datasets import make_classification
from sklearn.metrics import log_loss


def _binary(n: int = 1500, seed: int = 0):
    X, y = make_classification(n, 12, n_informative=5, random_state=seed)
    return X[:1100], y[:1100], X[1100:], y[1100:]


def _proba(model, X):
    return np.asarray(model.predict_proba(X))[:, 1]


def test_parameter_surface():
    model = GBMClassifier()
    assert model.get_params()["leaf_newton_steps"] is None
    assert "leaf_newton_steps=None" in repr(model)
    model.set_params(leaf_newton_steps=3)
    assert model.get_params()["leaf_newton_steps"] == 3


@pytest.mark.parametrize("value", [-1, 17, 1.5, True, "2"])
def test_invalid_values_rejected_at_fit(value):
    # Like the other parameters, values are checked when the model is fitted.
    X, y, _, _ = _binary(n=200)
    with pytest.raises(ValueError, match="leaf_newton_steps"):
        GBMClassifier(n_estimators=2, leaf_newton_steps=value).fit(X[:150], y[:150])
    with pytest.raises(ValueError, match="leaf_newton_steps"):
        GBMClassifier(n_estimators=2).set_params(leaf_newton_steps=value).fit(X[:150], y[:150])


def test_none_keeps_the_policy_choice():
    X, y, Xt, _ = _binary()
    common = {"n_estimators": 40, "learning_rate": 0.1, "seed": 0}
    # The auto policy uses two extra steps for binary log loss.
    auto = GBMClassifier(**common).fit(X, y)
    auto_two = GBMClassifier(**common, leaf_newton_steps=2).fit(X, y)
    np.testing.assert_array_equal(_proba(auto, Xt), _proba(auto_two, Xt))
    # Manual policy uses none.
    manual = GBMClassifier(**common, training_policy="manual").fit(X, y)
    manual_zero = GBMClassifier(**common, training_policy="manual", leaf_newton_steps=0).fit(X, y)
    np.testing.assert_array_equal(_proba(manual, Xt), _proba(manual_zero, Xt))


def test_explicit_steps_change_the_fit_under_either_policy():
    X, y, Xt, _ = _binary()
    common = {"n_estimators": 40, "learning_rate": 0.1, "seed": 0}
    auto_zero = GBMClassifier(**common, leaf_newton_steps=0).fit(X, y)
    auto_default = GBMClassifier(**common).fit(X, y)
    assert not np.array_equal(_proba(auto_zero, Xt), _proba(auto_default, Xt))
    manual_steps = GBMClassifier(
        **common, training_policy="manual", lambda_l2=3.0, leaf_newton_steps=2
    ).fit(X, y)
    manual_plain = GBMClassifier(**common, training_policy="manual", lambda_l2=3.0).fit(X, y)
    assert not np.array_equal(_proba(manual_steps, Xt), _proba(manual_plain, Xt))


def test_steps_help_with_leaf_l2():
    X, y, Xt, yt = _binary(seed=3)
    common = {
        "n_estimators": 60,
        "learning_rate": 0.1,
        "seed": 0,
        "training_policy": "manual",
        "lambda_l2": 3.0,
    }
    one = log_loss(yt, _proba(GBMClassifier(**common, leaf_newton_steps=0).fit(X, y), Xt))
    three = log_loss(yt, _proba(GBMClassifier(**common, leaf_newton_steps=2).fit(X, y), Xt))
    assert three < one


def test_regression_ignores_the_parameter():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 4))
    y = X[:, 0] - 2 * X[:, 1] + rng.normal(size=400)
    plain = GBMRegressor(n_estimators=20, seed=0).fit(X, y)
    stepped = GBMRegressor(n_estimators=20, seed=0, leaf_newton_steps=4).fit(X, y)
    np.testing.assert_array_equal(plain.predict(X), stepped.predict(X))


def test_pickle_from_before_the_parameter_existed():
    X, y, Xt, _ = _binary()
    model = GBMClassifier(n_estimators=10, seed=0).fit(X, y)
    state = model.__getstate__()
    state.pop("leaf_newton_steps")
    restored = GBMClassifier.__new__(GBMClassifier)
    restored.__setstate__(state)
    assert restored.leaf_newton_steps is None
    np.testing.assert_array_equal(_proba(restored, Xt), _proba(model, Xt))
    pickle.loads(pickle.dumps(restored))
