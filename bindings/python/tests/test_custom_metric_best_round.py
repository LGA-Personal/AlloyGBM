"""best_iteration_ / best_score_ with a custom eval_metric, on every estimator
that accepts one (regressor, binary classifier, ranker)."""

from __future__ import annotations

import numpy as np
import pytest

from alloygbm import GBMClassifier, GBMRanker, GBMRegressor


def _data(n, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    y = 2.0 * X[:, 0] + np.sin(X[:, 1]) + rng.normal(scale=0.3, size=n)
    return X, y


def _peaking_metric(n_val, best_round, higher_is_better):
    """Ignores predictions; best at ``best_round`` (1-based) either way."""
    calls = []

    def metric(y_true, y_pred):
        calls.append(len(y_pred))
        evaluated = sum(1 for n in calls if n == n_val)
        distance = abs(evaluated - best_round)
        value = -distance if higher_is_better else distance
        return ("peak", float(value), higher_is_better)

    return metric


@pytest.mark.parametrize("higher_is_better", [False, True])
def test_regressor_custom_metric_sets_best_round_and_score(higher_is_better):
    X, y = _data(200, 0)
    X_val, y_val = _data(100, 7)
    model = GBMRegressor(
        n_estimators=200, learning_rate=0.05, early_stopping_rounds=10, seed=1
    )
    model.fit(
        X,
        y,
        eval_set=(X_val, y_val),
        eval_metric=_peaking_metric(len(y_val), 6, higher_is_better),
    )
    assert model.stop_reason_ == "CustomMetricPlateau"
    assert model.rounds_completed_ == 6
    assert model.best_iteration_ == 5
    assert model.best_score_ == pytest.approx(0.0)
    assert model.evals_result_["validation"]["peak"][5] == pytest.approx(0.0)


def test_regressor_real_maximized_metric_best_round_is_its_argmax():
    X, y = _data(300, 1)
    X_val, y_val = _data(150, 8)

    def r2(y_true, y_pred):
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = max(float(np.sum((y_true - y_true.mean()) ** 2)), 1e-12)
        return ("r2", float(1.0 - ss_res / ss_tot), True)

    model = GBMRegressor(n_estimators=150, early_stopping_rounds=10, seed=3)
    model.fit(X, y, eval_set=(X_val, y_val), eval_metric=r2)
    curve = model.evals_result_["validation"]["r2"]
    assert model.best_iteration_ == int(np.argmax(curve))
    assert model.best_score_ == pytest.approx(max(curve))


def test_regressor_without_custom_metric_is_unchanged():
    X, y = _data(300, 2)
    X_val, y_val = _data(150, 9)
    model = GBMRegressor(n_estimators=150, early_stopping_rounds=10, seed=3)
    model.fit(X, y, eval_set=(X_val, y_val))
    mse = model.evals_result_["validation"]["mse"]
    assert model.best_score_ == pytest.approx(mse[model.best_iteration_])
    assert model.best_score_ == pytest.approx(min(mse), rel=1e-6)


def test_binary_classifier_custom_metric_best_round():
    X, y = _data(300, 4)
    X_val, y_val = _data(150, 10)
    labels, val_labels = (y > 0).astype(int), (y_val > 0).astype(int)
    model = GBMClassifier(n_estimators=200, learning_rate=0.05, early_stopping_rounds=10, seed=1)
    model.fit(
        X,
        labels,
        eval_set=(X_val, val_labels),
        eval_metric=_peaking_metric(len(val_labels), 4, True),
    )
    assert model.rounds_completed_ == 4
    assert model.best_iteration_ == 3
    assert model.best_score_ == pytest.approx(0.0)


def test_ranker_custom_metric_best_round():
    X, y = _data(400, 5)
    X_val, y_val = _data(200, 11)
    rel, val_rel = (y > 0).astype(int), (y_val > 0).astype(int)
    group = np.repeat(np.arange(40), 10)
    val_group = np.repeat(np.arange(20), 10)
    model = GBMRanker(n_estimators=200, learning_rate=0.05, early_stopping_rounds=10, seed=1)
    model.fit(
        X,
        rel,
        group=group,
        eval_set=(X_val, val_rel),
        eval_group=val_group,
        eval_metric=_peaking_metric(len(val_rel), 5, False),
    )
    assert model.rounds_completed_ == 5
    assert model.best_iteration_ == 4
    assert model.best_score_ == pytest.approx(0.0)
