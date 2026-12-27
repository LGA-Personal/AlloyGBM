"""Per-round ``fit(callbacks=...)`` hook."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

from alloygbm import GBMClassifier, GBMRanker, GBMRegressor, MultiLabelGBMRanker
from alloygbm.callbacks import (
    PHASE_AUTO_ROUNDS_HOLDOUT,
    PHASE_AUTO_ROUNDS_REFIT,
    PHASE_FIT,
    CallbackEnv,
    record_evaluation,
)


def _regression_data(rows: int = 400) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(rows, 5))
    y = 2.0 * X[:, 0] - X[:, 1] + 0.5 * X[:, 2] * X[:, 3] + rng.normal(scale=0.3, size=rows)
    return X, y


def _classification_data(classes: int, rows: int = 300) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(rows, 4))
    score = X[:, 0] + 0.5 * X[:, 1]
    edges = np.quantile(score, np.linspace(0, 1, classes + 1)[1:-1])
    return X, np.digitize(score, edges)


def _ranking_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(200, 4))
    group = np.repeat(np.arange(20), 10)
    y = np.clip(np.round(X[:, 0] + 1.5), 0, 3)
    return X, y, group


class _Recorder:
    def __init__(self) -> None:
        self.envs: list[CallbackEnv] = []

    def __call__(self, env: CallbackEnv) -> None:
        self.envs.append(env)


def test_callback_sees_every_round_with_losses_matching_evals_result() -> None:
    X, y = _regression_data()
    recorder = _Recorder()
    model = GBMRegressor(n_estimators=25).fit(
        X[:300], y[:300], eval_set=(X[300:], y[300:]), callbacks=[recorder]
    )

    assert [env.round for env in recorder.envs] == list(range(1, model.rounds_completed_ + 1))
    assert all(env.phase == PHASE_FIT for env in recorder.envs)
    assert all(env.model is model for env in recorder.envs)
    assert all(env.custom_metric is None for env in recorder.envs)
    np.testing.assert_allclose(
        [env.training_loss for env in recorder.envs], model.evals_result_["train"]["mse"]
    )
    np.testing.assert_allclose(
        [env.validation_loss for env in recorder.envs],
        model.evals_result_["validation"]["mse"],
    )


@pytest.mark.parametrize(
    ("make_estimator", "data"),
    [
        (lambda: GBMRegressor(n_estimators=20), _regression_data),
        (lambda: GBMClassifier(n_estimators=20), lambda: _classification_data(2)),
        (lambda: GBMClassifier(n_estimators=20), lambda: _classification_data(3)),
    ],
)
def test_callbacks_that_never_stop_do_not_change_the_model(make_estimator, data) -> None:
    X, y = data()
    eval_set = (X[:80], y[:80])
    plain = make_estimator().fit(X, y, eval_set=eval_set)
    recorder = _Recorder()
    observed = make_estimator().fit(X, y, eval_set=eval_set, callbacks=[recorder])

    assert observed.artifact_bytes == plain.artifact_bytes
    np.testing.assert_array_equal(observed.predict(X), plain.predict(X))
    assert len(recorder.envs) == plain.rounds_completed_
    assert all(env.validation_loss is not None for env in recorder.envs)


def test_ranker_callbacks_report_rounds_without_changing_the_model() -> None:
    X, y, group = _ranking_data()
    plain = GBMRanker(n_estimators=15).fit(X, y, group=group)
    recorder = _Recorder()
    observed = GBMRanker(n_estimators=15).fit(X, y, group=group, callbacks=recorder)

    assert observed.artifact_bytes == plain.artifact_bytes
    assert len(recorder.envs) == plain.rounds_completed_
    assert all(env.validation_loss is None for env in recorder.envs)


def test_truthy_return_stops_training_after_that_round() -> None:
    X, y = _regression_data()
    model = GBMRegressor(n_estimators=50).fit(X, y, callbacks=[lambda env: env.round >= 7])

    assert model.rounds_completed_ == 7
    assert model.stop_reason_ == "CallbackRequested"


def test_callback_stop_keeps_best_round_when_early_stopping_is_set() -> None:
    X, y = _regression_data()
    recorder = _Recorder()

    def stop_after_overfitting(env: CallbackEnv) -> bool:
        recorder(env)
        return env.round >= 40

    model = GBMRegressor(
        n_estimators=200, early_stopping_rounds=1000, learning_rate=0.5
    ).fit(X[:300], y[:300], eval_set=(X[300:], y[300:]), callbacks=[stop_after_overfitting])

    losses = [env.validation_loss for env in recorder.envs]
    assert model.stop_reason_ == "CallbackRequested"
    assert model.rounds_completed_ == int(np.argmin(losses)) + 1


def test_every_callback_runs_each_round_even_after_one_asks_to_stop() -> None:
    X, y = _regression_data()
    later = _Recorder()
    model = GBMRegressor(n_estimators=30).fit(
        X, y, callbacks=[lambda env: env.round == 3, later]
    )
    assert model.rounds_completed_ == 3
    assert [env.round for env in later.envs] == [1, 2, 3]


class _Abort(Exception):
    pass


def test_callback_exception_propagates_unchanged_and_leaves_model_unfitted() -> None:
    from sklearn.exceptions import NotFittedError

    X, y = _regression_data()
    seen: list[int] = []

    def abort(env: CallbackEnv) -> None:
        seen.append(env.round)
        if env.round == 4:
            raise _Abort("stop here")

    model = GBMRegressor(n_estimators=30)
    with pytest.raises(_Abort, match="stop here"):
        model.fit(X, y, callbacks=[abort])
    # The fit is not retried through a fallback path after the callback raised.
    assert seen == [1, 2, 3, 4]
    with pytest.raises(NotFittedError):
        model.predict(X)


def test_auto_rounds_report_holdout_then_refit_phases() -> None:
    X, y = _regression_data(600)
    history: dict[str, list] = {}
    model = GBMRegressor().fit(X, y, callbacks=[record_evaluation(history)])

    assert model.auto_rounds_["mode"] == "holdout"
    phases = history["phase"]
    holdout = phases.count(PHASE_AUTO_ROUNDS_HOLDOUT)
    refit = phases.count(PHASE_AUTO_ROUNDS_REFIT)
    assert phases == [PHASE_AUTO_ROUNDS_HOLDOUT] * holdout + [PHASE_AUTO_ROUNDS_REFIT] * refit
    assert refit == model.rounds_completed_
    # Only the holdout pass has validation data, and rounds restart at the refit.
    assert len(history["validation_loss"]) == holdout
    assert history["round"][holdout] == 1


def test_custom_metric_is_reported_per_round() -> None:
    X, y = _regression_data()

    def mae(y_true, y_pred):
        return "mae", float(np.mean(np.abs(y_true - y_pred))), False

    recorder = _Recorder()
    model = GBMRegressor(n_estimators=12).fit(
        X[:300], y[:300], eval_set=(X[300:], y[300:]), eval_metric=mae, callbacks=[recorder]
    )
    np.testing.assert_allclose(
        [env.custom_metric for env in recorder.envs], model.evals_result_["validation"]["mae"]
    )


def test_nested_fit_inside_a_callback_does_not_inherit_callbacks() -> None:
    X, y = _regression_data(200)
    outer = _Recorder()

    def fits_another_model(env: CallbackEnv) -> None:
        outer(env)
        if env.round == 1:
            GBMRegressor(n_estimators=5).fit(X, y)

    GBMRegressor(n_estimators=4).fit(X, y, callbacks=[fits_another_model])
    assert [env.round for env in outer.envs] == [1, 2, 3, 4]


@pytest.mark.parametrize("bad", ["not callable", 3, [print, 3]])
def test_invalid_callbacks_are_rejected(bad) -> None:
    X, y = _regression_data(50)
    with pytest.raises(TypeError, match="callbacks"):
        GBMRegressor(n_estimators=2).fit(X, y, callbacks=bad)


def test_fitted_model_with_callbacks_pickles_without_them() -> None:
    X, y = _regression_data(100)
    model = GBMRegressor(n_estimators=5).fit(X, y, callbacks=[_Recorder()])
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict(X), model.predict(X))


def test_grid_search_forwards_callbacks_as_fit_params() -> None:
    from sklearn.model_selection import GridSearchCV

    X, y = _regression_data(150)
    recorder = _Recorder()
    GridSearchCV(GBMRegressor(n_estimators=5), {"max_depth": [2, 3]}, cv=2).fit(
        X, y, callbacks=[recorder]
    )
    # 2 settings x 2 folds + the refit, 5 rounds each.
    assert len(recorder.envs) == 5 * 5


def test_multilabel_ranker_callbacks() -> None:
    X, y, group = _ranking_data()
    Y = np.column_stack([y, 3 - y])
    recorder = _Recorder()
    ranker = MultiLabelGBMRanker(n_estimators=4).fit(X, Y, group=group, callbacks=[recorder])
    assert len(recorder.envs) == sum(ranker.rounds_completed_)

    with pytest.raises(NotImplementedError, match="callbacks"):
        MultiLabelGBMRanker(n_estimators=4, multi_label_mode="joint").fit(
            X, Y, group=group, callbacks=[recorder]
        )


def test_return_value_whose_truthiness_raises_is_the_callbacks_error() -> None:
    from sklearn.exceptions import NotFittedError

    X, y = _regression_data()
    calls: list[int] = []

    def returns_array(env: CallbackEnv) -> np.ndarray:
        calls.append(env.round)
        return np.array([1.0, 2.0])

    model = GBMRegressor(n_estimators=10)
    with pytest.raises(ValueError, match="truth value"):
        model.fit(X, y, callbacks=[returns_array])
    # Reported once, not retried through a fallback path.
    assert calls == [1]
    with pytest.raises(NotFittedError):
        model.predict(X)


def test_stop_during_auto_rounds_holdout_ends_that_pass_then_refits() -> None:
    X, y = _regression_data(600)
    history: dict[str, list] = {}
    recorder = record_evaluation(history)

    def stop_holdout_early(env: CallbackEnv) -> bool:
        recorder(env)
        return env.phase == PHASE_AUTO_ROUNDS_HOLDOUT and env.round >= 5

    model = GBMRegressor().fit(X, y, callbacks=[stop_holdout_early])
    assert history["phase"].count(PHASE_AUTO_ROUNDS_HOLDOUT) == 5
    assert history["phase"].count(PHASE_AUTO_ROUNDS_REFIT) == model.rounds_completed_
    assert model.rounds_completed_ == model.auto_rounds_["refit_rounds"]


def test_multilabel_ranker_iterator_callbacks_reach_every_label() -> None:
    X, y, group = _ranking_data()
    Y = np.column_stack([y, 3 - y])
    recorder = _Recorder()
    ranker = MultiLabelGBMRanker(n_estimators=4).fit(
        X, Y, group=group, callbacks=iter([recorder])
    )
    assert len(recorder.envs) == sum(ranker.rounds_completed_)
    assert len({id(env.model) for env in recorder.envs}) == 2


def test_multilabel_joint_mode_accepts_empty_callbacks() -> None:
    X, y, group = _ranking_data()
    Y = np.column_stack([y, 3 - y])
    MultiLabelGBMRanker(n_estimators=4, multi_label_mode="joint").fit(
        X, Y, group=group, callbacks=[]
    )
