"""Optuna pruning through ``alloygbm.integration.optuna``."""

from __future__ import annotations

import numpy as np
import pytest

optuna = pytest.importorskip("optuna")

from alloygbm import GBMClassifier, GBMRegressor  # noqa: E402
from alloygbm.integration.optuna import AlloyPruningCallback  # noqa: E402

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _data(rows: int = 500) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(rows, 5))
    y = X[:, 0] - 2.0 * X[:, 1] + rng.normal(scale=0.5, size=rows)
    return X, y


def _objective(X, y, *, threshold_round: int | None = None):
    def objective(trial):
        model = GBMRegressor(
            n_estimators=60,
            max_depth=trial.suggest_int("max_depth", 2, 5),
            learning_rate=trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
        )
        model.fit(
            X[:400],
            y[:400],
            eval_set=(X[400:], y[400:]),
            callbacks=[AlloyPruningCallback(trial)],
        )
        return model.best_score_

    return objective


def test_study_prunes_trials_and_records_intermediate_values() -> None:
    X, y = _data()
    # Prunes as soon as a trial's validation loss exceeds a bar every trial
    # starts above, so pruning is deterministic.
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.RandomSampler(seed=0),
        pruner=optuna.pruners.ThresholdPruner(upper=0.0),
    )
    study.optimize(_objective(X, y), n_trials=3)

    assert all(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
    assert all(list(t.intermediate_values) == [1] for t in study.trials)


def test_median_pruner_prunes_some_trials_and_completes_others() -> None:
    X, y = _data()
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.RandomSampler(seed=3),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=2, n_warmup_steps=5),
    )
    study.optimize(_objective(X, y), n_trials=12)
    states = {t.state for t in study.trials}

    assert optuna.trial.TrialState.COMPLETE in states
    assert optuna.trial.TrialState.PRUNED in states
    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    # Completed trials report one value per round they trained.
    assert all(len(t.intermediate_values) >= 1 for t in complete)


def test_auto_rounds_holdout_supplies_validation_without_eval_set() -> None:
    X, y = _data(600)
    study = optuna.create_study(direction="minimize")
    trial = study.ask()
    model = GBMRegressor().fit(X, y, callbacks=[AlloyPruningCallback(trial)])

    assert model.auto_rounds_["mode"] == "holdout"
    # Only the holdout pass is reported, one step per holdout round.
    steps = sorted(trial.storage.get_trial(trial._trial_id).intermediate_values)
    assert steps == list(range(1, len(steps) + 1))
    assert len(steps) >= model.auto_rounds_["holdout_best_round"]


def test_classifier_custom_metric_pruning() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 4))
    y = (X[:, 0] + rng.normal(scale=0.5, size=300) > 0).astype(int)

    def accuracy(y_true, y_pred):
        return "accuracy", float(np.mean((y_pred > 0) == (y_true > 0.5))), True

    study = optuna.create_study(direction="maximize", pruner=optuna.pruners.NopPruner())
    trial = study.ask()
    model = GBMClassifier(n_estimators=10).fit(
        X[:200],
        y[:200],
        eval_set=(X[200:], y[200:]),
        eval_metric=accuracy,
        callbacks=[AlloyPruningCallback(trial, metric="custom_metric", higher_is_better=True)],
    )
    values = trial.storage.get_trial(trial._trial_id).intermediate_values
    assert len(values) == model.rounds_completed_


def test_direction_mismatch_is_rejected() -> None:
    trial = optuna.create_study(direction="maximize").ask()
    with pytest.raises(ValueError, match="direction"):
        AlloyPruningCallback(trial)


def test_missing_validation_data_is_explained() -> None:
    X, y = _data(100)
    trial = optuna.create_study(direction="minimize").ask()
    with pytest.raises(ValueError, match="eval_set"):
        GBMRegressor(n_estimators=5).fit(X, y, callbacks=[AlloyPruningCallback(trial)])


def test_unknown_metric_is_rejected() -> None:
    trial = optuna.create_study(direction="minimize").ask()
    with pytest.raises(ValueError, match="metric"):
        AlloyPruningCallback(trial, metric="auc")


def test_optuna_search_cv_drives_estimators() -> None:
    integration = pytest.importorskip("optuna_integration")
    from optuna.distributions import FloatDistribution, IntDistribution

    X, y = _data(200)
    search = integration.OptunaSearchCV(
        GBMRegressor(n_estimators=20),
        {
            "max_depth": IntDistribution(2, 5),
            "learning_rate": FloatDistribution(0.02, 0.3, log=True),
        },
        n_trials=3,
        cv=3,
        random_state=0,
    ).fit(X, y)
    assert set(search.best_params_) == {"max_depth", "learning_rate"}
