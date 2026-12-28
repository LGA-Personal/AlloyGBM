"""AlloyGBM estimators under common hyperparameter search tools.

The scikit-learn search tools are always exercised; third-party tools run
when installed.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.model_selection import (
    GridSearchCV,
    HalvingRandomSearchCV,
    RandomizedSearchCV,
    cross_val_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from alloygbm import GBMClassifier, GBMRegressor


def _regression(rows: int = 240) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(rows, 5))
    return X, X[:, 0] - X[:, 1] + rng.normal(scale=0.3, size=rows)


def _classification(rows: int = 240) -> tuple[np.ndarray, np.ndarray]:
    X, y = _regression(rows)
    return X, (y > 0).astype(int)


def test_randomized_search_over_auto_and_explicit_values() -> None:
    X, y = _regression()
    search = RandomizedSearchCV(
        GBMRegressor(),
        {
            "max_depth": [2, 3, "auto"],
            "n_estimators": [20, "auto"],
            "row_subsample": [0.7, 1.0],
        },
        n_iter=4,
        cv=3,
        random_state=0,
    ).fit(X, y)
    assert search.best_estimator_.rounds_completed_ >= 1


def test_halving_search_uses_n_estimators_as_the_resource() -> None:
    X, y = _classification()
    search = HalvingRandomSearchCV(
        GBMClassifier(),
        {"max_depth": [2, 3, 4], "learning_rate": [0.05, 0.1, 0.2]},
        resource="n_estimators",
        min_resources=5,
        max_resources=40,
        cv=3,
        random_state=0,
    ).fit(X, y)
    assert search.best_estimator_.n_estimators <= 40


def test_pipeline_grid_search_with_probability_scoring_in_parallel() -> None:
    X, y = _classification()
    search = GridSearchCV(
        make_pipeline(StandardScaler(), GBMClassifier(n_estimators=15)),
        {"gbmclassifier__max_depth": [2, 3]},
        scoring="neg_log_loss",
        cv=3,
        n_jobs=2,
    ).fit(X, y)
    assert search.best_params_["gbmclassifier__max_depth"] in (2, 3)


def test_hyperopt_fmin() -> None:
    hyperopt = pytest.importorskip("hyperopt")
    X, y = _regression()

    def loss(params):
        model = GBMRegressor(n_estimators=15, max_depth=int(params["max_depth"]))
        return -cross_val_score(model, X, y, cv=3).mean()

    best = hyperopt.fmin(
        loss,
        {"max_depth": hyperopt.hp.quniform("max_depth", 2, 5, 1)},
        algo=hyperopt.tpe.suggest,
        max_evals=3,
        rstate=np.random.default_rng(0),
        show_progressbar=False,
    )
    assert 2 <= best["max_depth"] <= 5


def test_flaml_tune_run() -> None:
    tune = pytest.importorskip("flaml.tune")
    X, y = _regression()

    def evaluate(config):
        model = GBMRegressor(n_estimators=15, max_depth=config["max_depth"])
        return {"score": cross_val_score(model, X, y, cv=3).mean()}

    analysis = tune.run(
        evaluate,
        config={"max_depth": tune.randint(2, 6)},
        metric="score",
        mode="max",
        num_samples=3,
        verbose=0,
    )
    assert 2 <= analysis.best_config["max_depth"] < 6
