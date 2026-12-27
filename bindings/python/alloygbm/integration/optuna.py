"""Optuna pruning for AlloyGBM.

.. code-block:: python

    import optuna
    from alloygbm import GBMRegressor
    from alloygbm.integration.optuna import AlloyPruningCallback

    def objective(trial):
        model = GBMRegressor(
            n_estimators=500,
            early_stopping_rounds=30,
            max_depth=trial.suggest_int("max_depth", 2, 8),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        )
        model.fit(
            X_train, y_train,
            eval_set=(X_valid, y_valid),
            callbacks=[AlloyPruningCallback(trial)],
        )
        return model.best_score_

    study = optuna.create_study(direction="minimize",
                                pruner=optuna.pruners.MedianPruner())
    study.optimize(objective, n_trials=50)

Requires ``optuna`` (``pip install optuna``); AlloyGBM itself does not.
"""

from __future__ import annotations

from typing import Any

from ..callbacks import PHASE_AUTO_ROUNDS_REFIT, CallbackEnv

__all__ = ["AlloyPruningCallback"]

_METRICS = ("validation_loss", "custom_metric")


def _import_optuna() -> Any:
    try:
        import optuna
    except ImportError as exc:  # pragma: no cover - exercised without optuna
        raise ImportError(
            "AlloyPruningCallback requires optuna; install it with `pip install optuna`."
        ) from exc
    return optuna


class AlloyPruningCallback:
    """Report each round's validation score to an Optuna trial and prune.

    Parameters
    ----------
    trial : optuna.trial.Trial
        The trial being evaluated.
    metric : {"validation_loss", "custom_metric"}, default "validation_loss"
        What to report. ``"validation_loss"`` is the objective's loss on the
        validation data (lower is better, so the study must minimize).
        ``"custom_metric"`` is the ``eval_metric`` passed to ``fit``.
    higher_is_better : bool or None, default None
        Direction of ``metric``. ``"validation_loss"`` is always lower-better.
        For ``"custom_metric"``, give the ``eval_metric``'s direction to have
        it checked against the study's direction; ``None`` skips the check.

    Notes
    -----
    The fit needs validation data: pass ``eval_set``, or keep
    ``n_estimators="auto"`` without ``eval_set`` so the automatic-rounds
    holdout pass provides it. Only the first training pass with validation
    data is reported (the automatic-rounds refit has none), so each round is
    reported to the trial once. When the trial should be pruned the callback
    raises ``optuna.TrialPruned``, which ``fit`` lets through unchanged.
    """

    def __init__(
        self,
        trial: Any,
        metric: str = "validation_loss",
        higher_is_better: bool | None = None,
    ) -> None:
        optuna = _import_optuna()
        if metric not in _METRICS:
            raise ValueError(f"metric must be one of {_METRICS}, got {metric!r}")
        if metric == "validation_loss":
            if higher_is_better:
                raise ValueError("validation_loss is lower-is-better")
            higher_is_better = False
        if higher_is_better is not None:
            study = getattr(trial, "study", None)
            directions = getattr(study, "directions", None)
            if directions is not None and len(directions) == 1:
                expected = (
                    optuna.study.StudyDirection.MAXIMIZE
                    if higher_is_better
                    else optuna.study.StudyDirection.MINIMIZE
                )
                if directions[0] != expected:
                    raise ValueError(
                        f"The study direction ({directions[0].name.lower()}) does not "
                        f"match {metric} ({'higher' if higher_is_better else 'lower'} "
                        "is better); create the study with the matching direction."
                    )
        self._optuna = optuna
        self._trial = trial
        self._metric = metric
        self._last_round = 0
        self._finished = False

    def __call__(self, env: CallbackEnv) -> None:
        if self._finished or env.phase == PHASE_AUTO_ROUNDS_REFIT:
            return None
        if env.round <= self._last_round:
            # A second training pass inside the same fit (e.g. a refit
            # wrapper fitting its base model twice): its rounds would repeat
            # steps already reported, so stop reporting.
            self._finished = True
            return None
        value = getattr(env, self._metric)
        if value is None:
            if self._metric == "custom_metric":
                raise ValueError(
                    "AlloyPruningCallback(metric='custom_metric') needs fit(eval_metric=...) "
                    "together with validation data."
                )
            raise ValueError(
                "AlloyPruningCallback needs validation data: pass eval_set to fit. "
                "n_estimators='auto' without eval_set only provides a holdout when the "
                "data and settings support one (enough rows, no DART/MorphBoost/"
                "neutralization, no warm start); this fit trained without one."
            )
        self._last_round = env.round
        self._trial.report(float(value), step=env.round)
        if self._trial.should_prune():
            raise self._optuna.TrialPruned(f"Trial was pruned at round {env.round}.")
        return None
