Hyperparameter tuning
=====================

AlloyGBM's estimators follow scikit-learn's estimator conventions, so the
common tuning tools drive them directly: scikit-learn's own search tools,
Optuna, Ray Tune, FLAML and Hyperopt. A per-round ``callbacks`` hook in
``fit`` adds what the tools need for early stopping of bad trials (pruning).

What works
----------

.. list-table::
   :header-rows: 1

   * - Tool
     - How
     - Pruning bad trials
   * - ``GridSearchCV``, ``RandomizedSearchCV``, ``cross_val_score``, ``Pipeline``
     - standard scikit-learn
     - n/a
   * - ``HalvingGridSearchCV``, ``HalvingRandomSearchCV``
     - standard scikit-learn; ``resource="n_estimators"`` works
     - built in (successive halving)
   * - Optuna (plain objective)
     - build the estimator inside ``objective(trial)``
     - ``AlloyPruningCallback``
   * - ``optuna_integration.OptunaSearchCV``
     - standard scikit-learn
     - not supported (needs ``partial_fit``)
   * - Ray Tune (function trainable)
     - fit inside the trainable
     - report each round from a callback
   * - FLAML ``flaml.tune.run``
     - fit inside the evaluation function
     - —
   * - Hyperopt ``fmin``
     - fit inside the loss function
     - —

``get_params`` / ``set_params``, ``clone``, pickling and fit parameters such
as ``eval_set`` all work as in scikit-learn, including ``"auto"`` values
(``n_estimators="auto"``, ``max_depth="auto"``) in a search space.

Per-round callbacks
-------------------

``fit(..., callbacks=[...])`` calls each callback after every boosting round
with an ``alloygbm.callbacks.CallbackEnv``:

- ``round``: rounds completed in the current training pass (1-based)
- ``training_loss``, ``validation_loss`` (or ``None``), ``custom_metric``
  (the ``eval_metric`` value, or ``None``)
- ``phase``: ``"fit"``, or with ``n_estimators="auto"`` and no ``eval_set``,
  ``"auto_rounds_holdout"`` then ``"auto_rounds_refit"``
- ``model``: the estimator being fitted

A callback that returns a truthy value stops training after that round (with
``early_stopping_rounds`` set, the model keeps its best validation round). A
callback that raises aborts ``fit`` and the exception propagates unchanged.
Callbacks only observe: a fit whose callbacks never stop it trains the same
model, byte for byte, as a fit without them.

With ``n_estimators="auto"`` and no ``eval_set``, one ``fit`` runs a holdout
pass and then a refit on every row. A stop during the holdout pass ends that
pass only: the refit trains the round count picked from it, and callbacks are
called again for the refit (check ``env.phase``).

Callbacks run on the native trainer's worker thread, not the thread that
called ``fit``, so the caller's thread-local state and ``contextvars`` aren't
visible inside them, and thread-bound objects (such as a ``sqlite3``
connection with ``check_same_thread=True``) can't be used from them.

.. code-block:: python

   from alloygbm import GBMRegressor
   from alloygbm.callbacks import record_evaluation

   history = {}
   model = GBMRegressor(n_estimators=300).fit(
       X_train, y_train,
       eval_set=(X_valid, y_valid),
       callbacks=[record_evaluation(history),
                  lambda env: env.validation_loss is not None and env.validation_loss < 0.1],
   )

Callbacks work on ``GBMRegressor``, ``GBMClassifier`` (binary and multiclass;
multiclass reports no ``custom_metric``), ``GBMRanker``, and
``MultiLabelGBMRanker(multi_label_mode="independent")``, which passes them to
each per-label fit. ``multi_label_mode="joint"`` does not support them yet.

Optuna with pruning
-------------------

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
           row_subsample=trial.suggest_float("row_subsample", 0.5, 1.0),
       )
       model.fit(
           X_train, y_train,
           eval_set=(X_valid, y_valid),
           callbacks=[AlloyPruningCallback(trial)],
       )
       return model.best_score_   # best validation loss

   study = optuna.create_study(direction="minimize",
                               pruner=optuna.pruners.MedianPruner(n_warmup_steps=20))
   study.optimize(objective, n_trials=100)

``AlloyPruningCallback(trial)`` reports the validation loss each round
(``trial.report(value, step=round)``) and raises ``optuna.TrialPruned`` when
the pruner says so. It needs validation data: pass ``eval_set``, or keep the
default ``n_estimators="auto"`` without ``eval_set``, whose internal holdout
pass is reported. To prune on your ``eval_metric`` instead, use
``AlloyPruningCallback(trial, metric="custom_metric", higher_is_better=...)``.
The callback checks that the study's direction matches the metric's. Optuna
is an optional dependency (``pip install optuna``).

Ray Tune with early stopping
----------------------------

.. code-block:: python

   from ray import tune
   from ray.tune.schedulers import ASHAScheduler

   def trainable(config):
       def report(env):
           tune.report({"validation_loss": env.validation_loss})
       GBMRegressor(n_estimators=500, **config).fit(
           X_train, y_train, eval_set=(X_valid, y_valid), callbacks=[report]
       )

   tune.Tuner(
       trainable,
       param_space={"max_depth": tune.randint(2, 8),
                    "learning_rate": tune.loguniform(0.01, 0.3)},
       tune_config=tune.TuneConfig(metric="validation_loss", mode="min",
                                   num_samples=50, scheduler=ASHAScheduler()),
   ).fit()

Known gaps
----------

- ``OptunaSearchCV(enable_pruning=True)`` requires ``partial_fit``, which
  AlloyGBM does not implement (neither do LightGBM, XGBoost or CatBoost). Use
  a plain Optuna objective with ``AlloyPruningCallback`` to prune.
- ``MultiLabelGBMRanker(multi_label_mode="joint")`` rejects ``callbacks``.
- scikit-learn's sample-weight equivalence checks are expected failures:
  histogram bin edges come from unweighted quantiles, the same reason
  scikit-learn marks them for its own ``HistGradientBoosting*`` estimators.
