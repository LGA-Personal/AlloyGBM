# Grow-then-refine (experimental)

`alloygbm.refit` adds a second stage after boosting. Boosting grows each tree
greedily and then freezes it; the refit keeps the trees' structure and
re-optimizes their leaf values jointly. It is experimental: the API may change
and it is not exported from the top-level `alloygbm` package.

```python
from alloygbm import GBMRegressor
from alloygbm.refit import RefitGBMRegressor, RefitGBMClassifier

model = RefitGBMRegressor(GBMRegressor(seed=7))   # unfitted base estimator
model.fit(X_train, y_train)
pred = model.predict(X_test)
print(model.selected_)          # the settings chosen, or the plain model
```

## What it does

With the default `mode="soft"`, each numeric split becomes a sigmoid (its
width set by a temperature relative to the feature's scale), and every leaf
value of every tree is refit at once with L-BFGS, pulled toward the boosted
values by a ridge penalty. Prediction uses the same soft routing, so the model
becomes a smooth function of the inputs. Categorical splits and missing values
stay hard.

The penalty strength and temperature are chosen on an internal 20% holdout:
a second base model is grown on the other rows, each candidate is refit there
and scored on the holdout, and the plain boosted model is always a candidate.
A refit is kept only if it beats the plain model by `min_improvement` (0.5%
by default) and the ensemble has at most `max_refit_leaves` leaves (500,000);
otherwise the wrapper predicts exactly like the plain model. The chosen
settings are then applied to a base model grown on all rows.

Other modes: `"leaves"` refits leaf values with hard routing, and `"trees"`
refits one multiplier per tree.

## Constructor

```text
RefitGBMRegressor(base_estimator=None, *, mode="soft", lambdas=None,
                  temperatures=(0.05, 0.1, 0.2, 0.4), validation_fraction=0.2,
                  min_improvement=0.005, max_iter=300, n_threads=None,
                  train_thresholds=False, backend="auto",
                  max_refit_leaves=500_000, random_state=0)
```

`RefitGBMClassifier` takes the same arguments with a `GBMClassifier` base and
adds `predict_proba`.

- `base_estimator`: an unfitted `GBMRegressor` (squared error only) or
  `GBMClassifier` (binary or multiclass); defaults to the estimator with
  default parameters.
- `lambdas`: candidate penalty strengths; `None` uses a built-in grid.
- `train_thresholds=True` also tunes split thresholds (slower, and no better in
  the tuning runs).
- `backend`: `"auto"` uses the Rust implementation, `"numpy"` the reference
  implementation. `n_threads` limits the native threads.

Fitted attributes: `base_model_`, `selected_`, `selection_scores_`,
`skipped_reason_`, `fit_timing_`.

## Results and costs

On generated held-out datasets plus four scikit-learn datasets (nothing from
TabArena or OpenML), with default base parameters, the refit lowered test RMSE
by about 7.5% over 22 regression datasets and log loss by about 4.6% over 18
classification datasets, roughly matching CatBoost's defaults on regression
and beating them on classification. One dataset got worse by more than 0.1%.
Fitting costs roughly 3 to 20 times a plain fit and soft prediction 2 to 4
times plain prediction. These figures come from the development runs
recorded in the [changelog](../changelog.md) entry for the refit stage.

## Limitations

- Linear leaves and objectives other than squared error, binary log loss and
  multiclass softmax are not supported.
- The wrappers are not scikit-learn estimators: they have no `score`,
  `cross_val_score` and `is_regressor` do not recognize them, and
  `get_params(deep=True)` ignores `deep`.
- `alloygbm.conformal.LoBoost` does not accept them (use `SplitConformal`).
- They pickle, but `save_model` is not available.
