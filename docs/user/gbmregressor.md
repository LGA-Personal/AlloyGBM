# GBMRegressor

`GBMRegressor` fits gradient-boosted trees to a continuous target. It shares
its constructor with the other estimators; see the
[Parameter reference](parameters.md) for every parameter and
[Automatic defaults](defaults.md) for what the defaults choose.

```python
from alloygbm import GBMRegressor

model = GBMRegressor(seed=7).fit(X_train, y_train)
pred = model.predict(X_test)
```

## Objectives

Set `objective=`:

| Value | Use | Target | `predict` returns |
| --- | --- | --- | --- |
| `None` or `"squared_error"` (default) | Least squares | any finite value | the prediction |
| `"poisson"` | Counts | `y >= 0` | `exp(raw)`, the expected count |
| `"gamma"` | Positive continuous | `y > 0` | `exp(raw)` |
| `"tweedie"` | Zero-inflated positive (claims, spend) | `y >= 0` | `exp(raw)` |
| `"quantile"` | A conditional quantile | any finite value | the quantile estimate |
| callable | Your own loss | any | the raw score |

- **GLM objectives** (`poisson`, `gamma`, `tweedie`) use a log link. Targets
  outside the domain raise before training. `tweedie_variance_power` (default
  1.5) must be in `(1, 2)`; use `poisson` for 1 and `gamma` for 2.
  `poisson_max_delta_step` and `glm_hessian` control the step size (see the
  [Parameter reference](parameters.md#objective)). Matching deviance metrics
  are `alloygbm.poisson_deviance`, `gamma_deviance` and `tweedie_deviance`.
- **Quantile** (`quantile_alpha`, default 0.5, in `(0, 1)`) minimizes pinball
  loss. Splits use a unit Hessian, and after each tree every leaf value is
  replaced by the empirical quantile of the residuals of all training rows in
  the leaf. Quantile works with DART, MorphBoost, linear leaves and
  `benchmark_mode="leaf"`; `benchmark_mode="split"` and `"both"` reject it,
  and leaf refinement is skipped while `neutralization="exposure_penalty"` is
  active.
- **Custom objective**: a callable `objective(y_true, y_pred)` returning
  `(gradient, hessian)` arrays, one value per row. Training starts from the
  weighted mean of `y`. Custom objectives always use the fixed 100 rounds when
  `n_estimators="auto"`, and models with a callable objective cannot be
  pickled.

```python
import numpy as np

def pseudo_huber(y_true, y_pred, delta=1.0):
    r = y_pred - y_true
    scale = 1.0 + (r / delta) ** 2
    return r / np.sqrt(scale), 1.0 / scale ** 1.5

model = GBMRegressor(objective=pseudo_huber, n_estimators=200).fit(X_train, y_train)
```

`neutralization="pre_target"` only works with squared error;
see [Specialized training modes](special-modes.md#factor-neutralization).

## Fitting

```text
fit(X, y, *, sample_weight=None, eval_set=None, eval_sample_weight=None,
    eval_time_index=None, time_index=None, eras=None,
    categorical_feature_values=None, categorical_feature_values_list=None,
    init_model=None, eval_metric=None, factor_exposures=None,
    time_limit=None, callbacks=None, benchmark=None)
```

- `eval_set=(X_val, y_val)`: validation data for early stopping and for
  `evals_result_`. With `n_estimators="auto"` it replaces the internal holdout.
- `time_index`: the period of each row (integers). With
  `n_estimators="auto"` the holdout becomes the newest periods; it also feeds
  `categorical_time_aware` encoding, per-era exposure penalties, era
  splitting and benchmark-orthogonal boosting. `eval_time_index` is the same
  for `eval_set`.
- `eras`: era labels for era splitting and benchmark-orthogonal boosting;
  defaults to `time_index`.
- `categorical_feature_values(_list)`: raw category labels; see
  [Data handling](data.md#categorical-features).
- `init_model`: a fitted model to continue from; see
  [Saving models](persistence.md#continuing-training).
- `eval_metric`: a callable `metric(y_true, y_pred)` returning
  `(name, value, higher_is_better)`, evaluated on `eval_set` each round. It is
  recorded in `evals_result_` and drives early stopping when
  `early_stopping_rounds` is set. Requires `eval_set`.
- `factor_exposures`: an `(n_rows, n_factors)` matrix for factor
  neutralization.
- `time_limit`: a wall-clock budget in seconds (see below).
- `callbacks`: functions called after every round (see below).
- `benchmark`: a 1-D `(n_rows,)` or 2-D `(n_rows, n_benchmarks)` array of
  existing predictions for benchmark-orthogonal boosting (`benchmark_mode` in
  `{"leaf", "split", "both"}`); see
  [Benchmark-orthogonal boosting](special-modes.md#benchmark-orthogonal-boosting).

`group` and `eval_group` are accepted for compatibility with the ranker and are
not used by regression objectives.

### Time budget

`fit(..., time_limit=seconds)` stops training at the first complete round
after the budget runs out and sets `stop_reason_="TimeBudgetReached"`. The
budget covers input preparation and both automatic-rounds passes. It is
checked between rounds, so a long round can overrun it. If not even one round
completes, `fit` raises `TimeoutError`.

### Callbacks

`fit(..., callbacks=[...])` calls each callback after every round with an
`alloygbm.callbacks.CallbackEnv` holding the round number, training and
validation loss, the `eval_metric` value and the automatic-rounds phase. A
truthy return value stops training (`stop_reason_="CallbackRequested"`); an
exception aborts `fit` and propagates. Callbacks never change what a round
trains. See [Hyperparameter tuning](tuning.md) for Optuna pruning.

## Prediction intervals

`alloygbm.conformal` turns point predictions into intervals with finite-sample
coverage. Fit the model on one part of the data, calibrate on rows it never
saw, then predict intervals:

```python
from alloygbm import GBMRegressor
from alloygbm.conformal import LoBoost

model = GBMRegressor().fit(X_fit, y_fit)
intervals = LoBoost(model).calibrate(X_cal, y_cal, alpha=0.1)
lower, upper = intervals.predict_interval(X_test)             # about 90% coverage
lower, upper = intervals.predict_interval(X_test, alpha=0.2)  # reuse for 80%
```

- `SplitConformal(model)`: one quantile of `|y - predict(X)|` over the
  calibration rows, so every interval has the same width. Works with any model
  that has `predict`.
- `LoBoost(model, *, n_part=50, p_min=0.005)`: local intervals from the
  model's own trees (Santos et al., arXiv 2602.22432). Calibration rows are
  grouped by the leaves they share while each group keeps at least
  `max(n_part, ceil(p_min * n_cal))` rows, and each group gets its own
  residual quantile, so widths adapt to the region a row falls in. With fewer
  than about `2 * n_part` calibration rows there is a single group and LoBoost
  equals split conformal. It needs leaf indices, so it works with
  `GBMRegressor` and `GBMRanker` but not with the
  [refit wrappers](refit.md).

Coverage is marginal: about `1 - alpha` of new rows from the same distribution
fall inside their interval. Neither wrapper accepts a classifier. Both pickle
with the model they wrap and leave training and the saved model unchanged.

## Methods

| Method | Returns |
| --- | --- |
| `predict(X)` | 1-D `float32` array |
| `score(X, y, sample_weight=None)` | R² |
| `apply(X)` | `(n_rows, n_trees)` int32 array: the leaf each row reaches in each tree, numbered per tree like LightGBM's `pred_leaf` |
| `shap_values(X, include_expected_value=False)` | per-feature contributions; see [Explanations](explanations.md) |
| `shap_interaction_values(X, include_expected_value=False)` | pairwise contributions |
| `feature_importances(X, method="shap")` | `(feature, mean |SHAP|)` pairs, largest first |
| `save_model(path)`, `load_model(path)` | see [Saving models](persistence.md) |
| `get_params()`, `set_params(**params)` | scikit-learn parameter access |

`artifact_bytes`, `save_artifact` and `predict_from_artifact` work with the raw
model artifact; see [Saving models](persistence.md#raw-artifacts).

## Fitted attributes

These exist after a successful `fit` (or `load_model`, which restores some of
them; see [Saving models](persistence.md)).

| Attribute | Meaning |
| --- | --- |
| `n_features_in_` | Number of input features. |
| `feature_names_in_` | Column names, when `X` was a DataFrame with string column names. |
| `n_estimators_` | Rounds trained by the latest `fit` (after a warm start, only the new rounds). |
| `rounds_completed_`, `stop_reason_` | Rounds completed and why training stopped (for example `"CompletedRequestedRounds"`, `"ValidationLossPlateau"`, `"NoSplitCandidate"`, `"TimeBudgetReached"`, `"CallbackRequested"`). |
| `best_iteration_`, `best_score_` | Best validation round (0-based) and its loss, or `None` without validation. The loss is the objective's own (mean squared error for regression), or the `eval_metric` value when one drives early stopping. |
| `evals_result_` | Per-round curves, for example `{"train": {"rmse": [...], "mse": [...]}, "validation": {...}}`. |
| `auto_rounds_`, `learning_rate_`, `max_depth_` | How the round count, learning rate and depth were chosen ([Automatic defaults](defaults.md)). |
| `resolved_training_policy_` | Leaf size, subsampling, leaf L2 and split noise the policy chose. |
| `fit_timing_` | Seconds spent in input adaptation, native preparation, native training and in total. |
| `diagnostics_per_round_` | One dict per round: gradient and Hessian norms, gradient variance, active rows and features, and `neutralization_effectiveness` when neutralization is active. |
| `factor_exposure_diagnostics_` | Exposure transform, column means and standard deviations, and prediction exposure; `None` without neutralization. |
| `feature_quantile_cut_methods_` | `"exact"` or `"sketch"` per feature. |
| `feature_bundling_diagnostics_` | Feature bundling summary. |
