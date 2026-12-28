# Time-aware validation

When rows are ordered in time, a random train/test split lets the model learn
from periods next to (or after) the ones it is tested on, and scores look
better than they will be in production. AlloyGBM has three tools for this:
purged cross-validation splits, `eval_set` validation, and `time_index` in
`fit`.

## Purged cross-validation splits

```python
from alloygbm import purged_time_series_splits, purged_panel_splits

splits = purged_time_series_splits(time_index, n_splits=5, purge_gap=1, embargo=1)
for train_idx, test_idx in splits:
    ...
```

`purged_time_series_splits(time_index, *, n_splits=5, purge_gap=0, embargo=0)`
returns a list of `(train_indices, test_indices)` pairs, each a plain list of
row positions.

How the folds are built:

- The distinct values of `time_index` (periods) are sorted and cut into
  `n_splits` contiguous blocks. Each block is the test set of one fold.
- **Training rows come from every other period, before and after the test
  block.** This is purged K-fold cross-validation (in the style of López de
  Prado), not walk-forward validation: fold 0 trains only on later periods.
- `purge_gap` removes that many periods immediately **before** each test block
  from training; `embargo` removes that many periods immediately **after** it.
  Both count periods, not rows.
- `n_splits` must be at least 2 and at most the number of distinct periods. A
  configuration that leaves a fold with no training rows raises.

Only the last fold trains purely on earlier periods. For walk-forward
evaluation (always training on the past only), build the splits yourself or
use scikit-learn's `TimeSeriesSplit` on the sorted periods.

`purged_panel_splits(time_index, group_index, *, n_splits=5, purge_gap=0,
embargo=0)` gives the same folds for panel data. `group_index` (for example
the asset or entity of each row) is only checked for length; folds are cut on
time across all groups, which is the right default when leakage is mainly
temporal.

Both functions work with any estimator:

```python
import numpy as np
from alloygbm import GBMRegressor, purged_time_series_splits, rmse

rng = np.random.default_rng(0)
X = rng.normal(size=(400, 4))
y = X[:, 0] + 0.1 * rng.normal(size=400)
time_index = np.repeat(np.arange(40), 10)

scores = []
for train_idx, test_idx in purged_time_series_splits(time_index, n_splits=5, purge_gap=1):
    model = GBMRegressor(seed=7).fit(X[train_idx], y[train_idx], time_index=time_index[train_idx])
    scores.append(rmse(y[test_idx], model.predict(X[test_idx])))
print(np.mean(scores))
```

## Validation sets in `fit`

Pass `eval_set=(X_valid, y_valid)` to record validation curves in
`evals_result_` and to stop early:

```python
model = GBMRegressor(n_estimators=2000, early_stopping_rounds=50, seed=7)
model.fit(X_train, y_train, eval_set=(X_valid, y_valid))
print(model.best_iteration_, model.best_score_, model.n_estimators_)
```

- With the default `n_estimators="auto"`, the `eval_set` chooses the round
  count directly (no internal holdout, no refit).
- With an integer `n_estimators`, `early_stopping_rounds` requires `eval_set`.
- Early stopping monitors the objective's own loss: mean squared error for
  squared-error regression, log loss for classifiers, the matching loss for
  GLM and quantile objectives, and for rankers the losses listed in
  [GBMRanker](gbmranker.md#objectives). `best_score_` and
  `min_validation_improvement` use the same units. Pass `eval_metric` to stop
  on your own metric instead.
- For a time-ordered problem, make the validation set the latest periods.

## `time_index` in `fit`

Pass `fit(..., time_index=periods)` whenever rows are ordered in time and you
will predict later periods:

- With `n_estimators="auto"` and no `eval_set`, the round count is chosen on a
  holdout of the newest periods instead of random rows
  (`auto_rounds_["holdout_split"] == "latest_periods"`).
- With `categorical_time_aware=True`, categorical target encoding uses only
  earlier periods. This mode trains a fixed 100 rounds without an `eval_set`,
  and needs `eval_time_index` for the `eval_set` rows when you pass one.
- It supplies the eras for era splitting when `eras` is not given, and the
  periods for `neutralization_per_era`.

`time_index` and `eras` must hold integers, such as period numbers or dates
converted to integers.
