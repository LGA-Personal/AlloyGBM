# Automatic defaults

A default `GBMRegressor()`, `GBMClassifier()` or `GBMRanker()` makes several
choices from the data: how many rounds to train, the learning rate, the tree
depth, and leaf and sampling regularization. This page describes all of them
in one place. Every automatic choice can be overridden by passing an explicit
value, and `training_policy="manual"` turns the data-dependent policy off.

After fitting, these attributes show what was used:

| Attribute | Contents |
| --- | --- |
| `auto_rounds_` | How the round count was chosen (`mode`, learning rate, holdout details). |
| `n_estimators_` | Rounds kept in the fitted model by this fit. |
| `learning_rate_` | Learning rate actually used. |
| `max_depth_` | Depth actually used. |
| `resolved_training_policy_` | Leaf size, subsampling, leaf L2 and split noise the policy chose. |
| `multiclass_strategy_` | Tree layout chosen for multiclass fits. |

## Rounds and learning rate

`n_estimators="auto"` and `learning_rate="auto"` are the defaults. Under
`training_policy="auto"` the round count is chosen by early stopping, in one of
four modes recorded in `auto_rounds_["mode"]`:

- **`"holdout"`** (no `eval_set`): a seeded 10% of the training rows is held
  out (stratified by class for classifiers, whole query groups for rankers).
  The model trains on the rest at learning rate 0.05 for up to 2,000 rounds and
  stops after 50 rounds without a 0.1% relative improvement in validation loss.
  It is then refit on every row for the chosen count divided by 0.9 (the share
  of rows it trained on), because the refit sees more rows per round.
  - When `fit` receives `time_index` — or `eras` with `era_split_mode != "none"`
    or `benchmark_mode != "none"` — the holdout is the newest periods instead
    of random rows: whole periods, newest first, until at least 10% of the rows
    are held out. `auto_rounds_["holdout_split"]` is `"latest_periods"`
    instead of `"random"`.
- **`"eval_set"`**: your `eval_set` drives the same early stopping (same
  learning rate, cap and patience) and there is no refit.
- **`"explicit"`**: you passed an integer `n_estimators`. Exactly that many
  rounds are trained (fewer if `early_stopping_rounds` stops them on an
  `eval_set`). A `learning_rate` left at `"auto"` means 0.1.
- **`"legacy"`**: automatic rounds do not apply, and the fit trains a fixed 100
  rounds at learning rate 0.1. This happens with `training_policy="manual"`;
  when continuing training (`warm_start=True` on a fitted model, or
  `init_model`); with `boosting_mode="dart"`, `training_mode="morph"`,
  `lr_schedule="warmup_cosine"` or a callable objective; and, when there is no
  `eval_set`, with factor neutralization, `categorical_time_aware=True`, fewer
  than 50 rows, or data that cannot be split into a usable holdout (for example
  a class with a single row, a single query group, or a single time period).

`early_stopping_rounds` replaces the patience of 50 in the holdout and
`eval_set` modes, and an explicit `learning_rate` replaces 0.05. With
`multiclass_strategy="vector_leaves"` the round cap doubles to 4,000, because a
vector-leaf round does the work of one round of per-class trees but usually
needs about twice as many rounds.

`MultiLabelGBMRanker` always uses the fixed 100 rounds at 0.1 unless you pass
integers.

Automatic rounds cost more fit time than a fixed 100 rounds: on the small
datasets of the default-quality suite, a default fit took roughly 7 to 10 times
as long and lowered test loss by about 9%
([benchmark notes](https://github.com/LGA-Personal/AlloyGBM/blob/main/docs/benchmarks/auto_rounds_v1.md)).
Pass `n_estimators=100, learning_rate=0.1` for the old fixed behaviour.

## Tree depth

`max_depth="auto"` resolves to:

- **4** for regression-family objectives (`squared_error`, `poisson`, `gamma`,
  `tweedie`, `quantile`, and callable objectives on `GBMRegressor`) when
  `training_policy="auto"`, `training_mode` is not `"morph"` and
  `leaf_model="constant"`. This also applies to `GBMRanker` with a GLM or
  quantile objective.
- **6** everywhere else: classifiers, ranking objectives, the manual policy,
  MorphBoost, linear leaves, and joint `MultiLabelGBMRanker`.

`get_params()["max_depth"]` returns the string `"auto"`; the depth used is in
`max_depth_`.

Whatever `max_depth` says, trees stop at depth 16, the deepest the model format
can store (node ids are heap-indexed and capped at 65,536 slots). Leaf-wise
growth (`tree_growth="leaf"`) is the only mode likely to get that deep.
`max_depth_` reports the capped value, so `max_depth=64` shows up as 16.

## Training policy

`training_policy="auto"` (the default) adjusts leaf size, subsampling and leaf
regularization from the objective and the shape of the data. It never depends
on the units of the target: rescaling `y` gives the same trees, rescaled.
`resolved_training_policy_` reports the values it settled on.

**Leaf regularization** (`lambda_l2`, `min_child_hessian`) is applied only when
you leave `lambda_l1`, `lambda_l2` and `min_child_hessian` all at `0.0`.
Setting any of them to a nonzero value turns the automatic values off and uses
yours as given.

| Objective family | Leaf `lambda_l2` | `min_child_hessian` | Other |
| --- | --- | --- | --- |
| Binary classification | 3.0 | 0.1 (scaled down below 64 rows) | Two extra Newton steps per leaf after each tree |
| Multiclass classification | 3.0 | 0 | Split-score noise 1.0 (see `random_strength`) |
| Regression | 0, or 2.0 on small, wide data | 0 | |
| Ranking | 0 | 0 | |

"Small, wide" means fewer than 1,024 rows, at least 8 features and fewer than
64 rows per feature. The extra Newton steps for binary classification are
skipped with `lambda_l1`, DRO leaves, MorphBoost, linear leaves, monotone
constraints, gradient neutralization and benchmark-orthogonal boosting.

**Rows per leaf.** An explicit `min_data_in_leaf` above 1 is always respected
as a floor.

- Regression: at least `min(20, rows / 20)` rows per leaf (at least 1).
- Other objectives: no extra floor below 1,024 rows; then at least 4 rows
  per leaf below 2,048 rows, 8 below 8,192 rows, and 16 from 8,192 rows.

In every case the floor is capped at half the training rows.

**Row subsampling** applies only when `row_subsample` is left at 1.0:

- Binary, multiclass and regression: 0.8 at every size.
- Ranking: 0.9 from 2,048 rows and 0.8 from 16,384 rows.

**Feature subsampling** applies only when `col_subsample` is left at 1.0, from
1,024 rows: 0.8 with at least 32 features, 0.65 with at least 128, and 0.5
with at least 256.

**No split-gain floor.** The policy adds no `min_split_gain`; an explicit value
still applies.

`training_policy="manual"` uses your parameters exactly as given, with none of
the adjustments above, and also turns off automatic rounds.

## Multiclass tree layout

`multiclass_strategy="auto"` uses vector leaves (one tree per round, one leaf
value per class) when there are at least 10 classes and at least 1,000 training
rows under the auto policy, and one tree per class per round otherwise. The
choice is in `multiclass_strategy_`. See [GBMClassifier](gbmclassifier.md).

## Other defaults worth knowing

- `continuous_binning_strategy="quantile"` with up to 256 bins per feature
  (255 for data, one for missing values). See [Data handling](data.md).
- `categorical_encoding_folds=5`: categorical target encoding is out-of-fold.
- `deterministic=True` and `seed=0`: repeated fits give identical models.
