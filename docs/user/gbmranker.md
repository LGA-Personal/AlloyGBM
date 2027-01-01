# GBMRanker and MultiLabelGBMRanker

`GBMRanker` learns to order documents within queries. `MultiLabelGBMRanker`
ranks against several relevance labels at once. Both need to know which rows
belong to the same query.

```python
from alloygbm import GBMRanker, ndcg

ranker = GBMRanker(ranking_objective="rank:ndcg", seed=7)
ranker.fit(X_train, relevance_train, group=query_ids_train)
scores = ranker.predict(X_test)
print(ndcg(relevance_test, scores, group=query_ids_test, k=10))
```

## Groups

`group` is required by `GBMRanker.fit` and can be either:

- one non-negative integer query ID per row (rows of a query do not have to be
  adjacent; AlloyGBM sorts them internally with a stable sort), or
- LightGBM-style group sizes: a shorter list of positive counts that sum to
  the number of rows, describing consecutive blocks.

With `eval_set`, pass `eval_group` in the same form. Float IDs are truncated to
integers, so pass integer IDs.

## Objectives

`ranking_objective` (default `"rank:ndcg"`):

| Value | Method | Early-stopping loss |
| --- | --- | --- |
| `"rank:ndcg"` | LambdaMART with NDCG weighting | 1 - mean NDCG |
| `"rank:pairwise"` | RankNet pairwise logistic loss | pairwise logistic loss |
| `"rank:xendcg"` | Cross-entropy approximation to NDCG (XE-NDCG) | cross-entropy |
| `"queryrmse"` | RMSE after removing each query's mean | mean per-query RMSE |
| `"yetirank"` | YetiRank as published and used by CatBoost: pairwise logistic loss over neighbours in 10 noise-perturbed rankings per query, weighted by label gap with 0.85 position decay | 1 - mean NDCG |
| `"rank:ndcg_smoothed"` | LambdaMART on noise-smoothed scores; this was called `"yetirank"` before 1.0 | 1 - mean NDCG |
| `"poisson"`, `"gamma"`, `"tweedie"`, `"quantile"` | The regression objectives of [GBMRegressor](gbmregressor.md#objectives) | the objective's loss |

The NDCG in the early-stopping loss is computed over the full list (no
cutoff). The regression objectives ignore `group` in their gradients but
`fit` still requires it; GLM objectives return `exp(raw)` from `predict`.

Ranker-specific parameters:

- `ranking_sigma=1.0`: sigmoid scale for `rank:pairwise`, `rank:ndcg`,
  `rank:ndcg_smoothed` and `yetirank`; larger values make score margins
  steeper.
- `lambdarank_truncation_level=30`: for `rank:ndcg`, only pairs with at least
  one document in a query's current top 30 contribute (LightGBM's default).
  `None` uses all pairs, which costs `O(n^2)` per query. Raise it, or use
  `None`, for large groups such as financial cross-sections when ranking
  quality matters more than fit time.
- `lambdarank_normalize=True`: for `rank:ndcg`, normalize each query's
  gradients, which helps when query sizes vary a lot. `False` gives the
  unnormalized objective.

## Behaviour to know

- **Sample weights.** `rank:ndcg`, `rank:pairwise`, `rank:xendcg`,
  `rank:ndcg_smoothed` and `yetirank` ignore `sample_weight` and warn;
  `queryrmse` and the regression objectives use it.
- **Defaults.** Automatic rounds work as for the other estimators, with a
  holdout of whole query groups. `max_depth="auto"` is 6 for ranking
  objectives and 4 for the GLM and quantile objectives. The auto policy adds
  no leaf regularization for ranking.
- **`predict`** returns a 1-D `float32` array of scores; only their order
  within a query matters (except for GLM objectives, where they are expected
  values).
- **`score`** is inherited from `GBMRegressor` and returns R² against the
  relevance labels, which is rarely meaningful for ranking. Use
  `alloygbm.ndcg`.
- **`fit`** accepts the keyword arguments of
  [`GBMRegressor.fit`](gbmregressor.md#fitting) except `time_limit` and
  `benchmark`, plus `group` and `eval_group`. Callbacks work.
  `benchmark_mode != "none"` is rejected on `GBMRanker` and
  `MultiLabelGBMRanker`.
- `neutralization="pre_target"` is rejected; the other neutralization modes
  work, and factor exposures are reordered with the rows.

## Evaluation

`alloygbm.ndcg(y_true, y_score, *, group, k=None)` uses gain `2^rel - 1` and
expects each query's rows to be contiguous (sort by query first if needed). A
query whose labels are all equal scores 1.0.

```python
from alloygbm import ndcg

ndcg(relevance, scores, group=query_ids)        # full-list NDCG
ndcg(relevance, scores, group=query_ids, k=10)  # NDCG@10
```

## MultiLabelGBMRanker

`MultiLabelGBMRanker` takes `y` shaped `(n_rows, n_labels)`, for example
clicks and purchases, and `predict` returns the same shape.

```python
import numpy as np
from alloygbm import MultiLabelGBMRanker

Y = np.column_stack([clicks, purchases])
model = MultiLabelGBMRanker(ranking_objective=["rank:ndcg", "rank:pairwise"])
model.fit(X, Y, group=query_ids)
scores = model.predict(X)             # shape (n_rows, 2)
```

Constructor: `ranking_labels=None` (optional label names),
`ranking_objective` (one string, or one per label), `multi_label_mode`
(`"independent"` or `"joint"`), and any other `GBMRanker` parameter as a
keyword. `MultiLabelGBMRanker` does not use automatic rounds: unless you pass
integers it trains 100 rounds at learning rate 0.1 per label. It has no
`score` or `apply`.

### Independent mode (default)

One `GBMRanker` per label, each receiving the same keyword arguments, `group`
and fit arguments; `eval_set` labels are split per column and callbacks run
once per label. Anything `GBMRanker` supports works here.
`feature_importances` averages each label's importances.

### Joint mode

`multi_label_mode="joint"` grows one set of trees shared by all labels: each
split is scored on the sum of the per-label gains and each leaf stores one
value per label. It is cheaper than independent mode and can share structure
between labels, but supports less:

- **Objectives:** `"squared_error"`, `"queryrmse"`, `"rank:pairwise"`,
  `"rank:ndcg"`, `"rank:xendcg"`, `"poisson"`, `"gamma"`, `"tweedie"`,
  `"quantile"`. `"yetirank"` and `"rank:ndcg_smoothed"` are not available.
  `group` is only required when a ranking objective is used.
- **Fit arguments:** only `group`, `time_index` and `factor_exposures`. No
  `eval_set`, early stopping, `sample_weight` or callbacks.
- **Parameters:** an allow-list; anything else raises `NotImplementedError`.
  Supported: `n_estimators`, `learning_rate`, `max_depth`, `seed`, `n_jobs`,
  `min_data_in_leaf`, `lambda_l2`, `min_split_gain`, `row_subsample`,
  `col_subsample`, `tree_growth`, `max_leaves`, `interaction_constraints`,
  the binning parameters (`continuous_binning_strategy`,
  `continuous_binning_max_bins`, `quantile_sketch_max_rows`,
  `tail_bin_fraction`), `categorical_feature_indices` and `max_cat_threshold`,
  the GOSS, DART and MVS parameters, MorphBoost and learning-rate schedule
  parameters, `leaf_solver`, `dro_radius`, `dro_metric`, `dro_robust_split`,
  the factor neutralization parameters (including `neutralization_per_era`),
  `tweedie_variance_power`, `poisson_max_delta_step`, `quantile_alpha`,
  `ranking_sigma`, `lambdarank_truncation_level`, `lambdarank_normalize`, and
  `warm_start`. Not supported include `lambda_l1`, `min_child_hessian`,
  `monotone_constraints`, `feature_weights`, `colsample_bynode`,
  `random_strength`, `leaf_model="linear"`, `quantized_grad`, `grn_strength`,
  `early_stopping_rounds` and `feature_bundling="exact"`.
- **DART** needs `dart_drop_rate` and `dart_max_drop` passed explicitly.
- **`neutralization="pre_target"`** needs every label's objective to be
  `"squared_error"`.
- **DRO:** leaves use the DRO solve; split selection stays standard unless you
  set `dro_robust_split=True` (experimental).
- **Native categorical splits** need dense integer category IDs `0..K-1` with
  `K` at most 64.
- To continue a joint model, pass both `warm_start=True` and
  `init_model=<fitted joint MultiLabelGBMRanker>` to the constructor (not to
  `fit`).

### Saving and explanations

`save_model` / `load_model` write a single bundle file (magic bytes `MLRK`,
format version 3; versions 1 and 2 still load). Independent-mode bundles
contain pickled sub-rankers, so **only load bundles you trust**. Pickle also
works. `shap_values` and `shap_interaction_values` return one array per label
in both modes.
