# GBMClassifier

`GBMClassifier` handles binary and multiclass classification. It takes the same
constructor parameters as `GBMRegressor` (see the
[Parameter reference](parameters.md)); the objective is chosen from the
labels:

- **Two classes:** binary log loss, one tree per round, sigmoid
  probabilities.
- **Three or more classes:** softmax cross-entropy, with one tree per class per
  round or vector-leaf trees ([below](#multiclass)).

```python
from alloygbm import GBMClassifier

clf = GBMClassifier(seed=7).fit(X_train, y_train)
labels = clf.predict(X_test)
proba = clf.predict_proba(X_test)
```

## Labels

`y` can hold numbers, booleans or strings. `classes_` stores the distinct
labels in sorted order, and `predict` returns labels in their original dtype.
Every class needs at least one training row; the automatic-rounds holdout is
stratified by class and falls back to fixed rounds when a class has a single
row.

There is no `scale_pos_weight`; use `sample_weight` for class imbalance.

## Methods

| Method | Returns |
| --- | --- |
| `predict(X)` | Labels as a NumPy array. Binary: the second class when its probability is at least 0.5; multiclass: the most probable class. |
| `predict_proba(X)` | `(n_rows, n_classes)` probabilities, columns in `classes_` order. Multiclass rows are renormalized in float64. |
| `predict_log_proba(X)` | Exactly `log(predict_proba(X))`. |
| `score(X, y, sample_weight=None)` | Accuracy. |
| `apply(X)` | Leaf indices; binary only (multiclass raises `NotImplementedError`). |
| `shap_values`, `shap_interaction_values`, `feature_importances` | See [Explanations](explanations.md). Binary values are in log-odds; multiclass returns one set per class. |

`fit` accepts the same keyword arguments as
[`GBMRegressor.fit`](gbmregressor.md#fitting), including `eval_set`,
`time_limit`, `callbacks` and `benchmark` (binary classification only, on the
raw log-odds margin; see
[Benchmark-orthogonal boosting](special-modes.md#benchmark-orthogonal-boosting)).
Early stopping and `best_score_` use log loss on the validation set.

Extra fitted attributes: `classes_`, `n_classes_`, and for multiclass fits
`multiclass_strategy_`.

## Objectives

`objective` accepts only `None` (automatic) or, for binary targets, a callable
custom objective. String objectives such as `"poisson"` or `"quantile"` raise
and point you to `GBMRegressor` or `GBMRanker`.

## Automatic defaults

Under `training_policy="auto"`, binary classifiers use leaf `lambda_l2=3.0`,
`min_child_hessian=0.1`, row subsampling 0.8 and two extra Newton steps per
leaf; multiclass classifiers use leaf `lambda_l2=3.0`, row subsampling 0.8 and
split-score noise 1.0. `max_depth="auto"` is 6. See
[Automatic defaults](defaults.md).

## Multiclass

`multiclass_strategy` chooses the tree layout:

- `"per_class_trees"`: each round grows one tree per class.
- `"vector_leaves"`: each round grows one tree whose splits are scored on the
  sum of the per-class gains and whose leaves hold one Newton step per class
  (like XGBoost's `multi_strategy="multi_output_tree"`). A vector-leaf round
  costs about as much as one per-class round but usually needs about twice as
  many rounds, so automatic rounds double their cap to 4,000.
- `"auto"` (default): vector leaves with at least 10 classes and 1,000
  training rows under the auto policy, per-class trees otherwise. In a sweep of
  14 datasets, vector leaves won with 10 or more classes and mostly lost with
  fewer classes or under 1,000 rows.

Vector leaves are saved as per-class trees that share one structure, so
prediction, SHAP and saved models work the same way. They are not available
with MorphBoost, linear leaves, DRO leaves, `neutralization="split_penalty"`,
interaction constraints or native categorical splits.

Related settings:

- `multiclass_hessian`: `"diagonal"` (default, `p(1-p)`), `"full"` (the full
  softmax Hessian in each vector leaf's solve; at most 16 classes, no factor
  neutralization) or `"abs_residual"` (`|p - y|`, which bounds each step).
  `"full"` makes `"auto"` choose vector leaves.
- `multiclass_sketch` and `multiclass_sketch_dim` (SketchBoost; Iosipoi &
  Vakhrushev, 2022): score vector-leaf splits on `multiclass_sketch_dim`
  columns derived from the class gradients instead of all of them, so
  histograms cost about `dim / n_classes` as much. Leaves still solve on every
  class. `"random_projection"` uses a Gaussian projection, `"random_sampling"`
  samples classes by gradient norm, and `"top_outputs"` keeps the classes with
  the largest gradient norms. A sketch makes `"auto"` choose vector leaves and
  raises with `"per_class_trees"`.
- Categorical target encoding produces one encoded column per class; SHAP and
  feature importances fold them back into the original feature.

## Not supported

- `colsample_bynode < 1.0`, `benchmark_mode != "none"`, monotone constraints,
  `apply` and GLM or quantile objectives on multiclass fits.
- `neutralization="pre_target"` on any classifier (target residualization is
  not defined for labels). The other neutralization modes work.

## scikit-learn

With scikit-learn installed, `GBMClassifier` is a `ClassifierMixin` estimator:
it works with `clone`, `Pipeline`, `cross_val_score` and the model-selection
searches, and CI runs scikit-learn's estimator checks against it.
