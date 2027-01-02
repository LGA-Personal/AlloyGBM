# Specialized training modes

All of these are off by default. Each section says what the mode does, when it
helps, and what it does not combine with. Parameter defaults and ranges are in
the [Parameter reference](parameters.md).

## Boosting modes

`boosting_mode` chooses which rows each round trains on.

- **`"standard"`** (default): every row, or a uniform sample of
  `row_subsample` rows.
- **`"goss"`** (Gradient-based One-Side Sampling, as in LightGBM): keep the
  `goss_top_rate` share of rows with the largest gradients, sample
  `goss_other_rate` of the rest, and up-weight the sampled small-gradient rows
  so gradient sums stay unbiased. `row_subsample` is ignored. For multiclass,
  rows are scored by the sum of absolute class gradients.
- **`"dart"`** (Dropouts meet Multiple Additive Regression Trees): each round
  drops a random subset of earlier trees, fits the new tree against the
  remaining ensemble, and rescales the dropped trees and the new tree.
  `dart_skip_drop` (default 0.5, as in LightGBM) is the chance that a round
  drops nothing, which is both faster and usually more accurate than always
  dropping; `dart_max_drop` (default 5) caps the trees dropped per round. For
  multiclass, the cap counts individual class trees. DART uses the fixed 100
  rounds when `n_estimators="auto"`, and per-tree weights are saved with the
  model.
- **`"mvs"`** (Minimal Variance Sampling, as in CatBoost): each row's
  importance is `sqrt(sum of squared gradients + mvs_reg * hessian^2)`; rows
  are kept with probability proportional to importance (capped at 1) so that
  about `row_subsample` of them are kept, and kept rows are reweighted by the
  inverse probability. `mvs_reg=None` sets the Hessian weight each round from
  the data. MVS needs an effective `row_subsample` below 1: under
  `training_policy="manual"` (or in joint `MultiLabelGBMRanker`) with
  `row_subsample=1.0` it does nothing and warns. In cross-dataset tests it was
  slightly worse than uniform sampling at 0.8 and about even at 0.5 or below.

All four work for regression, binary and multiclass classification, ranking
and joint `MultiLabelGBMRanker`.

## Monotone constraints

`monotone_constraints` forces predictions to be non-decreasing (`+1`) or
non-increasing (`-1`) in a feature when only that feature changes between
finite values. Missing values follow their learned branch and are not part of
the ordering. For binary classification the positive-class probability has the
same order.

Trees propagate lower and upper bounds from the root; split scoring uses the
unconstrained gain, and accepted child values are clipped into the inherited
bounds. Constraints work with standard and GOSS boosting and both growth
strategies. They raise with DART, linear leaves, multiclass, and native
categorical splits on the constrained feature.

## Linear leaves

`leaf_model="linear"` replaces each constant leaf with a small ridge regression
on numeric features used by splits on the path to that leaf: an intercept plus
at most 7 slopes, fitted jointly. Features are standardized internally, and a
slope prior proportional to the leaf's Hessian sum pulls slopes in small leaves
toward a constant leaf. `lambda_l2` adds further ridge regularization.

- Helps when the target varies smoothly within regions (trends, prices); costs
  several times the fit time per round.
- A missing regressor value contributes its training mean. Below a native
  categorical split the categorical feature is not used as a regressor.
- `max_depth="auto"` is 6 with linear leaves.
- `pl_split_candidates` (experimental, default 0) rescores the top features'
  thresholds with the linear-leaf criterion; slower, and quality varies by
  dataset.
- Not available with DRO leaves, `neutralization="split_penalty"`, quantized
  gradients, vector-leaf multiclass, monotone constraints or joint
  `MultiLabelGBMRanker`. Works with MorphBoost and the quantile objective, and
  SHAP values stay exactly additive.

## DRO leaves

`leaf_solver="dro"` shrinks leaves whose gradients are noisy. For a leaf with
`n` rows and within-leaf gradient standard deviation `sigma`, the gradient sum
is soft-thresholded by `lambda_l1 + dro_radius * sqrt(n) * sigma` before the
Newton step, and split gains use the same robust value. Prediction cost is
unchanged.

- It is a robust leaf update inspired by Wasserstein distributionally robust
  optimization, not a guarantee over the raw data distribution.
- `dro_radius` (default 0.05) is relative to gradient noise but its effect
  still depends on the objective and target scale; tune it on validation data.
  `0.0` gives standard leaves.
- Requires `leaf_model="constant"`. Works with MorphBoost and all estimators.
  In joint `MultiLabelGBMRanker` only the leaf values use it, unless
  `dro_robust_split=True` (experimental).

## Factor neutralization

Neutralization keeps the model from spending its capacity on known nuisance
factors (market, sector, style exposures). Pass the exposures at fit time:

```python
model = GBMRegressor(neutralization="per_round_gradient")
model.fit(X, y, factor_exposures=F)     # F: (n_rows, n_factors), finite
```

Exposures are fit data, not parameters, and are not saved with the model. It
is a training-time regularizer: predictions are not guaranteed to have zero
exposure to the factors at prediction time.

Modes, with `P(v) = v - F (FᵀWF + λI)⁻¹ FᵀW v` the weighted projection away
from the factors and `λ = factor_neutralization_lambda`:

- **`"pre_target"`**: train on `P(y)` instead of `y`. `GBMRegressor` with
  squared error only, and no `eval_set`.
- **`"per_round_gradient"`**: replace each round's gradients `g` by `P(g)`;
  Hessians are unchanged. Works for every estimator; multiclass projects each
  class's gradients.
- **`"split_penalty"`**: per-round projection plus a penalty on each candidate
  split, `factor_penalty * ||F_Lᵀ u_L + F_Rᵀ u_R||² / n`, where `u` are the
  candidate leaf values. The slowest mode. Exposures are standardized unless you
  set `factor_exposure_transform`. Requires constant leaves.
- **`"exposure_penalty"`**: penalizes the correlation of the running
  predictions with the factors, scaled by `factor_penalty` and normalized by
  the factors' largest singular value. Without `factor_exposures` it uses the
  model's own numeric input features (categorical columns excluded).
  `neutralization_per_era=True` computes it per period of `time_index`, for
  factors whose loadings change over time. With fixed global exposures,
  `per_round_gradient` usually neutralizes more strongly. The settings are
  saved in the model. It turns off quantile leaf refinement and the binary
  auto policy's extra Newton steps.

`factor_exposure_transform` (`"none"`, `"center"`, `"standardize"`) is applied
to the exposure columns first. `factor_exposure_diagnostics_` records the
transform, the column means and standard deviations, and the fitted
predictions' exposure (`prediction_exposure_dot`, `_abs`, `_l2`).

Neutralized fits use the fixed 100 rounds when `n_estimators="auto"` and no
`eval_set` is given. `"pre_target"` is rejected by classifiers and rankers.

## Era splitting

Era splitting scores candidate splits across eras (time periods or regimes)
and prefers splits whose effect holds across eras over ones driven by a single
era. Pass `fit(..., eras=labels)`, or `time_index`, which is used when `eras`
is omitted.

Each era's gain is normalized by that era's Hessian total. `era_split_mode`:

- `"directional"`: score splits by the share of eras in which the split moves
  the left and right leaf values in the same direction as the pooled split,
  with the mean per-era gain breaking ties. Splits whose pooled direction
  disagrees with most eras are dropped. Recommended for panels with regime
  shifts; in tests it lowered unseen-era RMSE by roughly 7 to 9% while staying
  neutral on panels without shifts.
- `"directional_gain"`: mean per-era gain times agreement raised to
  `era_split_directional_power`.
- `"mean"`: mean per-era gain. It hurt unseen-era RMSE in the same tests;
  prefer the directional modes.
- `"boltzmann"`: per-era gains averaged with weights
  `exp(era_split_beta * gain / mean gain)`. At the default
  `era_split_beta=0.0` it equals `"mean"`; negative values favour the eras
  where the split gains least.

`era_split_buckets` (default 64) groups consecutive eras into buckets when
there are more eras than buckets, and `era_split_min_eras` (default 2) is the
minimum number of eras with rows on both sides of a split. Agreement is
computed over those active eras only, so deep nodes that span few eras reach
full agreement more easily.

`era_screen_top_q` keeps only the highest-scoring features by pooled gain before
the era-aware scan. It trades split-search work for accuracy and can miss a
valid split. `era_split_max_depth` applies era-aware scoring only to nodes
shallower than the specified depth (the root has depth zero). Both default to
`None`.

Era splitting rebuilds per-era histograms at every node, so fits are typically
3 to 9 times slower. The saved model format is unchanged.

## Benchmark-orthogonal boosting

Use this when you already have a prediction set, a submodel, a factor or a
benchmark, and you want the model to find signal that it does not already
carry. Instead of neutralizing the target or the inputs before training, each
tree is built so that its output is orthogonal to the benchmark.

```python
model = GBMRegressor(benchmark_mode="both", benchmark_budget=0.0)
model.fit(X, y, eras=eras, benchmark=benchmark_predictions)
```

`benchmark` is a 1-D array, or a 2-D array with one column per benchmark
(every column is handled at once). `eras` (or `time_index` when `eras` is
omitted) gives each row's period; without either the whole training set is
one period.

**What is kept at zero.** Within each era the benchmark is standardized, and
the model's *exposure* is the era-mean of its within-era covariance with it.
With `benchmark_mode="leaf"`, every tree grows its splits as usual; then its
leaf values are moved as little as possible (in the Newton metric the tree was
fitted with) so that the tree's exposure fits the budget. With a zero budget
every tree, and so the whole model, has exactly zero exposure: its era-mean
correlation with the benchmark is zero. Exact zero inside every single era is
not generally possible (a tree has far fewer leaves than there are eras), so
individual eras still scatter around zero by about the noise of an era's
sample size.

**`benchmark_budget`** sets how much benchmark correlation the model may keep.
Each value is a cap on the model's era-mean correlation with the benchmark:

| Value | Meaning |
| --- | --- |
| `0.0` (default) | Strictly orthogonal. |
| `0.2` | The model's era-mean correlation stays within ±0.2. |
| `(0.0, 0.5)` | The cap moves linearly from the first tree to the last: strict early, looser late. `(0.5, 0.0)` is the reverse, and the late trees pull the model back to orthogonal. |
| `[0.0, 0.0, 0.1, ...]` | The cap after each tree; the last value repeats. |
| `lambda i, n: ...` | Any schedule, called with the tree index and the number of trees. |
| `{"target_corr": 0.3}` | Adaptive: each tree's budget is set from the model so far, so the model's correlation stays at 0.3. Negative targets are allowed. |

A schedule (tuple, list or callable) needs an integer `n_estimators`; with
`n_estimators="auto"` the round count differs between the early-stopping pass
and the final fit, which would stretch the schedule. With `"auto"` and `eras`,
the early-stopping holdout is the latest eras.

The cap is on the model, not on each tree: boosting keeps chasing whatever
part of the residual the benchmark explains, so a fixed allowance per tree
adds up until the model is as exposed as a plain one.

**Choosing splits, not just leaves.** `benchmark_mode="leaf"` keeps the usual
split search, so trees still spend splits on directions the benchmark already
explains, and the projection then shrinks them. `benchmark_mode="split"`
steers the split search instead: before each tree, within each era, it
removes from the gradients the part of the benchmark direction that the budget
does not leave room for, so the tree looks for what the benchmark misses. The
model's own accidental exposure stays visible, so later trees correct it.
`benchmark_mode="both"` steers the splits and then applies the exact leaf
projection, and is the usual choice when the budget must hold exactly.

For squared error with a zero budget, steering is the in-loop form of fitting
the target neutralized against the benchmark in each era (the two give nearly
the same model). Steering goes further: it follows a budget, a schedule or a
target correlation, works for binary classification, and leaves `y` and `X`
untouched. Steering alone only approximately meets the budget, and it can only
shrink the benchmark part of what each tree fits toward zero: on its own it
does not push the model to a negative `target_corr` or add exposure the data
does not supply. The projection in `"both"` enforces the budget exactly,
including targets, at some cost in out-of-sample signal (in our synthetic
tests, recovery of the planted orthogonal signal fell from 0.97 to 0.93).

`benchmark_split_penalty` (default `0.0`, off) adds a gain penalty in the split
search for the exposure a candidate split would add beyond the budget. At
`1.0` a split that lines up fully with the benchmark loses about half its gain;
from about `2.0` such splits are not taken. It can vary by depth:
`(root, deepest)` moves linearly from the root to the deepest level
(the resolved `max_depth`), and a list gives
one value per depth, the last value repeating. In our tests it added little on
top of steering and slows fitting, so it is off by default.

With `"leaf"` or `"both"`, training-set exposure is exact (and `sample_weight`,
when provided, weights the within-era covariance and standardization); on new
data the correlation is close to zero only as far as the benchmark's
relationship with the features holds there. The benchmark is needed only for
`fit`, not for prediction. `GBMRegressor` and binary `GBMClassifier` (on the
raw margin) are supported; `GBMRanker`, multiclass, DART, linear leaves and
monotone constraints are not, and steering (`"split"`, `"both"`) does not
support the quantile objective. The optional gain penalty also does not combine
with era splitting, `split_penalty` factor neutralization or quantized
gradients.

## Quantized gradients

`quantized_grad=True` builds split histograms from gradients stochastically
rounded to `quantized_grad_bits`-bit integers (LightGBM's
`use_quantized_grad`); leaf values still use full-precision gradients. It
reduces histogram work and is off by default. Not available with DRO leaves,
linear leaves, MorphBoost, `neutralization="split_penalty"` or joint
`MultiLabelGBMRanker`.
