# Parameter reference

`GBMRegressor`, `GBMClassifier` and `GBMRanker` share one constructor: every
parameter below is accepted by all three, with the same default, unless an
entry says otherwise. All parameters are keyword-only. `GBMRanker` adds four
ranking parameters ([below](#ranking-parameters)); `MultiLabelGBMRanker`
accepts a subset (see [GBMRanker](gbmranker.md#multilabelgbmranker)).

Values are checked when `fit` starts, so `clone` and `set_params` never raise
for a bad value. Parameters that only matter in a particular mode are ignored
otherwise, except where an entry says a non-default value raises.

## Rounds and learning rate

`n_estimators: int | "auto" = "auto"`
: Number of boosting rounds, or `"auto"` to choose it by early stopping. See
  [Automatic defaults](defaults.md#rounds-and-learning-rate).

`learning_rate: float | "auto" = "auto"`
: Shrinkage per round, in `(0, 1]`. `"auto"` is 0.05 when the round count is
  chosen automatically and 0.1 otherwise.

`early_stopping_rounds: int | None = None`
: Stop after this many rounds without validation improvement. With an integer
  `n_estimators` it needs `fit(..., eval_set=...)`; with `"auto"` it sets the
  patience of the automatic holdout.

`min_validation_improvement: float = 0.0`
: Smallest decrease in validation loss that counts as an improvement, in the
  units of the objective's loss (mean squared error for regression).

`training_policy: str = "auto"`
: `"auto"` adapts leaf size, subsampling and leaf regularization to the
  objective and data and enables automatic rounds; `"manual"` uses every
  parameter as given. See [Automatic defaults](defaults.md#training-policy).

## Tree shape

`max_depth: int | "auto" = "auto"`
: Maximum depth. `"auto"` is 4 for regression-family objectives under the auto
  policy and 6 otherwise ([details](defaults.md#tree-depth)). Trees never grow
  past depth 16, the deepest the model format can store: a larger value, such
  as `max_depth=64` for LightGBM-style unlimited leaf-wise growth, trains
  exactly like `max_depth=16`.

`tree_growth: str = "level"`
: `"level"` grows every node at a depth before going deeper. `"leaf"` always
  splits the leaf with the largest gain (best-first, like LightGBM) and
  requires `max_leaves`. `"symmetric"` shares one split feature and threshold
  (or categorical partition) across eligible nodes at a depth. It compares
  their total gain with `min_split_gain`, so a node can split even when its
  individual gain is below the threshold. A node with unseen numeric missing
  values sends them to its larger child.

`max_leaves: int | None = None`
: Leaf budget per tree, at least 2. Required with `tree_growth="leaf"`; with
  level-wise growth it caps the leaf count as well.

`min_data_in_leaf: int = 1`
: Minimum training rows in a leaf. The auto policy can raise it but never
  lowers a value you set above 1.

`min_child_hessian: float = 0.0`
: Minimum Hessian sum in each child of a split.

`min_split_gain: float = 0.0`
: Minimum gain for a split, in the objective's units. Used as given under both
  policies.

`lambda_l1: float = 0.0`, `lambda_l2: float = 0.0`
: L1 and L2 regularization of leaf values, used in both split scoring and the
  leaf solve. Under the auto policy, leaving all of `lambda_l1`, `lambda_l2`
  and `min_child_hessian` at 0 lets the policy choose leaf L2.

## Sampling

`row_subsample: float = 1.0`
: Fraction of rows sampled each round, in `(0, 1]`. Left at 1.0, the auto
  policy usually picks 0.8 or 0.9. GOSS ignores it; MVS uses it as the target
  sample size.

`col_subsample: float = 1.0`
: Fraction of features sampled for each tree, in `(0, 1]`.

`colsample_bynode: float = 1.0`
: Fraction of the tree's features considered at each node, in `(0, 1]`,
  composing with `col_subsample` and interaction constraints. Multiclass
  `GBMClassifier` and joint `MultiLabelGBMRanker` raise for values below 1.0.

`boosting_mode: str = "standard"`
: Row selection per round: `"standard"` (uniform, by `row_subsample`),
  `"goss"`, `"dart"`, `"mvs"`, or `"bayesian_bootstrap"`. See
  [Specialized training modes](special-modes.md#boosting-modes).

`goss_top_rate: float = 0.2`, `goss_other_rate: float = 0.1`
: GOSS keeps the `goss_top_rate` share of rows with the largest gradients and
  samples `goss_other_rate` of the rest. Each in `(0, 1)`, sum at most 1.

`dart_drop_rate: float = 0.1`, `dart_max_drop: int = 5`, `dart_skip_drop: float = 0.5`
: DART drop probability per tree in `(0, 1)`, maximum trees dropped per round
  (at least 1), and probability in `[0, 1]` that a round drops nothing.

`dart_normalize_type: str = "tree"`, `dart_sample_type: str = "uniform"`
: DART weight normalization (`"tree"` or `"forest"`) and drop sampling
  (`"uniform"` or `"weighted"`).

`mvs_reg: float | None = None`
: Hessian weight in the MVS importance score; `None` picks it each round from
  the data. Must be at least 0.

`bagging_temperature: float = 1.0`
: Strength of Bayesian bootstrap row weights. Zero gives every row weight 1.
  Supported for single-output and multiclass fits.

`path_smooth: float = 0.0`
: After a split has been selected, shrink each constant leaf output toward
  its parent in proportion to its Hessian sum. A root's children shrink
  toward zero. Use zero for vector leaves, joint training, and the quantile
  and absolute-error objectives.

`random_strength: float | None = None`
: Split-score noise, like CatBoost's `random_strength`. Each feature's best
  split competes on its gain times `max(0, 1 + random_strength * z)`, with `z`
  a deterministic standard normal keyed by seed, node and feature; the chosen
  split keeps its true gain. `None` lets the policy decide (1.0 for multiclass
  under the auto policy, off otherwise), `0.0` turns it off. Not applied with
  MorphBoost, the linear-leaf shortlist, or joint `MultiLabelGBMRanker`.

## Constraints

`monotone_constraints: list[int] | dict[int, int] | None = None`
: Per-feature `+1` (non-decreasing), `-1` (non-increasing) or `0`, as a list
  with one entry per feature or a dict of feature index to direction. Not
  available with DART, linear leaves, multiclass, or a native categorical
  split on the same feature. See
  [Specialized training modes](special-modes.md#monotone-constraints).

`interaction_constraints: list[list[int]] | None = None`
: Groups of feature indices (at most 64 groups). Each root-to-leaf path only
  splits on features from one group; features in no group can be used
  anywhere (LightGBM semantics).

`feature_weights: list[float] | dict[int, float] | None = None`
: Non-negative per-feature weights. Candidate splits are compared on gain times
  the feature's weight, and a feature with weight 0 is never split on.

## Objective

`objective: str | callable | None = None`
: `GBMRegressor`: `None` or `"squared_error"`, `"poisson"`, `"gamma"`,
  `"tweedie"`, `"quantile"`, `"huber"`, `"pseudo_huber"`,
  `"absolute_error"`, or a callable custom objective. `GBMClassifier`
  detects binary or multiclass from the labels and only accepts `None` or a
  callable for binary targets. `GBMRanker` uses `ranking_objective` instead.
  See [GBMRegressor](gbmregressor.md#objectives).

`huber_delta: float = 1.0`
: Positive residual scale for Huber and pseudo-Huber objectives. Use a value
  in the target's units. A value much smaller than typical residuals can
  slow convergence.

`quantile_alpha: float = 0.5`
: Quantile for `objective="quantile"`, in `(0, 1)`.

`tweedie_variance_power: float = 1.5`
: Variance power for `objective="tweedie"`, in `(1, 2)`.

`poisson_max_delta_step: float = 0.7`
: Poisson Hessian stabilizer: the Hessian is scaled by `exp(value)`. At least
  0. Ignored with `glm_hessian="bounded"`.

`glm_hessian: str = "exact"`
: Curvature for `poisson`, `gamma` and `tweedie`. `"bounded"` uses XGBoost's
  bounded pseudo-Hessians, which cap each leaf step. Opt-in.

`grn_strength: float = 0.0`, `grn_form: str = "per_leaf"`
: Gradient-regularized Newton (Mishchenko 2023): adds
  `grn_strength * sqrt(rms(gradient))` each round to the leaf L2 term
  (`"per_leaf"`) or to every row's Hessian (`"per_row"`). Off at 0. Not
  supported by joint `MultiLabelGBMRanker`.

## Multiclass

These apply to `GBMClassifier` with three or more classes and are ignored
elsewhere.

`multiclass_strategy: str = "auto"`
: `"per_class_trees"` grows one tree per class per round; `"vector_leaves"`
  grows one tree per round with one leaf value per class; `"auto"` picks
  vector leaves for at least 10 classes and 1,000 rows. See
  [GBMClassifier](gbmclassifier.md#multiclass).

`multiclass_hessian: str = "diagonal"`
: `"diagonal"` (`p(1-p)`), `"full"` (full softmax Hessian in the leaf solve;
  vector leaves, at most 16 classes) or `"abs_residual"` (`|p - y|`).

`multiclass_sketch: str = "none"`, `multiclass_sketch_dim: int = 5`
: SketchBoost: score vector-leaf splits on `multiclass_sketch_dim` columns
  derived from the class gradients (`"random_projection"`,
  `"random_sampling"` or `"top_outputs"`). Requires vector leaves.

## Binning

`continuous_binning_strategy: str = "quantile"`
: How numeric features are bucketed: `"quantile"` (greedy LightGBM-style
  borders), `"linear"` (equal width) or `"rank"`. See
  [Data handling](data.md#binning).

`continuous_binning_max_bins: int = 256`
: Bins per feature including the missing-value bin, in `[3, 65535]`. Above
  256 the binned matrix uses 16-bit storage.

`quantile_sketch_max_rows: int | None = None`
: When set, quantile borders are computed from a deterministic sample of at
  most this many rows. `None` sorts every row.

`tail_bin_fraction: float = 0.0`
: Share of the bin budget, in `[0, 0.5]`, reserved for the outer 2% of each
  tail under quantile binning.

`feature_bundling: str = "off"`
: `"exact"` stores mutually exclusive sparse columns together during training.
  See [Data handling](data.md#exact-feature-bundling).

## Categorical features

See [Data handling](data.md#categorical-features) for how these interact.

`categorical_feature_indices: list[int] | None = None`
: Columns to treat as categorical. Cannot be combined with
  `categorical_feature_index`.

`categorical_feature_index: int | None = None`
: Single-column form of the above, kept for compatibility.

`categorical_encoding_folds: int = 5`
: Folds for out-of-fold target encoding; `0` encodes in-sample. Any other
  value must be at least 2.

`categorical_smoothing: float = 20.0`
: Smoothing toward the global mean in target encoding.

`categorical_min_samples_leaf: int = 1`
: Minimum rows behind a category's encoded statistic.

`categorical_time_aware: bool = False`
: Encode each row only from earlier periods; requires `fit(..., time_index=...)`.

`max_cat_threshold: int = 0`
: Categorical columns with between 2 and this many categories get native
  partition splits instead of target encoding. `0` disables native splits.

## Leaves

`leaf_model: str = "constant"`
: `"linear"` fits a small ridge model in each leaf. See
  [Specialized training modes](special-modes.md#linear-leaves).

`pl_split_candidates: int = 0`
: Experimental, for linear leaves: rescore the top this-many features with the
  linear-leaf criterion. `0` keeps standard split selection.

`leaf_solver: str = "standard"`
: `"dro"` shrinks leaves with noisy gradients. Requires `leaf_model="constant"`.

`dro_radius: float = 0.05`, `dro_metric: str = "wasserstein"`
: Strength of the DRO shrinkage (at least 0) and its metric (only
  `"wasserstein"` exists).

`quantized_grad: bool = False`, `quantized_grad_bits: int = 4`
: Build split histograms from stochastically rounded integer gradients
  (LightGBM's `use_quantized_grad`), with 2 to 8 bits. Leaf values still use
  full-precision gradients. Not available with DRO leaves, linear leaves,
  MorphBoost, `neutralization="split_penalty"` or joint `MultiLabelGBMRanker`.

## Factor neutralization

See [Specialized training modes](special-modes.md#factor-neutralization).
Exposures are passed to `fit(..., factor_exposures=F)`.

`neutralization: str = "none"`
: `"pre_target"`, `"per_round_gradient"`, `"split_penalty"` or
  `"exposure_penalty"`.

`factor_neutralization_lambda: float = 1e-6`
: Ridge term in the factor projection.

`factor_penalty: float = 0.0`
: Penalty strength for `"split_penalty"` and `"exposure_penalty"`; must be 0
  for other modes.

`factor_exposure_transform: str = "none"`
: `"none"`, `"center"` or `"standardize"` applied to the exposure columns.
  Active `"split_penalty"` standardizes unless you choose.

`neutralization_per_era: bool = False`
: With `"exposure_penalty"`, compute the penalty separately for each period in
  `time_index`.

## Era splitting

See [Specialized training modes](special-modes.md#era-splitting). Eras come from
`fit(..., eras=...)`, or from `time_index` when `eras` is omitted.

`era_split_mode: str = "none"`
: `"mean"`, `"boltzmann"`, `"directional"` or `"directional_gain"`.

`era_split_buckets: int = 64`
: Eras are grouped into at most this many buckets, 1 to 256.

`era_split_min_eras: int = 2`
: Minimum eras with rows on both sides for era scoring at a split.

`era_split_beta: float = 0.0`
: Inverse temperature for `"boltzmann"`.

`era_split_directional_power: float = 1.0`
: Exponent on directional agreement for `"directional_gain"`.

## Benchmark-orthogonal boosting

See [Specialized training modes](special-modes.md#benchmark-orthogonal-boosting).
The benchmark is passed to `fit(..., benchmark=B)`; eras come from `eras`, or
from `time_index` when `eras` is omitted.

`benchmark_mode: str = "none"`
: `"leaf"` re-solves each tree's leaf values so its benchmark exposure fits
  the budget; `"split"` steers the split search by removing, per era, the
  benchmark direction the budget leaves no room for from each round's
  gradients; `"both"` does both.

`benchmark_budget: float | tuple | list | callable | dict = 0.0`
: Cap on the model's era-mean correlation with the benchmark: a number, a
  `(start, end)` linear schedule over trees, a list with one cap per tree, a
  callable `f(tree_index, n_trees)`, or `{"target_corr": c}` to hold the
  correlation at `c`.

`benchmark_split_penalty: float | tuple | list = 0.0`
: Optional gain penalty in `"split"`/`"both"` for exposure a split adds beyond
  the budget: a number, `(root, deepest)` linear over depth, or one value per
  depth. Off by default.

## MorphBoost and learning-rate schedules

See [MorphBoost](morphboost.md).

`training_mode: str = "auto"`
: `"morph"` enables MorphBoost. `"auto"` and `"manual"` both use the standard
  split criterion; `"manual"` promises to keep doing so in future releases,
  while `"auto"` may become adaptive.

`morph_rate: float = 0.1`, `evolution_pressure: float = 0.2`, `morph_warmup_iters: int = 5`, `info_score_weight: float = 0.1`, `depth_penalty_base: float = 0.9`, `balance_penalty: bool = True`
: MorphBoost settings, described on the MorphBoost page.

`lr_schedule: str = "constant"`, `lr_warmup_frac: float = 0.1`
: `"warmup_cosine"` warms the learning rate up over the first `lr_warmup_frac`
  of rounds and then decays it. Works with or without MorphBoost.
  `lr_warmup_frac` must stay at 0.1 unless the schedule is `"warmup_cosine"`.

## Continued training

`warm_start: bool = False`
: When `True`, a second `fit` on a fitted model adds `n_estimators` new rounds
  on top of the existing trees. See [Saving models](persistence.md#continuing-training).

## Reproducibility and threads

`seed: int = 0`
: Seed for row, column and node sampling, DART drops, split noise and the
  automatic-rounds holdout.

`deterministic: bool = True`
: With `False`, the clock is mixed into the sampling seed, so repeated fits
  differ.

`n_jobs: int | None = None`
: Threads for native fitting. `None` or `-1` uses every logical CPU; a positive
  integer uses that many. Each fit uses its own thread pool, and results do not
  depend on the thread count. Prediction and SHAP are not affected.

## Diagnostics

`store_node_stats: bool = False`
: Store per-node split statistics in the model artifact. No Python API reads
  them back yet.

## Ranking parameters

`GBMRanker` only (joint `MultiLabelGBMRanker` accepts the last three as well).

`ranking_objective: str = "rank:ndcg"`
: `"rank:ndcg"`, `"rank:pairwise"`, `"rank:xendcg"`, `"queryrmse"`,
  `"yetirank"`, `"rank:ndcg_smoothed"`, or one of `"poisson"`, `"gamma"`,
  `"tweedie"`, `"quantile"`.

`ranking_sigma: float = 1.0`
: Sigmoid scale for `rank:pairwise`, `rank:ndcg`, `rank:ndcg_smoothed` and
  `yetirank`. Must be positive.

`lambdarank_truncation_level: int | None = 30`
: For `rank:ndcg`, only pairs involving the top this-many documents of each
  query contribute. `None` uses all pairs.

`lambdarank_normalize: bool = True`
: For `rank:ndcg`, normalize each query's gradients.
