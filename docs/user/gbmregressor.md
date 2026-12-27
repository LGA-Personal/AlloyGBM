# GBMRegressor Parameters

`GBMRegressor` is the main Python estimator for regression in AlloyGBM.

When the optional scikit-learn dependency is installed, AlloyGBM certifies the
estimator contract against scikit-learn 1.8 and 1.9. Constructor and
`set_params(...)` assignments are clone-safe; known invalid values are rejected
when `fit(...)` begins. Numeric inputs must be dense and two-dimensional. NaN
features are supported, while sparse, complex, infinite, empty, and
one-dimensional inputs are rejected before native training.

## Core Training Parameters

- `learning_rate: float | "auto" = "auto"`
  - Step size for additive boosting updates. `"auto"` means `0.05` when the
    round count is chosen automatically and `0.1` otherwise.
- `max_depth: int | "auto" = "auto"`
  - Maximum tree depth. `"auto"` is 4 for regression objectives (squared
    error, GLM, quantile, custom) under `training_policy="auto"` with
    standard training and constant leaves, and 6 otherwise (classifiers,
    ranking objectives, the manual policy, MorphBoost, linear leaves). An
    integer always wins. The fitted depth is in `max_depth_`.
- `n_estimators: int | "auto" = "auto"`
  - Number of boosting rounds. An integer trains exactly that many (subject
    to early stopping). `"auto"` chooses the count by early stopping; see
    [Automatic rounds](#automatic-rounds).
- `row_subsample: float = 1.0`
  - Fraction of rows sampled per round.  Ignored when
    `boosting_mode="goss"` (GOSS uses gradient-based sampling instead).
- `col_subsample: float = 1.0`
  - Fraction of features sampled per round.
- `colsample_bynode: float = 1.0`
  - Fraction of features considered as split candidates at each individual
    tree node during the split search, composing multiplicatively with
    `col_subsample`'s per-round (per-tree) sampling and with any
    `interaction_constraints`. Default `1.0` disables it (inert, byte-identical
    to prior behavior). Must be in `(0.0, 1.0]`. Single-output estimators only
    (`GBMRegressor`, binary `GBMClassifier`, `GBMRanker`). Multiclass
    `GBMClassifier` and `MultiLabelGBMRanker(multi_label_mode="joint")` reject
    a value below `1.0` rather than silently ignoring it.
- `quantile_alpha: float = 0.5`
  - Target quantile for `"quantile"` regression. Must be strictly in `(0.0, 1.0)`.
- `random_strength: float | None = None`
  - Split-score noise strength, like CatBoost's `random_strength`. When a node
    picks its split, each feature's best candidate competes on its gain times
    `max(0, 1 + random_strength * z)`, where `z` is a deterministic unit normal
    keyed by `seed`, node and feature. The chosen split keeps its true gain.
    `None` keeps the training policy's choice (1.0 for auto multiclass
    softmax, otherwise off); `0.0` turns it off; a positive value applies it
    under either policy and for any objective. Not applied to MorphBoost,
    piecewise-linear shortlists or `MultiLabelGBMRanker(multi_label_mode="joint")`.
- `multiclass_strategy: str = "auto"`
  - Tree layout for multiclass softmax (`GBMClassifier` with 3+ classes);
    ignored by every other objective. `"auto"` picks `"vector_leaves"` under
    `training_policy="auto"` when there are at least 10 classes and 1,000
    training rows and nothing below rules vector leaves out, and
    `"per_class_trees"` otherwise; the choice is in `multiclass_strategy_`
    after fitting. Set `"per_class_trees"` or `"vector_leaves"` to override
    it. `"per_class_trees"` grows K trees per round, one per class. `"vector_leaves"` grows one tree per round: each
    split is scored on the sum of the per-class Newton gains and each leaf
    holds one Newton step per class (XGBoost's `multi_strategy=
    "multi_output_tree"`, CatBoost's multiclass trees). It is stored as K
    per-class trees sharing one structure, so prediction, SHAP and saved
    models work unchanged. A vector tree is about as fast as one per-class
    round but usually needs about twice the rounds, so `n_estimators="auto"`
    doubles its round cap for vector leaves. Not supported with
    `training_mode="morph"`, `leaf_model="linear"`, `leaf_solver="dro"`,
    `neutralization="split_penalty"`, `interaction_constraints` or native
    categorical splits.
- `multiclass_hessian: str = "diagonal"`
  - Newton Hessian for multiclass softmax. `"diagonal"` uses `p_k (1 - p_k)`.
    `"full"` (requires vector leaves, which `"auto"` then picks; at most 16
    classes, no factor neutralization) solves each vector leaf with the full
    softmax Hessian `diag(p) - p pᵀ` summed over the leaf's rows, plus
    `lambda_l2` on the diagonal; splits are still scored on the diagonal.
    `"abs_residual"` replaces the Hessian with `|p_k - y_k|`, which bounds
    each row's step.
- `multiclass_sketch: str = "none"`, `multiclass_sketch_dim: int = 5`
  - SketchBoost (Iosipoi & Vakhrushev, NeurIPS 2022): vector-leaf trees score
    their splits on `multiclass_sketch_dim` columns derived from the K class
    gradients instead of all K, so histograms and split scans cost about
    `multiclass_sketch_dim / K` of the full ones. Leaves still solve on all K
    classes. `"random_projection"` multiplies the gradients by a Gaussian
    `K x d` matrix (scaled by `1/sqrt(d)`), `"random_sampling"` draws `d`
    classes with probability proportional to their squared gradient norm
    (rescaled to stay unbiased), and `"top_outputs"` keeps the `d` classes
    with the largest gradient norms. The first two score with the per-row
    mean Hessian over classes; `"top_outputs"` keeps each class's own. A
    sketch needs vector leaves, which `multiclass_strategy="auto"` then
    picks; it raises with `"per_class_trees"`, and a width of K or more
    scores on all classes. Ignored by every other objective.
- `glm_hessian: str = "exact"`
  - Curvature for the log-link objectives (`"poisson"`, `"gamma"`,
    `"tweedie"`); ignored by every other objective. `"exact"` keeps today's
    Hessians. `"bounded"` uses XGBoost's bounded-step pseudo-Hessians
    (Poisson `(2μ + y)/3`, Gamma `(2y/μ + 1)/3`, Tweedie
    `(p·y·μ^(1−p) + (3−p)·μ^(2−p))/3`), which cap each Newton leaf step and
    replace the `poisson_max_delta_step` stabilizer (ignored under
    `"bounded"`). Opt-in while it is benchmarked.
- `grn_strength: float = 0.0`
  - Gradient-regularized Newton (Mishchenko 2023). Each round adds
    `λ = grn_strength · sqrt(rms(g))` to the leaf solve, where `rms(g)` is the
    root-mean-square row gradient that round, so the damping fades as the fit
    converges. Aimed at losses whose Hessian can vanish or blow up (custom
    robust losses, log-link objectives at a high learning rate); expect no
    gain on squared error. `0.0` (default) is off and byte-identical.
    Single-output estimators and multiclass `GBMClassifier`; rejected by
    `MultiLabelGBMRanker(multi_label_mode="joint")`. The per-round `λ` is in
    `diagnostics_per_round_[i]["grn_lambda"]`.
- `grn_form: str = "per_leaf"`
  - Where the GRN term enters: `"per_leaf"` adds `λ` to the split and leaf
    L2 term (`-G / (H + λ_l2 + λ)`); `"per_row"` adds `λ·w_i` to every row's
    Hessian, the paper's per-row regularizer (`-G / (H + λ·Σw)` in a leaf),
    which damps large leaves far more.
- `quantized_grad: bool = False`, `quantized_grad_bits: int = 4`
  - Quantized-gradient histograms (LightGBM's `use_quantized_grad`). Each
    tree stochastically rounds the row gradients and Hessians to
    `quantized_grad_bits`-bit integers (2 to 8) and builds its split
    histograms by integer accumulation; leaf values are still fitted from the
    full-precision gradients. Single-output estimators and multiclass
    `GBMClassifier` (with `multiclass_strategy="vector_leaves"` the splits are
    scored on the quantized gradients, without the integer kernel). Rejected
    with `leaf_solver="dro"`, `leaf_model="linear"`, `training_mode="morph"`,
    `neutralization="split_penalty"`, and by
    `MultiLabelGBMRanker(multi_label_mode="joint")`. Off (default) is
    byte-identical; `quantized_grad_bits` is ignored while it is off.

## Boosting Mode

- `boosting_mode: str = "standard"`
  - Per-round sample-selection strategy.  Four values are accepted:
    - `"standard"` (default) — uniform row subsampling under
      `row_subsample`.  Byte-identical to v0.7.5.
    - `"goss"` — LightGBM-style **G**radient-based **O**ne-**S**ide
      **S**ampling.  Each round, score rows by `|gradient|`, keep
      the top `goss_top_rate` fraction, uniformly sample
      `goss_other_rate` from the rest, and amplify the sampled-low
      rows' gradient and hessian by `(n - top_n) / other_n` so the
      histogram statistics remain an unbiased estimator of the
      full-data gradient sums.  Convergence is typically faster on
      data with a long-tailed gradient distribution.
    - `"dart"` — **D**ropouts meet **MART**.  Each round, drop a
      random subset of previously-trained trees, fit a new tree on
      the residuals of the dropped-out ensemble, and rescale the
      dropped trees + the new tree so the prediction sum stays
      unbiased.  Reduces over-specialization of late trees; can
      improve generalization on noisy data.
    - `"mvs"` — **M**inimal **V**ariance **S**ampling (CatBoost-style,
      Ibragimov et al., NeurIPS 2019).  Importance-samples rows using
      `row_subsample` and `p_i = min(1, sqrt(g_i^2 + reg) / t)`,
      reweighting selected rows by `1 / p_i` so gradient sums stay
      unbiased.  Requires an effective `row_subsample < 1.0`; under
      `training_policy="manual"` with `row_subsample=1.0` (or on the
      joint trainer with `row_subsample=1.0`), MVS is a no-op and
      emits a `UserWarning`.  In cross-dataset benchmarks, MVS was
      slightly worse than uniform subsampling at `row_subsample=0.8`
      (~1.8% higher RMSE on 22 regression sets, ~1.4% higher log loss
      on 24 classification sets) and roughly flat to slightly better at
      aggressive subsampling (`0.5` and `0.2`).
- `mvs_reg: float | None = None`
  - Non-negative regularization term inside `sqrt(g_i^2 + reg)` when
    `boosting_mode="mvs"`.  `None` uses the CatBoost adaptive default
    (squared mean gradient magnitude per round).
- `goss_top_rate: float = 0.2`
  - Top-by-gradient kept fraction when `boosting_mode="goss"`.  Must
    be in `(0, 1)`.
- `goss_other_rate: float = 0.1`
  - Random-sample fraction from remaining rows when
    `boosting_mode="goss"`.  Must be in `(0, 1)` and
    `goss_top_rate + goss_other_rate <= 1.0`.
- `dart_drop_rate: float = 0.1`
  - Per-tree drop probability per round when `boosting_mode="dart"`.
    Must be in `(0, 1)`.
- `dart_max_drop: int = 5`
  - Cap on the number of trees dropped per round. Must be `>= 1`. The public
    default was selected by the fixed PR #137 calibration matrix. For a
    positive drop rate, expected selected work per round is approximately
    `min(dart_max_drop, max(1, dart_drop_rate * existing_tree_count))`, with
    the forced-one rule applying when sampling selects no tree. Pass
    `dart_max_drop=50` to restore the previous default explicitly.
- `dart_normalize_type: str = "tree"`
  - Rescale policy after the new tree is fit.  `"tree"` mode sets
    new-tree weight to `1/(K+1)` and dropped-tree weights to
    `K/(K+1)`; `"forest"` mode sets both to `1/(K+1)` (more
    aggressive rescale).
- `dart_sample_type: str = "uniform"`
  - Dropout sampling strategy.  `"uniform"` picks each tree
    independently with probability `dart_drop_rate`.  `"weighted"`
    biases dropout probability toward heavier-weight trees.
- `dart_skip_drop: float = 0.5`
  - Probability that a round performs **no** dropout at all, rolled once per
    round independently of the per-tree draws. Matches LightGBM's
    `skip_drop`. Skipping dropout on some rounds lets the ensemble
    consolidate, which is both faster and usually more accurate; `0.0`
    reproduces always-drop behaviour.
  - Measured on California housing (200 rounds, `dart_drop_rate=0.1`,
    `dart_max_drop=5`): `0.0` gave 1.21 s / RMSE 0.6241, while the default
    `0.5` gave 0.77 s / RMSE 0.4815 (LightGBM DART at its own defaults:
    1.18 s / RMSE 0.5238).

GOSS and DART are supported on the binary classifier / regression /
ranking single-output objectives and multiclass classification. For
multiclass DART, the cap applies to the actual class-tree pool: a four-class
round adds four existing trees, not one logical-round unit. See the
[PR #137 calibration report](../benchmarks/dart_policy_calibration_pr137.md)
for the fixed matrix and compatibility evidence; the timing gate is
machine-dependent rather than a universal speed claim.

As of v0.10.0, **DART + `warm_start`** is supported on
`GBMRegressor`, `GBMClassifier` (including multiclass), and `GBMRanker`. The
continuation seeds `dart_state.tree_weights` from the prior model's
per-stump `tree_weight` snapshot and pre-populates the dropout
bookkeeping arrays so new-round dropouts can correctly subtract /
replay prior trees. Historical RNG-driven `dropped_per_round` is
intentionally not persisted; new rounds start fresh dropout
bookkeeping going forward.

```python
base = GBMRegressor(
    n_estimators=10,
    boosting_mode="dart",
    dart_drop_rate=0.1,
    seed=7,
)
base.fit(X, y)

cont = GBMRegressor(
    n_estimators=10,                # 10 additional rounds on top of base
    boosting_mode="dart",
    dart_drop_rate=0.1,
    warm_start=True,
    seed=7,
)
cont.fit(X, y, init_model=base)
```

## Automatic Rounds

With the default `n_estimators="auto"` and `training_policy="auto"`, a fit
chooses its own round count, the way most tuned GBDT models are trained:
many small steps, stopped by validation.

- Without `eval_set`: a seeded 10% of the training rows is held out
  (stratified by class for `GBMClassifier`, whole query groups for
  `GBMRanker`). The model trains on the rest at learning rate `0.05` for up
  to 2,000 rounds and stops after 50 rounds without a 0.1% relative
  improvement in validation loss. It is then refit on every row for the
  chosen count scaled by `1 / (1 - share held out)` (usually `1 / 0.9`),
  because the refit sees more rows per round.
- With `time_index` passed to `fit` (and no `eval_set`): the holdout is the
  newest periods instead of random rows, whole periods at a time, until at
  least 10% of the rows are held out. Rows close in time look alike, so a
  random holdout of time-ordered data rewards rounds that only fit the
  neighbours of the held-out rows, and picks too many. If every row shares one
  period, or a `GBMRanker` query group spans the cut, the fit uses the fixed
  defaults below.
- With `eval_set`: that set drives early stopping directly (same learning
  rate, cap and patience) and there is no refit.
- `early_stopping_rounds` sets the patience in both cases, and an explicit
  `learning_rate` replaces `0.05`.

`auto_rounds_` records what happened: the `mode` (`"holdout"`,
`"eval_set"`, `"explicit"` or `"legacy"`), the learning rate, and for the
holdout the validation rows, chosen round, refit rounds, the holdout fit's
seconds and `holdout_split` (`"random"` or `"latest_periods"`). `learning_rate_` is the rate actually used.

A fit uses the old fixed defaults, 100 rounds at learning rate `0.1`
(`mode="legacy"`), with `training_policy="manual"`, when continuing training
(`warm_start` or `init_model`; the continuation reuses the earlier fit's
learning rate), with `boosting_mode="dart"`, `training_mode="morph"`,
`lr_schedule="warmup_cosine"` or a custom objective, and, when no `eval_set`
is given, with factor neutralization, time-aware categorical encoding
(`categorical_time_aware=True`), or fewer than 50 rows. Pass `n_estimators=100, learning_rate=0.1`
to reproduce the old defaults exactly.

On the default-quality suite this lowers AlloyGBM's geometric-mean test loss
by about 9% versus the old defaults, at roughly 7 to 10 times the fit time on
those small datasets; see `docs/benchmarks/auto_rounds_v1.md`.
`MultiLabelGBMRanker` keeps the fixed defaults in both modes.

## Stopping And Training Policy

- `early_stopping_rounds: int | None = None`
  - Stops training early when validation metric progress stalls.
- `min_validation_improvement: float = 0.0`
  - Minimum validation improvement treated as meaningful.
- `training_policy: str = "auto"`
  - `auto` applies dataset-aware training heuristics.
  - `manual` preserves the requested controls more directly.

`training_policy="auto"` is the recommended default unless you are doing a
tight parameter ablation and want fewer adaptive adjustments.

What `auto` does depends on the objective, never on the units of the target
(rescaling `y` by 1000 gives the same trees, scaled):

- Binary classification: leaf `lambda_l2 = 3.0` (CatBoost's default) with a
  small `min_child_hessian = 0.1` (tapered linearly below 64 rows), row
  subsample 0.8 at every size, and two extra Newton steps on each leaf after
  a tree is built (CatBoost's `leaf_estimation_iterations`). The L2 keeps a
  leaf that holds only one class bounded without capping how confident the
  model can get. The extra Newton steps are skipped with `lambda_l1`, DRO
  leaves, MorphBoost, PL leaves and monotone constraints. See
  `docs/benchmarks/binary_small_data_v1.md`.
- Multiclass classification: leaf `lambda_l2 = 1.0`.
- Regression: no extra leaf regularization, except `lambda_l2 = 2.0` on
  small, wide data (under 1,024 rows, at least 8 features, fewer than 64 rows
  per feature).
- Ranking: no extra leaf regularization.
- All objectives: no implicit `min_split_gain` floor. Gain is measured in the
  target's squared units, so a fixed floor would change the model when the
  target is rescaled.

Setting any of `lambda_l1`, `lambda_l2` or `min_child_hessian` to a nonzero
value turns the auto leaf regularization off and uses your values as given.
Passing `0.0` is the same as leaving the default, so to train with no leaf
regularization at all use `training_policy="manual"`, which applies none of
the above.

After fitting, `resolved_training_policy_` reports the requested policy mode,
requested and effective round counts, effective leaf/split thresholds,
effective row/column sampling, and the effective leaf L2 (`effective_split_l2`,
with `auto_split_l2_applied` saying whether auto chose it), and the split-score
noise strength the fit used (`split_noise_strength`, `0.0` when off). It is a diagnostic
dictionary, not a constructor parameter or model-artifact field. It can be
`None` only for an older or mocked native summary, older saved wrapper
metadata, or an unfitted or reset estimator.

With an integer `n_estimators`, early stopping is explicit-only: if
`early_stopping_rounds` is set, you must call
`fit(..., eval_set=(X_valid, y_valid))`. With `n_estimators="auto"` it sets the
patience of the automatic holdout instead, and it is ignored when the fit falls
back to the fixed 100 rounds without an `eval_set`.

## Leaf And Split Controls

- `min_data_in_leaf: int = 1`
  - Minimum number of training rows allowed in a leaf. When
    `training_policy="auto"`, the engine may increase this value based on
    dataset size, but will never reduce it below the value you set.
- `lambda_l1: float = 0.0`
  - L1 regularization applied during split scoring.
- `lambda_l2: float = 0.0`
  - L2 regularization applied during split scoring.
- `min_child_hessian: float = 0.0`
  - Minimum child Hessian required for a split candidate.
- `min_split_gain: float = 0.0`
  - Minimum gain required for a split to be made. Used as given under both
    policies; `auto` adds no floor of its own.

## Tree Growth Strategy

- `tree_growth: str = "level"`
  - `level` grows trees level-by-level (depth-first). This is the default.
  - `leaf` grows trees leaf-by-leaf (best-first), selecting the leaf with the
    highest split gain at each step. This is similar to LightGBM's growth
    strategy and is often more efficient for the same leaf budget.
- `max_leaves: int | None = None`
  - Maximum number of leaves when using `tree_growth="leaf"`. If not set,
    defaults to `2^max_depth`.

## Constraints

- `monotone_constraints: list[int] | dict[int, int] | None = None`
  - Constrains features to be monotonically increasing (+1), decreasing (-1),
    or unconstrained (0). Pass a list with one entry per feature, or a dict
    mapping feature indices to constraints.

  With an active constraint, scalar-tree predictions are non-decreasing (`+1`)
  or non-increasing (`-1`) when only that constrained feature changes between
  finite numeric values. The bound applies to the final scalar prediction, not
  to an ordering involving a missing value: missing values follow a learned
  branch and are not part of numeric ordering. For binary classification,
  `predict_proba(...)[:, 1]` has the same order because sigmoid is
  order-preserving.

  The tree builders propagate finite lower/upper output bounds from the root.
  Basic split scoring still uses the unbounded gain; after a split is accepted,
  its scalar child outputs are projected into the inherited intervals. Both
  level-wise and leaf-wise growth use this rule. Standard and GOSS scalar
  ensembles are covered. Active constraints reject `boosting_mode="dart"`,
  `leaf_model="linear"`, multiclass softmax, and native categorical splits on
  the same constrained feature. DART predictor weights can change exact f32
  ordering after tree projection, so neither transient dropout predictions nor
  final weighted DART predictions are covered or claimed monotone. Empty or
  all-zero constraints keep ordinary DART behavior unchanged. A constrained
  warm start also rejects a retained model with non-unit DART weights, even
  when the resumed fit selects standard boosting.
- `feature_weights: list[float] | dict[int, float] | None = None`
  - Per-feature importance weights that influence split selection. Higher
  weights make a feature more likely to be chosen as a split candidate.
- `interaction_constraints: list[list[int]] | None = None`
  - LightGBM-compatible interaction constraints. Each inner list is a group
    of feature indices; any root-to-leaf path is restricted to splits on
    features from a single still-active group. Up to 64 groups per fit;
    enforced through both the level-wise and leaf-wise tree builders.
    Features that appear in no group are allowed everywhere.

## Reproducibility

- `seed: int = 0`
  - Random seed for training-time sampling.
- `deterministic: bool = True`
  - Keeps training deterministic when possible.
- `n_jobs: int | None = None`
  - Controls native fit-time parallelism. `None` and `-1` use the available
    logical CPUs; a positive integer uses exactly that many workers. `0` and
    values below `-1` are invalid.

Each fit creates a private Rayon thread pool. The setting covers native input
quantization and training, including eligible parallel multiclass class-tree
builds, without changing Rayon's process-global pool. Prediction and SHAP are
not controlled by `n_jobs`. When fitting multiple estimators concurrently,
budget each estimator's `n_jobs` separately to avoid oversubscribing the
machine.

## Continuous Feature Handling

- `continuous_binning_strategy: str = "quantile"`
  - One of `linear`, `rank`, or `quantile`.
- `continuous_binning_max_bins: int = 256`
  - Upper bound on bins used for continuous quantization. Supports up to 65,535
    bins. Higher bin counts may improve accuracy on high-cardinality features
    at the cost of additional memory.
- `quantile_sketch_max_rows: int | None = None`
  - Optional positive row cap for quantile-cut construction. When a fit has
    more rows than the cap, AlloyGBM derives cuts from a deterministic,
    evenly distributed row sample. `None` preserves exact full-column sorting.
- `tail_bin_fraction: float = 0.0`
  - Fraction (in `[0.0, 0.5]`) of the **data-bin budget** reserved for the
    extreme lower and upper 2% tails under `continuous_binning_strategy="quantile"`.
    Note that the tail mass itself is fixed at 2% of total weight per side —
    `tail_bin_fraction` controls how many bins those extreme 2% tails receive
    (split evenly across both sides, reclaiming unused bulk budget on heavily
    spiked features), not what fraction of rows counts as tail. Total bins
    remain `<= continuous_binning_max_bins` (8-bit `u8` storage is preserved
    at `256`). Default `0.0` keeps standard greedy borders. Moving bins to the
    tails reduces resolution in the bulk and can hurt RMSE when signal lives
    mostly in the middle of the distribution (see
    `docs/benchmarks/tail_bin_fraction_v1.md`).
- `feature_bundling: str = "off"`
  - `"exact"` enables deterministic, zero-conflict bundling of sparse numeric
    features during training. `"off"` preserves the standard matrix layout.

The default `quantile` strategy is more robust on skewed continuous feature
distributions. It chooses bin borders greedily, in the style of LightGBM: a
feature with no more distinct values than data bins gets one bin per value; a
value holding at least an equal share of the rows gets a bin of its own, and
the rest of the budget is spread evenly over the remaining rows. Each border
sits halfway between two neighbouring training values, so an unseen value
lands in the nearer bin. Models fitted before this change keep their stored
borders and predict exactly as before. Use `linear` when you want equal-width bins for compatibility
experiments. After fitting, `feature_quantile_cut_methods_` reports `"exact"`
or `"sketch"` for each feature; persisted models retain the selected cuts and
methods.

### Exact feature bundling

`feature_bundling="exact"` groups mutually exclusive sparse numeric columns
(contiguous one-hot blocks and the like) into shared storage columns.
Bundling is training-only: trees, feature names, importances, SHAP arrays, and
persisted artifacts continue to use the original feature indices, and a
bundled fit produces a **byte-identical artifact** to the same fit with
bundling off. `feature_bundling_diagnostics_` reports whether bundling
activated and gives the original/effective feature counts, bundle counts,
skipped features, and observed conflicts.

**Needs zeros in bin 0.** Bundle discovery treats *bin 0* as a feature's
"empty" value. Linear binning and the default `"quantile"` strategy's greedy
borders both map a raw `0.0` to bin 0 when the column has no negative values,
which covers one-hot and count columns. Under `"rank"`, or for a column with
negative values, the zeros can land in a higher bin, so every candidate is
skipped and training runs unbundled — AlloyGBM emits a `UserWarning` naming
this cause rather than failing silently.

**Not currently a speed knob.** Bundling reduces storage and histogram memory
traffic, but per-original-feature histograms are still materialized and
scanned, so fit time is typically unchanged. The usual EFB speedup needs a
bundle-aware split scanner, which would also forfeit the byte-identical
artifact guarantee above.

The first implementation is intentionally conservative. It skips categorical,
monotone-constrained, interaction-constrained, missing-valued,
greater-than-quarter-occupied, and all-zero columns. It also refuses
non-canonical conflict patterns and falls back for validation conflicts.
`MultiLabelGBMRanker(multi_label_mode="independent")` supports exact bundling;
joint mode does not. The default remains `"off"` because discovery has a
small cost when input is not bundleable.

## Categorical Support

- `categorical_feature_index: int | None = None`
  - Single categorical feature column (legacy interface, still supported).
- `categorical_feature_indices: list[int] | None = None`
  - Multiple categorical feature columns. Each listed column is treated as
    categorical during training.
- `categorical_smoothing: float = 20.0`
  - Smoothing strength for categorical target encoding.
- `categorical_min_samples_leaf: int = 1`
  - Minimum support for categorical leaf statistics.
- `categorical_time_aware: bool = False`
  - Enables time-aware categorical behavior when `time_index` is provided.
- `categorical_encoding_folds: int = 5`
  - Out-of-fold folds for categorical target encoding. Each training row is
    encoded from the other folds, so its own label never reaches its encoded
    value; prediction and `eval_set` rows use statistics from every training
    row. `0` restores the in-sample encoding of earlier releases. Ignored when
    `categorical_time_aware=True`, which already encodes from earlier periods
    only. For multiclass `GBMClassifier` fits, each target-encoded column
    becomes one column per class (the smoothed rate of that class within the
    category) instead of a single column of mean class indices; SHAP values
    and `feature_importances` fold those columns back into the original one.
- `max_cat_threshold: int = 0`
  - Maximum number of categories for native categorical splits. When a
    categorical feature has at most this many unique values, AlloyGBM uses the
    Fisher-sort algorithm to find the optimal binary partition in O(K log K)
    time and encodes it as a compact bitset for O(1) prediction. Features
    exceeding this threshold fall back to target encoding. Default 0 disables
    native categorical splits entirely (all categoricals use target encoding).

When both `categorical_feature_index` and `categorical_feature_indices` are
provided, they are merged.

Target-encoded columns are stored as bins ordered by each category's encoded
value, and the model keeps the category→bin mapping for prediction. At
`predict()`, DataFrame columns of category, object or string dtype are looked
up by value. Numeric columns (including NumPy input) are also looked up by
value when the training categories are numbers, so `2.0` matches the category
`"2"`. When the training categories are not numbers, numeric value `k` is the
`k`-th training category in sorted string order, the native categorical
convention. NaN gets the missing-category bin when training saw missing
values. Unseen categories, and NaN when training had no missing values, get
the bin of the global target mean.

## Era Splitting

Opt-in split scoring across discrete eras (time periods or regimes) to prefer
features whose effect stays consistent across eras rather than spiking in a
single era.

- `era_split_mode: str = "none"`
  - `"none"` (default): standard pooled split scoring. Byte-identical to
    prior releases.
  - `"mean"`: averages normalized per-era gains. Note: in regime-shift
    benchmarks, `"mean"` hurt unseen-era RMSE relative to `"none"` (`1.108x`
    RMSE), so prefer `"directional"` or `"directional_gain"`.
  - `"boltzmann"`: Boltzmann-weighted aggregation of per-era normalized gains
    using `era_split_beta`.
  - `"directional"`: scores splits by cross-era directional agreement
    (recommended for regime-shift panels; improved unseen-era RMSE to
    `0.932x` `"none"` with auto policy and `0.908x` with manual policy on
    4/4 seeds, while staying neutral on no-shift panels).
  - `"directional_gain"`: combines directional agreement (raised to
    `era_split_directional_power`) with pooled gain.
- `era_split_buckets: int = 64`
  - Maximum number of era buckets (`1` to `256`). When there are more distinct
    eras than buckets, consecutive eras are grouped chronologically into
    buckets for histogram accumulation.
- `era_split_min_eras: int = 2`
  - Minimum number of active eras (eras with rows on both sides of the split)
    required for era-based scoring at a split.
- `era_split_beta: float = 0.0`
  - Inverse temperature for `era_split_mode="boltzmann"`. At the default
    `0.0` every era gets the same weight, so `"boltzmann"` scores splits
    exactly like `"mean"`; set it explicitly to change that. Negative
    values (for example `-2.0`) down-weight eras where a split gains the
    most, emphasizing worst-case/consistent eras; positive values do the
    opposite.
- `era_split_directional_power: float = 1.0`
  - Exponent applied to directional agreement in
    `era_split_mode="directional_gain"`.
- `eras` (`fit(..., eras=...)`)
  - Optional 1D array of era labels aligned with training rows. Falls back to
    `time_index` when omitted.

Notes and trade-offs:
- **Speed:** fitting is typically 3–9× slower than `era_split_mode="none"`
  because each node rebuilds per-era histograms from its rows without the
  parent-minus-child subtraction trick.
- **Active-era denominator:** directional agreement is computed over active
  eras only (eras with rows on both sides of the split), matching Falcata's
  `TrainEraSplit`. Deep nodes that span only 2–3 eras can therefore achieve
  agreement `1.0` more easily than shallow nodes spanning all eras.
- **Artifacts:** zero binary artifact format changes; saved models use the
  standard v1 format.

## DRO Leaf Solver

- `leaf_solver: str = "standard"`
  - `"standard"` (default): the usual scalar Newton leaf update.
  - `"dro"`: a fast robust scalar update that penalizes weak leaf signal by
    within-leaf gradient dispersion before solving the leaf value.
- `dro_radius: float = 0.05`
  - Non-negative per-standard-error multiplier. For a leaf with `n` rows and
    within-leaf gradient standard deviation `sigma(g)`, the solver adds
    `dro_radius * sqrt(n) * sigma(g)` to the soft-threshold on the gradient
    sum (equivalently `dro_radius * sigma(g) / sqrt(n)` on the gradient mean).
    `0.0` preserves standard-leaf predictions while recording DRO metadata.
- `dro_metric: str = "wasserstein"`
  - Accepted value for v0.7.4. It denotes the Wasserstein-inspired
    closed-form robust counterpart over leaf gradient uncertainty.

The v0.7.4 DRO solver is intentionally conservative: it is not a full
Wasserstein optimizer over raw feature/target distributions and does not claim
guaranteed live-market stability. It modifies split gain and final scalar leaf
values consistently using the same robust effective gradient. Inference speed is
unchanged because leaf values are baked into the artifact.

For active numeric DRO on scalar models, split selection is exhaustive and uses a
safe four-lane SIMD scanner for the f64 variance/radius calculation. It evaluates
all valid thresholds and both missing-value directions; no top-k or approximate
selection is used. Native categorical, factor-penalized, and Morph+DRO scans keep
their scalar routing. This is a training-cost optimization only and does not
claim improved predictive quality.

`dro_radius` is dimensionless relative to the within-leaf gradient dispersion,
but its practical effect remains objective- and target-scale dependent and it
adds directly to `lambda_l1` in the same threshold. Treat `0.05` as a baseline,
not a portable default: tune it on a validation split that reflects the expected
label noise. The deterministic [DRO robustness benchmark](../benchmarks/dro_robustness_v1.md)
records clean-holdout results for the default radius.

`leaf_solver="dro"` works on `GBMRegressor`, `GBMClassifier`, and `GBMRanker`,
and composes with `training_mode="morph"`. It requires
`leaf_model="constant"` in v0.7.4; `leaf_model="linear"` continues to use the PL
leaf solver.

`MultiLabelGBMRanker(multi_label_mode="joint")` accepts the same DRO parameters,
but applies them only when final per-output leaf values are computed. Its shared
histogram does not retain the gradient-square statistics needed for robust split
gain, so joint split selection remains standard.

## Factor-Neutral Boosting

- `neutralization: str = "none"`
  - One of `"none"`, `"pre_target"`, `"per_round_gradient"`, or
    `"split_penalty"`.
- `factor_neutralization_lambda: float = 1e-6`
  - Finite, non-negative ridge term added to `F^T W F`.
- `factor_penalty: float = 0.0`
  - Finite, non-negative split exposure penalty scale. Only active for
    `neutralization="split_penalty"`.
- `factor_exposure_transform: str = "none"`
  - One of `"none"`, `"center"`, or `"standardize"`. Applies column-wise
    preprocessing to fit-time `factor_exposures` before the projector and
    split-penalty calculations. When `neutralization="split_penalty"` and
    `factor_penalty > 0`, the default effective transform is `"standardize"`
    because the penalty scale depends on exposure units. Other neutralization
    modes still default to no transform.

Pass factors as fit-time data:

```python
model = GBMRegressor(neutralization="per_round_gradient", seed=7)
model.fit(X_train, y_train, factor_exposures=F_train)
```

`factor_exposures` must be dense, row-major, finite, and shaped
`(n_rows, n_factors)`. It is not stored as an estimator constructor parameter,
so sklearn cloning remains clean and large matrices are not embedded in
estimator params.
When `factor_exposure_transform="center"`, each factor column is mean-centered.
When `"standardize"`, each column is centered and divided by its population
standard deviation; near-constant columns use a safe scale of `1.0`.
When active `split_penalty` uses the default constructor value (`"none"`), the
fitted diagnostics report `transform="standardize"` to reflect the effective
preprocessing actually applied.
The fitted estimator records the training-column `means` and `stds` in
`factor_exposure_diagnostics_`. After fitting, the same diagnostics dict also
reports post-fit prediction exposure against the transformed fit-time factors:
`prediction_exposure_dot` (`F^T y_hat`, per factor), `prediction_exposure_abs`,
and `prediction_exposure_l2`.

Mode semantics:

`neutralization="none"` preserves current behavior and ignores
`factor_exposures` unless a non-`None` matrix is provided with an inactive mode,
in which case Python raises a clear validation error to prevent silent user
mistakes.

`neutralization="pre_target"` residualizes the regression target once before
training:

```text
y_perp = y - F (F^T W F + lambda I)^-1 F^T W y
```

This mode is supported for `GBMRegressor` only. It is rejected for
classification and ranking because target residualization is not well-defined
for class labels or ranking relevance. `eval_set` is also rejected for
`pre_target` in this release because the public API does not yet accept
validation-set factor exposures to residualize validation targets consistently.

`neutralization="per_round_gradient"` projects objective gradients before each
boosting round:

```text
g_perp = g - F (F^T W F + lambda I)^-1 F^T W g
```

Hessians are unchanged. For squared error, where the Hessian is constant, this
is an exact gradient-space residualization. For binary, GLM, ranking, and other
non-constant-Hessian objectives, the Newton numerator is projected while the
denominator remains the objective Hessian, so leaf values are not simply the
projection of an unneutralized model's leaf values. This mode is supported for
regression, binary classification, multiclass, and ranking. For multiclass,
each class-gradient column is projected independently against the same factor
projector.

`neutralization="split_penalty"` includes per-round gradient projection and
subtracts a factor-load penalty from split gain:

```text
penalty = factor_penalty * || F_L^T update_L + F_R^T update_R ||^2 / max(row_count, 1)
gain_final = gain_after_existing_modes - penalty
```

For scalar leaves, `update_L` and `update_R` are the candidate scalar leaf
values before any final MorphBoost depth/iteration leaf scaling. For DRO
leaves, the scalar values use the DRO effective gradients. For MorphBoost, the
order is: project gradients, compute standard/DRO gradient gain, blend
MorphBoost information score, subtract factor penalty, then apply MorphBoost
leaf scaling when storing leaves. `split_penalty` performs additional
factor-exposure work during split search and should be treated as the slowest
neutralization mode until production-scale benchmarks justify stronger claims.

`neutralization="exposure_penalty"` adds a spectral-normalized,
learning-rate-damped exposure penalty that penalizes the correlation of the
running ensemble predictions with risk factors using `factor_penalty` as λ:

- When `factor_exposures` is provided, it penalizes exposure to those columns.
  When omitted (feature-only mode), it penalizes exposure to numeric input
  features while automatically skipping native and target-encoded categorical
  columns.
- `neutralization_per_era: bool = False` computes and applies the exposure
  penalty independently per era using `time_index` (useful when factor loadings
  rotate or flip sign across eras).
- **When to use it:** when fixed global `factor_exposures` are given,
  `per_round_gradient` generally achieves stronger neutralization and higher
  alpha correlation than `exposure_penalty` across λ values. Prefer
  `exposure_penalty` when you need per-era neutralization
  (`neutralization_per_era=True`) or want to neutralize against the model's own
  features without supplying a separate exposure matrix.
- **Known limitations:**
  - Empirical quantile leaf refinement (`objective="quantile"`) is skipped
    whenever `exposure_penalty` is active, which can shift quantile coverage
    even at small λ (e.g., `0.902 → 0.936` at the 0.9 quantile with λ = 0.1).
- **Saved models:** the artifact records the `exposure_penalty` settings
  (λ, `neutralization_per_era`, and whether it neutralized against the
  training features) in its own `ExposurePenaltyMetadata` section (kind 15),
  so they survive `save_model` / `load_model`, pickling and raw
  `artifact_bytes`. Earlier 1.x readers skip that section and still load and
  predict with the model. Prediction never reads it.

Compatibility:

| Feature | pre_target | per_round_gradient | split_penalty |
| --- | --- | --- | --- |
| `GBMRegressor` | supported | supported | supported |
| `GBMClassifier` | rejected | supported | supported |
| `GBMRanker` | rejected | supported | supported |
| `training_mode="morph"` | supported | supported | supported |
| `leaf_solver="dro"` | supported | supported | supported |
| `leaf_model="linear"` | supported | supported | rejected |
| warm start | supported | supported | supported |

This is a training-time regularization tool. It does not guarantee
prediction-time zero exposure unless predictions are neutralized against
evaluation-time factors outside the model.

Exposure matrices are not persisted in the estimator or artifact. As of
v0.7.1, neutralized warm-start and `init_model` continuation are supported
across all three modes: the caller must supply the same `factor_exposures`
matrix used for the initial fit, and `neutralization`,
`factor_neutralization_lambda`, and (for `split_penalty`) `factor_penalty`
must match the persisted contract. Mismatches raise a clear "does not
match" error. `pre_target` neutralization is idempotent under repeated
residualization against the same exposures, so warm-start continuation
residualizes the original targets again on the resumed fit and trains on
the same target stream as a fresh `N + M`-round fit.

## Piecewise-Linear Leaves

- `leaf_model: str = "constant"`
  - `"constant"` (default): standard scalar leaf value — identical to all prior
    AlloyGBM behaviour.
  - `"linear"`: each leaf stores a small linear model
    `f_s(x) = b_s + Σ α_j z_j`, where `z_j` is the training-time standardized
    value of a split-path regressor feature. Each leaf uses the distinct
    numeric features encountered on that leaf's root-to-leaf split path, capped
    at `MAX_PL_REGRESSORS = 8`. The cap is internal and not user-tunable.
    Optimal weights are solved in closed form:
    `α* = -(ZᵀHZ + λI)⁻¹ Zᵀg`, regularised by the same `lambda_l2` you pass to
    the estimator.

- `pl_split_candidates: int = 0`
  - `0` (default) preserves the standard split-selection path and current model
    artifacts.
  - A positive value enables experimental PL-aware split selection: standard
    gain shortlists at most that many eligible numeric features, then every
    threshold and missing direction for those features is rescored with the PL
    criterion. Values above the eligible feature count are clipped.

  The implementation reuses one feature-histogram scratch allocation per worker,
  so storage is bounded independently of the candidate count. Positive values
  are slower than `0` and can improve or regress held-out quality depending on
  the dataset; tune them as an explicit training-time tradeoff. MorphBoost and
  native-categorical winners retain their existing split behavior. The setting
  does not change prediction cost or the artifact format. The full five-seed
  matrix is in [the PR #136 report](../benchmarks/pl_topk_pr136.md).

  **When to use `"linear"`**: datasets where the residual signal within each tree
  node is approximately linear in the input features (e.g. smooth tabular
  regression, classification with well-separated linear decision boundaries).
  Benchmarks show ~10× faster convergence on linearly-structured data, +3.5%
  RMSE on California Housing, and +1.75pp accuracy on Breast Cancer, at a 2–8×
  training time overhead.

  **Recommended `lambda_l2`**: internal standardization makes the ridge penalty
  much less sensitive to raw feature units, but `leaf_model="linear"` still
  solves small per-leaf linear systems. Use at least `lambda_l2=0.01` for noisy
  or high-round-count fits, and increase it when the linear leaves visibly
  overfit.

  **Multi-class softmax**: when `GBMClassifier` is fit with K > 2 classes, each
  per-class tree sequence independently uses linear leaves.

  **Limitations**:

  - Training time scales with the number of regressors per node (≤ 8×8
    Cholesky solve).
  - Native-bitset categorical features that use Fisher-sort splits
    (`max_cat_threshold > 0`) fall back to constant leaves for that split node;
    descendant leaves below such a split can still use linear leaves, but only
    on eligible numeric split-path regressors. The categorical split feature is
    excluded from the PL regressor path.
  - NaN regressor values contribute the standardized mean-imputed value
    (`z_j = 0`) to the linear term. Split routing still uses AlloyGBM's native
    missing-value direction.
  - SHAP (`shap_values`, `feature_importances`) supports
    `leaf_model="linear"` with strict additivity as of v0.7.4: the
    path-attributed leaf "constant part" plus per-visited-node row
    deviations against persisted global feature means reconstruct
    `predict(x)` within `atol + rtol·|predict(x)|` on the default
    predictor-aligned binning path. See
    [explanations.md](explanations.md) for the full decomposition and
    [../limitations.md](../limitations.md) for the legacy-non-binning
    exemption.

## MorphBoost (Adaptive Split Criterion)

`GBMRegressor` supports an opt-in MorphBoost training mode that augments the
standard gradient gain with an information-theoretic term, EMA-driven gain
shaping, and depth/iteration leaf shrinkage. See
[MorphBoost](morphboost.md) for the full parameter reference and the
[paper](https://arxiv.org/pdf/2511.13234) for the formulation.

- `training_mode: str = "auto"`
  - `auto` (default): standard training with dataset-aware policy heuristics.
  - `manual`: standard training, applies user-supplied controls verbatim.
  - `morph`: enable MorphBoost.
- `morph_rate: float = 0.1`
  - Per-iteration leaf shrinkage rate when `training_mode="morph"`.
- `evolution_pressure: float = 0.2`
  - Strength of EMA-driven gain shaping when `training_mode="morph"`.
- `morph_warmup_iters: int = 5`
  - Initial rounds for which the morph blend collapses to the pure
    gradient gain.
- `info_score_weight: float = 0.1`
  - Mixing weight for the information-theoretic term post-warmup. Set to
    `0.0` to disable the info-theoretic term entirely.
- `depth_penalty_base: float = 0.9`
  - Base of the leaf depth penalty applied as
    `depth_penalty_base ** (child_depth / 3.0)`.
- `balance_penalty: bool = True`
  - Penalize highly imbalanced splits.
- `lr_schedule: str = "constant"`
  - Per-iteration learning-rate schedule. One of `constant` or
    `warmup_cosine`. Independent of `training_mode` — usable on its own.
- `lr_warmup_frac: float = 0.1`
  - Fraction of `n_estimators` spent in the linear-warmup phase when
    `lr_schedule="warmup_cosine"`. Range `[0.0, 1.0]`.

## Warm-Starting

- `warm_start: bool = False`
  - When `True`, calling `fit()` continues training from the previously fitted
    model instead of starting from scratch. This enables incremental training.

## Diagnostics

- `store_node_stats: bool = False`
  - Stores optional node-level training statistics in the model artifact for
    later analysis.

## Main Methods

- `fit(X, y, *, sample_weight=None, eval_set=None, eval_sample_weight=None, group=None, eval_group=None, eval_time_index=None, categorical_feature_values=None, time_index=None, factor_exposures=None)`
- `predict(X)` -- returns a one-dimensional `np.ndarray` of numeric predictions
- `shap_values(X, *, include_expected_value=False)`
- `feature_importances(X, *, method="shap")`
- `predict_from_artifact(artifact_bytes, X)` -- compatibility helper returning `list[float]`
- `save_model(path)`
- `load_model(path)` (classmethod)
- `artifact_bytes` -- property returning the raw artifact bytes
- `score(X, y)` -- returns R-squared (sklearn `RegressorMixin` convention)
- `apply(X)` -- returns an `(n_samples, n_trees)` int32 array with the leaf each row reaches in each tree (single-output models; see [Prediction intervals](#prediction-intervals))

Important `fit(...)` rules:

- If `early_stopping_rounds` is set, `eval_set` is required, unless
  `n_estimators="auto"` holds out its own validation rows.
- If `eval_time_index` is passed, `eval_set` is required.
- If `categorical_time_aware=True`, training requires `time_index`, and
  validation also requires `eval_time_index` when `eval_set` is used.
- `sample_weight` applies per-sample weights to the training loss.
  Zero-weight rows are equivalent to omitting those rows; an all-zero vector is
  rejected.

## Post-Fit Attributes

Learned attributes do not exist before a successful fit or model load. After
fitting, `GBMRegressor` exposes:

- `n_features_in_`
  - Number of input features seen during fit.
- `feature_names_in_`
  - String feature names, only when the fit input supplies all-string names.

- `best_iteration_`
  - Best 0-based validation round, or `None` if no validation run happened.
- `best_score_`
  - Best validation metric, or `None` if no validation run happened.
- `n_estimators_`
  - Number of boosting rounds actually kept in the fitted model.
- `evals_result_`
  - Training summary shaped like `{"train": {"rmse": [...]}, "validation": {"rmse": [...]}}`.
- `fit_timing_`
  - Stage timing dictionary with:
    - `input_adaptation_seconds`
    - `native_bridge_prepare_seconds`
    - `native_train_seconds`
    - `total_fit_seconds`
- `feature_names_`
  - Feature names captured from the training data (when available), or
    auto-generated as `f0`, `f1`, etc.
- `diagnostics_per_round_`
  - List of per-round dicts containing `gradient_l2_norm`,
    `gradient_variance`, `hessian_l2_norm`, sampling counts
    (`n_active_rows`, `n_active_features`), and (when factor neutralization
    is active) `neutralization_effectiveness` in `[0, 1]`.
- `factor_exposure_diagnostics_`
  - `None` unless neutralization is active. Otherwise a dict with the selected
    `transform` plus per-factor training `means` and `stds` used by
    `factor_exposure_transform`. After fit it also includes
    `prediction_exposure_dot`, `prediction_exposure_abs`, and
    `prediction_exposure_l2`, computed from transformed fit-time exposures and
    fitted training predictions. Joint multi-label models report the dot/abs
    entries as factor-by-label matrices.
- `stop_reason_` / `rounds_completed_`
  - Engine's early-stop reason and actual committed round count.

## Regression objectives (v0.11.1+)

`GBMRegressor` accepts the following values for the `objective` kwarg:

- `"squared_error"` (default) — standard least-squares regression.
- `"poisson"` — log-link Poisson regression for count targets. Targets
  must be `>= 0`. `predict()` returns `exp(raw)` (the conditional mean).
  Newton gradients/hessians; weighted-mean-in-log-space initial prediction.
- `"gamma"` — log-link Gamma regression for strictly-positive continuous
  targets. Targets must be `> 0`. `predict()` returns `exp(raw)`.
- `"tweedie"` — log-link compound Poisson-gamma regression for
  `1 < variance_power < 2`. Useful for insurance/claims data with a mass
  at zero and a positive tail. Set `tweedie_variance_power=1.5` (or
  another value in `(1, 2)`). Targets must be `>= 0`. `predict()`
  returns `exp(raw)`. Uses LightGBM/XGBoost's simplified Newton hessian
  (drops the negative second-derivative term that breaks histogram aggregation).
- `"quantile"` — pinball loss regression with parameter `quantile_alpha`.
  Uses a proxy Hessian `h_i = w_i` (sample weight) during split-finding,
  and performs an empirical quantile leaf refinement step at the end of
  each round acting on the full dataset.
- Custom callable — any user-supplied `(predictions, targets) →
  (gradients, hessians)` function.

`tweedie_variance_power: float = 1.5` — only used when
`objective="tweedie"`. Must satisfy `1 < p < 2`. For `p = 1` use
`objective="poisson"`; for `p = 2` use `objective="gamma"`.

`quantile_alpha: float = 0.5` — quantile to estimate when `objective="quantile"`.
Must be in `(0, 1)`.

Target-domain pre-validation runs before training starts, raising
`ValueError` with `min(y)` in the message when targets violate the
objective's domain (negative y for Poisson/Tweedie, non-positive y for
Gamma).

The three GLM objectives compose with `boosting_mode="dart"`,
`boosting_mode="goss"`, warm-start, `tree_growth="leaf"`,
`neutralization="per_round_gradient"` and
`neutralization="split_penalty"`, and `training_mode="morph"`.
`neutralization="pre_target"` remains squared-error-only (the
residualize-target == residualize-gradient identity doesn't hold under
log-link).

The `"quantile"` objective is supported in combination with DART, MorphBoost, and piecewise-linear leaves (`leaf_model="linear"`). It is explicitly rejected when combined with classification, ranking, or joint multi-output training.

Three deviance metrics are exported from `alloygbm.evaluation`:

```python
from alloygbm.evaluation import (
    poisson_deviance, gamma_deviance, tweedie_deviance
)
```

## Prediction intervals

`alloygbm.conformal` wraps a fitted regressor and turns its point predictions
into intervals with a finite-sample coverage guarantee. Fit the model on one
part of the training data, calibrate on rows the model never saw, then ask for
intervals:

```python
from alloygbm import GBMRegressor
from alloygbm.conformal import LoBoost

model = GBMRegressor().fit(X_fit, y_fit)
intervals = LoBoost(model).calibrate(X_cal, y_cal, alpha=0.1)
lower, upper = intervals.predict_interval(X_test)        # ~90% coverage
lower, upper = intervals.predict_interval(X_test, alpha=0.2)  # re-use for 80%
```

- `SplitConformal(model)` -- classic split conformal: one quantile of
  `|y - predict(X)|` over the calibration rows, so every interval has the same
  width.
- `LoBoost(model, n_part=50, p_min=0.005)` -- local conformal intervals from
  the model's own trees (Santos et al., arXiv 2602.22432). Calibration rows are
  grouped by the leaves they share, one tree at a time, while a group keeps at
  least `max(n_part, ceil(p_min * n_cal))` rows; smaller groups are merged into
  the group with the closest leaf path. Each group gets its own residual
  quantile, so the width adapts to the region a row falls in. A row that
  reaches a leaf no calibration row reached gets the quantile of the deepest
  group it matched. With fewer than about `2 * n_part` calibration rows
  there is one group and LoBoost is plain split conformal.

Both work with `GBMRegressor` and `GBMRanker` (any single-output regression
objective), pickle with the model they wrap, and do not change training or
the model artifact. Coverage is marginal: about `1 - alpha` of new rows from
the same distribution are covered. Neither wraps a classifier.

`model.apply(X)` exposes the leaf indices LoBoost uses. Leaves are numbered
`0..n_leaves - 1` within each tree, like LightGBM's `pred_leaf`; it is
available on `GBMRegressor`, `GBMRanker` and binary `GBMClassifier`, not on
multiclass models yet.

## SHAP interaction values (v0.11.0+)

`GBMRegressor.shap_interaction_values(X)` returns pairwise SHAP
attributions as an `(n_rows, n_features, n_features)` tensor.
Implements Lundberg et al. (2020) "From local explanations to global
understanding with explainable AI for trees" Algorithm 2 in polynomial
time `O(T · L · D² · M)` where `M` is the feature count.

Invariants (within `atol = 1e-5 + rtol = 1e-4 · |predict(x)|`):

- **Symmetric**: `values[r][i][j] == values[r][j][i]`.
- **Row-marginal**: `sum_j values[r][i][j] == shap_values(X)[r][i]`.
- **Full additivity**: `sum_i sum_j values[r][i][j] + expected_value
  == predict(x)`.

The diagonal `values[r][i][i]` is the "main effect" of feature `i`
after subtracting all off-diagonal interactions; the off-diagonals
`values[r][i][j]` (i ≠ j) are the pairwise interaction contributions.

Pass `include_expected_value=True` to receive a `(expected_value,
interactions)` tuple.

Scope limits in v0.11.0:

- `leaf_model="linear"` (piecewise-linear leaves) is rejected with a
  clear error. The interventional row-deviation term lacks a
  polynomial-time pairwise decomposition; this is deferred to a future
  release.
- Multi-output (joint multi-label) and multiclass softmax interactions
  are not supported.

See [Quickstart](quickstart.md) for an end-to-end example.

### Fit-time resource budget

`fit(X, y, time_limit=seconds)` accepts an optional finite positive wall-clock
budget. The default, `None`, preserves unrestricted training. The budget includes
input preparation and both automatic-round probe/refit phases. Training checks it
at complete-round boundaries and records `stop_reason_="TimeBudgetReached"` when
it stops with a usable model. A round or finalization can overrun the limit; this
is a cooperative budget, not a hard real-time deadline. If no round can complete,
`fit` raises `TimeoutError`. When `eval_set` is supplied, automatic rounds use that
validation set directly rather than creating another holdout.

### Per-round callbacks

`fit(X, y, callbacks=[...])` calls each callback after every boosting round with
an `alloygbm.callbacks.CallbackEnv` (round, training and validation loss,
`eval_metric` value, automatic-rounds phase). A truthy return stops training
(`stop_reason_="CallbackRequested"`); an exception aborts `fit` and propagates
unchanged. Callbacks never change what a round trains. See
[Hyperparameter Tuning](tuning.md) for Optuna pruning and other tools.
