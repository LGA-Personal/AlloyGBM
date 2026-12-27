GBMRegressor
============

``GBMRegressor`` is the main Python estimator for regression in AlloyGBM.

With the optional scikit-learn dependency installed, the estimator contract is
certified against scikit-learn 1.8 and 1.9. Constructor and ``set_params``
assignments remain clone-safe and known invalid values are rejected when
``fit`` begins. Numeric inputs must be dense and two-dimensional. NaN features
are supported; sparse, complex, infinite, empty, and one-dimensional inputs are
rejected before native training.

Core parameters
---------------

- ``learning_rate: float | "auto" = "auto"``
  - additive update step size; ``"auto"`` is ``0.05`` when the round count is
    chosen automatically and ``0.1`` otherwise
- ``max_depth: int | "auto" = "auto"``
  - maximum tree depth; ``"auto"`` is 4 for regression objectives under the
    auto training policy (standard training, constant leaves) and 6
    otherwise; the fitted depth is in ``max_depth_``
- ``n_estimators: int | "auto" = "auto"``
  - boosting rounds; ``"auto"`` chooses the count by early stopping on
    ``eval_set`` or, without one, on a seeded 10% holdout (stratified for
    classifiers, whole groups for rankers) followed by a refit on every row.
    When ``fit`` gets ``time_index``, that holdout is the newest periods
    instead of random rows. ``auto_rounds_`` records the choice. ``training_policy="manual"``,
    continued training, DART, MorphBoost, learning-rate schedules, custom
    objectives and fits under 50 rows keep the fixed 100 rounds at ``0.1``.
    See ``docs/benchmarks/auto_rounds_v1.md``.
- ``row_subsample: float = 1.0``
  - per-round row sampling fraction; ignored when ``boosting_mode="goss"`` (GOSS uses gradient-based sampling instead).
- ``col_subsample: float = 1.0``
  - per-round feature sampling fraction
- ``colsample_bynode: float = 1.0`` -- fraction of features considered as split
  candidates at each individual tree node, composing multiplicatively with
  ``col_subsample``'s per-tree sampling and with any ``interaction_constraints``.
  Must be in ``(0.0, 1.0]``; ``1.0`` is inert. Supported on ``GBMRegressor``,
  binary ``GBMClassifier``, and ``GBMRanker``. Multiclass ``GBMClassifier`` and
  ``MultiLabelGBMRanker(multi_label_mode="joint")`` reject a value below ``1.0``
  rather than silently ignoring it.
- ``random_strength: float | None = None`` -- split-score noise strength, like
  CatBoost's ``random_strength``: each feature's best split candidate competes
  on its gain times ``max(0, 1 + random_strength * z)`` with ``z`` a
  deterministic unit normal, and the chosen split keeps its true gain. ``None``
  keeps the training policy's choice (1.0 for auto multiclass softmax,
  otherwise off), ``0.0`` turns it off, and a positive value applies it under
  either policy. Not applied to MorphBoost, piecewise-linear shortlists or
  ``MultiLabelGBMRanker(multi_label_mode="joint")``.
- ``multiclass_strategy: str = "auto"`` -- tree layout for multiclass softmax
  (ignored by other objectives). ``"auto"`` picks ``"vector_leaves"`` under
  ``training_policy="auto"`` with at least 10 classes and 1,000 training rows
  when nothing below rules vector leaves out, and ``"per_class_trees"``
  otherwise; the choice is in ``multiclass_strategy_`` after fitting. Set
  ``"per_class_trees"`` or ``"vector_leaves"`` to override it.
  ``"per_class_trees"`` grows K trees per round; ``"vector_leaves"`` grows one
  tree per round whose splits are scored on the sum of per-class Newton gains
  and whose leaves hold one Newton step per class. It is stored as K per-class
  trees sharing one structure, so prediction, SHAP and saved models are
  unchanged. Vector leaves need about twice the rounds, so
  ``n_estimators="auto"`` doubles their round cap. Not supported with
  ``training_mode="morph"``, ``leaf_model="linear"``,
  ``leaf_solver="dro"``, ``neutralization="split_penalty"``,
  ``interaction_constraints`` or native categorical splits.
- ``multiclass_hessian: str = "diagonal"`` -- Newton Hessian for multiclass
  softmax: ``"diagonal"`` (``p_k (1 - p_k)``), ``"full"`` (vector leaves only,
  which ``"auto"`` then picks; at most 16 classes: each leaf solves with the
  full softmax Hessian ``diag(p) - p p^T``; splits are still scored on the
  diagonal) or ``"abs_residual"`` (``|p_k - y_k|``).
- ``multiclass_sketch: str = "none"``, ``multiclass_sketch_dim: int = 5`` --
  SketchBoost split scoring for vector leaves: splits are scored on
  ``multiclass_sketch_dim`` columns derived from the K class gradients instead
  of all K, while leaves still solve on all K classes.
  ``"random_projection"`` (Gaussian ``K x d`` projection), ``"random_sampling"``
  (``d`` classes drawn by squared gradient norm, rescaled) and
  ``"top_outputs"`` (the ``d`` classes with the largest gradient norms). A
  sketch selects vector leaves under ``multiclass_strategy="auto"`` and is
  rejected with ``"per_class_trees"``; a width of K or more scores on all
  classes.
- ``glm_hessian: str = "exact"`` -- curvature for the log-link objectives
  (``"poisson"``, ``"gamma"``, ``"tweedie"``). ``"bounded"`` uses XGBoost's
  bounded-step pseudo-Hessians, which cap each Newton leaf step and replace
  ``poisson_max_delta_step``. Ignored by other objectives.
- ``grn_strength: float = 0.0`` -- gradient-regularized Newton: each round adds
  ``grn_strength * sqrt(rms(g))`` to the leaf solve, fading as the gradients
  shrink. ``0.0`` is off. Single-output estimators and multiclass
  ``GBMClassifier``; not ``MultiLabelGBMRanker(multi_label_mode="joint")``.
- ``grn_form: str = "per_leaf"`` -- ``"per_leaf"`` adds the GRN term to the
  leaf L2 denominator; ``"per_row"`` adds it to every row's Hessian (the
  paper's form).
- ``quantized_grad: bool = False``, ``quantized_grad_bits: int = 4`` --
  quantized-gradient histograms (LightGBM's ``use_quantized_grad``): splits are
  scored on gradients stochastically rounded to 2-8 bits, leaves are fitted
  from the full-precision gradients. Not with DRO leaves, linear leaves,
  MorphBoost, ``split_penalty`` neutralization or joint multi-label mode.
- ``quantile_alpha: float = 0.5``
  - Target quantile for ``"quantile"`` regression. Must be strictly in ``(0.0, 1.0)``.

Boosting mode
-------------

- ``boosting_mode: str = "standard"`` -- per-round sample-selection
  strategy.  Four values are accepted:

  - ``"standard"`` (default) -- uniform row subsampling under
    ``row_subsample``.  Byte-identical to v0.7.5 on every API
    surface.
  - ``"goss"`` -- LightGBM-style **G**\ radient-based **O**\ ne-**S**\ ide
    **S**\ ampling.  Each round, score rows by ``|gradient|``, keep
    the top ``goss_top_rate`` fraction, uniformly sample
    ``goss_other_rate`` fraction from the rest, and amplify the
    sampled-low rows' gradient and hessian by
    ``(n - top_n) / other_n`` (realized counts) so the histogram
    statistics remain an unbiased estimator of the full-data
    gradient sums.  Convergence is typically faster on data with a
    long-tailed gradient distribution (the canonical LightGBM
    advantage).
  - ``"dart"`` -- **D**\ ropouts meet **MART**.  Each round, drop a
    random subset of previously-trained trees, fit a new tree on the
    residuals of the dropped-out ensemble, then rescale the dropped
    trees + the new tree so the prediction sum stays unbiased.
    Reduces over-specialization of late trees; can improve
    generalization on noisy data.  Per-stump ``tree_weight: f32`` is
    persisted via a new ``DartTreeWeights`` artifact section.
  - ``"mvs"`` -- **M**\ inimal **V**\ ariance **S**\ ampling
    (CatBoost-style, Ibragimov et al., NeurIPS 2019).
    Importance-samples rows using ``row_subsample`` and
    ``p_i = min(1, sqrt(g_i^2 + reg) / t)``, reweighting selected
    rows by ``1 / p_i`` so gradient sums remain unbiased.  Requires
    an effective ``row_subsample < 1.0``; under
    ``training_policy="manual"`` with ``row_subsample=1.0`` (or on
    the joint trainer with ``row_subsample=1.0``), MVS is a no-op
    and emits a ``UserWarning``.  In cross-dataset benchmarks, MVS
    was slightly worse than uniform subsampling at
    ``row_subsample=0.8`` (~1.8% higher RMSE on 22 regression sets,
    ~1.4% higher log loss on 24 classification sets) and roughly
    flat to slightly better at aggressive subsampling (``0.5`` and
    ``0.2``).

- ``mvs_reg: float | None = None`` -- non-negative regularization
  term inside ``sqrt(g_i^2 + reg)`` when ``boosting_mode="mvs"``.
  ``None`` uses the CatBoost adaptive default (squared mean
  gradient magnitude per round).
- ``goss_top_rate: float = 0.2`` -- top-by-gradient kept fraction
  when ``boosting_mode="goss"``.  Must be in ``(0, 1)``.
- ``goss_other_rate: float = 0.1`` -- random-sample fraction from
  the remaining rows when ``boosting_mode="goss"``.  Must be in
  ``(0, 1)`` and ``goss_top_rate + goss_other_rate <= 1.0``.
- ``dart_drop_rate: float = 0.1`` -- per-tree drop probability per
  round when ``boosting_mode="dart"``.  Must be in ``(0, 1)``.
- ``dart_max_drop: int = 5`` -- cap on the number of trees dropped
  and therefore on dropped-tree traversal work per round. Must be
  ``>= 1``. The public default was selected by the fixed PR #137
  calibration matrix. For a positive drop rate, expected selected work
  per round is approximately
  ``min(dart_max_drop, max(1, dart_drop_rate * existing_tree_count))``;
  the forced-one rule applies when sampling selects no tree. Pass
  ``dart_max_drop=50`` to restore the previous default explicitly. DART
  uses reusable aggregate scratch storage to restore normalized dropped-tree
  contributions without a second walk over those trees.
- ``dart_normalize_type: str = "tree"`` -- rescale policy after the
  new tree is fit.  ``"tree"`` mode sets new-tree weight to
  ``1 / (K + 1)`` and each dropped-tree weight to ``K / (K + 1)``;
  ``"forest"`` mode sets both to ``1 / (K + 1)`` (more aggressive
  rescale).
- ``dart_sample_type: str = "uniform"`` -- dropout sampling strategy.
  ``"uniform"`` picks each tree independently with probability
  ``dart_drop_rate``.  ``"weighted"`` biases dropout probability
  toward heavier-weight trees.
- ``dart_skip_drop: float = 0.5`` -- probability that a round performs no
  dropout at all, rolled once per round independently of the per-tree draws
  (LightGBM's ``skip_drop``). Letting the ensemble consolidate on some
  rounds is both faster and usually more accurate; ``0.0`` reproduces
  always-drop behaviour. Measured on California housing (200 rounds):
  ``0.0`` gave 1.21 s / RMSE 0.6241 against 0.77 s / RMSE 0.4815 at the
  ``0.5`` default (LightGBM DART: 1.18 s / RMSE 0.5238).

GOSS and DART are supported on the binary classifier / regression /
ranking single-output objectives and multiclass classification. For
multiclass DART, the cap applies to the actual class-tree pool: a four-class
round adds four existing trees, not one logical-round unit. See the
``docs/benchmarks/dart_policy_calibration_pr137.md`` report for the fixed
matrix and compatibility evidence; the timing gate is machine-dependent
rather than a universal speed claim.

As of v0.10.0, **DART + ``warm_start``** is supported on
``GBMRegressor``, ``GBMClassifier`` (including multiclass), and
``GBMRanker``. The
continuation seeds ``dart_state.tree_weights`` from the prior model's
per-stump ``tree_weight`` snapshot and pre-populates the dropout
bookkeeping arrays so new-round dropouts can correctly subtract /
replay prior trees. Historical RNG-driven ``dropped_per_round`` is
intentionally not persisted; new rounds start fresh dropout
bookkeeping going forward.

.. code-block:: python

   base = GBMRegressor(n_estimators=10, boosting_mode="dart",
                       dart_drop_rate=0.1, seed=7)
   base.fit(X, y)

   cont = GBMRegressor(n_estimators=10, boosting_mode="dart",
                       dart_drop_rate=0.1, warm_start=True, seed=7)
   cont.fit(X, y, init_model=base)

Stopping and policy controls
----------------------------

- ``early_stopping_rounds: int | None = None``
- ``min_validation_improvement: float = 0.0``
- ``training_policy: str = "auto"``

``training_policy="auto"`` applies dataset-aware heuristics and is the
recommended default for practical use. ``manual`` is more appropriate for
controlled ablation work.

What ``auto`` does depends on the objective, never on the units of the target:

- binary classification: leaf ``lambda_l2 = 3.0`` with ``min_child_hessian =
  0.1`` (tapered linearly below 64 rows), row subsample 0.8 at every size, and
  two extra Newton steps on each leaf after a tree is built (skipped with
  ``lambda_l1``, DRO leaves, MorphBoost, PL leaves and monotone constraints);
- multiclass classification: leaf ``lambda_l2 = 1.0``;
- regression: ``lambda_l2 = 2.0`` only on small, wide data (under 1,024 rows,
  at least 8 features, fewer than 64 rows per feature);
- ranking: no extra leaf regularization;
- no implicit ``min_split_gain`` floor for any objective.

A nonzero ``lambda_l1``, ``lambda_l2`` or ``min_child_hessian`` turns the auto
leaf regularization off. Passing ``0.0`` is the same as the default; use
``training_policy="manual"`` to train with no leaf regularization.

After fitting, ``resolved_training_policy_`` reports the requested policy
mode, requested and effective round counts, effective leaf/split thresholds,
effective row/column sampling, the effective leaf L2, and the split-score
noise strength (``split_noise_strength``). It is a diagnostic
dictionary, not a constructor parameter or model-artifact field. It can be
``None`` only for an older or mocked native summary, older saved wrapper
metadata, or an unfitted or reset estimator.

With an integer ``n_estimators``, early stopping is explicit-only: if
``early_stopping_rounds`` is set, call ``fit(..., eval_set=(X_valid, y_valid))``.
With ``n_estimators="auto"`` it sets the patience of the automatic holdout.

Leaf and split controls
-----------------------

- ``min_data_in_leaf: int = 1`` -- when ``training_policy="auto"``, the engine
  may increase this based on dataset size but will never reduce it below the
  value you set.
- ``lambda_l1: float = 0.0``
- ``lambda_l2: float = 0.0``
- ``min_child_hessian: float = 0.0``
- ``min_split_gain: float = 0.0`` -- minimum gain required for a split, used as
  given under both policies.

These map directly to native training controls instead of relying on
environment-variable overrides.

Tree growth strategy
--------------------

- ``tree_growth: str = "level"`` -- ``level`` (depth-first) or ``leaf``
  (best-first, similar to LightGBM)
- ``max_leaves: int | None = None`` -- maximum leaves for leaf-wise growth

Constraints
-----------

- ``monotone_constraints: list[int] | dict[int, int] | None = None`` --
  constrain features to monotone increasing (+1), decreasing (-1), or
  unconstrained (0)

  With an active constraint, scalar-tree predictions are non-decreasing
  (``+1``) or non-increasing (``-1``) when only that constrained feature
  changes between finite numeric values. The bound applies to the final scalar
  prediction, not to an ordering involving a missing value: missing values
  follow a learned branch and are not part of numeric ordering. For binary
  classification, ``predict_proba(...)[:, 1]`` has the same order because
  sigmoid is order-preserving.

  The tree builders propagate finite lower/upper output bounds from the root.
  Basic split scoring still uses the unbounded gain; after a split is accepted,
  its scalar child outputs are projected into inherited intervals. Both
  level-wise and leaf-wise growth use this rule. Standard and GOSS scalar
  ensembles are covered. Active constraints reject ``boosting_mode="dart"``,
  ``leaf_model="linear"``, multiclass softmax, and native categorical splits
  on the same constrained feature. DART predictor weights can change exact f32
  ordering after tree projection, so neither transient dropout predictions nor
  final weighted DART predictions are covered or claimed monotone. Empty or
  all-zero constraints keep ordinary DART behavior unchanged. A constrained
  warm start also rejects a retained model with non-unit DART weights, even
  when the resumed fit selects standard boosting.
- ``feature_weights: list[float] | dict[int, float] | None = None`` --
  per-feature importance weights influencing split selection
- ``interaction_constraints: list[list[int]] | None = None`` --
  LightGBM-compatible interaction constraints.  Each inner list is a group
  of feature indices; any root-to-leaf path is restricted to splits on
  features from a single allowed group.  Features outside every group are
  unconstrained and may appear alongside any group.  Up to 64 groups per
  fit; enforced in both level-wise and leaf-wise growth.  ``None``
  disables the constraint (default).

Reproducibility
---------------

- ``seed: int = 0``
- ``deterministic: bool = True``
- ``n_jobs: int | None = None`` -- fit-time native worker count. ``None`` and
  ``-1`` use the available logical CPUs; a positive integer uses exactly that
  many workers. ``0`` and values below ``-1`` are invalid.

Each fit creates a private Rayon thread pool. The setting covers native input
quantization and training, including eligible parallel multiclass class-tree
builds, without mutating Rayon's process-global pool. Prediction and SHAP are
not controlled by ``n_jobs``. When fitting multiple estimators concurrently,
budget each estimator's ``n_jobs`` separately to avoid oversubscription.

Continuous-feature controls
---------------------------

- ``continuous_binning_strategy: str = "quantile"``
- ``continuous_binning_max_bins: int = 256``
- ``quantile_sketch_max_rows: int | None = None`` -- optional positive row cap
  for deterministic sampled quantile-cut construction. ``None`` keeps exact
  full-column sorting.
- ``tail_bin_fraction: float = 0.0`` -- fraction (in ``[0.0, 0.5]``) of the
  data-bin budget allocated to the extreme lower and upper 2% tails under
  ``continuous_binning_strategy="quantile"``. The tail mass is fixed at 2% per
  side (this sets bin allocation, not tail row mass), keeping total bins within
  ``continuous_binning_max_bins``. Can hurt accuracy when signal lives mostly
  in the bulk (e.g., Student-t features with bulk signal); see
  ``docs/benchmarks/tail_bin_fraction_v1.md``.
- ``feature_bundling: str = "off"`` -- set to ``"exact"`` for deterministic,
  zero-conflict training-time bundling of sparse numeric features.

Supports up to 65,535 bins per feature. The default ``quantile`` strategy gives
more robust handling of skewed continuous features. It chooses bin borders
greedily, in the style of LightGBM: a feature with no more distinct values than
data bins gets one bin per value; a value holding at least an equal share of
the rows gets a bin of its own, and the rest of the budget is spread evenly
over the remaining rows. Each border sits halfway between two neighbouring
training values, so an unseen value lands in the nearer bin. Models fitted
before this change keep their stored borders and predict exactly as before. Fitted estimators expose
``feature_quantile_cut_methods_`` with one ``"exact"`` or ``"sketch"`` value
per feature, and persisted models retain the native cuts and methods.

Exact feature bundling
----------------------

``feature_bundling="exact"`` groups mutually exclusive sparse numeric columns
(contiguous one-hot blocks and the like) into shared storage columns.
Bundling is training-only: trees, feature names, importances, SHAP arrays, and
persisted artifacts continue to use original feature indices, and a bundled
fit produces a **byte-identical artifact** to the same fit with bundling off.
``feature_bundling_diagnostics_`` reports activation, original/effective
feature counts, bundle counts, skipped features, and observed conflicts.

.. important::

   Bundle discovery treats **bin 0** as a feature's "empty" value. Linear
   binning and the default ``"quantile"`` strategy's greedy borders both map
   a raw ``0.0`` to bin 0 when the column has no negative values, which covers
   one-hot and count columns. Under ``"rank"``, or for a column with negative
   values, the zeros may land in a higher bin, so every candidate is skipped
   and training runs unbundled. AlloyGBM emits a ``UserWarning`` naming this cause whenever
   ``feature_bundling="exact"`` yields no bundles, and
   ``feature_bundling_diagnostics_["active"]`` stays ``False``.

.. note::

   Bundling currently reduces *storage* and histogram memory traffic, but it
   does not yet reduce split-search work: per-original-feature histograms are
   still materialized and scanned, so wall-clock fit time is typically
   unchanged. Realising EFB's usual speedup requires a bundle-aware split
   scanner, which would also give up the byte-identical-artifact guarantee
   above (bundle-level accumulation changes float summation order). Treat
   this parameter as a storage/compatibility feature rather than a speed
   knob for now.

The first implementation skips categorical, monotone-constrained,
interaction-constrained, missing-valued, greater-than-quarter-occupied, and
all-zero columns. It refuses non-canonical conflict patterns and falls back
for validation conflicts. Independent ``MultiLabelGBMRanker`` fits support
exact bundling; joint mode does not. The default remains ``"off"`` because
discovery has a small cost on non-bundleable input.

Categorical support
-------------------

- ``categorical_feature_index: int | None = None`` -- single column (legacy)
- ``categorical_feature_indices: list[int] | None = None`` -- multiple columns
- ``categorical_smoothing: float = 20.0``
- ``categorical_min_samples_leaf: int = 1``
- ``categorical_time_aware: bool = False``
- ``categorical_encoding_folds: int = 5`` -- out-of-fold folds for target
  encoding: each training row is encoded from the other folds, so its own
  label never reaches its encoded value. ``0`` restores in-sample encoding.
  Multiclass classifiers encode one column per class.
- ``max_cat_threshold: int = 0`` -- maximum category cardinality for native
  categorical splits. When a categorical feature has at most this many
  unique values, AlloyGBM uses the Fisher-sort algorithm for O(K log K)
  optimal binary partition with O(1) bitset prediction. Features exceeding
  the threshold fall back to target encoding. Default 0 disables native
  splits.

Era splitting
-------------

Opt-in split scoring across discrete eras (time periods or regimes) to prefer
features whose effect stays consistent across eras rather than spiking in a
single era.

- ``era_split_mode: str = "none"`` -- ``"none"`` (default, byte-identical to
  prior releases), ``"mean"``, ``"boltzmann"``, ``"directional"``, or
  ``"directional_gain"``. In regime-shift benchmarks, ``"directional"``
  improved unseen-era RMSE to ``0.932x`` ``"none"`` with auto policy
  (``0.908x`` manual) on 4/4 seeds while staying neutral on no-shift panels;
  ``"mean"`` hurt RMSE relative to ``"none"`` (``1.108x``).
- ``era_split_buckets: int = 64`` -- maximum number of era buckets (``1`` to
  ``256``). When there are more distinct eras than buckets, consecutive eras
  are grouped chronologically into buckets for histogram accumulation.
- ``era_split_min_eras: int = 2`` -- minimum number of active eras (eras with
  rows on both sides of the split) required for era-based scoring.
- ``era_split_beta: float = 0.0`` -- inverse temperature for
  ``era_split_mode="boltzmann"``. At the default ``0.0`` every era gets the
  same weight, so ``"boltzmann"`` scores splits exactly like ``"mean"``;
  set it explicitly to change that. Negative values (for example ``-2.0``)
  down-weight eras where a split gains the most, emphasizing
  worst-case/consistent eras; positive values do the opposite.
- ``era_split_directional_power: float = 1.0`` -- exponent applied to
  directional agreement in ``era_split_mode="directional_gain"``.
- ``eras`` (``fit(..., eras=...)``) -- optional 1D array of era labels
  aligned with training rows. Falls back to ``time_index`` when omitted.

Fitting with era splitting enabled is typically 3–9x slower because each node
rebuilds per-era histograms without subtraction. Directional agreement is
computed over active eras only (eras with rows on both sides of the split),
matching Falcata's ``TrainEraSplit``, so deep nodes spanning only 2–3 eras
can score ``1.0`` more easily than shallow nodes. Zero artifact format
changes.

DRO leaf solver
---------------

- ``leaf_solver: str = "standard"`` -- ``"standard"`` keeps the usual scalar
  Newton leaf update; ``"dro"`` enables a fast robust scalar update that
  penalizes weak leaf signal by within-leaf gradient dispersion.
- ``dro_radius: float = 0.05`` -- non-negative per-standard-error multiplier.
  For a leaf with ``n`` rows and within-leaf gradient standard deviation
  ``sigma(g)``, it adds ``dro_radius * sqrt(n) * sigma(g)`` to the soft-threshold
  on the gradient sum (or ``dro_radius * sigma(g) / sqrt(n)`` on the gradient
  mean). ``0.0`` preserves standard-leaf predictions while recording DRO metadata.
- ``dro_metric: str = "wasserstein"`` -- the only accepted value today. It
  denotes a Wasserstein-inspired closed-form robust counterpart over leaf
  gradient uncertainty.

This is not a full Wasserstein optimizer over raw feature/target
distributions. Inference speed is unchanged because robust scalar leaf values
are stored directly in the artifact. ``leaf_solver="dro"`` works on all three
estimators, composes with ``training_mode="morph"``, and requires
``leaf_model="constant"``. The radius remains objective- and target-scale
dependent and adds to ``lambda_l1`` in the same threshold, so ``0.05`` is a
baseline to tune on validation data rather than a portable robustness guarantee.
See ``docs/benchmarks/dro_robustness_v1.md`` for the deterministic default-radius
clean-holdout result.

For active numeric DRO on scalar models, split selection is exhaustive and uses a
safe four-lane SIMD scanner for the f64 variance/radius calculation. It evaluates
all valid thresholds and both missing-value directions without a top-k or other
approximation. Native categorical, factor-penalized, and Morph+DRO scans retain
their scalar routing; this changes training cost only and makes no predictive
quality claim.

``MultiLabelGBMRanker(multi_label_mode="joint")`` accepts the same DRO
parameters, but applies them only to final per-output leaf values. Its shared
histogram does not retain the gradient-square statistics needed for robust split
gain, so joint split selection remains standard.

Factor-neutral boosting
-----------------------

- ``neutralization: str = "none"``

  - one of ``"none"``, ``"pre_target"``, ``"per_round_gradient"``, or
    ``"split_penalty"``

- ``factor_neutralization_lambda: float = 1e-6`` -- finite, non-negative ridge
  term added to ``F^T W F``.
- ``factor_penalty: float = 0.0`` -- finite, non-negative split exposure penalty
  scale. Only active for ``neutralization="split_penalty"``.
- ``factor_exposure_transform: str = "none"`` -- one of ``"none"``,
  ``"center"``, or ``"standardize"``. Applies column-wise preprocessing to
  fit-time ``factor_exposures`` before the projector and split-penalty
  calculations. When ``neutralization="split_penalty"`` and
  ``factor_penalty > 0``, the default effective transform is ``"standardize"``
  because the penalty scale depends on exposure units. Other neutralization
  modes still default to no transform.

Pass factors as fit-time data:

.. code-block:: python

   model = GBMRegressor(neutralization="per_round_gradient", seed=7)
   model.fit(X_train, y_train, factor_exposures=F_train)

``factor_exposures`` must be dense, row-major, finite, and shaped
``(n_rows, n_factors)``. It is fit data, not constructor state, so sklearn
cloning remains clean and large matrices are not embedded in estimator params.
With ``factor_exposure_transform="center"``, each factor column is
mean-centered. With ``"standardize"``, each column is centered and divided by
its population standard deviation; near-constant columns use a safe scale of
``1.0``. When active ``split_penalty`` uses the default constructor value
(``"none"``), the fitted diagnostics report ``transform="standardize"`` to
reflect the effective preprocessing actually applied. The fitted estimator records the training-column ``means`` and
``stds`` in ``factor_exposure_diagnostics_``. After fitting, the same
diagnostics dict also reports post-fit prediction exposure against the
transformed fit-time factors: ``prediction_exposure_dot`` (``F^T y_hat``, per
factor), ``prediction_exposure_abs``, and ``prediction_exposure_l2``.

Mode semantics:

``neutralization="none"`` preserves current behavior and ignores
``factor_exposures`` unless a non-``None`` matrix is provided with an inactive
mode, in which case Python raises a clear validation error to prevent silent
user mistakes.

``neutralization="pre_target"`` residualizes the regression target once before
training:

.. code-block:: text

   y_perp = y - F (F^T W F + lambda I)^-1 F^T W y

This mode is supported for ``GBMRegressor`` only. It is rejected for
classification and ranking because target residualization is not well-defined
for class labels or ranking relevance. ``eval_set`` is also rejected for
``pre_target`` in this release because the public API does not yet accept
validation-set factor exposures to residualize validation targets consistently.

``neutralization="per_round_gradient"`` projects objective gradients before
each boosting round:

.. code-block:: text

   g_perp = g - F (F^T W F + lambda I)^-1 F^T W g

Hessians are unchanged. For squared error, where the Hessian is constant, this
is an exact gradient-space residualization. For binary, GLM, ranking, and other
non-constant-Hessian objectives, the Newton numerator is projected while the
denominator remains the objective Hessian, so leaf values are not simply the
projection of an unneutralized model's leaf values. This mode is supported for
regression, binary classification, multiclass, and ranking. For multiclass,
each class-gradient column is projected independently against the same factor
projector.

``neutralization="split_penalty"`` includes per-round gradient projection and
subtracts a factor-load penalty from split gain:

.. code-block:: text

   penalty = factor_penalty * || F_L^T update_L + F_R^T update_R ||^2 / max(row_count, 1)
   gain_final = gain_after_existing_modes - penalty

For scalar leaves, ``update_L`` and ``update_R`` are the candidate scalar leaf
values before any final MorphBoost depth/iteration leaf scaling. For DRO
leaves, the scalar values use the DRO effective gradients. For MorphBoost, the
order is: project gradients, compute standard/DRO gradient gain, blend
MorphBoost information score, subtract factor penalty, then apply MorphBoost
leaf scaling when storing leaves. ``split_penalty`` performs additional
factor-exposure work during split search and should be treated as the slowest
neutralization mode until production-scale benchmarks justify stronger claims.

``neutralization="exposure_penalty"`` adds a spectral-normalized,
learning-rate-damped exposure penalty that penalizes the correlation of the
running ensemble predictions with risk factors using ``factor_penalty`` as λ.
When ``factor_exposures`` is provided, it penalizes exposure to those columns;
when omitted (feature-only mode), it penalizes exposure to numeric input
features while skipping native and target-encoded categorical columns.
``neutralization_per_era: bool = False`` computes and applies the exposure
penalty independently per era using ``time_index``.

For fixed global ``factor_exposures``, ``per_round_gradient`` generally
achieves stronger neutralization and higher alpha correlation than
``exposure_penalty`` across λ values. Prefer ``exposure_penalty`` for
per-era rotating exposures (``neutralization_per_era=True``) or feature-only
neutralization without a separate exposure matrix.

Known limitations:

- Empirical quantile leaf refinement (``objective="quantile"``) is skipped
  whenever ``exposure_penalty`` is active, which can degrade quantile
  calibration even at small λ (e.g., ``0.902 → 0.936`` at the 0.9 quantile
  with λ = 0.1).

Saved models record the ``exposure_penalty`` settings (λ,
``neutralization_per_era``, and whether it neutralized against the training
features) in their own ``ExposurePenaltyMetadata`` artifact section (kind 15),
so they survive ``save_model`` / ``load_model``, pickling and raw
``artifact_bytes``. Earlier 1.x readers skip that section and still load and
predict with the model. Prediction never reads it.

Compatibility:

.. list-table::
   :header-rows: 1

   * - Feature
     - pre_target
     - per_round_gradient
     - split_penalty
   * - ``GBMRegressor``
     - supported
     - supported
     - supported
   * - ``GBMClassifier``
     - rejected
     - supported
     - supported
   * - ``GBMRanker``
     - rejected
     - supported
     - supported
   * - ``training_mode="morph"``
     - supported
     - supported
     - supported
   * - ``leaf_solver="dro"``
     - supported
     - supported
     - supported
   * - ``leaf_model="linear"``
     - supported
     - supported
     - rejected
   * - warm start
     - supported
     - supported
     - supported

This is a training-time regularization tool. It does not guarantee
prediction-time zero exposure unless predictions are neutralized against
evaluation-time factors outside the model.

Exposure matrices are not persisted in the estimator or artifact (they
would balloon the model size and surface sensitive data). As of v0.7.1
neutralized warm-start and ``init_model`` continuation are supported: the
caller must supply the same ``factor_exposures`` matrix used for the
initial fit so the projection has the same column space. Omitting
``factor_exposures`` on a resumed fit raises a contract error.

``pre_target`` neutralization is idempotent under repeated residualization
against the same exposures, so warm-start continuation residualizes the
original targets again on the resumed fit and trains on the same
target stream as a fresh ``N + M``-round fit.

Piecewise-linear leaves
-----------------------

- ``leaf_model: str = "constant"``

  - ``"constant"`` (default) -- standard scalar leaf value, identical to all
    prior AlloyGBM behaviour.
  - ``"linear"`` -- each leaf stores a small linear model
    ``f_s(x) = b_s + Σ α_j z_j``, where ``z_j`` is the training-time
    standardized value of a split-path regressor feature. Each leaf uses the
    distinct numeric features encountered on that leaf's root-to-leaf split
    path, capped at ``MAX_PL_REGRESSORS = 8``. The cap is internal and not
    user-tunable. Optimal weights are solved in closed form via the ridge
    regression ``α* = -(ZᵀHZ + λI)⁻¹ Zᵀg``, regularised by the same
    ``lambda_l2`` you pass to the estimator.

- ``pl_split_candidates: int = 0``

  - ``0`` (default) preserves the standard split-selection path and current
    model artifacts.
  - A positive value enables experimental PL-aware split selection: standard
    gain shortlists at most that many eligible numeric features, then every
    threshold and missing direction for those features is rescored with the PL
    criterion. Values above the eligible feature count are clipped.

The opt-in path reuses one feature-histogram scratch allocation per worker, so
storage is bounded independently of candidate count. Positive values are slower
than ``0`` and held-out quality is dataset-dependent; validate them explicitly.
MorphBoost and native-categorical winners retain their existing split behavior.
Prediction cost and the artifact format are unchanged. See
``docs/benchmarks/pl_topk_pr136.md`` for the PR #136 evidence.

Empirically, ``"linear"`` converges in fewer rounds on data with linear
within-node residual structure (~10× faster on linearly-structured datasets,
+3.5% RMSE on California Housing, +1.75pp accuracy on Breast Cancer), at a
2–8× per-round training overhead. Internal standardization makes the ridge
penalty much less sensitive to raw feature units, but ``leaf_model="linear"``
still solves small per-leaf linear systems. Use at least ``lambda_l2=0.01``
for noisy or high-round-count fits, and increase it when the linear leaves
visibly overfit.

Limitations:

- Native-bitset categorical splits (``max_cat_threshold > 0``) fall back to
  constant leaves at the categorical split node; descendant leaves below the
  split can still use linear leaves, but only on eligible numeric split-path
  regressors. The categorical split feature is excluded from the PL regressor
  path.
- NaN regressor values contribute the standardized mean-imputed value
  (``z_j = 0``) to the linear term. Split routing still uses AlloyGBM's native
  missing-value direction.
- SHAP (``shap_values``, ``feature_importances``) supports
  ``leaf_model="linear"`` with strict additivity as of v0.7.4: the
  reconstruction satisfies ``atol + rtol·|predict(x)|`` (default
  ``1e-5 + 1e-4·|predict(x)|``) on the default predictor-aligned binning
  path.  See :doc:`explanations` for the decomposition and
  ``docs/limitations.md`` for the legacy-non-binning exemption.
- ``leaf_model="linear"`` composes with ``training_mode="morph"``.

Multi-label ranking
-------------------

``MultiLabelGBMRanker`` is a unified multi-output ranking estimator: ``y``
has shape ``(n_rows, n_labels)`` and ``predict`` returns scores with the
same column layout.  As of v0.7.1 the wrapper trains one independent
:class:`GBMRanker` per label using a shared ``group`` (and optional shared
``factor_exposures``) so every per-label fit observes the same query
structure.  Each per-label ranker independently picks up every existing
:class:`GBMRanker` feature (warm-start, neutralization, MorphBoost, PL
leaves, DRO, interaction constraints, custom eval metrics).

``ranking_objective`` may be a single string (applied to every label) or
a list of length ``n_labels`` for heterogeneous objectives.  ``save_model``
serialises every per-label ranker into a single ``.mlrk`` bundle via
``pickle.HIGHEST_PROTOCOL``.

Joint shared-tree multi-label boosting is deferred to v0.10.0
(paired with the K-output shared-histogram primitive); see
``docs/limitations.md`` for the upgrade-path caveat.

MorphBoost (Adaptive Split Criterion)
-------------------------------------

GBMRegressor (and the classifier / ranker subclasses) support an opt-in
MorphBoost training mode. See :doc:`morphboost` for the full guide.

- ``training_mode: str = "auto"`` -- split-criterion selector: ``"auto"``
  (default), ``"manual"``, or ``"morph"``. ``"morph"`` enables the MorphBoost
  adaptive criterion described below. ``"auto"`` delegates the choice to
  AlloyGBM and currently resolves to the standard criterion, making it
  behaviourally identical to ``"manual"`` today; the distinction is that
  ``"auto"`` may become adaptive in a future release, whereas ``"manual"``
  is a commitment to the standard criterion. Pin ``"manual"`` if you need
  the criterion to stay fixed across upgrades.
- ``morph_rate: float = 0.1`` -- per-iteration leaf shrinkage rate.
- ``evolution_pressure: float = 0.2`` -- EMA-driven gain shaping strength.
- ``morph_warmup_iters: int = 5`` -- rounds before the morph blend engages.
- ``info_score_weight: float = 0.1`` -- maximum mixing weight for the
  information-theoretic gain term.
- ``depth_penalty_base: float = 0.9`` -- depth-based leaf penalty base.
- ``balance_penalty: bool = True`` -- whether to penalize imbalanced splits.
- ``lr_schedule: str = "constant"`` -- per-iteration LR schedule
  (``"constant"`` or ``"warmup_cosine"``); independent of ``training_mode``.
- ``lr_warmup_frac: float = 0.1`` -- linear-warmup fraction when
  ``lr_schedule="warmup_cosine"``.

Warm-starting
-------------

- ``warm_start: bool = False`` -- when ``True``, ``fit()`` continues from the
  previously fitted model

Diagnostics
-----------

- ``store_node_stats: bool = False``

This stores optional node-level debug statistics inside the artifact for later
analysis. It is not required for ordinary prediction.

Main methods
------------

- ``fit(X, y, *, sample_weight=None, eval_set=None, eval_sample_weight=None, group=None, eval_group=None, eval_time_index=None, categorical_feature_values=None, time_index=None, factor_exposures=None)``
- ``predict(X)`` -- returns a one-dimensional ``np.ndarray`` of numeric
  predictions
- ``shap_values(X, *, include_expected_value=False)``
- ``feature_importances(X, *, method="shap")``
- ``predict_from_artifact(artifact_bytes, X)`` -- compatibility helper returning
  ``list[float]``
- ``save_model(path)``
- ``load_model(path)`` (classmethod)
- ``artifact_bytes`` -- property returning the raw artifact bytes
- ``score(X, y)``
- ``apply(X)`` -- ``(n_samples, n_trees)`` int32 leaf indices (single-output
  models); see `Prediction intervals`_

Important ``fit(...)`` rules:

- ``early_stopping_rounds`` requires ``eval_set``, unless ``n_estimators="auto"``
  holds out its own validation rows
- ``eval_time_index`` requires ``eval_set``
- ``categorical_time_aware=True`` requires ``time_index`` during training and
  ``eval_time_index`` for validation when ``eval_set`` is used
- ``sample_weight`` applies per-sample weights to the training loss
  (zero-weight rows are equivalent to omission; an all-zero vector is rejected)

Post-fit attributes
-------------------

Learned attributes do not exist before a successful fit or model load. After
fitting, the estimator exposes:

- ``n_features_in_`` -- number of input features seen during fit
- ``feature_names_in_`` -- present only for fit inputs with all-string names
- ``best_iteration_``
- ``best_score_``
- ``n_estimators_``
- ``rounds_completed_``
- ``stop_reason_``
- ``evals_result_`` -- shaped like ``{"train": {"rmse": [...]}, "validation": {"rmse": [...]}}``
- ``diagnostics_per_round_`` -- list of per-round dicts containing
  ``gradient_l2_norm``, ``gradient_variance``, ``hessian_l2_norm``,
  ``original_gradient_l2_norm``, ``projected_gradient_l2_norm``,
  ``neutralization_effectiveness``, ``n_active_rows``, ``n_active_features``.
  The three projection-related entries are ``None`` unless factor
  neutralization (``per_round_gradient`` or ``split_penalty``) is configured;
  ``pre_target`` mode never projects per round and therefore omits them.
- ``factor_exposure_diagnostics_`` -- ``None`` unless neutralization is active.
  Otherwise a dict with the selected ``transform`` plus per-factor training
  ``means`` and ``stds`` used by ``factor_exposure_transform``. After fit it
  also includes ``prediction_exposure_dot``, ``prediction_exposure_abs``, and
  ``prediction_exposure_l2``, computed from transformed fit-time exposures and
  fitted training predictions. Joint multi-label models report the dot/abs
  entries as factor-by-label matrices.
- ``fit_timing_``
- ``feature_names_`` -- captured from training data or auto-generated

Regression objectives (v0.11.1+)
--------------------------------

``GBMRegressor`` accepts the following values for the ``objective`` kwarg:

- ``"squared_error"`` (default) -- standard least-squares regression.
- ``"poisson"`` -- log-link Poisson regression for count targets.
  Targets must be ``>= 0``. ``predict()`` returns ``exp(raw)``.
- ``"gamma"`` -- log-link Gamma regression for strictly-positive
  continuous targets. Targets must be ``> 0``. ``predict()`` returns
  ``exp(raw)``.
- ``"tweedie"`` -- log-link compound Poisson-gamma regression for
  ``1 < variance_power < 2``. Useful for insurance/claims data with a
  mass at zero and a positive tail. Set
  ``tweedie_variance_power=1.5`` (or another value in ``(1, 2)``).
  Targets must be ``>= 0``. ``predict()`` returns ``exp(raw)``.
- ``"quantile"`` -- pinball loss regression with parameter ``quantile_alpha``.
  Uses a proxy Hessian ``h_i = w_i`` (sample weight) during split-finding,
  and performs an empirical quantile leaf refinement step at the end of
  each round acting on the full dataset.
- Custom callable -- any user-supplied
  ``(predictions, targets) → (gradients, hessians)`` function.

``tweedie_variance_power: float = 1.5`` -- only used when
``objective="tweedie"``. Must satisfy ``1 < p < 2``. For ``p = 1`` use
``objective="poisson"``; for ``p = 2`` use ``objective="gamma"``.

``quantile_alpha: float = 0.5`` -- quantile to estimate when ``objective="quantile"``.
Must be in ``(0, 1)``.

All three GLM objectives compose with ``boosting_mode="dart"``,
``boosting_mode="goss"``, warm-start, ``tree_growth="leaf"``,
``neutralization="per_round_gradient"`` /
``neutralization="split_penalty"``, and ``training_mode="morph"``.
``neutralization="pre_target"`` remains squared-error-only.

The ``"quantile"`` objective is supported in combination with DART, MorphBoost, and piecewise-linear leaves (``leaf_model="linear"``). It is explicitly rejected when combined with classification, ranking, or joint multi-output training.

Three deviance metrics in ``alloygbm.evaluation`` partner with the new
objectives: ``poisson_deviance``, ``gamma_deviance``, and
``tweedie_deviance``.

Prediction intervals
--------------------

``alloygbm.conformal`` wraps a fitted regressor and turns its point predictions
into intervals with a finite-sample coverage guarantee. Fit on one part of the
training data, calibrate on rows the model never saw, then predict intervals:

.. code-block:: python

   from alloygbm import GBMRegressor
   from alloygbm.conformal import LoBoost

   model = GBMRegressor().fit(X_fit, y_fit)
   intervals = LoBoost(model).calibrate(X_cal, y_cal, alpha=0.1)
   lower, upper = intervals.predict_interval(X_test)
   lower, upper = intervals.predict_interval(X_test, alpha=0.2)

- ``SplitConformal(model)`` -- one quantile of ``|y - predict(X)|`` over the
  calibration rows; every interval has the same width.
- ``LoBoost(model, n_part=50, p_min=0.005)`` -- local conformal intervals from
  the model's own trees (Santos et al., arXiv 2602.22432). Calibration rows are
  grouped by shared leaves, one tree at a time, while a group keeps at least
  ``max(n_part, ceil(p_min * n_cal))`` rows; smaller groups merge into the
  group with the closest leaf path, and each group gets its own residual
  quantile. A row reaching a leaf no calibration row reached gets the
  quantile of the deepest group it matched.

Both work with ``GBMRegressor`` and ``GBMRanker``, pickle with their model and
leave training and the artifact unchanged. Coverage is marginal. ``apply(X)``
exposes the leaf indices (numbered ``0..n_leaves - 1`` per tree) on
``GBMRegressor``, ``GBMRanker`` and binary ``GBMClassifier``.

SHAP interaction values (v0.11.0+)
----------------------------------

``GBMRegressor.shap_interaction_values(X)`` returns pairwise SHAP
attributions as an ``(n_rows, n_features, n_features)`` tensor in
``O(T · L · D² · M)`` time via Lundberg et al. (2020) Algorithm 2.
See :doc:`explanations` for the full contract and scope limits.

Per-round callbacks
-------------------

``fit(X, y, callbacks=[...])`` calls each callback after every boosting round
with an ``alloygbm.callbacks.CallbackEnv`` (round, training and validation
loss, ``eval_metric`` value, automatic-rounds phase). A truthy return stops
training (``stop_reason_="CallbackRequested"``); an exception aborts ``fit``
and propagates unchanged. Callbacks never change what a round trains. See
:doc:`tuning` for Optuna pruning and other tools.

Recommended usage pattern
-------------------------

For most users:

- start with ``training_policy="auto"``
- keep ``deterministic=True`` during evaluation
- use time-aware validation for temporal or panel-like problems
- use the benchmark suite to compare profile shapes rather than trusting a
  single run
