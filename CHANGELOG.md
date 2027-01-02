# Changelog

## Unreleased

### Changed

- Correct MorphBoost's imbalance penalty and initialize its gradient EMA from
  the first valid round. Newly fitted MorphBoost models can differ from 1.2.0,
  including when `balance_penalty=False`, which still uses the corrected EMA.

- Ranking validation uses its own query boundaries even when the training
  and validation sets contain the same number of rows. Ranking objectives now
  support sample weights. Pairwise objectives average the two document weights
  for each pair, and listwise metrics weight queries by their mean row weight.

- Batch prediction can use QuickScorer on eligible trees within a mixed
  ensemble while preserving the original tree summation order. Compaction
  of piecewise-linear leaf terms can change the last bits of their predictions.

- Add `tree_growth="symmetric"` for sharing a split feature and threshold
  across eligible nodes at each depth. The sum of their gains is compared
  with `min_split_gain`. A numeric split that saw no missing values routes
  unseen missing values to its own larger child.

- Add opt-in Era Split feature screening with `era_screen_top_q` and
  `era_split_max_depth` for capping the depth of era-aware scoring. Screening
  can skip the feature that would win the full era scan, or miss a valid split.
- Add experimental float histogram kernels behind
  `ALLOYGBM_EXPERIMENT_FLOAT_HISTOGRAMS=1`. Their summation order can change
  fitted models, and throughput depends on the data shape and thread count.

- Add Huber, pseudo-Huber, and absolute-error regression objectives.
- Add `path_smooth` to shrink constant child leaf outputs toward their
  parent's output after choosing a split. Shrinkage is Hessian-weighted.
- Add deterministic `boosting_mode="bayesian_bootstrap"` for single-output
  and multiclass fits. The joint multi-label trainer rejects this mode.

- Add external initial margins (`init_score`, `eval_init_score`) and record
  in the model artifact when prediction needs the external margin.
- Add `colsample_bylevel`, `extra_trees`, and native categorical split
  regularization. `cat_l2` affects split selection. Leaf outputs still use
  the model's `lambda_l2`.

- **Faster benchmark-orthogonal boosting and split-penalty search, same models.**
  With `benchmark_mode="leaf"` or `"both"`, the leaf projection writes the
  round's predictions during its single leaf-routing pass using a compact
  DFS node table and `bin_at`, skips the redundant `tree_scores` allocation
  and builder-side candidate updates on full-replay rounds, short-circuits
  `era_mean_sd_of` / `regularized_response` when the budget cap is `0.0`,
  computes ensemble benchmark exposure once per tree, and parallelizes the
  per-row gradient steering update and response pass on large datasets.
  The split-penalty scan (`benchmark_split_penalty` and
  `neutralization="split_penalty"`) skips redundant per-node validation for
  pre-validated trainer contexts and uses exact cross-feature upper-bound
  pruning (including per-threshold floors) to skip penalty evaluations for
  features and thresholds that cannot beat the current best split. Fitted
  models are byte-identical. Fits with `benchmark_mode="none"` are unaffected.

## 1.2.0 (2026-12-31)

### Added

- **Benchmark-orthogonal boosting** (`benchmark_mode="leaf"`,
  `benchmark_budget`, `fit(..., benchmark=B)`): finds signal that an existing
  prediction set does not already carry, inside the boosting loop instead of
  by neutralizing the target first. Each tree's leaf values are re-solved so
  its era-mean covariance with the (era-standardized) benchmark fits a budget.
  The budget caps the model's era-mean correlation with the benchmark and can
  be fixed (`0.0` is strictly orthogonal), scheduled across trees, or adaptive
  (`{"target_corr": c}`). Supports several benchmark columns and sample
  weights, on `GBMRegressor` and binary `GBMClassifier`. Off by default;
  default fits are unchanged.
- **Benchmark-aware split search** (`benchmark_mode="split"` or `"both"`):
  before each tree, removes from the gradients, within each era, the part of
  the benchmark direction that the budget leaves no room for, so trees look
  for signal the benchmark misses while the model's own exposure stays visible
  to later trees. For squared error with a zero budget this reproduces fitting
  the per-era neutralized target, without changing `y`; it also follows
  budgets, schedules and target correlations, and works for binary
  classification. `"both"` adds the exact leaf projection. An optional gain
  penalty (`benchmark_split_penalty`, off by default) can vary by depth.
  Steering rejects the quantile objective (use `benchmark_mode="leaf"` for
  quantile) and skips the binary auto policy's extra Newton steps.

## 1.1.1 (2026-12-31)

Two changes in this release can change results for existing code: missing
values at nodes that saw none in training now go to the larger child (see
*Changed*), and with a custom `eval_metric`, `best_score_` reports that
metric's value instead of the built-in validation loss (see *Fixed*).

### Added

- `benchmarks/numerai_scale.py`: an at-scale Numerai benchmark that trains,
  early-stops and tests on separate chronological era chunks with deep,
  heavily regularized trees for every library. Results are in
  `docs/benchmarks/numerai_scale_v1.md`.


- **A missing value that a node never saw in training goes to its larger
  child.** The split scan learns where missing values go from the node's own
  missing rows; when it has none, it used to send them left whatever the
  children's sizes. They now follow the child with more rows, which is closer
  to the node's average. Trees and leaves fitted on complete rows are
  unchanged; predictions change only for rows that reach such a node with a
  missing value. On Friedman #1 with 10% of test values missing and none in
  training, test RMSE drops from 3.75 to 2.11 (binary AUC 0.933 to 0.968).
  Where missing values are as common in training as at prediction the effect
  is neutral. The idea comes from hboost.

### Performance

- **Large nodes are partitioned in parallel.** A node of 50k rows or more
  used to sum its children's gradient statistics in parallel and then sort
  every row left or right on one thread. Each 4,096-row chunk now does both
  at once, in parallel, and the chunks are joined in order. Fits at 500k to
  1M rows are about 5-11% faster on 4 cores; trained models are bit-identical
  to before at any thread count. The idea comes from hboost's row splitting.

### Fixed

- **Deep trees stop at depth 16 instead of failing the fit.** Node ids are
  heap-indexed, so a tree can store splits down to depth 16. With
  `tree_growth="leaf"` and a large `max_depth` (for example 64, LightGBM-style
  unlimited), a branch could grow past that and the fit failed partway through
  with "local node_id ... exceeds supported tree-node slot limit 65536". Every
  tree builder (standard, vector-leaf multiclass and the joint multi-label
  ranker) now caps the depth at 16, so such a fit trains exactly like
  `max_depth=16`, and `max_depth_` reports 16. Models whose trees stay within
  depth 16 are unchanged.

- **`best_iteration_` and `best_score_` follow a custom `eval_metric`.** When
  an `eval_metric` callable drove early stopping, the model was cut back to the
  metric's best round, but `best_iteration_` and `best_score_` still described
  the round where the built-in validation loss was lowest, which could lie past
  the trees the model kept. `best_iteration_` is now the metric's best round
  and `best_score_` the metric's value there, as with XGBoost and LightGBM.

### Dependencies

- `serde` 1.0.230 and `pyo3` 0.29.3 in `Cargo.lock`.
- CI actions: `actions/checkout` v7, `actions/setup-python` v7,
  `codecov/codecov-action` v7.
- Development requirements: `pytest>=9.1.1`, `coverage>=7.14.3`,
  `pandas>=3.0.3`, `lightgbm>=4.6.0`, `catboost>=1.2.10`.

### Documentation

- The release checklist now says that publishing the GitHub release, not
  pushing the tag, starts the PyPI workflow, and that the upload waits for an
  approval in the `pypi` environment.

## 1.1.0 (2026-12-28)

1.1.0 is the first release after 0.12.10 and the first stable one; a 1.0.0
release was prepared but never published. This section covers everything merged to `main` since 0.12.10: the
1.1.0 bug fixes, an upgrade summary, July 2026 changes that were missing from
earlier notes, the changes made after the 1.0.0 readiness review, and the
readiness review itself (originally dated 2026-09-05).

### Fixed in 1.1.0

- **`predict_from_artifact` gave wrong predictions on ordinary input.** The
  artifact stored trees with bin-index thresholds but no record of the
  binning, so raw feature values were read as bin indices (results were often
  a single constant). `artifact_bytes` and `save_artifact` now include an
  optional `FeatureBinning` section (artifact section kind 16) with the
  quantile cuts, linear bounds or pre-binned flag, and `predict_from_artifact`
  uses it to match `predict` on raw values. Models whose encodings live only
  in the estimator (categorical features, multiclass classifiers, the
  `"rank"` binning strategy) now raise a `ValueError` that points to
  `load_model` or pickle. Artifacts exported before 1.1.0 keep the old
  behaviour (input read as bin indices) with a `UserWarning`; a feature
  binning section that is present but can't be read raises instead. `save_model`
  and pickle are unchanged.
- **`MultiLabelGBMRanker.feature_importances` raised in independent mode**
  (the default). It now averages each label's importances by feature, as the
  joint mode already did.
- **Native categorical splits misread numeric labels.** With
  `max_cat_threshold > 0`, a numeric value at prediction time was taken as
  the category's position in sorted label order even when the labels were
  numbers, so numpy input `7.0` meant "the 7th label" and DataFrame float
  columns and float list values never matched the label `"7"`. Numeric values
  are now looked up by value when the training labels are numbers, the rule
  target encoding already used. Non-numeric labels keep the positional
  convention.
- Native categorical lookup at prediction now keeps a missing value that was
  seen in training as its own category (training reads categories through
  `str()`, so it is the category `"nan"` or `"None"`), handles pandas nullable
  integer columns with `pd.NA`, and treats integers too large for a float as
  unseen categories instead of raising.
- Multiclass one-vs-rest target encoding gets the same label lookup fixes:
  pandas 3 `str` columns are matched by label, and a float-valued category
  column matches integer training labels.
- **Dependency security update:** `serde_json` is raised to 1.0.157 (minimum
  version in `alloygbm-core`) for RUSTSEC-2026-0649, -0650 and -0659. -0650
  (stack overflow on deeply nested JSON) matters here because the artifact's
  metadata header is JSON and artifacts can come from untrusted sources.
- Text columns with the pandas 3 default `str` dtype were cast to float when
  looking up categories at prediction time; they are now matched by label. A
  category label that is not found but reads as a number (a float-valued
  category column holding `3.0` against the training label `"3"`) is then
  looked up by value.

### Upgrading from 0.12.10

Defaults and return types that changed. Each can be restored explicitly
unless noted.

- **Rounds and learning rate are chosen automatically.** `n_estimators` and
  `learning_rate` default to `"auto"` (were `6` and `0.1`): the round count is
  picked by early stopping on `eval_set`, or on a seeded 10% holdout followed
  by a refit (see the user guide's *Automatic defaults* page). Pass
  integers to fix them.
- **`max_depth` defaults to `"auto"`** (was `6`): depth 4 for regression-family
  objectives under the auto policy, 6 otherwise. `get_params()["max_depth"]`
  now returns the string `"auto"`.
- **The auto training policy depends on the objective.** Binary
  classification: leaf `lambda_l2=3`, `min_child_hessian=0.1`,
  `row_subsample=0.8`, two extra Newton steps per leaf. Multiclass: leaf
  `lambda_l2=3`, `row_subsample=0.8`, split-score noise `1.0`. Regression:
  at least `min(20, rows/20)` rows per leaf, `row_subsample=0.8`. The
  implicit `min_split_gain` floor is gone. `training_policy="manual"` turns
  all of this off.
- **`continuous_binning_strategy` defaults to `"quantile"`** (was
  `"linear"`), with LightGBM-style greedy borders. Saved models keep their
  stored cuts.
- **Categorical target encoding is out-of-fold by default**
  (`categorical_encoding_folds=5`; `0` restores in-sample encoding).
  Multiclass fits encode one column per class.
- **`GBMRegressor.predict` and `GBMRanker.predict` return a 1-D
  `numpy.ndarray`** (were lists). `predict_from_artifact` still returns a list.
- **`predict_from_artifact` takes raw feature values** for artifacts exported
  by 1.1.0 (see *Fixed in 1.1.0*). Bytes exported by earlier versions are
  still read as bin indices, with a warning; re-export them from the fitted
  model to predict on raw values.
- **`GBMClassifier.predict_proba` is no longer rounded** to seven decimals.
- **MorphBoost `info_score_weight` defaults to `0.1`** (was `0.3`), and the
  blend is recalibrated (normalized gain inputs, horizon-scaled ramp).
- **DART:** `dart_max_drop` defaults to `5` (was `50`); new `dart_skip_drop`
  defaults to `0.5` (use `0.0` for the old always-drop behaviour).
- **Ranking:** `yetirank` is now the published CatBoost YetiRank; the old
  objective is `rank:ndcg_smoothed`. New `ranking_sigma` (default `1.0`),
  `lambdarank_truncation_level` (default `30`) and `lambdarank_normalize`
  (default `True`); pass `lambdarank_truncation_level=None` and
  `lambdarank_normalize=False` for untruncated, unnormalized LambdaMART.
- **Factor neutralization:** active `neutralization="split_penalty"` now
  standardizes exposures unless you set `factor_exposure_transform`.
- **The engine's training-loss acceptance gate is off** by default (it could
  stop fits after a few rounds); validation early stopping is unaffected.
- **`GBMClassifier` rejects string `objective=` values** with a message
  pointing to `GBMRegressor` or `GBMRanker`; a callable custom objective still
  works.

### July 2026 changes missing from earlier notes

These were merged after 0.12.10 and before the readiness review.

#### Added

- `poisson_max_delta_step` (default `0.7`) scales the Poisson Hessian by
  `exp(value)` to stabilize early log-link steps.
- `ranking_sigma`, `lambdarank_truncation_level` and `lambdarank_normalize`
  on `GBMRanker` and joint `MultiLabelGBMRanker`.
- `quantile_sketch_max_rows` (default `None`, exact) derives quantile cuts
  from a deterministic row sample on large data; `feature_quantile_cut_methods_`
  reports `"exact"` or `"sketch"` per feature.
- `factor_exposure_diagnostics_` reports post-fit prediction exposure
  (`prediction_exposure_dot`, `_abs`, `_l2`).

#### Fixed

- `row_subsample < 1` and `boosting_mode="goss"` updated the committed
  predictions only for the sampled rows, which badly underfit; DART fits
  could stop after a few rounds.
- GLM baselines and losses accumulate in f64.
- Linear leaves: conditioning of the leaf solve and the choice of path
  regressors (#95, #106). Later, #156 solved the intercept jointly with the
  slopes and added a slope prior (1.0 x the leaf Hessian sum), so a leaf now
  holds an intercept plus at most 7 slopes; on the 67-task dev suite, linear
  leaves went from a 1.137 loss ratio against constant leaves to 0.999.
- With `leaf_model="linear"` and a categorical feature, the validation curve
  used binned values, so early stopping and automatic rounds stopped after a
  handful of trees (#153).
- `min_data_in_leaf` is enforced inside split scans, not only after a split is
  chosen.
- Joint native categorical columns must be dense integer IDs with at most 64
  categories.
- Model metadata JSON is decoded by key with `serde_json`; unknown fields are
  skipped.
- Artifact loading rejects oversized section tables, payload lengths and
  per-tree node counts before allocating.

#### Performance

- Native training, prediction, SHAP and callback training release the Python
  GIL.
- Faster quantile cut derivation, ranking gradients, joint gradients, factor
  projection and split-penalty scans, predictor traversal, weighted quantile
  leaf refinement and Python metrics; level-wise node training runs in
  parallel; scalar histograms use struct-of-arrays storage; the binned matrix
  is no longer stored twice.

### Changes since the 1.0.0 readiness review (September to December 2026)

#### Added

- **Per-round `fit(callbacks=...)` and Optuna pruning.** `GBMRegressor`,
  `GBMClassifier`, `GBMRanker` and independent-mode `MultiLabelGBMRanker`
  accept `callbacks`, called after every boosting round with an
  `alloygbm.callbacks.CallbackEnv` (round, training/validation loss,
  `eval_metric` value, automatic-rounds phase). A truthy return stops training
  (stop reason `CallbackRequested`; the best validation round is kept when
  `early_stopping_rounds` is set); an exception aborts `fit` and propagates
  unchanged. `alloygbm.integration.optuna.AlloyPruningCallback` reports each
  round to an Optuna trial and raises `optuna.TrialPruned` (Optuna stays an
  optional dependency). Adds `alloygbm.callbacks.record_evaluation`, the
  engine `RoundObserver` trait (`Trainer::with_round_observer`), and a
  tuning guide (`docs/user/tuning.md`) covering scikit-learn search tools,
  Optuna, Ray Tune, FLAML and Hyperopt. Fits without callbacks, or whose
  callbacks never stop, are byte-identical to before. Joint-mode
  `MultiLabelGBMRanker` rejects `callbacks`.

- **Tail-aware 8-bit quantile binning (`tail_bin_fraction`, default `0.0`).**
  Reserves up to `tail_bin_fraction` (in `[0.0, 0.5]`) of the data-bin budget
  for the extreme lower and upper 2% tails (fixed 2% tail mass per side) under
  `continuous_binning_strategy="quantile"`, keeping total bins within
  `continuous_binning_max_bins` (`u8` storage unchanged at 256). Improves
  tail-sensitive heavy-tailed regression and imbalanced classification, while
  reducing bulk resolution when signal lives in the middle of the distribution
  (see `docs/benchmarks/tail_bin_fraction_v1.md`). Default `0.0` is
  byte-identical to before.
- **Minimal Variance Sampling (`boosting_mode="mvs"`, `mvs_reg`).** Adds CatBoost-style importance sampling across single-output, multiclass, ranking, and joint multi-label trainers. Each row's weight is `sqrt(sum_k g_k^2 + lambda * h^2)` (gradients summed over outputs, `h` the Hessian); `mvs_reg=None` sets `lambda = sum(g^2) / sum(h^2)` (floored at 1e-6) each round. Rows are kept with probability `min(1, weight / threshold)`, the threshold solved so the expected sample size is `row_subsample * n`, and kept rows are reweighted by the inverse probability. Emits a `UserWarning` when `boosting_mode="mvs"` is a no-op (`row_subsample=1.0` under `training_policy="manual"` or the joint trainer). Zero artifact format changes.
- **Era Splitting & Directional Era Splitting (`era_split_mode`, `era_split_buckets`, `era_split_min_eras`, `era_split_beta`, `era_split_directional_power`, and `fit(..., eras=...)`).** Evaluates split quality across era buckets (`"none"`, `"mean"`, `"boltzmann"`, `"directional"`, `"directional_gain"`) to favor features whose signal persists across time/regimes. `"directional"` is recommended for regime-shift panels; `"mean"` typically underperforms `"none"` on shifted panels. Opt-in only (3–9× slower fit because per-era histograms are rebuilt without subtraction); default `era_split_mode="none"` is byte-identical to prior releases. Zero artifact format changes.
- **Spectral exposure-penalty neutralization (`neutralization="exposure_penalty"`, `neutralization_per_era`).** Adds a spectral-normalized, LR-damped linear exposure penalty using `factor_penalty` as λ, supporting both explicit `factor_exposures` and feature-only mode (skipping native and target-encoded categoricals) plus per-era neutralization via `time_index`. For fixed global exposures, `per_round_gradient` remains stronger; `exposure_penalty` is intended for per-era rotating factors or neutralizing against model features. Note: quantile leaf refinement is currently skipped when `exposure_penalty` is active (can affect quantile calibration). Saved models record the `exposure_penalty` settings (λ, per-era, feature-only) in a new optional `ExposurePenaltyMetadata` artifact section (kind 15) that earlier 1.x readers skip.

- Optional fit-time `time_limit` for regression and classification. A monotonic budget includes Python/native preparation and automatic-round phases; native training stops at complete-round boundaries and reports `TimeBudgetReached`. `None` preserves unrestricted model bytes.

- **Prediction intervals: `alloygbm.conformal.LoBoost` and `SplitConformal`.**
  Wrap a fitted regressor, `calibrate(X_cal, y_cal, alpha)` on held-out rows,
  then `predict_interval(X)` returns `(lower, upper)` with finite-sample
  marginal coverage. LoBoost (Santos et al., arXiv 2602.22432) groups
  calibration rows by the leaves they share along the boosting path, so widths
  adapt to the region a row falls in. On the 33 dev-suite regression tasks
  (3 seeds, alpha = 0.1) it covers 90.5% of test rows, cuts the mean interval
  score to 0.94x split conformal's (lower on 23 of 33 tasks) and raises
  worst-slab coverage from 0.84 to 0.88; against conformalized quantile
  regression with two `objective="quantile"` models its pooled interval score
  is 0.95x, but CQR is lower on 22 of 33 tasks, so LoBoost's edge is cost
  (about 0.05 s of calibration instead of two extra fits) and small or
  irregular data. New API only; training and the artifact are unchanged.
- **`apply(X)` on single-output estimators** returns the leaf index each row
  reaches in every tree (`(n_samples, n_trees)` int32, numbered per tree like
  LightGBM's `pred_leaf`), backed by a new `Predictor::predict_leaf_dense`.
- **Experimental grow-then-refine wrapper: `alloygbm.refit`.**
  `RefitGBMRegressor` / `RefitGBMClassifier` fit a normal model, then turn
  its numeric splits into sigmoids and refit every leaf value of every tree
  jointly (L-BFGS, pulled toward the boosted values). The pull strength and
  temperature are chosen on a 20% holdout, and the plain model is kept unless
  a refit beats it by 0.5% or the ensemble has more than `max_refit_leaves`
  (500k) leaves. On generated held-out families plus four sklearn datasets
  (nothing from TabArena/OpenML, main's defaults as the base) test RMSE fell
  7.7% over 22 regression datasets (10.7% at 600 rows, 4.3% at 6,000;
  CatBoost's defaults 11.4%) and log loss 4.6% over 18 classification
  datasets (all 18 better; CatBoost 3.1%). One dataset got worse by more
  than 0.1% (friedman3 at 6,000 rows, +3.4%). On main with the new
  regression defaults the regression gain is 7.5% (CatBoost 7.7%).
  Fitting costs roughly 3-20x a plain fit and soft prediction 2-4x plain
  prediction: each refit routes the rows once and reuses the stored leaf
  weights, L-BFGS is preconditioned by the Hessian diagonal, and the
  settings search warm-starts along its path (same picks, 3-17x faster
  than the first version). Opt-in and not exported at top level; the
  soft passes and leaf refit run in a new `alloygbm_predictor::soft`
  module, and `Predictor::tree_arrays()` exports the fitted trees as flat
  arrays.

- **`quantized_grad` / `quantized_grad_bits` (opt-in).** Quantized-gradient
  histograms, the equivalent of LightGBM's `use_quantized_grad`: each tree's
  gradients and Hessians are stochastically rounded to 2-8 bits and histograms
  are built by integer accumulation, while leaves are still fitted from the
  float gradients. On the 68-task dev suite (4 bits, equal rounds) loss ties on
  binary and multiclass and is 1% lower on regression, with fits 1.06x slower;
  on wide five-level data (Numerai-like, 200k x 300) fits take 0.92x the time.
  Off by default and byte-identical when off.
- **SketchBoost split scoring for vector leaves: `multiclass_sketch` and
  `multiclass_sketch_dim` on `GBMClassifier`.** Vector-leaf trees can score
  their splits on a few columns derived from the K class gradients
  (`"random_projection"`, `"random_sampling"` or `"top_outputs"`, Iosipoi &
  Vakhrushev 2022) instead of all K, while leaves still solve on every class.
  Off by default; setting it selects vector leaves. On 8 many-class datasets
  (10 to 100 classes, defaults regime, 5-fold) a one-column random projection
  lowered log loss 5.8% against the current default (shifted geometric mean),
  with the largest gains on small many-class data (movement_libras −21%,
  soybean −16%, micro-mass −11%, each also ahead of plain vector leaves) and
  helena (100 classes) −0.8% at 31% less fit time; mnist fit 50% faster at
  equal loss. It lost on krkopt (+4.7%) and volkert (+0.9%).
- **`multiclass_strategy` (`"auto"`, `"per_class_trees"`, `"vector_leaves"`)
  and `multiclass_hessian` on `GBMClassifier`.** Vector leaves grow one tree
  per round for multiclass softmax, scoring splits on the sum of per-class
  Newton gains and storing one Newton step per class in each leaf; the tree is
  saved as K per-class trees with one shared structure, so prediction, SHAP
  and saved models are unchanged. `multiclass_hessian="full"` solves vector
  leaves with the full softmax Hessian (at most 16 classes);
  `"abs_residual"` uses `|p - y|` as the Hessian. On the 38 PMLB multiclass
  datasets (matched regime, 5-fold × 2) vector leaves are 2.1% behind
  per-class trees on log loss (4 wins, 12 losses; full Hessian 1.8%, 6/10)
  at about twice the fit time, winning on the wider, many-class sets
  (movement_libras −9%, mnist −14%, krkopt −2%). The default, `"auto"`,
  picks vector leaves under `training_policy="auto"` with at least 10 classes
  and 1,000 training rows, and per-class trees otherwise (the previous
  behaviour); the choice is in `multiclass_strategy_`. In a learning-curve
  sweep at default settings (14 datasets, 500 to 20k rows) the rule switched
  18 cells, lowering log loss 3.6% on average (15 wins: mnist −13 to −17%,
  helena −2 to −4%, volkert −1 to −3%, krkopt −1 to −3%) at about twice the
  fit time; the cells it leaves alone would have lost 1.7% with vector
  leaves. `n_estimators="auto"` doubles its round cap (to 4,000) for vector
  leaves, which need about twice the rounds.
- **Opt-in bounded log-link Hessians: `glm_hessian="bounded"`.** Poisson,
  Gamma and Tweedie use XGBoost's bounded-step pseudo-Hessians
  (dmlc/xgboost#12538), which cap each Newton leaf step and replace
  `poisson_max_delta_step` (ignored in this mode). On the dev suite's
  non-negative regression tasks it lowers test RMSE 3.4% (Poisson) and 3.5%
  (Gamma) and ties on Tweedie, and it makes `learning_rate=0.3` safe: with exact
  Hessians that rate costs 15% on Gamma and 26% on Tweedie, with bounded ones
  it fits in 0.37–0.48× the time at roughly baseline loss. Default stays
  `"exact"` until the held-out run. See `docs/benchmarks/leaf_math_v1.md`.
- **Opt-in gradient-regularized Newton: `grn_strength` and `grn_form`.** Each
  round adds `grn_strength · sqrt(rms(g))` to the leaf solve (Mishchenko
  2023), either to the L2 term (`"per_leaf"`) or to every row's Hessian
  (`"per_row"`), so the damping fades as the fit converges. It is meant for
  custom losses whose Hessian can vanish: a Charbonnier objective at learning
  rate 1.0 diverges with plain Newton and converges with `"per_row"`. On the
  built-in log-link objectives it ties at the default learning rate. Single-
  output estimators and multiclass `GBMClassifier`; not
  `MultiLabelGBMRanker(multi_label_mode="joint")`. `diagnostics_per_round_`
  reports each round's `grn_lambda`.
- **`random_strength` on every single-output estimator and multiclass
  `GBMClassifier`.** It sets the split-score noise strength (CatBoost's
  `random_strength`) under either training policy: `None` (default) keeps the
  policy's choice (1.0 for auto multiclass, otherwise off), `0.0` turns it off,
  and a positive value turns it on for any objective. Not supported by
  `MultiLabelGBMRanker(multi_label_mode="joint")`. `resolved_training_policy_`
  now also reports `split_noise_strength`. Saved wrapper metadata from before
  this change still loads, with `split_noise_strength=None`.
- `benchmarks/default_quality.py`: every library at its own defaults, multi-seed,
  normalized loss, and a paired gate (`compare --gate`) for default changes.
  It also has an `alloy-fixed` arm (the old 100 rounds at 0.1), a
  `--max-depth` option that caps every library's depth for depth sweeps, and a
  total fit-seconds row.
- `benchmarks/auto_rounds_variants.py`: the design sweep behind
  `n_estimators="auto"`.

#### Changed

- **Better regression defaults under the auto policy.** Regression leaves
  now need `min(20, rows / 20)` rows (was 1 below 1,024 rows, then 4-16),
  rows are subsampled at 0.8 at every size (was 0.9 from 2,048 rows), and
  small, wide data no longer stops at 96 rounds. Chosen on generated tune
  families and scored once on separate held-out families: test RMSE fell
  3.5% (geomean, 19 of 22 datasets better, worst +1.3%), level with
  LightGBM's defaults and ahead of XGBoost's; CatBoost's defaults are still
  about 9% ahead. Explicit `min_data_in_leaf` / `row_subsample` still win;
  classification and ranking are unchanged.
  `ALLOYGBM_EXPERIMENT_LEGACY_REGRESSION_POLICY=1` restores the old rules.
  See docs/benchmarks/regression_defaults_v1.md.
- **`max_depth` defaults to `"auto"`.** It resolves to 4 for regression
  objectives under the auto training policy (standard training, constant
  leaves) and to the previous 6 everywhere else, including all classifiers
  and ranking objectives; an explicit integer still wins and `max_depth_`
  reports the depth used. With the regression rules above, held-out test
  RMSE is 4.4% lower than the old defaults (20 of 22 datasets better),
  1.3% lower than LightGBM's defaults and 7.5% lower than XGBoost's;
  CatBoost's defaults stay about 8% ahead. `get_params()["max_depth"]` now
  returns `"auto"` unless set.

- **Categorical target encoding is out of fold by default
  (`categorical_encoding_folds=5`).** Each training row is encoded from the
  other four folds, so rare categories no longer hand a row its own label;
  prediction still uses every training row's statistics. Multiclass
  classifiers now encode each target-encoded column as one column per class
  instead of the mean class index, which ordered nominal labels arbitrarily.
  On synthetic categorical tasks (3 seeds) test loss fell from 0.601 to 0.572
  (binary, 2,000 Zipf levels), 1.015 to 0.952 (5-class, 40 nominal levels) and
  1.123 to 1.104 (regression RMSE). On a well-populated 40-level binary task it
  rose about 0.7% (0.573 to 0.577). `categorical_encoding_folds=0` restores the
  previous encoding; time-aware encoding is unchanged.

- **`n_estimators="auto"` picks the round count on the newest periods when
  `fit` gets `time_index`.** Before, a fit given `time_index` (without
  `eval_set`) fell back to the fixed 100 rounds at `0.1`. It now holds out
  the latest whole periods (at least 10% of rows) instead of random rows,
  then refits on every row. A random holdout of time-ordered rows leaks,
  because neighbouring periods look alike, and it picked 9 to 36 times too
  many trees. On rolling-origin tests (5 seeds × 5 folds) elec2 log loss
  fell 24% and Beijing PM2.5 MSE fell 9.2%, both 25/25 folds with 95%
  intervals clear of zero and fits 8 to 22 times faster. Weather, household
  power and i.i.d. synthetic panels were unchanged within noise.
  `auto_rounds_["holdout_split"]` records `"random"` or `"latest_periods"`.
  `categorical_time_aware=True` fits keep the fixed defaults. See
  `docs/benchmarks/time_holdout_v1.md`.

- **`ranking_objective="yetirank"` is now the published YetiRank; the old
  objective is `rank:ndcg_smoothed`.** Retraining with `"yetirank"` gives
  different models from v1.0.0. The new objective follows Gulin et al. as
  CatBoost implements it: Logistic noise on the scores, 10 noisy rankings
  per query per round, pairs only between neighbours in each noisy ranking,
  weighted by label gap times a 0.85 position decay, and a pairwise logistic
  loss on the clean scores. The objective that shipped as `"yetirank"` was
  LambdaMART NDCG over all pairs on uniform-noise-smoothed scores; it is
  unchanged as `ranking_objective="rank:ndcg_smoothed"`, so pass that to
  reproduce earlier results. Saved models load and predict exactly as before:
  rankers store raw-score trees and the artifact's objective name only picks
  the identity post-transform. At default settings the new objective ties or
  beats the old one on three small ranking sets and trails it by 0.009
  NDCG@10 on an MSLR-WEB10K slice, fitting 4x faster there; with
  `lambda_l2=100` both reach 0.497. See `docs/benchmarks/yetirank_v1.md`.

- **Multiclass auto policy: leaf L2 3, row subsample 0.8 and split-score
  noise.** Under `training_policy="auto"`, multiclass softmax now uses leaf L2
  3 (was 1), row subsample 0.8 at every size (was none below 2,048 rows), and
  new random split-score noise of strength 1. The noise works like CatBoost's
  `random_strength`: each feature's best candidate competes on a randomly
  perturbed gain, so close features take turns across trees, while the
  chosen split keeps its true gain. On a 38-dataset PMLB multiclass dev suite
  (matched depth 6, lr 0.05, early stopping) loss vs CatBoost went from 1.095
  to 0.991. Manual policy and other objectives are unchanged.
  `ALLOYGBM_EXPERIMENT_SPLIT_NOISE_STRENGTH` overrides the strength. See
  `docs/benchmarks/multiclass_gap_v1.md`.

- **Better binary classification on small data.** Under
  `training_policy="auto"`, binary classifiers now use leaf `lambda_l2 = 3.0`
  with a minimum child Hessian of 0.1 (was 1.0 and no L2), row subsample 0.8
  at every size, and two extra Newton steps on each leaf after a tree is
  built. The old Hessian floor capped how confident the model could get. On
  a 51-cell small-data binary dev suite (PMLB, no OpenML-CC18 overlap) test
  log loss falls 12.6% (geomean; 26 wins, 2 losses) and moves from 1.13x to
  0.99x CatBoost's; on 26 larger dev tasks it is unchanged. Fits run more
  rounds before early stopping and each round costs about 15% more. See
  `docs/benchmarks/binary_small_data_v1.md`.
- **`n_estimators` and `learning_rate` default to `"auto"`: the round count
  is chosen by early stopping.** On `GBMRegressor`, `GBMClassifier` and
  `GBMRanker` under `training_policy="auto"`, a fit without `eval_set` holds
  out a seeded 10% of the rows (stratified by class, whole groups for
  rankers), trains at learning rate 0.05 for up to 2,000 rounds with patience
  50 and a 0.1% relative tolerance, then refits on every row for the chosen
  count × 1/(1 − share held out), usually 1/0.9. With `eval_set`, that set drives the early stopping and there
  is no refit. `auto_rounds_` and `learning_rate_` record the choice. An
  integer `n_estimators` trains exactly as before (learning rate 0.1 unless
  set); manual policy, continued training, DART, MorphBoost, learning-rate
  schedules, custom objectives and some no-`eval_set` cases (neutralization,
  time-aware categorical encoding, under 50 rows) keep the old 100 rounds at
  0.1, as does `MultiLabelGBMRanker`. (A later change replaced the original
  `time_index` fallback with a latest-periods holdout; see above.) `early_stopping_rounds` no longer requires
  `eval_set` when `n_estimators="auto"`; it sets the holdout's patience. On
  the default-quality suite AlloyGBM's test loss improves 8% at default depth
  (paired Wilcoxon p < 1e-4, 17 of 19 datasets better, no significant
  regression) and 14% / 6% at depth 4 / 8, putting its defaults ahead of
  LightGBM and XGBoost at every depth tried. Default fits cost about 7.6 times
  as long on those small datasets; `n_estimators=100, learning_rate=0.1`
  restores the old behaviour. See `docs/benchmarks/auto_rounds_v1.md`.

- **The auto training policy is objective-aware and no longer depends on the
  target's units.** Under `training_policy="auto"`, binary classifiers got
  `min_child_hessian = 1.0` (tapered below 64 rows) and multiclass classifiers
  leaf `lambda_l2 = 1.0`; later entries above replaced these with binary
  `lambda_l2 = 3.0` plus `min_child_hessian = 0.1`, and multiclass
  `lambda_l2 = 3.0`. The implicit absolute `min_split_gain` floor is
  gone for every objective. The small-wide regression L2 rule now looks at the
  data's shape only. A nonzero `lambda_l1`, `lambda_l2` or
  `min_child_hessian` disables the auto values; `training_policy="manual"` is
  unchanged and turns them all off. On the new default-quality suite this improves AlloyGBM's
  defaults by 18% (geometric-mean test loss, 5 seeds, paired Wilcoxon
  p = 0.003): `breast_cancer` log loss falls about 5x and `wine` about 3.6x.
  Model outputs under `auto` change; see
  `docs/benchmarks/default_quality_v1.md`.

- **Quantile binning chooses borders greedily, in the style of LightGBM's
  `GreedyFindBin`.** A feature with no more distinct values than data bins gets
  one bin per value; otherwise heavy values get their own bins and the rest of
  the budget is spread over the remaining rows. Borders sit halfway between
  neighbouring training values. Equal-frequency cuts wasted most of the budget
  on skewed or discrete features (48 of 255 bins on a Zipf feature). On the
  default-quality suite `skewed_discrete` improves 17% with no significant
  regression, and AlloyGBM's normalized geomean moves from 1.236 to 1.215
  (LightGBM 1.222). A side effect is that `feature_bundling="exact"` now
  bundles nonnegative sparse columns under the default `"quantile"` strategy.
  Models fitted before this change keep their stored cuts and predict exactly
  as before; `ALLOYGBM_EXPERIMENT_EQUAL_FREQUENCY_BINS=1` restores the old cuts
  for new fits. See `docs/benchmarks/greedy_borders_v1.md`.

#### Fixed

- **Category labels that look like huge numbers no longer crash `fit`.** A
  label such as `"7e46"` or `"3E44"` parses as a finite Python float, so its
  row-matrix placeholder passed the finite check but overflowed to infinity
  when cast to f32, and the native side rejected the row ("must not be
  infinite"). This hit `kdd_cup_09_appetency` on TabArena. Placeholders outside
  the f32 range now map to `0.0`, like NaN and `"inf"` labels already did.
  Categorical columns are rebinned from their string values, so the
  placeholder never decides their splits. Placeholders that fit in f32 are
  kept as before (the native side also scans them when it checks whether the
  matrix is already pre-binned), so existing models and predictions are
  byte-identical.
- **`feature_importances()` paired names with the wrong scores.** The native
  importances come back sorted by score, but names were assigned by that
  sorted position, so a column could be reported with another column's
  value. Names are now mapped by feature index. For multiclass models with
  one-vs-rest encoded columns, signed per-class SHAP is folded back to the
  input column before taking mean |SHAP|.
- **Multiclass models saved before this release** that use native
  categorical splits still load and predict as saved, and Python
  `save_model()` / pickling still work because they copy the original
  artifact bytes. Rebuilding the native artifact from such a model, or
  continuing training from it (`init_model` / `warm_start`), now raises a
  clear "retrain" error, because their category sets were never stored.
- **Automatic rounds ignored explicit category values on its validation
  rows.** With `n_estimators="auto"` and `categorical_feature_values(_list)`,
  the internal holdout passed the explicit values for its training rows only
  and re-read validation categories from the raw `X` column, so early
  stopping could pick the round count from wrongly encoded features. The
  validation rows now keep their explicit values and are mapped with the
  training rows' statistics only.

- **Multiclass native categorical splits predicted near chance.** The
  multiclass artifact never wrote the `NativeCategoricalSplits` section, so
  prediction routed categorical splits by a bare bin index. Multiclass fits
  with `max_cat_threshold > 0` now save and reload the category sets; on a
  5-class task with a 40-level category, test log loss fell from 1.575 to
  0.947.

- **Quantile leaf refinement now counts NaN and categorical rows in the
  right leaf.** The pass that resets quantile leaves to the empirical
  quantile of their residuals sent every row left when its bin was at or
  below the split threshold. That ignored the split's learned missing
  direction and native categorical bitsets, so leaves were refined on rows
  the predictor sends elsewhere. It now uses the same routing rule as
  prediction. Affects `objective="quantile"` on regressors and rankers,
  including joint `MultiLabelGBMRanker`, when features have missing values
  or `max_cat_threshold > 0`.

- **Integer-valued features above the bin range no longer fail to fit or
  lose splits.** A feature matrix whose values were all non-negative integers
  was always treated as already-binned data. Values above 65,535, such as
  prices, counts or IDs, failed with "value at index N exceeds max supported
  bin"; values from 255 up to 65,535 trained silently wrong, because 255 fell
  in the missing-value bin and larger values were never split on (this also
  hit 8-bit pixel data). Integers are now taken as bins only when every
  value is at most `continuous_binning_max_bins - 2`, the top data bin;
  anything larger gets the usual continuous binning. The default 256 bins
  also now use the compact 8-bit bin storage, as intended (the threshold
  was off by one).
- **Target-encoded categoricals now predict correctly.** A categorical column
  trained with target encoding (the default, `max_cat_threshold=0`, or any
  column above the threshold) was fed to `predict()` as its raw category
  values instead of the bins it was trained on, so predictions ignored the
  column even on training rows, and `eval_set` rows were binned
  inconsistently too. Training now stores each such column as bins ordered
  by encoded value, keeps the category→bin mapping on the model (saved by
  `save_model` and pickle), and applies it at prediction and to `eval_set`.
  Unseen categories get the bin of the global target mean. Columns with
  more distinct encodings than bins no longer fail ("encoded cardinality
  exceeds supported max 256"); neighbouring encodings share bins instead.
  Models saved by earlier builds load as before but keep the old behavior
  until refit.
- A feature with `feature_weights` 0 could still be split on when no
  positively weighted feature had positive gain. It is now never a split
  candidate.

#### Performance

- **Gauss-Legendre Quadrature TreeSHAP** (`crates/shap`): replaces polynomial-expansion `unwind`/`extend` recursion with exact Gauss-Legendre quadrature for trees with unique feature depth `<= 64` (falling back automatically to the existing exact polynomial path for deeper paths). Delivers ~4.6x faster `shap_values` and ~61–64x faster `shap_interaction_values` with exact numerical parity (`max_abs_diff = 0.0`).
- **Safe-Rust QuickScorer CPU evaluator** (`crates/predictor`): accelerates batch `predict` / `predict_proba` (including multiclass dense paths) on eligible scalar ensembles with a feature-outer L1-tiled bitmask scan (`unsafe_code = "forbid"`, zero new dependencies). It applies to ensembles of at least 16 trees whose trees each have at most 64 leaves, with no categorical bitset splits and no linear leaves. Caches are built lazily via `OnceLock` on the first batch of at least 8 rows, so single-row, SHAP and leaf-index callers pay no load-time cost. Delivers ~1.6–1.7x end-to-end batch speedups with bit-exact parity (`max_abs_diff = 0.0`).

- **Wide data with mostly-constant columns fits about twice as fast.** When
  one bin holds at least 80% of a feature's rows, histograms skip it and fill
  it as the node total minus the other bins, and large nodes walk only that
  feature's other rows. On the 14 sparsest dev-suite tasks default fits take
  0.70× the time (fabert 0.43×, QSAR 0.49–0.54×) with loss unchanged within
  noise (geomean ratio 1.0005). Models differ from before only in float
  rounding. See `docs/benchmarks/fit_speed_v4.md`.
- **Dense and multiclass fits take 0.72–0.84× the time, with bit-identical
  models.** The multiclass softmax normalizer is computed once per row
  instead of once per class (helena, 100 classes: 108 s to 15.6 s for 100
  rounds); rows are partitioned through a per-split direction table without
  a per-row branch; the out-of-bag replay walks an index tree instead of a
  hash map; the split scan skips threshold chunks that cannot win; the
  row-sample pivot is found by bucketing; and row-wise gradients and binary
  log loss run in parallel with serial-order sums. See
  `docs/benchmarks/fit_speed_v3.md`.
- **Wide, low-cardinality data fits about twice as fast, with bit-identical
  models.** Each feature's histogram is now sized to the bins it actually
  uses instead of the full `max_bin` width, so a 0/1 column no longer pays
  for 255 empty slots at every node. A 3,000 × 1,000 mostly-binary matrix
  fits in 0.46× the time (1 thread); dense continuous data is unchanged. See
  `docs/benchmarks/fit_speed_v2.md`.
- **Faster fits with bit-identical models.** The split search skips
  thresholds whose left statistics did not change (empty bins) and the
  second missing-value pass when a node has no missing rows; the histogram
  kernel dispatches on bin width once per column; and the auto-rounds
  holdout now stops in the engine under its own 0.1% relative rule instead
  of training out the flat tail (new
  `TrainParams::early_stopping_relative_tolerance`, default off). On the
  default-quality suite total fit time falls 29% with auto rounds and 36% at
  100 fixed rounds (depth 6; 19%–43% across depths 4 to 8), with every test
  loss identical to the previous build. See `docs/benchmarks/fit_speed_v1.md`.

#### Documentation

- **Documentation rewritten against the current code.** The Read the Docs
  site now renders the Markdown user guide in `docs/user/` directly (MyST),
  replacing the hand-maintained reStructuredText copies that had drifted from
  it; the site configuration moved to `docs/conf.py`, the changelog replaces
  the separate release-notes page, and CI builds the site with warnings as
  errors. New pages: automatic defaults, a complete parameter reference, data
  handling, saving models, specialized training modes, and the experimental
  refit stage. Corrected claims include: 1.0.0 was never published to PyPI;
  `lambdarank_normalize` defaults to `True`; the two categorical index
  parameters are mutually exclusive; `tree_growth="leaf"` requires
  `max_leaves`; `training_mode="auto"` and `"manual"` both use the standard
  split criterion; purged splits train on periods both before and after the
  test block; early stopping monitors the objective's own loss;
  `warm_start` adds `n_estimators` rounds; `feature_bundling="exact"` works
  with the default quantile binning; SHAP interactions are supported for
  every model type. Pages that described the three bugs fixed in 1.1.0
  were updated when those fixes landed.

### 1.0.0 readiness review (July to September 2026, never released)

These notes were written for a 1.0.0 release planned for 2026-09-05; that
release was not tagged or published, and some of the defaults below were
changed again afterwards (see *Upgrading from 0.12.10* above). "Was" values
refer to the state of `main` at the time, not necessarily to 0.12.10.

**Planned as the first stable release.** AlloyGBM's public API, artifact format, and
determinism guarantees are now covered by semantic versioning: breaking changes
require a major version. See "Stability guarantees" below for exactly what is
and is not covered.

This release is the outcome of three review passes (see `docs/reviews/`) that
audited the whole workspace for correctness, efficiency, and release
readiness. It carries four deliberate breaking changes to defaults — each one
because the old default was measurably the wrong choice — and fixes three
defects that could silently degrade model quality.

#### Stability guarantees

Covered by semantic versioning from this release onward:

- The public Python API: `GBMRegressor`, `GBMClassifier`, `GBMRanker`,
  `MultiLabelGBMRanker`, `alloygbm.evaluation`, `alloygbm.validation`, and
  their constructor parameters, fitted attributes, and method signatures.
- The binary artifact format (`AGBM` magic, versioned sections). A v1.x
  artifact will be readable by any later 1.x release.
- Determinism: a fixed `seed` with `deterministic=True` produces byte-identical
  artifacts across repeated fits **and across thread counts** (`n_jobs`).

Explicitly *not* covered:

- The Rust crates (`alloygbm-core`, `-engine`, `-backend-cpu`, `-predictor`,
  `-shap`, `-categorical`) are internal implementation detail and are not
  published to crates.io. Their APIs may change in any release.
- Exact floating-point model *values* across releases. Algorithmic fixes and
  optimizations may shift predictions; quality is guarded by the benchmark
  gates rather than by bit-exact reproduction across versions.
- Parameters documented as experimental (currently `dro_robust_split`).


#### Changed (breaking, v1.0 readiness review)

- **`n_estimators` now defaults to `100`** (was `6`) on `GBMRegressor`,
  `GBMClassifier`, `GBMRanker`, and the `MultiLabelGBMRanker` joint bridge.
  A default construction previously trained a nearly-untrained model. (Since
  replaced by `n_estimators="auto"`.)
- **`lambdarank_truncation_level` now defaults to `30`** (was `None`) for
  `rank:ndcg`, matching LightGBM. All-pairs LambdaMART is `O(n^2)` per query
  group. On 50 groups of 2,000 documents: 3.65s/NDCG 0.9901 all-pairs vs
  2.05s/NDCG 0.9735 truncated (LightGBM: 0.47s/NDCG 0.9727). This is a
  speed/quality trade -- pass `None` to restore all-pairs scoring.
- **`dart_skip_drop` added, defaulting to `0.5`** (LightGBM's `skip_drop`),
  so DART rounds now skip dropout half the time instead of always dropping.
  On California housing (200 rounds): 1.21s/RMSE 0.6241 -> 0.77s/RMSE 0.4815,
  beating LightGBM DART's 1.18s/RMSE 0.5238. `dart_skip_drop=0.0` reproduces
  the previous behaviour.
- **`lambdarank_normalize` now defaults to `True`** (was `False`), matching
  LightGBM's `lambdarank_norm`. Per-query lambda normalization keeps queries
  with very different document counts contributing comparably. Measured
  NDCG@10: `california_ranking` 0.6547 -> 0.7674 (moving AlloyGBM from last to
  second, ahead of LightGBM and CatBoost); uniform 50-document groups 0.9649
  -> 0.9697. Pass `False` for the unnormalized objective.
- **`GBMClassifier.predict_proba` no longer rounds to 7 decimals.** The
  rounding manufactured exact-zero probabilities without renormalizing;
  multiclass rows are now renormalized in float64 instead.
  `predict_log_proba` is now exactly `log(predict_proba)`, including `-inf`
  on a true zero, per the sklearn contract.

#### Fixed (v1.0 readiness review)

- **Quantile binning merged the two highest quantiles.** Cut selection received
  the full `max_bins` budget, so the default 256 produced 255 cuts addressing
  256 intervals while only 255 data bins exist — the top slot is reserved for
  missing values. Quantization clamped the highest interval into its
  neighbour, so the two highest quantiles shared one bin. Cut selection now
  receives `max_bins - 1`. Quantile is the default strategy, so this changes
  models trained on continuous features; previously saved models are
  unaffected, because their borders are stored in the model and the clamp is
  retained for them.
- **Thread count could change the trained model.** Partition gradient
  statistics were reduced in chunks whose width was derived from
  `rayon::current_num_threads()`, so the summation order -- and therefore node
  statistics and leaf values -- varied with `n_jobs`. Fits from roughly 100k
  rows upward produced genuinely different artifacts at different thread
  counts, contradicting the determinism guarantee published above. The chunk
  width is now fixed and independent of the thread count; the fix is
  performance-neutral. It survived until now because the existing
  thread-invariance tests use ~1,000 rows, where the drift stays below the last
  mantissa bit of every leaf value -- regression tests at 100k rows (Python)
  and on adversarially-scaled gradients (Rust) now cover it.

- **Piecewise-linear leaves could diverge with `lambda_l2=0`.** A
  near-singular `XᵀHX` passed the positive-definiteness and diagonal-ratio
  guards (both inspect only the diagonal), so Cholesky returned weights
  orders of magnitude too large; because only a leaf's intercept is clamped
  and never its `Σ wⱼ·zⱼ` term, the error compounded every round. An
  observed 200-round fit reached a training RMSE of ~1.08e6. Two guards now
  apply: the effective ridge is floored at `1e-6 x` the mean diagonal of
  `XᵀHX` (leaving any explicit `lambda_l2` untouched), and a leaf whose
  bounded output would exceed `max_abs_leaf_value` is rejected in favour of
  a scalar leaf. Measured: training RMSE 1.08e6 -> 0.19, test 13.13 -> 0.52.
- **`feature_bundling="exact"` failed silently under the default binning.**
  Bundle discovery treats bin 0 as a feature's empty value, which only
  `continuous_binning_strategy="linear"` reliably produces; under the
  default `"quantile"` strategy every candidate was skipped with no signal.
  It now emits a `UserWarning` naming the cause, and the docs state both the
  bin-0 requirement and the fact that bundling is not currently a speed knob.

#### Performance (v1.0 readiness review)

- **SHAP is dramatically faster on typical models.** Any model splitting on
  ≤ 25 distinct features was routed to the legacy brute-force `O(2^N)`
  Shapley path; TreeSHAP is exact for tree models and is now used
  everywhere, with brute force retained only as a test-time parity oracle.
  Rows are also explained in parallel. Measured on a 50-tree depth-6
  12-feature model over 200 rows: 18.2s -> 0.015s (91 ms/row -> 0.07 ms/row).

#### Benchmarks

- **Comparative benchmark harness fairness fixes.** The harness pinned
  LightGBM, XGBoost, and CatBoost to a single thread while leaving AlloyGBM
  unconstrained, so it used every core -- inflating every published speed
  comparison by roughly AlloyGBM's parallel speedup. `--threads N` now applies
  one budget to all four libraries through their own knobs, with the
  OpenMP/BLAS environment pinned to match. Two LightGBM-specific corrections
  were also needed for hyperparameter equality to be real: `subsample` is
  silently ignored without `subsample_freq >= 1` (so LightGBM had been
  training on 100% of rows against the others' 80%), and its `num_leaves`
  default of 31 capped trees below the depth-wise peers' `2 ** max_depth`.
  Runs now record the thread budget, host, and library versions in their JSON
  output under `params.fairness` and `params.environment`.
- **New large-scale comparison** (`benchmarks/scale_comparison.py`) covering
  200k- and 1M-row datasets at multiple thread budgets. The curated suite is
  run single-threaded because at its sizes (142-40,000 rows) forcing all cores
  measures thread-spawn overhead rather than throughput -- LightGBM and
  XGBoost are *slower* multi-threaded below ~40,000 rows on the reference
  host.
- **Published v1.0.0 results** in `docs/benchmarks/v1.0.0_comparison.md`.
  AlloyGBM wins 5 of 15 curated scenarios and is top-two on 11; accuracy is
  effectively tied with all three peers at 200k-1M rows. Fit speed is
  reported plainly as the weak axis. The previous claim that
  `panel_time_series` was AlloyGBM's strongest scenario came from a run with
  LightGBM's bagging disabled and its capacity halved, and has been corrected
  rather than dropped.

#### Testing (v1.0 readiness review)

- **New per-mode quality gate** (`benchmarks/mode_quality_gate.py`, wired
  into CI) trains 21 mode configurations on fixed seeds and asserts each
  beats the constant predictor and stays within a factor of the
  plain-boosting baseline. Byte-equivalence tests structurally cannot catch
  a mode that regresses in quality -- both sides share the defect -- which
  is how the subsample/GOSS, DART, and PL regressions all shipped.
- The performance-regression gate gained a 50k-row x 40-feature scenario so
  its scaling check exercises the regime where histogram construction
  dominates.

#### Added (pre-1.0 development series)

- **Experimental opt-in joint-DRO robust split selection.**
  `MultiLabelGBMRanker(multi_label_mode="joint", leaf_solver="dro", dro_radius>0,
  dro_robust_split=True)` carries a parallel per-bin `grad_sq` buffer so
  numeric-threshold split *selection* is scored through the DRO effective
  gradient (previously only leaf values were DRO-robust), reusing the
  single-output `leaf_gain_term` so the parent-baseline invariant holds.
  **Off by default and byte-identical when off.** It is explicitly
  experimental: the committed evidence benchmark
  (`benchmarks/joint_dro_robust_split_benchmark.py`,
  [report](https://github.com/LGA-Personal/AlloyGBM/blob/main/docs/benchmarks/joint_dro_robust_split_evidence.md)) found **no
  reliable quality benefit** on synthetic homoscedastic/heteroscedastic
  fixtures and a ~1.1–1.3x fit-time cost when enabled; it is retained for
  evaluation on real heteroscedastic workloads. Native-categorical and
  MorphBoost joint splits are unaffected even when the flag is on (deferred).

- **Per-node feature subsampling.** `GBMRegressor`, `GBMClassifier`, and
  `GBMRanker` now expose `colsample_bynode` (default `1.0`, range `(0.0,
  1.0]`). At each split-search node, a deterministic draw seeded from
  `(seed, node_id, feature)` decides whether a feature is a split candidate,
  composing with `col_subsample`'s per-tree sampling and with
  `interaction_constraints` at the same per-node histogram filter. When the
  composed draw would leave zero candidates at a node, colsample is dropped
  for that node so it always has at least the interaction-allowed set. The
  default `1.0` is inert and byte-identical to prior behavior; there is no
  auto-policy for this parameter. Single-output estimators only —
  `colsample_bylevel` and joint multi-output / multiclass parity are tracked
  as follow-ups in the roadmap.

- **Recalibrated the public DART expected-drop default.** `dart_max_drop` now
  defaults to `5` across the Python estimator constructors, selected by a fixed
  five-seed matrix spanning regression, binary/multiclass classification, and
  ranking. The cap bounds expected selected-tree work as
  `min(dart_max_drop, max(1, dart_drop_rate * existing_tree_count))` per
  round; `dart_max_drop=50` explicitly restores the previous default. The
  artifact format, dropout behavior, and predictor are unchanged. See the
  [PR #137 calibration report](https://github.com/LGA-Personal/AlloyGBM/blob/main/docs/benchmarks/dart_policy_calibration_pr137.md).
  The strict comparator uses five 200/300-round stress fixtures (25 records
  per cap); warm-start and `n_jobs` remain separate regression sentinels.

- **Bounded, opt-in PL-aware split rescoring.** `GBMRegressor`,
  `GBMClassifier`, and `GBMRanker` now expose `pl_split_candidates` for linear
  leaves. The default `0` exactly preserves the production split path; positive
  values shortlist numeric features by standard gain and exhaustively rescore
  those features with reusable one-feature matrix-histogram scratch. The mode is
  experimental because broad A/B evidence found mixed quality and an 8.09x
  median cost versus `0`, although `k=8` used only 13.96–20.66% of exhaustive
  rescoring time on wide fixtures. Prediction and artifact formats are unchanged.

#### Fixed (from the pre-1.0 development series)

- **Vectorized exhaustive MorphBoost numeric split scanning.** Ordinary
  post-warmup numeric Morph scans now evaluate all thresholds and both missing
  directions in safe eight-lane SIMD, while warmup dispatches to the exact
  standard scanner. Morph+DRO, factor-penalized, and native-categorical paths
  retain scalar fallbacks. The parent L1/DRO gain term is now computed from the
  independently adjusted parent signal. On Apple M4, 255-bin scanning improved
  1.92x and the nine-shape paired matrix improved median Morph fit time 30.4%;
  quality/default trials retained the existing information and balance settings.

- **Closed the sklearn estimator contract.** `GBMRegressor` and
  `GBMClassifier` now pass every applicable scikit-learn 1.8 and 1.9 estimator
  check, with correct semantic mixin order, clone-safe parameter handling,
  fit-only learned attributes, `n_features_in_`, standard fitted-state and
  dense-input validation, zero-weight semantics, and NumPy prediction outputs.
  Classifiers preserve arbitrary numeric, boolean, and string labels through
  prediction and persistence. A group-supplying test adapter gives
  `GBMRanker` equivalent coverage without weakening its required `group=` API.
  Sparse matrices remain unsupported and are rejected explicitly.

- **Hardened model artifact and dense-input trust boundaries.** Artifact writers,
  contract validation, engine/predictor loaders, and optional section decoders
  now share explicit resource budgets, checked count arithmetic, finite-value
  checks, and cross-section reference validation before allocation. Scalar and
  multiclass tree sections must match their objective metadata, corrupt embedded
  artifacts fail during Python model loading, dense public APIs reject shape
  overflow, and SHAP binning contexts reject malformed cuts, ranges, and reserved
  missing-bin values. The v1 artifact format and bytes for valid models are
  unchanged.

- **Made active scalar monotone constraints globally enforceable.** Constrained
  level-wise and leaf-wise trees now propagate finite output bounds and project
  accepted scalar child outputs into inherited intervals, while preserving the
  existing unbounded split-gain scoring. `+1` and `-1` order final scalar
  predictions only over finite numeric values; missing values continue through
  learned, unordered branches, and binary positive-class probabilities inherit
  the order through sigmoid. Linear leaves, multiclass softmax, and native
  categorical splits on the constrained feature are rejected. Standard and
  GOSS scalar ensembles are covered. Active constraints are rejected with
  `boosting_mode="dart"` because predictor weights can change exact f32 order;
  neither transient nor final weighted DART predictions are claimed monotone,
  while empty/all-zero constraints preserve ordinary DART behavior. Constrained
  warm starts also reject retained non-unit DART weights even when the resumed
  fit selects standard boosting. Public Rust prediction now matches compact
  artifact arithmetic by grouping arbitrary stump order by tree ID and local
  node ID, accumulating each selected path root-to-leaf, and adding one
  completed tree contribution to the baseline. Refinement and constrained warm starts validate
  or project scalar trees without changing artifact format, schema, or public
  parameters. The
  acceptance gate now requires exact canonical declarations, evidence counts,
  record metadata, and a full source commit. Joint multi-output training
  continues to reject monotone constraints; that existing unsupported
  combination is unchanged.

- **Preserved multiclass DART weights across artifacts and warm starts.**
  Multiclass artifacts now reuse the optional `DartTreeWeights` section in
  class-major stump order, artifact-backed prediction applies those weights,
  and warm starts rebuild dense round-major class-tree weights from encoded
  tree IDs, including phantom gaps. Warm-start validation loss now evaluates
  the replayed prior ensemble rather than baseline-only scores, and replay
  shares predictor-equivalent missing-value and native-categorical routing.

#### Features

- **Added explicit fit-time thread control.** `GBMRegressor`,
  `GBMClassifier`, `GBMRanker`, and both `MultiLabelGBMRanker` modes now
  accept `n_jobs`. `None` and `-1` use the available logical CPUs, while a
  positive value creates a fit-scoped Rayon pool with exactly that many
  workers. Training no longer depends on or mutates Rayon's global pool, so
  callers can budget concurrent estimator fits independently.

- **Added fitted auto-policy diagnostics and calibration evidence.**
  `resolved_training_policy_` reports the requested policy mode, requested and
  effective round counts, effective leaf/split thresholds, effective
  row/column sampling, and split-L2 selection after fitting. A predeclared
  ten-shape, five-objective, three-seed matrix selected `current_auto` after
  `manual_default`, `no_gain_floor`, and `quality_first` failed their quality
  gates; production heuristics remain unchanged. Public Python `current_auto`
  did not activate split-only L2 in any of the 150 calibration records.

- **Added opt-in exact exclusive feature bundling.**
  `feature_bundling="exact"` deterministically compresses contiguous,
  zero-conflict sparse numeric groups during training while preserving
  original feature indices in artifacts, prediction, importance, and SHAP
  output. Categorical and constrained features are excluded, validation
  conflicts fall back to the original matrix, fitted diagnostics report
  activation and effective feature counts, and `"off"` remains the default.

#### Performance (from the pre-1.0 development series)

- **Vectorized active numeric DRO split scanning.** Scalar-model numeric DRO now
  evaluates every valid threshold and both missing directions with an exhaustive
  safe four-lane f64 SIMD scanner. Native categorical, factor-penalized,
  Morph+DRO, and joint-output split paths retain their documented fallbacks.
  On the Apple M4 evidence host, 255-bin scanning improved 1.51x and the paired
  nine-case matrix improved the accepted shape-median DRO fit time by 26.3% with
  exact baseline/candidate quality values. The 64-bin scanner case remains below
  the 1.5x target, so acceptance uses the declared 15% end-to-end fallback. The
  worst five-seed standard-case median was 1.18%, within the 3% sentinel; the
  worst individual record ratio remains descriptive in
  `docs/benchmarks/dro_simd_pr135.md`.
- **Reused selected-row prediction deltas for sampled scalar and multiclass
  fits.** Eligible standard and GOSS rounds now retain the builder's selected-row
  prediction updates and replay the accepted tree only for excluded rows, while
  keeping committed and candidate buffers synchronized. A manifest-attested
  same-host 10-case x 5-repetition benchmark preserved exact artifact and
  prediction digests in all 50 pairs. Delta-sensitive native time was 0.7439x,
  all-eligible native time was 0.7179x, and aggregate incremental RSS was
  0.9410x versus baseline; the worst eligible median was 1.0376x, below the
  1.08x limit. DART and quantile retain their full-replay lifecycle, while joint
  multi-output training retains its independent path. Both shared full-tree
  replay and restricted replay now use the matrix's logical missing bin for u16
  routing, a separate correctness correction rather than a performance claim.
- **Reused histogram, partition, and split-scan allocations during tree
  construction.** Consumed parent histogram storage now becomes the larger
  child's subtraction result, owned row partitioning retains one parent vector
  for a child, and standard numeric SIMD scans use worker-local prefix scratch.
  A native-build-provenance-attested eight-case benchmark preserved exact
  artifact and prediction digests across all 40 recorded pairs. Aggregate
  native fit time changed by +1.8% and incremental RSS by -7.4%; every case
  used less RSS, while shallow/tall native time increased by 7.3%-8.1%. No
  Python API or artifact format changed; the internal Rust-facing `BackendOps`
  trait gains one additive method with a default implementation.
- **Parallelized eligible multiclass class-tree builds.** Multiclass rounds
  now prepare independent class candidates in parallel inside the fit-scoped
  pool, then commit them in class order. Small workloads remain serial, and
  nested tree-building parallelism reuses the same pool rather than creating
  child pools. A 72-record, three-shape benchmark preserved artifact and
  prediction hashes exactly; median four-worker speedups ranged from 1.26x to
  2.13x for 12-class fits and from 1.01x to 2.31x for 3-class fits.
- **Avoided a repeated DART dropped-tree walk during normalization.** Training
  now aggregates selected dropped-tree contributions while forming the
  dropout prediction state, then reuses that aggregate for normalization.
  Multiclass finalization clears and applies only class slices with material
  dropped trees; standard and GOSS fits no longer allocate scalar DART scratch.
- On the full 80,000-row one-hot benchmark, exact bundling reduced 512 logical
  features to 32 physical columns, improved median native training time by
  33.3%, and improved total fit time by 21.3%. Dense input remained inactive
  with no measured regression, and artifact and prediction digests matched the
  unbundled baseline in every repetition.

## v0.12.10 (2026-07-02)

Patch optimization release on top of v0.12.9. The focus is faster training and
inference on existing workflows while preserving model behavior and the public
prediction contracts. There is no artifact format change.

### Performance

- **Avoided full piecewise-linear histogram construction for selected child
  leaves.** Linear-leaf training now builds only the selected split feature's
  linear-bin histogram when solving the chosen child leaves, then reuses the
  existing `leaf_linear_stats_for_split` reducer. This preserves the old
  histogram solve order and NaN-bin sanitizer behavior while avoiding the cost
  of rebuilding PL histograms for every feature after the split is selected.
- **Sped up `neutralization="split_penalty"` numeric split search** with
  per-feature factor prefix sums. Numeric threshold candidates no longer rescan
  the node rows for every threshold, reducing split-search overhead on
  factor-neutralized models without changing the penalty formula.
- **Kept public regression prediction behavior stable.** The native predictor
  retains lower-level NumPy prediction helpers for future dedicated APIs, but
  `GBMRegressor.predict(...)` continues to return `list[float]` across native
  and fallback paths.

### Python API

- **Added `factor_exposure_transform`** to the estimator family. Use
  `"none"` (default), `"center"`, or `"standardize"` to preprocess fit-time
  `factor_exposures` before factor projection and split-penalty calculations.
  Fitted estimators expose `factor_exposure_diagnostics_` with the selected
  transform plus training-column means and standard deviations.
- **Exposed `alloygbm.__version__`** from package metadata so runtime checks can
  report the installed package version without importing distribution metadata
  manually.

### Verification

- CI is green on macOS and Ubuntu for Python 3.11, 3.12, and 3.13.
- Local verification included `cargo test --workspace`, clippy with
  `-D warnings`, a release `maturin develop`, and the full Python suite:
  **452 cargo tests** and **657 pytest tests**.

## v0.12.9 (2026-06-17)

Security and maintenance release on top of v0.12.8. No user-facing API or
artifact-format changes — the public surface and trained-model behavior are
identical to v0.12.8. This release clears the outstanding RustSec advisories
and brings the CI action and dependency baseline current.

### Security

- **Upgraded `pyo3` and `numpy` 0.24 → 0.29**, clearing two advisories that
  affected `pyo3` 0.24.2 (both patched in `pyo3` ≥ 0.29.0):
  - **RUSTSEC-2026-0177** — missing `Sync` bound on `PyCFunction::new_closure`
    closures (#58).
  - **RUSTSEC-2026-0176** — out-of-bounds read in `nth` / `nth_back` for
    `PyList` / `PyTuple` iterators (#57).

  `cargo deny check` now reports `advisories`, `bans`, `licenses`, and
  `sources` all OK. The abi3-py311 wheel ABI is unchanged.

### Internal

- **PyO3 0.24 → 0.29 API migration** in the Python bridge: `Bound::downcast`
  → `Bound::cast`, `Py::downcast_bound` → `Py::cast_bound`,
  `Python::with_gil` → `Python::attach`, and an explicit opt-out of the
  now-deprecated auto-derived `FromPyObject` on `#[pyclass]` handle/output
  types via `skip_from_py_object` (none are extracted from Python by value).

### CI / dependencies

- **GitHub Actions moved off the deprecated Node 20 runtime onto Node 24** via
  major bumps: `actions/checkout` 4 → 6 (#25), `actions/setup-python` 5 → 6
  (#20), `actions/upload-artifact` 4 → 7 (#22), `actions/download-artifact`
  4 → 8 (#23), `codecov/codecov-action` 5 → 6 (#24).
- **Rust dependency bumps:** `rayon` 1.11 → 1.12 (#55).
- **Python dev/test tooling bumps** (`requirements-dev.txt`, not shipped):
  `pytest` (#17), `pytest-cov` (#19), `coverage` (#21), `scikit-learn` (#16),
  `sphinx-rtd-theme` (#18).
- **Deferred `wide` 0.7 → 1.x** (#56): this SIMD-API-breaking major touches
  the histogram/leaf hot paths and is pinned out in `.github/dependabot.yml`
  pending a dedicated, benchmarked migration tracked in #59.

## v0.12.8 (2026-06-04)

Feature release on top of v0.12.7. Narrows limitation #4 from `docs/limitations.md`: the GLM (`"poisson"`, `"gamma"`, `"tweedie"`) and `"quantile"` objectives now work on `GBMRanker` and `MultiLabelGBMRanker` in addition to single-output `GBMRegressor`. Only the Classifier / multiclass softmax paths still reject these objectives.

### Features

- **GLM and Quantile objectives on `GBMRanker`.** `GBMRanker(ranking_objective="poisson" | "gamma" | "tweedie" | "quantile", …)` is now accepted. The objectives reuse `GBMRegressor`'s training path and artifact-recorded post-transform (the predictor applies `exp` for GLM objectives), so predictions come back on the natural scale. `tweedie_variance_power` and `quantile_alpha` are honored. The previous `objective="quantile"` rejection guards were removed.
- **GLM and Quantile objectives on `MultiLabelGBMRanker`.** Both `multi_label_mode="independent"` (per-label `GBMRanker` fan-out) and `"joint"` (shared-tree trainer) accept per-label GLM/quantile objectives, including mixed lists such as `ranking_objective=["poisson", "gamma", "tweedie", "quantile"]`. In joint mode the GLM `exp` post-transform is applied on the Python predict surface (the joint predictor returns raw log-space scores); the `.alloy` bundle format (v3) now persists `ranking_objective` so the post-transform survives a `save_model`/`load_model` roundtrip.

### Engine

- **`JointObjective` extended** with `Poisson`, `Gamma`, `Tweedie { variance_power }`, and `Quantile { alpha }` variants. Initial predictions and gradients delegate to the existing single-output `PoissonObjective` / `GammaObjective` / `TweedieObjective` / `QuantileObjective` `ObjectiveOps` impls, so the math matches the regressor path exactly.
- **Joint empirical-quantile leaf refinement** (`refine_joint_quantile_leaves`). After each joint round, leaves for `Quantile` outputs are refined to the empirical α-quantile of residuals over all rows in each leaf — mirroring the single-output `refine_quantile_leaf_values` pass — before the existing per-round learning-rate / MorphBoost pre-scaling applies. Non-quantile outputs are untouched.

### Bug fixes

- **Joint GLM/quantile predictions now survive `save_model`/`load_model`.** The joint `.alloy` bundle previously did not persist `ranking_objective`, so a reloaded model lost the per-output objective and skipped the GLM post-transform, returning raw log-space scores. The v3 bundle metadata now stores and restores `ranking_objective`.

## v0.12.7 (2026-06-02)

Feature and compatibility release on top of v0.12.6. Closes limitation #6 from `docs/limitations.md`: Quantile regression now fully composes with DART boosting, MorphBoost training, and piecewise-linear (`leaf_model="linear"`) leaves.

### Features

- **Quantile objective compatibility extended.** `GBMRegressor(objective="quantile")` now successfully composes with:
  - **DART boosting** (`boosting_mode="dart"`): leaf refinement operates correctly on dropped-out residuals.
  - **MorphBoost** (`training_mode="morph"`): leaf refinement scales intercept updates by MorphBoost per-round shrinkage and depth-based penalty.
  - **Piecewise-linear leaves** (`leaf_model="linear"`): leaf refinement calculates residual targets by subtracting the linear portion of predictions from training values (correctly walking from root to terminal leaf to accumulate parent-relative delta weights for `max_depth >= 2`), and only refines the flat leaf intercept (avoiding double-scaling of build-time solved linear slopes).
- **Linear leaves + quantile numeric test.** Added a new robust, multi-feature, `max_depth >= 4` numeric test `test_quantile_linear_leaves_numeric` verifying that linear-leaf quantile regression fits linear relationships significantly better than standard constant-leaf models and that path-level weights accumulate correctly.

### Bug fixes

- **Fixed double-scaling blocker** on linear leaf weights during quantile leaf refinement. Solved linear weights already carry the appropriate learning rate scale from build time and are now left untouched during intercept refinement.
- **Aligned MorphBoost shrinkage calculation.** Aligned `iter_shrinkage` calculation in `trainer/mod.rs` with the authoritative tree builder (`tree_build.rs`) formula, removing the redundant `.max(0.0)` clamp to avoid cosmetic divergence.

## v0.12.6 (2026-06-01)

Feature release on top of v0.12.5. Closes limitation #3 from `docs/limitations.md`: SHAP values and interaction values are now supported on multiclass classifiers and multi-output (joint) rankers in addition to single-output regressors.

### Features

- **Multiclass and multi-output SHAP** (#52). `GBMClassifier.shap_values(X)`, `GBMClassifier.shap_interaction_values(X)`, `MultiLabelGBMRanker.shap_values(X)`, and `MultiLabelGBMRanker.shap_interaction_values(X)` are now supported. All return a list of `K` arrays — one per class (multiclass classifier) or per output label (multi-label ranker). The Rust crate gained four new public entry points (`explain_rows_from_artifact_bytes_per_output`, `explain_rows_from_artifact_bytes_with_binning_per_output`, `explain_interactions_from_artifact_bytes_per_output`, `explain_interactions_from_artifact_bytes_with_binning_per_output`) that return `Vec<ShapExplanationBatch>` / `Vec<ShapInteractionBatch>` — element `k` is the SHAP attribution for class `k`'s logit (multiclass) or output `k` (joint multi-output). The original single-output entry points keep their `ShapResult<ShapExplanationBatch>` signature and now error on K>1 artifacts ("use the `_per_output` variants"). `MultiLabelGBMRanker(multi_label_mode="joint")` routes through the per-output Rust bridge via `_ShapMixin` (binning context preserved); independent mode fans out to per-label `GBMRanker.shap_values`. `global_importance_from_artifact_bytes` averages over outputs (divides by `n_models`) so importance magnitudes remain comparable across single-output and multi-output models. Internally, `load_artifact_context` unrolls the artifact into K independent `TrainedModel` instances — multiclass via `MultiClassTrainedModel.class_stumps` (with `FeatureBaseline` + `NativeCategoricalSplits` threaded into each per-class model), joint multi-output via per-stump residualization (`leaf_value[k] − parent_value[k]`) with per-output baselines parsed from the joint trainer's objective metadata. Covered by 4 new tests in `bindings/python/tests/test_shap_multiclass_multioutput.py` pinning additivity, symmetry, and row-marginal invariants for both multiclass classifiers (including `leaf_model="linear"`) and joint multi-output rankers.

### Internal refactors

- **`crates/shap/src/types.rs::load_artifact_context` decomposed** into four focused helpers (`unroll_multiclass`, `parse_joint_baselines`, `unroll_multi_output`) so the orchestrator stays ~45 lines and each helper does one thing. Continues the v0.12.2 SHAP-crate decomposition pattern.
- **`bindings/python/src/predict.rs` split into `predict.rs` + `shap_bridge.rs`**. After this PR added 8 new `_multi` PyO3 wrappers (one per existing SHAP entry point), `predict.rs` would have crossed an organizational threshold. Instead, all 16 SHAP wrappers (8 single-output + 8 `_multi`) now live in a dedicated `shap_bridge.rs`; `predict.rs` shrunk to 396 lines and contains only the `NativePredictorHandle` and `predictor_predict_*` family. `lib.rs` re-exports through `use crate::shap_bridge::{...}`.

### Documentation

- `docs/limitations.md` limitation #3 moved from Remaining to Resolved (v0.12.6). `docs/user/explanations.md`, `docs/site/source/explanations.rst`, and `CLAUDE.md` SHAP-interactions bullet all updated to describe the new multiclass and multi-output surfaces. Four new `_per_output` Rust functions have rustdoc covering output-index contract, dispatch semantics, additivity invariant, and cost. PR description rewritten to accurately describe the implementation across all commits.

No artifact format change. Test counts: **648 pytest** (the v0.12.5 baseline of 644 plus the 4 new `test_shap_multiclass_multioutput.py` cases) and **447 cargo** (unchanged).

## v0.12.5 (2026-05-31)

Small feature release on top of v0.12.4. Closes the `leaf_model="linear"` exception on SHAP interaction values that was carved out when interactions shipped in v0.11.0.

### Features

- **SHAP interaction values now accept `leaf_model="linear"` artifacts** (#51). `GBMRegressor.shap_interaction_values(X)` previously rejected piecewise-linear (PL) leaf artifacts because the standard TreeSHAP polynomial path operates on constant leaf values. The row-dependent linear deviation `w_j · (x_j − μ_j)` carried by PL leaves is now credited to the diagonal of the interaction matrix (the regressor feature's main effect): standard TreeSHAP interactions run on the constant part of each leaf (`intercept + Σⱼ wⱼ·μⱼ`), then `distribute_linear_terms_for_row` — the same helper that backs PL-leaf `shap_values` — folds the per-row deviations onto `Φ[j][j]`. Mathematical guarantees: full additivity (`Σᵢⱼ Φᵢⱼ + E = ŷ`) and row-marginal (`Σⱼ Φᵢⱼ = φᵢ`) hold by construction; matrix is symmetric and `expected_value` is unchanged (the deviations have zero expectation under the recorded baseline). Pragmatic caveat: this attribution does not split linear-deviation credit across path-feature × regressor-feature off-diagonals; a faithful PL-leaf interaction decomposition remains an open extension. Covered by 3 new tests pinning all three invariants (Rust + Python), plus a new Python test exercising the LinearRank × linear-leaves binning combination.

### Internal refactors

- **`explain_interactions_from_model` moved from `crates/shap/src/lib.rs` to `crates/shap/src/tree_shap.rs`** next to its peer `explain_rows_tree_shap`. Continues the v0.12.2 SHAP-crate decomposition pattern: `lib.rs` is back to thin entry-point glue (~165 lines) and the algorithmic body lives alongside the helpers it consumes (`tree_shap_interactions_row`, `distribute_linear_terms_for_row`, `model_has_linear_leaves`). No behavioral change.

### Documentation

- `crates/shap/src/lib.rs` rustdoc on `explain_interactions_from_artifact_bytes`, `bindings/python/alloygbm/_regressor/_shap.py` docstring on `shap_interaction_values`, `docs/user/explanations.md`, `docs/site/source/explanations.rst`, and the CLAUDE.md SHAP-interactions bullet all updated to describe the new linear-leaf treatment (replacing the v0.11.0 rejection language).

No artifact format change. Test counts: **644 pytest** (the v0.12.4 baseline of 643 plus the renamed-and-extended `test_shap_interaction_values_accepts_linear_leaf_model` and the new `test_shap_interaction_values_linear_rank_with_linear_leaves`) and **447 cargo** (the v0.12.4 baseline of 445 plus the two new `shap_interactions_linear_leaves_*_satisfies_additivity` tests).

## v0.12.4 (2026-05-29)

Bugfix release on top of v0.12.3. Two issues raised by post-merge LLM review of the v0.12.2 and v0.12.3 refactor PRs:

### Bug fixes

- **`GBMRegressor.__module__` now advertises the public shim path** (#48). After the v0.12.3 `_regressor/` package decomposition, `GBMRegressor` was defined inside `alloygbm._regressor._core`, so `__module__` exposed the private implementation path. This leaked the internal layout through `repr` (`<class 'alloygbm._regressor._core.GBMRegressor'>`) and, more importantly, newly-created pickles serialized with that private path — tying the pickle format to internals that the v0.12.3 refactor explicitly framed as private. `GBMRegressor.__module__` is now `"alloygbm.regressor"` (the stable back-compat shim). Old v0.12.3 pickles still load because `_regressor._core` continues to define the class; new pickles use the public path that survives future internal moves. Regression tests added in `bindings/python/tests/test_module_identity.py` pin both invariants (`__module__` equals the public path; pickle payload contains the public path and not the private one).
- **Joint trainer module docs refreshed** (#49). `crates/engine/src/joint/mod.rs`'s module-level documentation still described the original v0.10.0 minimal scope (no DART, no GOSS, no MorphBoost, no DRO, no neutralization, no leaf-wise growth, no warm-start, no native categorical splits, no interaction constraints), but the joint path reached full feature parity over the v0.10.x line. Docstring rewritten to describe the current capability matrix accurately with per-feature release tags (v0.10.2 leaf-wise + interaction constraints + native categorical + row/col subsample; v0.10.3 GOSS + DART + warm-start; v0.10.4 MorphBoost; v0.10.5 DRO leaves; v0.10.6 factor neutralization) plus a note that this `mod.rs` is the scaffolding / re-export layer added in v0.12.2 (PR #46).

No behavioral change, no API change, no artifact format change. Test counts: **643 pytest** (the v0.12.3 baseline of 641 plus the two new `test_module_identity.py` regression tests) and **445 cargo**.

## v0.12.3 (2026-05-29)

Completion of the structural refactor begun in v0.12.0. **No user-facing API changes, no behavioral changes, no new features.** This release decomposes the two remaining large files — the PyO3 bridge and the `GBMRegressor` estimator — into focused, single-responsibility modules. Patch release because every change is mechanical; the full test suite (445 cargo + 641 pytest) holds at every individual commit. Closes the file-decomposition program tracked in issue #44 (Phases 6–8).

### What changed structurally

- **`bindings/python/src/lib.rs`** (the PyO3 bridge crate `_alloygbm`) shrank from **6,619 lines to ~110 lines**. The remaining lines are module declarations, shared `pub(crate)` constants, the `#[pymodule] fn _alloygbm` registration, a shared `dense_rows_from_flat_values` helper, and `#[cfg(test)] mod tests;`. Nine new sibling modules under `bindings/python/src/` host the moved code:
  - `errors.rs` — `PredictorError`/`EngineError`/`ShapError` → `PyErr` converters
  - `callbacks.rs` — `CustomPythonObjective`, `CustomPythonMetricCallback`, numpy transfer helpers
  - `pyclasses.rs` — `NativeRuntimeInfo`, `NativeContinuousBinningMetadata`, `NativeTrainingSummary`, `NativeTrainingResult`, `NativeIterationDiagnostics`, `diagnostics_to_native`
  - `quantization.rs` — dense-value → binned-matrix preparation (`PreparedTrainingMatrices`, all `quantize_*`/`derive_*`/`prepare_*_matrices`, binning-strategy parse/validate)
  - `params.rs` — `build_train_params`, `build_binning_context`, and the `parse_*` config parsers
  - `categorical_bridge.rs` — categorical encoding + the Cholesky/residualize factor-neutralization bridge
  - `predict.rs` — `NativePredictorHandle`, the predict/shap `_impl` functions, and the 16 predictor/shap `#[pyfunction]` wrappers
  - `train.rs` — `train_regression_artifact_with_summary_dense_impl`, the summary builders, and the 5 `train_regression_artifact*` `#[pyfunction]`s
  - `joint.rs` — `JointPredictorHandle` + `train_joint_multi_label_ranker`
  - plus `tests/mod.rs` + `tests/main.rs` (the extracted unit tests)
  - Every previously-registered pyfunction/pyclass remains registered and importable from `alloygbm._alloygbm` unchanged.
- **`bindings/python/alloygbm/regressor.py`** (the `GBMRegressor` estimator, 4,909 lines) was decomposed into a `_regressor/` package, with `regressor.py` reduced to a back-compat shim:
  - `_base.py` — module-level constants, bin-size helpers, the native `_load_native_*` loaders, the sklearn `_GBMRegressorBase`, `_diagnostics_to_dicts`, `_validate_quantile_alpha`
  - `_validation.py` — `_ValidationMixin` (param resolution, objective/neutralization-contract, input validators, categorical inference — 27 methods)
  - `_quantization.py` — `_QuantizationMixin` (`predict_from_artifact`, native-matrix handling, dense/row quantization + binning derivation — 33 methods)
  - `_shap.py` — `_ShapMixin` (`shap_values`, `shap_interaction_values`, `feature_importances`, `_shap_binning_kwargs`)
  - `_persistence.py` — `_PersistenceMixin` (`__getstate__`/`__setstate__`, `save_model`/`load_model`, `save_artifact`, `artifact_bytes`, native predictor-handle, `_reset_fitted_state`)
  - `_core.py` — the `GBMRegressor` shell: `__init__`, `__repr__`, `get_params`/`set_params`, `fit`, `predict`, `score`, sklearn glue (the 11 headline methods) assembled over the four mixins
  - `from alloygbm.regressor import GBMRegressor` and the `alloygbm.regressor` module name are unchanged. `GBMClassifier`/`GBMRanker` continue to subclass `GBMRegressor` transparently via the MRO. Native loaders are now invoked as `_base._load_native_*()` so monkeypatch-based tests retarget cleanly to the `_base` module.

### Deferred (out of scope, documented)

- Tightening the `use crate::*;` glob in `crates/engine/src/trainer/mod.rs` to an explicit list — the list would exceed ~50 entries and hurt readability; engine-crate scope, not this release.
- The single `#[allow(dead_code)]` in `crates/engine/src/factor.rs` — predates this release.

## v0.12.2 (2026-05-27)

Continuation of the structural refactor begun in v0.12.0 and continued in v0.12.1. **No user-facing API changes, no behavioral changes, no new features.** This release decomposes the SHAP crate and the engine joint multi-output trainer into focused, single-responsibility modules. Patch release because every change is mechanical; the full test suite (445 cargo + 641 pytest) holds at every individual commit.

### What changed structurally

- **`crates/shap/src/lib.rs`** shrank from **3,925 lines to 246 lines** (93.7% reduction). The remaining 246 lines are mod declarations, `pub use` re-exports, the public `explain_*` entry points, and the `#[cfg(test)] mod tests;` line. Eight new sibling modules under `crates/shap/src/` host the moved code:
  - `error.rs` — `ShapError` enum, `ShapResult<T>` alias
  - `types.rs` — `ShapBatch`, `ShapInteractionBatch`, `ShapFeatureContribution`, plus shared artifact-loader helpers
  - `binning.rs` — `BinningContext` plus shared binning constants used by both SHAP entry points
  - `linear_leaf.rs` — Linear-leaf (PL) SHAP helpers for interventional decomposition through PL leaves
  - `importance.rs` — `feature_importance_from_artifact_bytes` global importance API
  - `brute_force.rs` — Legacy brute-force Shapley algorithm (`explain_from_artifact_bytes` legacy path)
  - `tree_shap.rs` — TreeSHAP polynomial-time algorithm (Lundberg et al. 2020) for both row-level Shapley values and pairwise interactions
  - `tests/` — extracted `tests/mod.rs` + `tests/main.rs` mirroring the established crate-test pattern

- **`crates/engine/src/joint.rs`** (5,088 lines) was promoted to a `crates/engine/src/joint/` subdir. `joint/mod.rs` is now 42 lines (scaffolding only — mod declarations + `pub use` re-exports). Five new sibling modules under `crates/engine/src/joint/` host the moved code:
  - `helpers.rs` — Private RNG / row-sampling / factor-sums / iteration helpers
  - `types.rs` — `JointObjective`, `JointPredictor`, `JointPredictorStump`, `JointWarmStartState`, `JointMorphContext`, and other joint-specific data types
  - `build_round.rs` — Per-round tree builders (`build_joint_round_inner`, `build_joint_round_leafwise`) for both level-wise and leaf-wise growth
  - `fit.rs` — Public training entry points (`fit_joint_multi_output`, `fit_joint_multi_output_with_categorical`, `fit_joint_multi_output_with_warm_start`) and the shared `fit_joint_inner` driver
  - `tests.rs` — Extracted joint-trainer unit tests

### What did NOT change

Behavioral surface, public API, on-disk artifact format, training output bytes, prediction output bytes. The full test suite — 445 cargo workspace tests + 641 pytest tests — passes at every individual commit (9 commits for the SHAP decomposition, 6 commits for the joint-trainer decomposition).

### Import compatibility

External consumers can keep their existing `use alloygbm_shap::*;` and `use alloygbm_engine::joint::*;` imports unchanged. Every previously-`pub` item is re-exported via `pub use` from the crate root (SHAP) or from `joint/mod.rs` (engine), so paths like `alloygbm_shap::explain_interactions_from_artifact_bytes` and `alloygbm_engine::joint::fit_joint_multi_output` continue to resolve. Items inside the joint subdir that were module-private are now `pub(super)` or `pub(crate)` for sibling-module access but remain inaccessible outside the engine crate.

### Remaining refactor follow-ups

This release closes Phases 4 and 5 of the original decomposition plan (tracking issue [#44](https://github.com/LGA-Personal/AlloyGBM/issues/44)). The remaining phases — the PyO3 binding (Phase 6), the Python regressor (Phase 7), and a cross-cutting verification + `CLAUDE.md` refresh (Phase 8) — ship as separate patch releases.

## v0.12.1 (2026-05-26)

Continuation of the structural refactor begun in v0.12.0. **No user-facing API changes, no behavioral changes, no new features.** This release decomposes two more large monolithic files — `crates/core/src/lib.rs` and `crates/backend_cpu/src/lib.rs` — into focused, single-responsibility modules. Patch release because every change is mechanical; the full test suite (445 cargo + 641 pytest) holds at every individual commit.

### What changed structurally

- **`crates/core/src/lib.rs`** shrank from **4,822 lines to 73 lines** (98.5% reduction). The 73 remaining lines are entirely `mod` declarations, `pub use` re-exports, and the `#[cfg(test)] mod tests;` line. Thirteen new sibling modules under `crates/core/src/` host the moved code:
  - `error.rs` — `CoreError` enum, `CoreResult<T>` alias
  - `dro.rs` — `DroMetric`, `DroConfig`
  - `neutralization.rs` — `NeutralizationKind`, `FactorNeutralizationConfig`, `FactorExposureMatrix`
  - `training_mode.rs` — `LrSchedule`, `MorphConfig`, `MorphPrecomputed`, `TrainingMode`, `GradientEmaStats`
  - `config.rs` — `TreeGrowth`, `LeafModelKind`, `LeafSolverKind`, `DartNormalize`, `DartSampleType`, `BoostingMode`, `Device`, `TrainParams`
  - `dataset.rs` — `DatasetSchema`, `DatasetMatrix`, `DenseMatrixView`, `ColumnarMatrixView`, `ColumnarMatrixColumnView`, `TrainingDataset`
  - `binned.rs` — `MISSING_BIN_U8`/`U16`, `BinStorage`, `BinnedMatrix`, transpose helpers
  - `histogram.rs` — `GradientPair`, `leaf_effective_gradient`, `leaf_gain_term`, `FeatureTile`, `NodeSlice`, `NodeStats`, `HistogramBin`, `FeatureHistogram`, `HistogramBundle`
  - `linear_histogram.rs` — `MAX_PL_REGRESSORS`, `MAX_PL_MATRIX_ENTRIES`, `LinearHistogramBin`, `pl_matrix_index`, `LinearFeatureHistogram`, `LinearHistogramBundle`, `subtract_linear_histogram_bundle`
  - `leaf.rs` — `LinearLeaf`, `LeafValue`, `SplitCandidate`, `PartitionResult`
  - `artifact_format.rs` — All artifact section types, payload encoders/decoders, JSON metadata serde, and the private JSON parsing helpers (1,710 lines — the largest leaf module)
  - `validation.rs` — All `validate_*` functions
  - `tests/` — extracted `tests/mod.rs` + `tests/main.rs` mirroring the Phase 1 engine-crate pattern

- **`crates/backend_cpu/src/lib.rs`** shrank from **3,987 lines to 1,507 lines** (62.2% reduction). The remaining 1,507 lines are predominantly the giant `impl CpuBackend { ... }` intrinsic-methods block (histogram building and split finding) which was intentionally kept intact — splitting an inherent `impl` across files in Rust requires fragmenting it into multiple `impl` blocks per file, which adds boilerplate without proportional payoff. Five new sibling modules under `crates/backend_cpu/src/` host the moved code:
  - `arena.rs` — `HistogramArena`, `HistogramKernelPath`, workload threshold constants
  - `split_helpers.rs` — `GainStrategy`, `ScalarSideStats`, `MissingDirectionCandidate`, `apply_feature_weight`, `l1_threshold_gradient`, `split_gain_term`, `categorical_bitset_for_prefix*`, `goes_left_for_split`
  - `factor_split.rs` — `FactorSplitScratch`, `FactorSplitCandidate`, `factor_split_penalty*`, `validate_factor_split_context`
  - `backend_ops.rs` — The `impl BackendOps for CpuBackend { ... }` trait implementation (449 lines)
  - `tests/` — extracted `tests/mod.rs` + `tests/main.rs`

### What did NOT change

Behavioral surface, public API, on-disk artifact format, training output bytes, prediction output bytes. The full test suite — 445 cargo workspace tests + 641 pytest tests — passes at every individual commit (13 commits for the core decomposition, 5 commits for the backend_cpu decomposition).

### Import compatibility

External consumers can keep their existing `use alloygbm_core::*;` and `use alloygbm_backend_cpu::*;` imports unchanged. Every previously-`pub` item is re-exported via `pub use` from each crate's `lib.rs`, so `alloygbm_core::TrainParams`, `alloygbm_core::ModelMetadata`, etc. all continue to resolve. Items inside `backend_cpu` that were module-private are now `pub(crate)` for sibling-module access but remain inaccessible outside the crate.

### Remaining refactor follow-ups

Tracking issue [#44](https://github.com/LGA-Personal/AlloyGBM/issues/44) lists the remaining four phases of the original decomposition plan: the SHAP crate (Phase 4), the engine joint trainer (Phase 5), the PyO3 binding (Phase 6), the Python regressor (Phase 7), and a cross-cutting verification + CLAUDE.md refresh (Phase 8). These ship as separate patch releases.

## v0.12.0 (2026-05-25)

Engine crate refactor. **No user-facing API changes, no behavioral changes, no new features.** This is a structural release: `crates/engine/src/lib.rs` was a 15,189-line monolith covering errors, training params, objectives, the trainer impl, artifact serde, sampling, leaf refinement, and more. This release decomposes that single file into 24 focused, single-responsibility modules.

### What changed structurally

`crates/engine/src/lib.rs` shrank from **15,189 lines to 101 lines** (99.3% reduction). The 101 remaining lines are entirely module declarations and `pub use` re-exports — no logic, no types, no impls. Twenty-eight new sibling modules and one new `trainer/` submodule directory were added:

| Module | Lines | Holds |
|---|---:|---|
| `crates/engine/src/error.rs` | 34 | `EngineError`, `EngineResult` |
| `crates/engine/src/env.rs` | 78 | `ALLOYGBM_EXPERIMENT_*` env-var consts + parsers |
| `crates/engine/src/tree_node.rs` | 116 | `TREE_NODE_STRIDE` + tree-node ID encode/decode |
| `crates/engine/src/morph_state.rs` | 161 | `MorphState` + `resolve_lr_schedule` + `MorphTreeContext` |
| `crates/engine/src/factor.rs` | 210 | `FactorProjector` + Cholesky + `apply_pre_target_neutralization` |
| `crates/engine/src/split_options.rs` | 84 | `SplitSelectionOptions`, `CategoricalFeatureInfo`, `FactorSplitContext`, `MorphContext`, `LinearContext` |
| `crates/engine/src/traits.rs` | 255 | `BackendOps`, `PerRoundMetricCallback`, `ObjectiveOps` traits |
| `crates/engine/src/objectives/squared.rs` | 144 | `SquaredErrorObjective` |
| `crates/engine/src/objectives/binary.rs` | 153 | `BinaryCrossEntropyObjective` + `sigmoid` |
| `crates/engine/src/objectives/glm.rs` | 356 | `PoissonObjective`, `GammaObjective`, `TweedieObjective` |
| `crates/engine/src/objectives/quantile.rs` | 278 | `QuantileObjective` + `weighted_quantile` + `resolve_boundaries_for_len` |
| `crates/engine/src/objectives/ranking.rs` | 839 | `QueryRMSEObjective`, `PairwiseRankingObjective`, `LambdaMARTObjective`, `XeNDCGObjective`, `YetiRankObjective`, `compute_group_boundaries` |
| `crates/engine/src/objectives/multiclass.rs` | 151 | `MultiClassSoftmaxObjective` |
| `crates/engine/src/multiclass_model.rs` | 378 | `MultiClassTrainedModel`, `MultiClassIterationRunSummary` |
| `crates/engine/src/types.rs` | 469 | `TrainedStump`, `IterationControls`, `IterationDiagnostics`, `IterationStopReason`, `TrainingPolicyMode`, `ArtifactCompatibilityReport`, etc. |
| `crates/engine/src/warm_start.rs` | 45 | `WarmStartState`, `MultiClassWarmStartState` |
| `crates/engine/src/trained_model.rs` | 533 | `TrainedModel` + impl |
| `crates/engine/src/artifact.rs` | 393 | Artifact section encode/decode (`encode_trained_model_payload`, etc.) |
| `crates/engine/src/loss.rs` | 115 | `squared_error_loss`, `binary_crossentropy_loss` |
| `crates/engine/src/sampling.rs` | 327 | `mixed_hash`, `goss_sample_indices`, `select_row_indices_for_round*` |
| `crates/engine/src/tiling.rs` | 70 | Feature-tile helpers |
| `crates/engine/src/round.rs` | 244 | Round application + tree-walk appliers |
| `crates/engine/src/leaf_refinement.rs` | 632 | Newton + empirical-quantile leaf refinement |
| `crates/engine/src/trainer/mod.rs` | 2,821 | `Trainer` struct + impl (the giant 40-method block) |
| `crates/engine/src/trainer/tree_build.rs` | 1,256 | `build_tree_level_wise`, `build_tree_leaf_wise`, `find_best_split_dispatch`, `PendingSplit` |
| `crates/engine/src/trainer/interaction.rs` | — | `InteractionConstraintIndex` + `filter_histogram_bundle_by_features` |
| `crates/engine/src/trainer/policy.rs` | — | `split_selection_options_for_training`, `should_apply_auto_split_l2` |
| `crates/engine/src/trainer/validate.rs` | 301 | `validate_*` fit-contract helpers |
| `crates/engine/src/tests/main.rs` | 4,431 | Engine unit tests (previously inline) |
| `crates/engine/src/tests/morph_state.rs` | 419 | MorphState unit tests (previously inline) |

The pre-existing `dart.rs`, `shared_histogram.rs`, and `joint.rs` modules are unchanged.

### Discipline rules followed (and verified)

This refactor was done as a sequence of 24 small commits, one per logical extraction. At every commit:

- **All 207 engine unit tests passed unchanged.**
- **Full workspace `cargo test --workspace` passed** (445 Rust tests across all crates: engine 207, backend_cpu 79, core 68, predictor 47, ranking-integration 20, shap 14, categorical 10).
- **Full pytest suite passed unchanged**: 641 passed, 16 subtests, identical to v0.11.1 baseline.
- **No public API changes**: every `pub` symbol from v0.11.1 still resolves at its old path. `alloygbm_engine::TrainedModel`, `alloygbm_engine::Trainer`, `alloygbm_engine::WarmStartState`, etc. all remain importable from the crate root via `pub use` re-exports.
- **No behavioral changes**: every moved function body is byte-identical to its v0.11.1 form. Visibility modifiers were promoted (e.g. private `fn` → `pub(crate) fn`) only when strictly required by the new module boundary; never promoted past `pub(crate)`.
- **No dependency changes**: lockfile diff is the version bumps and nothing else.

### Why the version bump

Even though there are zero user-facing changes, this is a v0.12.0 minor bump rather than a v0.11.2 patch because:

1. **Scope.** Twenty-four commits, ~5,000 lines of code physically relocated, twenty-eight new module files in the engine crate. A patch release implies a small targeted fix; this is structural surgery.
2. **Bug risk surface area.** Mechanical refactors at this scale have a non-zero risk of subtle defects — a visibility promotion that accidentally lets test code reach into private impls, a `use crate::*;` glob that masks an unused import, a tree-node ID re-encoding helper that resolves to the wrong constant. The test suite covers most paths but not all. A minor version bump signals to downstream consumers that the engine's internal layout has changed and they should re-run their own integration tests.
3. **CHANGELOG hygiene.** Future patch releases (v0.12.1, v0.12.2) for bugs discovered after merge should be obviously distinguishable from the refactor itself.

### What did NOT change

No new objectives. No new estimator parameters. No new training modes. No artifact format changes. No predictor post-transform changes. No Python API surface changes. No `GBMRegressor` / `GBMClassifier` / `GBMRanker` / `MultiLabelGBMRanker` method additions or removals. No `__getstate__`/`__setstate__` schema changes. Model artifacts written by v0.11.1 load and predict identically under v0.12.0. Model artifacts written by v0.12.0 are byte-identical to what v0.11.1 would have produced from the same training data.

### Known scope limits of this refactor

This release refactors **only** `crates/engine/src/lib.rs`. The remaining large files in the repository (`bindings/python/src/lib.rs`, `crates/engine/src/joint.rs`, `bindings/python/alloygbm/regressor.py`, `crates/core/src/lib.rs`, `crates/backend_cpu/src/lib.rs`, `crates/shap/src/lib.rs`) are untouched and will be tackled in follow-up releases per the plan at `docs/superpowers/plans/2026-05-23-refactor-large-files.md`.

## v0.11.1 (2026-05-23)

Quantile regression objective feature release.

### Quantile regression objective

`GBMRegressor` accepts a new quantile regression objective (`objective="quantile"`) with pinball loss semantics and parameter `quantile_alpha` (default `0.5`, strictly in `(0.0, 1.0)`):

- **Empirical Quantile Leaf Refinement**: At the end of each round, a custom post-growth leaf refinement step (`refine_quantile_leaf_values`) is run to replace Newton-Raphson leaf predictions with the actual empirical quantiles of residuals for all rows in each leaf.
- **Full-dataset refinement**: Under `row_subsample < 1.0`, split-finding runs on the subsampled subset, but leaf refinement uses the entire training set to minimize the estimation variance of the empirical quantile.
- **Proxy Hessian**: Since the pinball loss has a zero second derivative everywhere, a proxy Hessian `h_i = w_i` (sample weight) is used during split-finding.
- **Quickselect optimization**: The unweighted refinement path uses a fast `O(N)` quickselect algorithm (`select_nth_unstable_by`) instead of sorting `O(N log N)`, avoiding performance degradation.
- **Validation**: Gated validation ensures that invalid `quantile_alpha` settings are only rejected when `objective="quantile"` is active, leaving non-quantile models unaffected.

Scope limit: Single-output `GBMRegressor` only. Rejects combinations with DART boosting, MorphBoost, linear leaves (`leaf_model="linear"`), classification, ranking, and joint multi-output training.

## v0.11.0 (2026-05-22)

Two small, independent wins in one release.

### SHAP interaction values (Lundberg Algorithm 2)

`GBMRegressor.shap_interaction_values(X)` returns pairwise SHAP
attributions as a `(n_rows, n_features, n_features)` tensor.  Implements
Lundberg et al. (2020) "From local explanations to global understanding
with explainable AI for trees" Algorithm 2 in polynomial time
`O(T · L · D² · M)` where `M` is the feature count.  The implementation
is a verbatim port of the canonical `slundberg/shap` C++ reference
(`shap/cext/tree_shap.h::tree_shap_recursive`) — including the
`condition_fraction` accumulator approach, the "skip path-extend on
parent_feature_index == conditioning_feature" trick, and the unsigned
underflow that produces an empty leaf scan when conditioning fires at
the very first split of a tree.

Three invariants pinned by tests (within `atol = 1e-5 + rtol = 1e-4 · |predict(x)|`):

- **Symmetric**: `Φ_ij == Φ_ji`.
- **Row-marginal**: `Σ_j Φ_ij == φ_i` (per-feature SHAP).
- **Full additivity**: `Σ_i Σ_j Φ_ij + expected_value == predict(x)`.

The diagonal is filled from the row-marginal invariant; off-diagonals
match the brute-force exact-Shapley enumeration within 5e-3 on
synthetic depth-3 4-feature and depth-5 3-feature models (the latter
with forced feature duplicates on every path).

New Rust crate-level surface:

- `alloygbm_shap::ShapInteractionBatch`
- `alloygbm_shap::explain_interactions_from_artifact_bytes`
- `alloygbm_shap::explain_interactions_from_artifact_bytes_with_binning`

New PyO3 pyfunctions: `shap_explain_interactions`,
`shap_explain_interactions_dense`, and `_with_binning` variants.

Scope limit: constant-leaf artifacts only.  `leaf_model="linear"` is
rejected by the entry point with a clear error.  Multi-output and
multiclass softmax interactions are deferred.

### Poisson / Gamma / Tweedie regression objectives

`GBMRegressor` accepts three new GLM regression objectives with log-link
semantics (`predict()` returns `exp(raw)`):

- `objective="poisson"` — count regression. Targets must be `>= 0`.
  Gradients: `(μ − y) · w`; hessians: `μ · w`; loss: Poisson deviance.
- `objective="gamma"` — strictly-positive continuous regression. Targets
  must be `> 0`. Gradients: `(1 − y/μ) · w`; hessians: `(y/μ) · w`;
  loss: Gamma deviance.
- `objective="tweedie"` — compound Poisson-gamma for
  `1 < variance_power < 2`. Set via new
  `tweedie_variance_power: float = 1.5` constructor kwarg. Targets must
  be `>= 0`. Gradients: `(μ^(2-p) − y · μ^(1-p)) · w`; hessians:
  `μ^(2-p) · w` (LightGBM/XGBoost simplified Newton form).

All three use weighted-mean-in-log-space initial predictions and reuse
the standard `ObjectiveOps` machinery — Newton-Raphson leaves and all
training features (DART, GOSS, leaf-wise, warm-start, MorphBoost,
`neutralization="per_round_gradient"` and `"split_penalty"`) compose
without modification.

Pre-target factor neutralization remains squared-error-only (the
residualize-target == residualize-gradient identity doesn't hold for
log-link objectives).

New deviance metrics in `alloygbm.evaluation`:
`poisson_deviance(y_true, y_pred)`, `gamma_deviance(y_true, y_pred)`,
`tweedie_deviance(y_true, y_pred, variance_power=p)`.

Target-domain validation raises `ValueError` before training starts
when targets violate the objective's domain (negative y for
Poisson/Tweedie, non-positive y for Gamma).

`TrainParams` gains one new public field: `tweedie_variance_power: f32`
(default 1.5).  Only consulted for `objective="tweedie"`; ignored
otherwise.  Predictor post-transform table extended: `exp(raw.clamp(-50, 50))`
for `"poisson"`, `"gamma"`, `"tweedie"` artifacts.

Scope limit: single-output regression only.  Not on `GBMRanker`,
`GBMClassifier`, multiclass softmax, or the joint multi-output ranker.

### Internal helpers (small)

- New `glm_clamp_exp(eta)` and `glm_weighted_target_sum(targets, weights)`
  helpers in `crates/engine/src/lib.rs` shared across the three GLM
  objectives.

## v0.10.6 (2026-05-22)

### Joint trainer: factor neutralization (all three modes)

`MultiLabelGBMRanker(multi_label_mode="joint", neutralization=…,
factor_exposures=…)` now supports all three factor-neutralization modes
with the same surface as the single-output `GBMRegressor` /
`GBMRanker`. Closes the last v0.10.4-deferred follow-up; the joint
trainer reaches full feature parity with the single-output path.

Three modes, all activated via the `neutralization` kwarg:

- **`pre_target`** — residualize each per-output target through the factor
  exposures once before training. Requires every per-output objective to be
  `squared_error` (the only objective where residualize-target equals
  residualize-gradient, the identity pre_target relies on).
- **`per_round_gradient`** — project each of the K gradient buffers in
  place every round after computing them. Mirrors the single-output
  multiclass per-class projection pattern; works for any per-output
  objective.
- **`split_penalty`** — subtract a K-output factor-load penalty from each
  candidate split's gain. Applies under both `tree_growth="level"` and
  `tree_growth="leaf"`; the leaf-wise heap ranks candidates by penalized
  gain.

Three new kwargs admitted by `_JOINT_SUPPORTED_KWARGS`:

- `neutralization` — `"none"` (default), `"pre_target"`,
  `"per_round_gradient"`, or `"split_penalty"`
- `factor_neutralization_lambda` — ridge regularization on the projector
  Gram matrix (default `1e-6`)
- `factor_penalty` — `split_penalty` mode's penalty multiplier (default
  `0.0` — `0` collapses to standard byte-for-byte)

Plus the `factor_exposures=` kwarg on `fit()` (already existed for the
independent-mode fallback; now honored on joint too). The PyO3 bridge
cross-validates the exposures-vs-config invariant: active config requires
exposures, exposures require an active config.

### Artifact

New `ModelSectionKind::NeutralizationMetadata` (kind=14) records the
active config in the artifact so joint models are self-describing.
Metadata only; prediction never reads it (neutralization is a
training-time transformation on targets/gradients/split-gains; the
trained leaf values already bake in the projection).

### Byte-equivalence

A fit with `neutralization='none'` (or `kind=None`, or `split_penalty=0`)
produces byte-identical artifact bytes to a pre-v0.10.6 fit. Pinned by
`joint_neutralization_inert_configs_match_v0_10_5_byte_for_byte` in
`crates/engine/src/joint.rs`. Composes with MorphBoost
(`training_mode="morph"`), DRO leaves (`leaf_solver="dro"`),
DART boosting, and warm-start.

## v0.10.5 (2026-05-22)

### Joint trainer: DRO leaves

`MultiLabelGBMRanker(multi_label_mode="joint", leaf_solver="dro", dro_radius=…, dro_metric="wasserstein")`
now applies Wasserstein-distributionally-robust leaf values on the joint
multi-output trainer, mirroring `GBMRegressor` / `GBMRanker`'s single-output
leaf solver. Leaf-only: split-gain dispatch still uses the standard
K-output sum-of-XGBoost-gains (multi-output histogram doesn't carry per-bin
`grad_sq` and adding it would cost ~1.5× joint-round memory — split-time
DRO is deferred pending benchmark evidence).

Three new kwargs allowed in `_JOINT_SUPPORTED_KWARGS`:
- `leaf_solver` — `"standard"` (default) or `"dro"`
- `dro_radius` — float ≥ 0; `0.0` collapses to standard byte-for-byte
- `dro_metric` — `"wasserstein"` (only supported value in v0.10.5)

Works under both `tree_growth="level"` and `tree_growth="leaf"`, and
composes with MorphBoost (`training_mode="morph"`) and DART/GOSS
boosting modes. Factor neutralization on the joint trainer remains
deferred to **v0.10.6**.

## 0.10.4

Adds MorphBoost (Kriuk 2025, arXiv:2511.13234) to the joint multi-output
trainer used by `MultiLabelGBMRanker(multi_label_mode="joint")`. This is
the first of three deferred items from `docs/limitations.md` Limitation 2
to ship; DRO leaves and factor neutralization on the joint trainer land
in v0.10.5 and v0.10.6 respectively. Default behaviour for every existing
user-facing API remains byte-identical to v0.10.3 when MorphBoost is not
opted into (the engine skips morph plumbing entirely when
`params.morph_config.is_none()`).

### Added — MorphBoost on the joint trainer

- `MultiLabelGBMRanker(multi_label_mode="joint", training_mode="morph", …)`
  now activates MorphBoost on the shared-tree multi-output trainer.
  Honors the full single-output MorphBoost surface:
  `morph_rate`, `evolution_pressure`, `morph_warmup_iters`,
  `info_score_weight`, `depth_penalty_base`, `balance_penalty`,
  `lr_schedule`, `lr_warmup_frac`. Per-iteration LR schedule (constant
  or warmup-cosine), per-leaf depth penalty
  (`depth_penalty_base ^ (depth/3)` where
  `depth = (local_node_id + 1).ilog2()`), and per-iteration leaf
  shrinkage (`1 − morph_rate * round/total`) all apply uniformly across
  the K-output leaf values.

- Multi-output split-gain dispatch: two new helpers in
  `crates/engine/src/shared_histogram.rs` —
  `compute_multi_output_split_gain_morph` and
  `find_best_multi_output_categorical_split_morph` — sum per-output
  morph gain across K outputs. Each output uses its own
  `(grad_mean, grad_std)` snapshot from `MorphState::ema_stats[k]`. The
  morph formula (`crates/backend_cpu/src/morph.rs::compute_morph_gain`)
  is inlined per-output rather than depended on through the backend
  crate (engine cannot depend on backend-cpu).

- Per-side row count for the info-gain term is approximated via
  `hess.max(0.0) as u32` (multi-output histogram doesn't carry exact
  counts). Exact for objectives where hessian ≡ 1 per row
  (`squared_error`, `queryrmse`) and a monotone proxy for ranking. The
  dominant post-warmup signal is the gradient-gain term (weighted by
  `1 - info_score_weight`) which uses `(g, h)` directly. Threading
  exact per-bin counts would require a 1.5× expansion of
  `MultiOutputHistogram` and is deferred. Warmup byte-equivalence with
  the standard K-output gain is guaranteed regardless.

- MorphBoost EMA persists through the artifact's `MorphMetadata`
  section. `JointWarmStartState.initial_ema_stats: Option<Vec<GradientEmaStats>>`
  re-seeds `MorphState::ema_stats` on warm-resume so the gradient-
  statistics smoothing is continuous across the resume boundary — new
  rounds see the same per-output `(mean, std)` they would have seen
  had training never been interrupted. The PyO3 bridge auto-extracts
  the snapshot from `init_artifact_bytes` via
  `TrainedModel::from_artifact_bytes(...).morph_metadata` and threads
  it through.

  **MorphBoost warm-resume is NOT byte-equivalent to a fresh longer fit
  (PR #37 review C3).** Per-iteration leaf shrinkage
  (`1 − morph_rate * round/total`) and LR schedule are resolved against
  the `total_iterations` horizon at training time. A prior fit with
  `n_estimators=6` baked its first six trees against a 6-round horizon;
  resuming with `n_estimators=4` runs the new four rounds against a
  10-round horizon but the prior six trees keep their original
  shrinkage. So a `6+4` warm-resumed MorphBoost fit does not match a
  fresh `n_estimators=10` MorphBoost fit; the prior trees can't be
  retroactively re-scaled. The EMA continuity is the practical
  guarantee; byte-level reproducibility across a horizon change is
  intentionally out of scope. This mirrors the single-output MorphBoost
  warm-start behavior. The regression
  `joint_morph_warm_resume_preserves_ema_continuity_not_byte_equivalence`
  pins both invariants.

### Internal

- New `JointMorphContext` (private to `crates/engine/src/joint.rs`)
  carries the per-round morph snapshot needed by `build_joint_round*`:
  K per-output `(grad_mean, grad_std)` extracted from
  `MorphState::ema_stats`, the precomputed per-iteration constants,
  and the iteration / total horizon. Distinct from the `pub(crate)`
  `crate::MorphTreeContext` which is tied to single-output `MorphState`.

- `build_joint_round` factored into a public no-morph wrapper + a
  private `build_joint_round_inner` that takes
  `Option<&JointMorphContext>` and routes both the numeric threshold
  sweep and the Fisher-sort categorical scan through the morph
  variants when present. `build_joint_round_leafwise` gains the same
  `morph_ctx` parameter.

- `fit_joint_inner` constructs `MorphState::new(cfg, K,
  total_iterations, learning_rate)` when `params.morph_config.is_some()`.
  `total_iterations` covers warm-start prefix + new rounds so the LR
  schedule + leaf-shrink curve see the full horizon, mirroring the
  single-output multiclass path. EMA stats are updated per-round from
  freshly computed gradients BEFORE GOSS / row-subsample / tree-building
  so morph split selection sees the latest snapshot.

- `_JOINT_SUPPORTED_KWARGS` now contains 31 entries — 9 MorphBoost
  kwargs added. New `_build_joint_morph_config` helper in
  `bindings/python/alloygbm/multi_label_ranker.py` reuses the existing
  `alloygbm._morph.build_morph_config_dict` so defaults match
  `GBMRegressor` / `GBMRanker`.

### Deferred to v0.10.5 / v0.10.6

- **Joint DRO leaves** — `leaf_solver="dro"` on the joint trainer.
  Tracked for v0.10.5.

- **Joint factor neutralization** — `neutralization="pre_target" |
  "per_round_gradient" | "split_penalty"` + `factor_exposures=`. The
  PyO3 bridge currently rejects `factor_exposures` unconditionally
  under `multi_label_mode="joint"`. Tracked for v0.10.6.

Both deferred items remain in `docs/limitations.md` Limitation 2 with
explicit version markers.

## 0.10.3

Closes the four "v0.10.3" follow-ups carved out of the v0.10.2 joint-trainer
parity work in `docs/limitations.md` Limitation 2. The
`MultiLabelGBMRanker(multi_label_mode="joint")` wrapper now accepts
native-categorical splits from the Python surface, and the joint trainer
gains `boosting_mode="goss"`, `boosting_mode="dart"`, and `warm_start=True` +
`init_model=...`. Default behaviour for every existing user-facing API
remains byte-identical to v0.10.2 when the new knobs are not opted into.

### Added — joint native-categorical Python wiring

- The Rust-level joint native-categorical path
  (`fit_joint_multi_output_with_categorical` +
  `find_best_multi_output_categorical_split`) was already in v0.10.2; the
  PyO3 bridge now re-bins requested columns to `bin_index == category_id`
  before invoking the trainer, mirroring the single-output path's
  `apply_categorical_encoding_to_training_matrices_multi`. The
  `_JOINT_SUPPORTED_KWARGS` allow-list re-adds
  `categorical_feature_indices` and `max_cat_threshold`.

### Added — joint GOSS row sampling

- New `select_joint_row_indices_for_round` helper inside
  `crates/engine/src/joint.rs` mirrors
  `select_row_indices_for_round_multiclass`: per-row score is
  `s_i = Σₖ |g_{i,k}|` across the K per-output gradient buffers, a single
  row mask is shared across all buffers, and the amplification factor
  mutates every per-output gradient/hessian in lockstep so histograms
  remain unbiased.
  `MultiLabelGBMRanker(multi_label_mode='joint', boosting_mode='goss',
  goss_top_rate=..., goss_other_rate=...)`.

### Added — joint DART boosting

- Dropout / normalize cycle added to `fit_joint_inner` (the renamed
  inner of `fit_joint_multi_output_with_categorical`). One tree per
  round on the joint trainer simplifies bookkeeping vs. multiclass
  DART: `dart_state.tree_weights` has length `rounds_completed` and
  `dart_round_start_offsets[r]` / `dart_round_counts[r]` collapse to a
  flat per-round pair. Reuses `engine::dart::{select_dropouts,
  apply_normalization}` unchanged. The per-round flow:
  subtract dropped trees at -w_old → compute gradients on the
  dropped-out residual → build tree → pre-scale leaves by lr → walk
  new tree at scale 1.0 → rescale new tree from 1.0 → new_w; re-add
  dropped trees at w_old · drop_factor.
- After the round loop, per-tree `tree_weight` is stamped onto every
  stump in that tree so `TrainedModel::to_artifact_bytes` emits the
  existing `DartTreeWeights` section (kind=11) automatically.
- `JointPredictor` extended with `tree_weights: Vec<f32>` parallel to
  `rounds`. `predict_row` multiplies each tree's leaf contribution by
  `tree_w`, collapsing to v0.10.2 behavior when every weight is 1.0.
- Refactored the v0.10.0 in-loop joint tree walk into a shared
  `walk_tree_into_predictions(tree_stumps, ..., sign, scale)` helper,
  used by the new-tree update, DART dropout subtraction, DART
  re-add, and warm-start replay. The helper extracts local node IDs
  via `node_id % TREE_NODE_STRIDE` so it works both pre-encode
  (round-result stumps) and post-encode (stumps already in `all_stumps`).
  `MultiLabelGBMRanker(multi_label_mode='joint', boosting_mode='dart',
  dart_drop_rate=..., dart_max_drop=..., dart_normalize_type=...,
  dart_sample_type=...)`.

### Added — joint warm-start

- New `JointWarmStartState { baselines, stumps,
  initial_rounds_completed, initial_dart_tree_weights }` + new
  `fit_joint_multi_output_with_warm_start` entry point.
  `MultiLabelGBMRanker(multi_label_mode='joint', warm_start=True,
  init_model=<prior_fit>)` cracks open the prior fit's joint artifact
  + baselines + rounds_completed, replays prior stumps' contributions
  onto `predictions`, re-encodes new-round `node_id` starting at
  `initial_rounds_completed`, and (under DART) reconstructs
  `dart_state.tree_weights` from per-stump `tree_weight`.
- All per-round seeds (GOSS, row_subsample, col_subsample,
  `build_joint_round*`, DART `select_dropouts`) mix
  `global_round = round + initial_rounds` so an N+M warm-resumed fit
  produces identical RNG draws to a fresh N+M fit on rounds N..N+M.
- The `MultiLabelGBMRanker` bundle format v2 mode byte already encoded
  everything needed for warm-resume.
- `JointTrainingSummary.rounds_completed` now reports the TOTAL
  (prior + new) count.

### Deferred

- **Joint MorphBoost / DRO / factor neutralization** — tracked for
  v0.10.4. These touch the per-row gradient pipeline more invasively
  than GOSS/DART/warm-start and need their own design pass.

### Internal

- `fit_joint_multi_output_with_categorical` now delegates to a private
  `fit_joint_inner`, matching the single-output engine's
  `fit_iterations*` → inner-impl pattern. Both the cold-start and
  warm-start public entry points route through `fit_joint_inner`.
- Refactored the v0.10.0 in-loop tree walk into
  `walk_tree_into_predictions` (shared by round-end add, DART
  subtract/re-add, warm-start replay).
- PyO3 bridge `train_joint_multi_label_ranker` signature extended with
  six new keyword-only args (`boosting_mode`, `goss_*`, `dart_*`,
  `init_artifact_bytes`, `init_baselines`, `init_rounds_completed`)
  via PyO3's `#[pyo3(signature = ...)]` defaults.

### Fixed in v0.10.3 (PR #36 review)

- **C1 + C3 — joint native-categorical rebinner**: the v0.10.3 rebinner
  initially used `v.round() as i64` for category ID extraction and
  remapped raw values to dense `0..K-1` IDs in the binned matrix.
  `JointPredictor::predict_row` reads the raw feature value via `v as i64`
  (truncation) and treats it directly as the category ID, so two
  invariants must hold for train/predict agreement: (a) values must be
  exact integer-valued floats (round vs truncate disagree on `0.6`);
  (b) values must already be dense zero-based IDs (the dense remapping
  isn't reflected at predict time). The rebinner now uses truncation
  consistently AND validates both invariants up front, raising a clean
  `ValueError` pointing users at sklearn `LabelEncoder` when violated.
  Persisting and applying a per-feature `cat_to_id` mapping in the
  joint artifact path (so arbitrary numeric category IDs work without
  user pre-encoding) is tracked for v0.10.4 alongside
  `categorical_state` plumbing on the joint predictor.
- **C2 — warm-start stump feature_index validation**: the joint
  warm-start replay path (`walk_tree_into_predictions`) indexes
  `binned_matrix.bins[row * feature_count + feature]`. Without
  validation, a prior fit trained on a wider feature set would panic
  the Rust side via out-of-bounds indexing instead of surfacing a
  clean error. `fit_joint_inner` now validates every prior stump's
  `feature_index < feature_count` before replay and returns a
  user-actionable error.
- **C4 — `_fit_joint` init_model schema validation**: defense in depth
  on the Python boundary so we never trigger the Rust panic from C2.
  Validates `init_model._joint_feature_count == feature_count`,
  `init_model.n_labels_ == n_labels`, and rejects DART <-> non-DART
  warm-resume transitions (silently mishandles per-tree weights).

## 0.10.2

Closes the leaf-wise multiclass DART limitation and the first slice of
joint-path feature parity. The joint trainer
(`engine::joint::fit_joint_multi_output`) gains leaf-wise growth + native
categorical splits + interaction constraints + min_split_gain + row/col
subsample. `GBMClassifier(boosting_mode="dart")` with K ≥ 3 classes now
works under `tree_growth="leaf"`. Default behaviour for every existing
user-facing API remains byte-identical to v0.10.1 when the new features
are not opted into.

### Added — joint trainer core feature parity

- `engine::joint::fit_joint_multi_output` honors `tree_growth="leaf"` +
  `max_leaves` via new `build_joint_round_leafwise` (priority-queue
  best-first growth keyed by K-output split gain). Same constraints as
  level-wise (`min_data_in_leaf`, `min_split_gain`, etc.) apply.
- Native-categorical splits on the joint path (Rust-level only). The
  new `find_best_multi_output_categorical_split` in
  `crates/engine/src/shared_histogram.rs` (Fisher-sort over K outputs,
  ordering by output-0 Newton score, ≤ 64 categories per feature) is
  sound when fed bins where `bin_index == category_id`. The new entry
  point `fit_joint_multi_output_with_categorical` accepts a
  `&[CategoricalFeatureInfo]` slice; the original
  `fit_joint_multi_output` remains as a thin wrapper passing an empty
  slice (byte-identical to v0.10.1).
  **Python surface is NOT yet wired in v0.10.2** — the
  `MultiLabelGBMRanker(multi_label_mode="joint")` wrapper rejects
  `categorical_feature_indices` and `max_cat_threshold` because the
  current Python bridge bins all features with
  `ContinuousBinningStrategy::Linear`, which doesn't preserve the
  `bin_index == category_id` invariant the JointPredictor relies on.
  Wiring the proper categorical preparation path through the joint
  bridge is tracked for v0.10.3.
- `interaction_constraints` on the joint trainer — reuses the
  single-output `InteractionConstraintIndex` via `pub(crate)` visibility.
  `HashMap<u32, u64>` tracks per-node active group bitset; descent
  narrows on each split.
- `min_split_gain` honored on the joint trainer (rejects splits below
  the threshold).
- `row_subsample` on the joint trainer — seeded per-round Bernoulli row
  mask via xorshift64*; masked rows get zeroed gradients (LightGBM
  `bagging_fraction` semantics).
- `col_subsample` on the joint trainer — seeded per-round feature mask;
  all-masked edge case falls back to all-allowed (LightGBM
  `feature_fraction` behavior).
- Python `_JOINT_SUPPORTED_KWARGS` expanded to permit
  `min_split_gain`, `row_subsample`, `col_subsample`,
  `interaction_constraints`, `tree_growth`, `max_leaves`.
  `categorical_feature_indices` and `max_cat_threshold` are *not*
  permitted in joint mode in v0.10.2 (see native-categorical bullet
  above); they remain rejected with a clear `NotImplementedError`.

### Fixed in v0.10.2 (post-merge review)

- **Joint `col_subsample`**: the per-round feature mask was seeded by
  `params.seed` alone, so every tree sampled the identical feature
  subset (defeating column sampling's purpose). The seed now also
  mixes in the round index, matching LightGBM `feature_fraction` and
  the single-output trainer's per-round behavior.
- **Joint `row_subsample`**: previously zeroed gradients of unsampled
  rows but kept them in `node.row_indices`, which meant
  `min_data_in_leaf` could be satisfied by rows that didn't actually
  contribute to the histogram. The root node now contains only the
  sampled row subset, so `min_data_in_leaf` operates on the sampled
  set (matching the single-output trainer).
- **Test rename**: `test_multiclass_dart_leaf_wise_validation_early_stopping_works`
  was accidentally defined under the same name as the existing
  `test_multiclass_dart_with_validation_early_stopping`, so Python
  silently kept only the second and the v0.10.2 leaf-wise validation
  case wasn't running. Renamed to its intended name and re-verified
  it exercises the new code path.

### Added — leaf-wise multiclass DART

- `GBMClassifier(boosting_mode="dart")` with K ≥ 3 classes now supports
  `tree_growth="leaf"` + `max_leaves`. The v0.10.1 level-wise
  restriction in `fit_multiclass_iterations_impl` was lifted; the
  per-class `dart_round_start_offsets[k]` / `dart_round_counts[k]`
  bookkeeping was already growth-mode-agnostic (snapshots
  `class_stumps[k].len()` around each `build_tree_*` call). Validation
  early-stopping DART transition and DART warm-start tree-weight
  reconstruction both work without code changes; verified by new
  regression tests in `bindings/python/tests/test_multiclass_dart.py`.

### Deferred

- Joint trainer GOSS / DART / warm-start: v0.10.3
- Joint trainer MorphBoost / DRO / neutralization: v0.10.4

## 0.10.1

Closes the three v0.10.x deferred limitations from v0.10.0: joint
`MultiLabelGBMRanker` Python surface, multiclass softmax + GOSS, and
multiclass softmax + DART (including warm-start). Default behaviour
for every existing user-facing API remains byte-identical to v0.10.0
when the new features are not opted into.

### Added

- **`MultiLabelGBMRanker(multi_label_mode="joint")` Python surface.**
  New PyO3 entry point `train_joint_multi_label_ranker` wraps
  `engine::joint::fit_joint_multi_output` (v0.10.0 infra); new
  `JointPredictorHandle` py-class wraps `engine::joint::JointPredictor`
  for K-output prediction. Default mode is still `"independent"` (the
  K-per-label `GBMRanker` fallback from v0.7.1) — joint is opt-in.
  Bundle format (`.alloy` files written via `save_model`) bumped to
  v2 with an explicit mode byte; v1 bundles still load as independent
  mode. Joint mode in v0.10.1 supports level-wise growth, the
  standard boosting mode, and the built-in `squared_error` /
  `queryrmse` / `rank:pairwise` / `rank:ndcg` / `rank:xendcg`
  objectives. Joint-path feature parity (MorphBoost, neutralization,
  DRO, interaction constraints, leaf-wise, GOSS, DART, warm-start)
  is targeted for later v0.10.x releases.
- **`GBMClassifier(boosting_mode="goss")` for K ≥ 3 classes.** Per-row
  score `s_i = Σₖ |g_{i,k}|` (LightGBM convention) drives a shared
  sampling mask across all K class gradient buffers; the
  amplification factor is applied identically to every class's grad
  and hess. The multiclass round loop was refactored so the K
  gradient buffers are pre-computed before sampling (every class
  channel must be visible to the scorer before deciding which rows
  to keep / amplify).
- **`GBMClassifier(boosting_mode="dart")` for K ≥ 3 classes.** Per-
  class prediction vectors get per-round subtract/readd of dropped
  tree contributions scaled by `dart_state.tree_weights`. Dropout
  flat index `prior_round * K + class_k` resolves to a single stump
  in `class_stumps[class_k][prior_round]`. After K new trees are
  built each round they are rescaled to `new_w = 1/(n_dropped + 1)`,
  the dropped trees are re-added at their rescaled weights, and
  `stump.tree_weight = new_w` is stamped on each new stump. Requires
  `tree_growth="level"` in v0.10.1.
- **Multiclass DART warm-start.**
  `MultiClassWarmStartState.initial_dart_tree_weights` carries the
  flat round-major × class-k per-tree weights from the prior fit so
  continuation seeds `dart_state.tree_weights` correctly. Historical
  RNG-driven dropouts are intentionally not persisted; new rounds
  start fresh dropout bookkeeping (matching the v0.10.0 binary path).


- **`MultiLabelGBMRanker.__init__` accepts `multi_label_mode`.**
  Defaults to `"independent"`; `"joint"` opts into the new shared
  tree training. The kwarg name avoids collision with
  `GBMRanker.training_mode` (MorphBoost selector `"manual"` /
  `"morph"`) that would have broken v0.7.1 callers passing
  `training_mode="morph"` through the multi-label wrapper.
- **`JointTrainingSummary`** gains a `rounds_completed: usize` field
  for parity with single-output training summaries.

## 0.10.0

Infrastructure release: lays the Rust-level foundation for joint
multi-output learning and closes the v0.9.0 `DART + warm_start`
follow-up. Default behaviour for every existing user-facing API
(`GBMRegressor`, `GBMClassifier`, `GBMRanker`, `MultiLabelGBMRanker`)
remains byte-identical to v0.9.0 — the new artifact section is only
emitted when the (currently Rust-only) joint trainer produces a model.

### Added

- **DART + `warm_start` continuation.** `GBMRegressor`,
  `GBMClassifier`, and `GBMRanker` now accept the combination
  `boosting_mode="dart"` + `warm_start=True` (or `fit(..., init_model=prior_model)`).
  `WarmStartState` gains an optional `initial_dart_tree_weights`
  field that captures the per-stump `tree_weight` snapshot from the
  prior fit. The engine seeds `dart_state.tree_weights` from this
  snapshot and pre-populates the `round_start_offsets` /
  `dart_round_counts` arrays from the warm-start tree shapes so
  new-round dropouts can correctly subtract/replay prior trees.
  Historical RNG-driven `dropped_per_round` is intentionally not
  persisted; new rounds start fresh dropout bookkeeping going
  forward, matching the natural semantics of resuming an arbitrary
  DART continuation. The v0.9.0 rejection error is removed.
- **K-output shared-histogram primitive** (`crates/engine/src/shared_histogram.rs`).
  `MultiOutputHistogram` accumulates K (grad, hess) pairs per
  (feature, bin) in one sweep. Layout:
  `feature-major → bin-major → output-major → (grad, hess) interleaved`.
  Includes `build_multi_output_histogram_inplace`,
  `subtract_multi_output_histogram` (subtraction trick for K
  outputs), and `compute_multi_output_split_gain` (sums per-output
  Newton/XGBoost gain across K outputs). Foundation for joint
  multi-label boosting (v0.10.1) and multiclass DART/GOSS (v0.10.1+).
- **`MultiOutputLeafValues` artifact section** (kind index 13). New
  optional artifact section storing per-stump K-output leaf values
  (`Vec<f32>` of length `2 * n_outputs` per stump). `TrainedStump`
  gains an optional `multi_output_leaf_values: Option<(Vec<f32>, Vec<f32>)>`
  field carrying the K-vector for each child. Emitted only when a
  joint trainer is used; scalar / linear-leaf / multiclass-softmax
  artifacts remain byte-identical to v0.9.0.
- **Rust-level joint multi-output trainer.**
  `crates/engine/src/joint.rs` exposes:
  - `JointObjective` enum (`squared_error`, `queryrmse`, `rank:pairwise`,
    `rank:ndcg`, `rank:xendcg`) for per-output gradient dispatch.
  - `build_joint_round(params, binned_matrix, grads_per_output, n_outputs)` —
    one shared-tree level-wise round that uses the K-output histogram
    primitive and emits stumps carrying K-output leaf values.
  - `fit_joint_multi_output(params, feature_count, binned_matrix,
    targets_per_output, group_id, per_output_objective, n_estimators)` —
    full training loop returning a `JointTrainingSummary { baselines,
    model, per_output_objective_names }`. Each model serializes
    cleanly through the existing `TrainedModel::to_artifact_bytes`
    pipeline.
  - `JointPredictor` — compact joint-mode predictor that decodes a
    joint artifact and exposes `predict_row` / `predict_batch`
    returning shape `(n_outputs,)` / `(n_rows, n_outputs)`.
  Scope is intentionally minimal for v0.10.0: level-wise growth
  only, no MorphBoost / DRO / neutralization / leaf-wise /
  native-categorical / GOSS / DART / warm-start on the joint path.

### Deferred to v0.10.x

- **Python `MultiLabelGBMRanker(training_mode="joint")` user-facing surface** —
  the Rust infrastructure is complete; the Python wrapper is targeted
  for v0.10.1.
- **Multiclass softmax + DART / GOSS** — engine plumbing into the
  K-output histogram primitive is targeted for v0.10.1+.
- **Leaf-wise / MorphBoost / DRO / neutralization on the joint path** —
  feature parity with the single-output trainer is targeted for v0.10.x.

### Resolved limitations

- v0.9.0 "DART + warm_start not yet supported" → resolved.

## 0.9.0

Minor feature release: closes the v0.8.0 DART placeholder (Limitation 2)
and resolves the carry-forward NaN routing bug on the linear-rank
predict path (Limitation 4). Default behaviour is byte-identical to
v0.8.0 on every API surface — DART artifacts only emit the new
`DartTreeWeights` section when at least one stump has a non-1.0 weight,
which never happens under `boosting_mode="standard"` (the default) or
`boosting_mode="goss"`.

### Added

- **DART boosting mode (Dropouts meet MART).** New `boosting_mode="dart"`
  on `GBMRegressor`, binary `GBMClassifier`, and `GBMRanker`. Four
  parameters expose the LightGBM-style API:
  - `dart_drop_rate` (default `0.1`) — per-tree drop probability per round
  - `dart_max_drop` (default `50`) — cap on the number of trees dropped
    per round
  - `dart_normalize_type` (`"tree"` or `"forest"`, default `"tree"`) —
    rescale policy after the new tree is fit
  - `dart_sample_type` (`"uniform"` or `"weighted"`, default
    `"uniform"`) — uniform sampling or `|tree_weight|`-weighted sampling
  The per-round dropout + normalization cycle lives in a new module
  `crates/engine/src/dart.rs` (no new dependencies — uses the existing
  `mixed_hash` splitmix64 derivative for deterministic per-stump
  decisions). Per-stump `tree_weight: f32` is plumbed through
  `TrainedStump` and persisted via a new `DartTreeWeights` artifact
  section (kind index 12), emitted only when at least one weight
  diverges from 1.0. Multiclass DART and DART + `warm_start` are
  rejected with clear errors — tracked as v0.10.x follow-ups.

### Fixed

- **NaN routing on the linear-rank predict path (Limitation 4
  resolved).** The predict-time quantize helpers
  (`quantize_dense_values_linear_inplace_wide`,
  `quantize_dense_values_linear_rank_inplace_wide`, and the inline
  loop in `predict_dense_quantized_with_summary_bytes`) now preserve
  `f32::NAN` through the f32 cast instead of falling through to bin 0.
  The predictor's existing `feature_value.is_nan() → default_left`
  short-circuit at `crates/predictor/src/lib.rs:148` then fires
  automatically, restoring the learned-missing-direction routing on
  rank-binned columns. Additionally, `LinearLeaf::eval` and
  `LinearLeafCompact::eval` now skip NaN regressor features when
  accumulating the linear sum so PL-leaf predictions don't NaN-poison
  on a `w · NaN` step. Pure-linear, pure-quantile, and linear-rank
  paths now share consistent NaN semantics.

### Known limitations carried forward to v0.10.0

- Multiclass softmax + DART is still rejected — requires per-class
  gradient bookkeeping during the dropout step.
- DART + `warm_start` is rejected — requires persisting
  `tree_weights` and `dropped_per_round` in `WarmStartState`.
- Joint shared-tree multi-label ranking and the K-output
  shared-histogram engine primitive remain v0.10.0 targets.

## 0.8.0

Minor feature release: closes the mixed linear-rank SHAP carry-forward
from v0.7.4 (Limitation 4) and adds LightGBM-style GOSS sampling as a
new opt-in boosting mode.  Default behaviour is byte-identical to v0.7.5
on every API surface.

The other two original v0.8.0 targets — DART boosting mode and joint
shared-tree multi-label ranking — were scope-split out to v0.9.0 and
v0.10.0 respectively to keep this release reviewable.  `BoostingMode::Dart`
is reserved in the API (Python `boosting_mode="dart"` raises
`NotImplementedError`; the Rust trainer rejects it with a clear error
message) so v0.9.0 can land DART training without further `TrainParams`
changes.

### Added

- **GOSS sampling (gradient-based one-side sampling).**  New
  `boosting_mode="goss"` opt-in on `GBMRegressor`, `GBMClassifier`
  (binary), and `GBMRanker`, with `goss_top_rate` (default `0.2`) and
  `goss_other_rate` (default `0.1`) controlling the kept-top fraction
  and sampled-low fraction respectively.  Implements the LightGBM
  algorithm: score rows by `|gradient|`, keep the top `top_rate`,
  sample `other_rate` from the rest, and multiply the sampled-low
  rows' gradient + hessian by `(1 - top_rate) / other_rate` so the
  histogram statistics remain an unbiased estimator of the full-data
  gradient sums.  See `engine::goss_sample_indices` and
  `engine::select_row_indices_for_round`.  Multiclass softmax rejects
  non-Standard boosting modes with a clear error message
  ("...not yet supported for multiclass objectives...") — a v0.8.1
  follow-up will add per-class gradient scoring.
- `BoostingMode` enum and validation in `alloygbm-core` covering
  Standard / Goss / Dart.  DART is a placeholder in v0.8.0: the
  Python `__init__` raises `NotImplementedError("dart is reserved
  for a v0.8.0 follow-up commit")` and the Rust validation layer
  passes through the placeholder so DART implementation work can
  proceed incrementally without further core changes.

### Fixed

- **SHAP strict additivity on the mixed linear-rank binning path
  (Limitation 4).**  When `continuous_binning_strategy="linear"` is
  combined with per-feature *rank-based* linear binning on at least
  one column (`_continuous_feature_linear_rank_flags` has any `True`
  entry), `shap_values()` previously fell back to the legacy
  quantize-then-walk SHAP path, which exempts `leaf_model="linear"`
  artifacts from strict additivity via the
  `binning.is_none() && model_has_linear_leaves(model)` rule in
  `crates/shap/src/lib.rs::verify_additivity`.
  v0.8.0 adds `BinningContext::LinearRank`, a new variant carrying
  per-feature sorted unique values, global `feature_mins` /
  `feature_maxs`, and `max_data_bin`.  At the
  `explain_rows_from_model` entry point SHAP internally quantizes
  raw rows to bin indices using exactly the same rules as
  `predict_dense_quantized_linear_rank`
  (linear-quantize unflagged features, rank-quantize flagged
  features, both following `round_half_away_from_zero` clamped to
  `[0, max_data_bin]`) and dispatches the remainder of the
  path-walker with `BinningContext::PreBinned` semantics.  Both
  tree traversal and PL-leaf evaluation now share the bin-index
  space the predictor evaluates in, so strict additivity holds for
  `leaf_model="linear"` (and constant leaves stay correct).
  The Python `_shap_binning_kwargs()` helper returns
  `{"binning_kind": "linear_rank", "feature_mins": …,
  "feature_maxs": …, "max_data_bin": …,
  "linear_rank_per_feature": …}` whenever any per-feature rank
  flag fires; `GBMClassifier` and `GBMRanker` inherit the fix via
  the shared `GBMRegressor._shap_binning_kwargs` implementation.

## 0.7.5

Bug-fix release.  Closes Limitation 5 from v0.7.4 — the pre-existing
TreeSHAP polynomial-path additivity drift on trees with a feature
appearing more than once on a root-to-leaf path.  No user-visible API
breakage.

### Bug fixes

- **TreeSHAP polynomial-path strict additivity (Limitation 5).**  The
  Rust port of the TreeSHAP polynomial algorithm in
  `crates/shap/src/lib.rs::ts_unextend_path` was shifting the entire
  `PathElement` struct (including `pweight`) to fill the gap left by
  removing a duplicate feature from the path.  This clobbered the
  pweights that the unwind loop had just carefully recomputed in
  place — the reference implementation in `slundberg/shap`
  (`shap/explainers/pytree.py`) stores the four path fields as four
  parallel arrays and only shifts the first three
  (`feature_index`, `zero_fraction`, `one_fraction`), preserving
  pweights.  The fix shifts those three fields explicitly and leaves
  `pweight` alone.  Strict additivity now holds end-to-end on the
  polynomial path for the broad cases that were previously failing.
  Hands-on validation: a synthetic full-tree sweep
  (`tree_shap_polynomial_path_matches_brute_force_on_full_trees`)
  covers depths 2-7 × n_features {2,3,5,8,12} including all
  configurations that force path-duplicate features, asserting
  polynomial matches brute-force per-feature within 1e-5.  End-to-end
  Python coverage: the formerly `@xfail(strict=True)` regression
  `test_strict_additivity_via_tree_shap_polynomial_path` in
  `bindings/python/tests/test_shap_pl_strict_additivity.py` now
  passes as a regular test.  Pre-existing in v0.7.3 and earlier;
  uncovered during v0.7.4 PR #27 review and pinned with an xfail at
  that time pending the v0.7.x follow-up that this release ships.

### Documentation

- `docs/limitations.md`: Limitation 5 promoted to Resolved.
- Other documented v0.7.x follow-ups (mixed linear-rank SHAP path,
  GOSS+DART, joint multi-label ranking, shared-histogram engine)
  remain deferred to v0.8.0.

## 0.7.4

Bug-fix release.  Closes the remaining v0.7.x carryover documented in
`docs/limitations.md` for SHAP strict additivity on
`leaf_model="linear"` artifacts.  No user-visible API breakage.

### Bug fixes

- **SHAP strict additivity for PL leaves.**  Pre-v0.7.4,
  `distribute_linear_terms_for_row` credited the per-feature deviation
  `Σⱼ wⱼ·(xⱼ − μⱼ)` only at the **terminal** leaf of each tree.  The
  predictor accumulates `leaf.eval_row(row)` at **every visited node**
  along the row's path, so SHAP was uncrediting one
  `Σⱼ wⱼ·(xⱼ − μⱼ)` per internal node per tree per row.  On a typical
  `n_estimators=100, max_depth=6` model this produced additivity gaps
  on the order of the predictions themselves (~4 units on
  predictions of magnitude ~10).  The fix walks the full path and
  credits the linear deviation for every visited leaf; the brute-force
  Shapley and TreeSHAP polynomial paths share the same helper so both
  get the fix.  The `model_has_linear_leaves` exemption in
  `verify_additivity` is now gated on `binning.is_none()` so the
  predictor-aligned `BinningContext` callers — i.e. the default Python
  path for continuous features — get the strict tolerance check
  (`atol + rtol·|predicted|`).
  Coverage: 44 new regression tests in
  `bindings/python/tests/test_shap_pl_strict_additivity.py` exercising
  every binning strategy × max-bin width × lambda × max-depth ×
  n-estimators combination plus `training_mode="manual"` and
  `"morph"`, `interaction_constraints`, `GBMRanker`, `GBMClassifier`
  (via the internal Rust check, since the raw margin isn't exposed in
  Python), `feature_importances()` (brute-force exact path), and
  mixed scalar+linear-leaf artifacts.  Strict additivity holds on the
  default predictor-aligned binning path for any model that dispatches
  to the brute-force exact Shapley path
  (`distinct_split_feature_count ≤ MAX_EXACT_SPLIT_FEATURES = 25`).
  Larger models that trigger the polynomial-TreeSHAP path are subject
  to a pre-existing additivity drift documented as Limitation 5 (also
  present in v0.7.3 and earlier).

### Documentation

- New Limitation 4 (`docs/limitations.md`): SHAP on the mixed
  linear-rank binning path — narrow edge case where
  `continuous_binning_strategy="linear"` combined with per-feature
  rank-based binning falls back to the legacy non-binning SHAP entry
  point, triggering the `leaf_model="linear"` exemption.  Deferred to
  v0.8.0.
- New Limitation 5 (`docs/limitations.md`): pre-existing TreeSHAP
  polynomial-path additivity drift on large gradient-trained trees
  (≥ 30 distinct split features, depth ≥ 6).  Uncovered during PR #27
  review; investigated but not isolated in minimal Rust reproductions.
  Coverage pinned by an `@xfail(strict=True)` regression test
  (`test_strict_additivity_via_tree_shap_polynomial_path`) so the
  eventual fix will flip the xfail to a regular pass.

### Documented for v0.7.x follow-ups (deferred to 0.8.0)

- Joint shared-tree multi-label ranking.  The current
  `MultiLabelGBMRanker` trains K independent per-label rankers under a
  unified API; this is numerically equivalent to training each label
  separately.  Joint shared-tree training (where a single ensemble
  updates all label predictions simultaneously) lands alongside the
  v0.8.0 shared-histogram speedup, where the architectural change has
  a real performance story.

## 0.7.3

Bug-fix release.  Closes the four limitations queued in v0.7.2 and
clears RUSTSEC-2025-0020.  No user-visible API breakage.

### Bug fixes

- **SHAP additivity tolerance.**  The check now uses
  `atol + rtol * |predicted|` (numpy `allclose` convention with
  `atol=1e-5`, `rtol=1e-4`) instead of a fixed `1e-5` absolute bound.
  Accumulated f32 round-off across larger explanation batches —
  `feature_importances()` over ~1000 rows of California Housing with
  `n_estimators=200` was the public-facing reproducer — no longer
  raises spurious "additivity check failed" `RuntimeError`s on healthy
  `leaf_model="constant"` artifacts.
- **SHAP path-walker uses predictor-aligned float thresholds.**
  Introduces `shap::BinningContext` (`Linear`, `Quantile`, `PreBinned`)
  and four new PyO3 entry points (`shap_explain_rows_with_binning`,
  `shap_global_importance_with_binning`, plus the `_dense` variants).
  When a binning context is provided, the path walkers compare
  `feature_value < float_threshold` with strict less-than (matching
  `convert_bin_thresholds_to_float*` in the predictor), eliminating
  the path-walk vs. predict-path divergence on continuous features.
  The Python regressor / classifier / ranker estimators now pass
  feature mins / maxs / cuts / binning kind into SHAP automatically,
  so `model.shap_values()` and `model.feature_importances()` Just Work
  for constant-leaf artifacts on continuous data.  The linear-leaf
  `model_has_linear_leaves` exemption stays in place for
  `binning=None` callers and is now only triggered for that legacy
  path.
- **MorphBoost warm-start now persists EMA.**  The MorphMetadata
  artifact section is bumped from v1 to v2 with an appended
  `Vec<GradientEmaStats>` (one entry per class).  `WarmStartState`
  and `MultiClassWarmStartState` gain an
  `initial_ema_stats: Option<Vec<GradientEmaStats>>` field; both
  single-class and multiclass training loops seed the fresh
  `MorphState.ema_stats` from this snapshot when warm-starting.
  Resuming a MorphBoost-trained model with `init_model=` now produces
  numerically meaningful continuations rather than starting the EMA
  cold.  v1 artifacts (pre-v0.7.3) decode with `ema_stats: Vec::new()`
  and the PyO3 bridge translates that into `initial_ema_stats: None`,
  preserving prior cold-EMA behaviour for legacy artifacts.
- **PyO3 0.23 → 0.24 (clears RUSTSEC-2025-0020).**  Bumps
  `pyo3 = "0.24"` and `numpy = "0.24"` in `bindings/python/Cargo.toml`.
  The bindings were already on the `Bound<>`-first API — zero
  `&PyAny`, zero `IntoPy`, no source changes needed.  The ignore
  entries in `deny.toml` and the cargo-audit CI step are removed; the
  advisory list is now intentionally empty.

### Documented for the next release (v0.7.4)

- **SHAP additivity for piecewise-linear leaves on continuous
  features.**  The bin-index vs. float-threshold mismatch in the path
  walker is fixed in v0.7.3, but linear-leaf weights and the
  `feature_baseline` are still trained in bin space, so SHAP's
  decomposition of `wⱼ · (xⱼ − μⱼ)` for `leaf_model="linear"`
  artifacts can still drift on continuous features.  Until a follow-up
  release switches PL weight training to raw feature space, the
  linear-leaf additivity check stays exempted.
- **Joint shared-tree multi-label boosting.**  `MultiLabelGBMRanker`
  still trains K independent per-label rankers.  A K-tree-per-round
  shared-ensemble objective for ranking is the remaining v0.7.x
  follow-up.

## 0.7.2

Documentation, supply-chain, and repo-hygiene release.  No user-facing
Python API surface changes.

### Documentation

- **Docs re-alignment with the v0.7.1 surface.**  Multiple docs still
  said "warm-start is rejected", "SHAP requires `leaf_model='constant'`",
  "no interaction constraints", or "single-label only" after v0.7.1
  shipped those features.  README, `docs/user/*.md`, the Sphinx mirror
  under `docs/site/source/*.rst`, `docs/roadmap/current.md`,
  `CLAUDE.md`, `AGENTS.md`, and `benchmarks/README.md` are now
  consistent with the actually-shipped v0.7.1 API.
- **Release guide & checklist.**  `docs/reference/release_checklist.md`
  is now a top-to-bottom operating manual: the authoritative inventory
  of every file that needs a version bump or content update, the stale-
  content `git grep` queries, the local + CI verification matrix, the
  tag/publish commands, and post-release bookkeeping.
- **API reference.**  `docs/site/source/api.rst` now auto-documents
  `MultiLabelGBMRanker` (missing in v0.7.1).
- **Runnable examples.**  New `examples/` directory with 8
  self-contained end-to-end scripts covering every public estimator,
  factor-neutral boosting, interaction constraints, warm-start
  continuation, and SHAP explanations.

### Repo hygiene & supply chain

- **CI now runs the full pytest suite.**  v0.7.1's `python-smoke` CI
  job built a wheel and ran 7 hand-written smoke snippets, but never
  invoked `pytest bindings/python/tests/` — meaning the 455-test
  Python suite was not enforced on merge.  It is now.
- **Cargo.lock is tracked.**  Reproducible builds between CI / local
  dev / release builds; standard guidance for workspaces that produce
  binaries (the Python extension cdylib).
- **`maturin` pinned in publish.yml** to the `>=1.7,<2.0` range
  declared in `pyproject.toml`'s build-system.requires, so a maturin
  major bump can't silently break a release.
- **`cargo-audit` + `cargo-deny` weekly + on every PR that touches
  Cargo manifests** via `.github/workflows/security-audit.yml`.
  Configured via the new `deny.toml` (narrow license allowlist,
  banned/duplicate dep checks, `crates.io`-only source restriction).
- **Coverage reporting** via `.github/workflows/coverage.yml`
  (`cargo-llvm-cov` + `pytest-cov`, both uploaded to Codecov).
- **`publish = false` on every workspace crate.**  None of them ship
  to crates.io; this prevents an accidental `cargo publish` from
  fragmenting the release surface and clears `cargo-deny`'s wildcard-
  dep warnings on workspace-internal `path` deps.
- **Repo metadata.**  New `CONTRIBUTING.md`, `SECURITY.md`,
  `.github/ISSUE_TEMPLATE/{bug_report,feature_request,config}.yml`,
  `.github/PULL_REQUEST_TEMPLATE.md`, `.github/CODEOWNERS`,
  `.github/dependabot.yml`, `.editorconfig`, `requirements-dev.txt`.
- **README badges:** CI status, PyPI version, Python versions, RTD
  docs, MIT license, Rust 1.92+.

### Documented for the next release (v0.7.3)

These are the limitations carried over from v0.7.1 plus two new ones
surfaced during this release's work:

- **SHAP path-walker still compares feature values against bin-index
  thresholds**; strict additivity is relaxed for PL-leaf artifacts.
  Path-walk alignment with the predictor's float thresholds.
- **MorphBoost warm-start does not restore the EMA snapshot** from the
  artifact, so resumed training starts EMA cold.
- **`MultiLabelGBMRanker` trains K independent per-label rankers.**
  Joint shared-tree multi-label boosting (one ensemble, K-tree-per-round
  ranking objective).
- **SHAP additivity tolerance is f32-tight (NEW).**  `shap_values()` and
  `feature_importances()` enforce
  `|predict(x) - (sum(shap) + expected_value)| <= 1e-5` per row.
  Accumulated f32 round-off across larger evaluation samples (e.g.
  `feature_importances()` over ~1000 rows of California Housing with
  `n_estimators=200`) exceeds it by a few ulps even on healthy
  `leaf_model="constant"` artifacts.  The arithmetic is correct; the
  tolerance is the issue.  Loosening to a relative-plus-absolute bound
  (`atol + rtol * |predict(x)|`) is queued.  Workaround: call
  `feature_importances()` on a representative subsample (≤500 rows).
- **PyO3 0.23 pinned — known advisory (NEW).**
  RUSTSEC-2025-0020 documents a buffer-overflow risk in
  `PyString::from_object` for `pyo3 < 0.24.1`.  AlloyGBM does not call
  `PyString::from_object`, so the advisory is not exploitable through
  the public Python API.  The upgrade to `pyo3 0.24+` (and matching
  `numpy` crate version) requires migrating the ~5,300-line bindings
  to the `Bound<>`-first API.  Ignored in `deny.toml` until the
  migration lands.

## 0.7.1

### New Features

- **SHAP for piecewise-linear leaves.**  `shap_values()` now accepts
  `leaf_model="linear"` artifacts and returns an interventional
  decomposition: the path-based TreeSHAP / brute-force machinery
  attributes each leaf's "constant part" (`intercept + Σ wⱼ·μⱼ_global`)
  while per-leaf row deviations `wⱼ·(xⱼ − μⱼ_global)` are credited
  directly to each regressor.  Global feature means are persisted in a
  new `FeatureBaseline` artifact section so SHAP is self-contained at
  explain time.
- **Per-round training diagnostics.**  Every estimator now exposes
  `diagnostics_per_round_` — a list of dicts containing
  `gradient_l2_norm`, `gradient_variance`, `hessian_l2_norm`, sampling
  counts, and (when factor neutralization is active) the
  `neutralization_effectiveness` score `1 − ‖projₘ‖ / ‖origₘ‖` clamped
  to `[0, 1]`.
- **Neutralized warm-start.**  `init_model` / `warm_start=True` with
  `neutralization=*` is now supported across `pre_target`,
  `per_round_gradient`, and `split_penalty` provided the caller supplies
  the same `factor_exposures` matrix used for the initial fit.  Mode,
  `factor_neutralization_lambda`, and (for `split_penalty`)
  `factor_penalty` must match the persisted contract; mismatches raise
  a clear "does not match" error.
- **Interaction constraints.**  LightGBM-compatible
  `interaction_constraints=[[…]]` on every estimator.  Each group is a
  set of feature indices; any root-to-leaf path is restricted to splits
  on features from a single still-active group.  Up to 64 groups per
  fit; enforced through both the level-wise and leaf-wise tree
  builders.
- **`MultiLabelGBMRanker`.**  Unified multi-output ranking estimator
  with `y` shaped `(n_rows, n_labels)` and `predict` returning the same
  shape.  Trains one independent `GBMRanker` per label sharing `group`
  / `factor_exposures` / kwargs, supports per-label
  `ranking_objective` lists, and slices `eval_set` y-columns per label
  so early stopping and custom eval metrics work end-to-end.

### Limitations Documented For The Next Release

- SHAP path-walker still compares feature values against bin-index
  thresholds; strict additivity is relaxed for PL-leaf artifacts.
  Path-walk alignment with the predictor's float thresholds is queued
  for v0.7.2.
- MorphBoost warm-start does not restore the EMA snapshot from the
  artifact, so resumed training starts EMA cold.  Persisting EMA is
  queued for v0.7.2.
- `MultiLabelGBMRanker` trains K independent per-label rankers.  Joint
  shared-tree multi-label boosting (one ensemble, K-tree-per-round
  ranking objective) is queued for v0.7.2.

## 0.7.0

### New Features

- **Factor-neutral boosting** via `neutralization` on `GBMRegressor`,
  `GBMClassifier`, and `GBMRanker`, with row-aligned fit-time
  `factor_exposures`. Supported modes are `none`, `pre_target`,
  `per_round_gradient`, and `split_penalty`.
- `neutralization="per_round_gradient"` projects each boosting round's
  objective gradients away from user-supplied factors. `split_penalty` also
  subtracts a factor-load penalty from split gain via `factor_penalty`.
- `factor_neutralization_lambda` controls the ridge term added to the factor
  Gram matrix used by target or gradient projection.

### Compatibility And Limitations

- `pre_target` is supported for `GBMRegressor` only and is rejected for
  classification and ranking.
- `per_round_gradient` supports `GBMRegressor`, `GBMClassifier`, and
  `GBMRanker`; multiclass classification projects each class-gradient column
  independently.
- `split_penalty` supports constant leaves and rejects
  `leaf_model="linear"`. It is compatible with `leaf_solver="dro"` and
  `training_mode="morph"`.
- `pre_target` rejects `eval_set` in this release because the public API does
  not yet accept validation-set factor exposures for consistent validation
  target residualization.
- `split_penalty` performs additional factor-exposure work during split search;
  benchmark it on production-sized data before assuming standard training
  throughput.
- Estimator `repr(...)` output now includes `neutralization`,
  `factor_neutralization_lambda`, and `factor_penalty`.
- This is training-time factor/gradient neutralization and split exposure
  regularization. It does not guarantee live-market or prediction-time zero
  exposure unless predictions are neutralized against evaluation-time factors
  outside the model.

### Benchmarks

- Added `alloygbm_factor_neutral` and `alloygbm_factor_neutral_dro` arms to
  `benchmarks/run_model_comparison.py`. For these arms, benchmark datasets
  without explicit factors synthesize `factor_exposures` from the first
  `min(5, n_features)` feature columns. These arms are smoke and stability
  checks, not standalone quality claims, because the synthesized factors are
  also present as model features.

## 0.6.0

### New Features

- **DRO-style scalar leaf solver** via `leaf_solver="dro"` on `GBMRegressor`,
  `GBMClassifier`, and `GBMRanker`. The v0.6.0 implementation is a fast,
  closed-form robust Newton update over within-leaf gradient uncertainty:
  `dro_radius` scales a dispersion penalty before the usual L1 soft-threshold
  and L2 Hessian denominator. `dro_metric="wasserstein"` is the only accepted
  value and denotes this Wasserstein-inspired gradient-uncertainty counterpart,
  not a full optimizer over raw feature/target distributions.
- **Zero-radius parity**: `leaf_solver="dro", dro_radius=0.0` preserves standard
  constant-leaf predictions while writing optional DRO metadata to artifacts.
- **MorphBoost composition**: `leaf_solver="dro"` composes with
  `training_mode="morph"`; robust gradient gain is computed first, then MorphBoost
  blends in its information score and leaf scaling.

### Compatibility And Limitations

- Default `leaf_solver="standard"` preserves existing behavior.
- `leaf_solver="dro"` requires `leaf_model="constant"` in v0.6.0. PL trees
  (`leaf_model="linear"`) continue to use the standard linear-leaf solver.
- Inference speed is unchanged for DRO constant-leaf models because the robust
  leaf values are baked into the model artifact.

### Benchmarks

- Added an `alloygbm_dro` arm to `benchmarks/run_model_comparison.py`.
- Benchmark reports now include a temporal/panel stability section with mean,
  worst, and standard deviation of a task-normalized score across repeated runs.

## 0.5.1

### Performance

- **PL trees ~3× faster on Apple Silicon (NEON), expected ~5× on x86_64 with AVX2.** Inner-loop matrix histogram accumulation is now SIMD-vectorised via `wide::f32x8`. The per-row cost of a linear-leaf tree was ~30-44× slower than constant leaves in 0.5.0; 0.5.1 brings the ratio down to ~10-13×.
- Concrete numbers (regression, n_features=8, max_depth=6, manual policy, Apple M-series; before/after on the same hardware):

  | Scenario | 0.5.0 linear | 0.5.1 linear (SIMD) | Speedup |
  | --- | ---: | ---: | ---: |
  | n=20K, n_est=200 | 6.84 s | 2.31 s | **2.96×** |
  | n=50K, n_est=200 | 16.02 s | 4.99 s | **3.21×** |
  | n=100K, n_est=200 | 31.17 s | 9.49 s | **3.28×** |
  | n=50K, n_est=500 | 40.07 s | 12.40 s | **3.23×** |

### Internal

- `LinearHistogramBin.xt_hx` layout changed from a 36-entry compacted upper-triangle to a 64-entry stride-8 row-major (`xt_hx[j * 8 + k]`). The lower-triangle slots stay zero in the current scalar code paths and are populated by mirror values in the SIMD outer-product path; both representations are mathematically equivalent under the closed-form ridge solve, which only reads the upper triangle. `MAX_PL_MATRIX_ENTRIES` is now `MAX_PL_REGRESSORS * MAX_PL_REGRESSORS = 64`.
- `pl_matrix_index(j, k)` simplified to `j * MAX_PL_REGRESSORS + k`.
- New SIMD helpers in `crates/backend_cpu/src/pl.rs` (`add_xt_hx`, `sub_xt_hx`, `diff_xt_hx`, `copy_xt_hx`, `add_xtg`, `sub_xtg`, `diff_xtg`) replace the previous scalar versions throughout the bin scan and leaf solve. All are bit-exact with their scalar counterparts (lane-independent ops).
- `subtract_linear_histogram_bundle` operates on all 64 matrix entries instead of upper-triangle only — required so the histogram subtraction trick stays correct under the SIMD outer-product write pattern.
- 13 new property tests (7 SIMD-vs-scalar helpers, 1 layout-uniqueness invariant, 1 SIMD-vs-scalar-reference equivalence test on 1000 rows × 5 split features × d=6).

### Compatibility

- **Backward compatible.** v0.5.0 PL-trees model artifacts (`leaf_model="linear"`) load and predict identically in 0.5.1 — the layout change is internal to histogram construction at training time only; the `LinearLeafCoefficients` artifact section format is unchanged. Constant-leaf artifacts are unaffected.

## 0.5.0

### New Features

- **Piecewise-linear (PL) tree leaves** via `leaf_model="linear"` on `GBMRegressor`, `GBMClassifier`, and `GBMRanker`. Each leaf stores a small linear model `f_s(x) = b_s + Σ α_j x_j` (up to 8 regressors per leaf, inherited from the split path's feature indices). Optimal weights are solved in closed form: `α* = -(XᵀHX + λI)⁻¹ Xᵀg`, regularised by `lambda_l2`. Default `leaf_model="constant"` preserves all prior behaviour exactly.
- **`LinearHistogramBundle`** -- parallel histogram structure accumulating `xtg` vector and `xtHx` matrix statistics alongside standard grad/hess bins. Standard SIMD histogram path is untouched.
- **`GainStrategy::Linear`** -- new dispatch arm in the split-gain criterion; closed-form PL gain computed via an ≤8×8 Cholesky solve in the new `crates/backend_cpu/src/pl.rs` module.
- **`LeafValue` enum** (`Scalar(f32)` | `Linear(LinearLeaf)`) replaces the plain `f32` leaf fields on `TrainedStump`. In-memory prediction during boosting evaluates the leaf's linear model at each row's feature values.
- **New artifact section** `ModelSectionKind::LinearLeafCoefficients` stores per-stump linear leaf data. Backward-compatible with v0.4.0 artifacts: a per-stump flag bit indicates linear leaves; older readers continue to work for constant-leaf models.
- **Categorical-native split interaction**: native-bitset categorical splits (`max_cat_threshold > 0`) continue to use constant leaves for that split node; descendant leaves below such a split use linear leaves on all remaining numeric regressors.

### Performance

- Benchmarks show **~10× faster convergence** on linearly-structured datasets (fewer rounds to reach the same RMSE) and **+3.5% RMSE improvement** on California Housing vs constant leaves.
- +1.75pp accuracy improvement on Breast Cancer classification with `leaf_model="linear"`.
- 2–8× training time overhead (Cholesky solve per node); recommended with `lambda_l2=0.01` for weight stability.

### Benchmarks

- **`alloygbm_linear` arm** added to `benchmarks/run_model_comparison.py` for all four task types.
- **`benchmarks/pl_trees_benchmark.py`** -- convergence-curve and λ-sweep analysis across regression, classification, and ranking scenarios.
- Benchmark report committed to `docs/benchmarks/pl_trees_v1.md`.

## 0.4.0

### New Features

- **MorphBoost adaptive training mode** -- opt-in via `training_mode="morph"` on `GBMRegressor`, `GBMClassifier`, and `GBMRanker`. Augments the standard gradient gain with a normalized information-theoretic term (with `tanh(iter/20)` warmup ramp), per-class EMA-driven gain shaping, depth-based leaf penalty, per-iteration leaf shrinkage, and an optional balance penalty. Implementation follows the formulation in [Kriuk (2025), *MorphBoost*](https://arxiv.org/pdf/2511.13234) with deliberate corrections vs the paper's reference code.
- **Per-iteration learning-rate schedules** -- new `lr_schedule` parameter (`"constant"` default or `"warmup_cosine"`), independent of `training_mode`. The `warmup_cosine` schedule does linear warmup over `lr_warmup_frac * n_estimators` rounds then half-cosine decay to a `0.01 * learning_rate` floor.
- **Schedule-aware auto early-stopping** -- when an LR schedule is active, the auto-tuned `min_loss_improvement` threshold is scaled by `current_lr / max_lr`, and warmup-phase rounds (empty trees, slightly-negative loss improvements) do not terminate training. Outside warmup, behaviour is bit-identical to the previous policy.
- **MorphBoost configuration in artifacts** -- the `MorphConfig` and `final_iteration` are persisted as an optional artifact section so loaded models predict consistently.

### Performance

- **SIMD-accelerated kernels** via the `wide` crate (safe API; AVX2 / NEON intrinsics under the hood, scalar fallback otherwise). Standard-path histogram bin-scan and `GradientEmaStats` mean+variance pass are vectorized.
- **Tile-size auto-tuning** for histogram parallelism. The hard-coded `MAX_TILE_FEATURE_WIDTH=64` is replaced by a thread-count-aware helper that targets ~2 tiles per thread, clamped to `[16, 64]`. Improves utilization at high feature counts (Numerai 780-feature `medium` set, etc.).
- **Hoisted morph per-round constants** -- `tanh(iter/20)`, gradient/info-score blend coefficients, and warmup-branch flags are precomputed once per round into `MorphPrecomputed` rather than evaluated per bin candidate.

### Benchmarks

- **`alloygbm_morph` and `alloygbm_morph_cosine` arms** added to `benchmarks/run_model_comparison.py` for all four task types. New `--models` flag filters which arms run.
- **`benchmarks/morph_report.py`** -- focused MorphBoost-vs-peers comparison on a curated set of sklearn datasets (~2 minutes with `--quick`).
- **`benchmarks/morph_ablation.py`** -- toggles MorphBoost components individually on synthetic regression/binary/ranking datasets to attribute per-component impact.
- **`benchmarks/numerai_benchmark.py`** -- adds `alloygbm_morph` and `alloygbm_morph_cosine` arms, plus a startup build-freshness check that logs the loaded extension's mtime, the worktree's git HEAD, and a `STALE BUILD` warning if the extension predates HEAD.

### Documentation

- New dedicated MorphBoost guides at `docs/user/morphboost.md` and `docs/site/source/morphboost.rst`, with the formulation, full parameter reference, LR-schedule behaviour, and tuning notes.
- Cross-references and parameter notes added across the user guide, Sphinx site, benchmark READMEs, and the limitations doc.

## 0.3.2

### Bug Fixes

- **GBMRanker silent zero-tree training** -- the auto training policy's density-based `min_split_gain` and `min_loss_improvement` floors were being applied to ranking objectives, whose gradient magnitudes are an order of magnitude smaller than regression/classification gradients; on datasets with `row_count * feature_count >= 65_536` no split cleared the floor and training exited after round 1. The auto policy is now objective-aware and skips those floors for all ranking objectives (`rank:pairwise`, `rank:ndcg`, `rank:xendcg`, `queryrmse`, `yetirank`).
- **Training loop loss-regression break for ranking** -- the main training loop's unconditional `loss_improvement < 0` early-exit was firing on ranking objectives where round-to-round loss oscillation is expected; that guard is now skipped for objectives that require group IDs.
- **`GBMRanker` signature introspection** -- `inspect.signature(GBMRanker.__init__)` previously returned only `(self, ranking_objective, **kwargs)`, causing tools that build parameters via signature inspection (sklearn clone, benchmark runners, IDEs) to silently use `n_estimators=6` default; `__init__.__signature__` is now set to the combined `GBMRegressor + ranking_objective` parameter list.

### New Features

- **`stop_reason_` and `rounds_completed_` attributes** on all estimators (`GBMRegressor`, `GBMClassifier`, `GBMRanker`) -- set after `fit()` to surface the engine's early-stop reason and actual round count for diagnostics and debugging.

### Benchmarks

- **`california_ranking` scenario** -- California Housing dataset reframed as learning-to-rank: 1-degree lat/lon grid cells act as query groups (~44 queries × 468 docs = ~20,595 rows), and `median_house_value` is bucketed into 5 quantile-based relevance levels; provides a real-data complement to `synthetic_ranking`.

## 0.3.1

### Bug Fixes

- **Multiclass predictor threshold conversion** -- `convert_bin_thresholds_to_float*` functions in `crates/predictor` now correctly convert `class_trees` in addition to `trees`; previously, multiclass models with continuous float features produced near-random predictions because `class_trees` bin-ID thresholds were never converted to float values
- **Multiclass argmax label mapping** -- benchmark runner maps `np.argmax` column indices through `model.classes_` so accuracy is computed correctly when class labels are not exactly `0..K-1`

### Benchmarks

- **Real-dataset benchmark scenarios** -- added `wine_multiclass` (sklearn Wine, 3-class, 178 rows), `digits_multiclass` (sklearn Digits, 10-class, 1797 rows), `adult_income` (UCI Adult, binary classification, ~30K rows, mixed features), `abalone_regression` (UCI Abalone, regression, 4177 rows), and `news_ranking` (placeholder with setup instructions)
- **Multiclass classification support** in `run_model_comparison.py` -- stratified split, argmax predictions with label mapping, multiclass log-loss, separate factory functions with correct per-library multiclass objectives
- **Activated dormant scenarios** -- `synthetic_multiclass` and `synthetic_categorical` are now included in `AVAILABLE_SCENARIOS`
- **Rewritten `benchmarks/README.md`** -- comprehensive scenario table, task-type split strategies, feature coverage table, per-record timing reference, recently-shipped feature coverage matrix

## 0.3.0

### Native Categorical Splits

- **Fisher-sort categorical split-finding** -- optimal binary partition of categories in O(K log K) time via gradient-ordered category sorting with O(K) prefix-scan split evaluation
- **Bitset-based O(1) prediction** -- compact `Vec<u8>` bitset encoding where bit K=1 means category K goes left; prediction is a single bit-test per tree node
- **`max_cat_threshold` parameter** -- controls the maximum number of categories for native splits (default 0 = disabled, opt-in); features exceeding the threshold fall back to target encoding
- **Backward-compatible artifact format** -- new `NativeCategoricalSplits` section (ID=7) with `stump_flags` bit 1 encoding; old artifacts load without changes
- **Category-to-ID mapping** -- string categories are mapped to integer IDs at the Python layer; mappings are preserved through pickle, save/load, and get/set params
- **Full estimator support** -- works with `GBMRegressor`, `GBMClassifier`, and `GBMRanker` (via inheritance)

### Multi-Class Classification

- **`GBMClassifier` multi-class support** -- softmax (multinomial cross-entropy) objective for K > 2 classes, auto-detected from training labels
- **`predict_proba`** returns (n_samples, K) probability matrix with softmax normalization
- **Label encoding** -- arbitrary integer labels are mapped to 0..K-1 internally

### Custom Objectives and Metrics

- **Custom objective functions** via `objective=callable` -- user-defined gradient/hessian computation with fast numpy I/O
- **Custom evaluation metrics** via `eval_metric=callable` -- user-defined metric callbacks for early stopping and `evals_result_` tracking
- **`higher_is_better` protocol** -- custom metrics declare optimization direction

### Benchmarks

- **`synthetic_categorical`** benchmark scenario for evaluating native categorical split performance
- **`synthetic_custom_objective`** and **`synthetic_multiclass`** benchmark scenarios

## 0.2.0

Major capability expansion from the regression-only `0.1.x` series.

### New Estimators

- **`GBMClassifier`** -- binary classification with binary cross-entropy (log-loss) objective, `predict_proba`, `predict_log_proba`, sklearn `ClassifierMixin` integration
- **`GBMRanker`** -- learning-to-rank with 5 objectives:
  - `rank:pairwise` (RankNet)
  - `rank:ndcg` (LambdaMART)
  - `rank:xendcg` (cross-entropy NDCG approximation)
  - `queryrmse` (query-grouped RMSE)
  - `yetirank` (stochastic NDCG-weighted pairwise)

### Core Improvements

- **NaN / missing value support** across all crates -- training and prediction handle NaN natively with learned split directions
- **Sample weight support** via `fit(..., sample_weight=...)`
- **Group ID support** via `fit(..., group=...)` for ranking objectives
- **Model persistence** -- pickle round-trip, `save_model(path)` / `load_model(path)`, and `artifact_bytes` property for artifact export
- **Feature name capture** from pandas DataFrames and other named inputs
- **sklearn compatibility** -- `BaseEstimator`, `RegressorMixin`, `ClassifierMixin`, `get_params`, `set_params`, `score`, pipeline/cross-validation support
- **`min_split_gain` exposed** as a user-facing parameter

### Training Enhancements

- **Leaf-wise (best-first) tree growth** via `tree_growth="leaf"` -- similar to LightGBM's growth strategy
- **Monotone constraints** via `monotone_constraints` parameter
- **Feature importance weighting** via `feature_weights` parameter
- **`max_leaves` parameter** for leaf-budget-oriented training
- **Warm-starting / incremental training** via `warm_start=True`
- **Up to 65,535 bins per feature** (up from 256) with adaptive u8/u16 storage
- **Multiple categorical column support** via `categorical_feature_indices`
- **Histogram buffer reuse** to reduce allocation pressure
- **Objective-aware training metric tracking** -- `evals_result_` now tracks the appropriate metric per objective (RMSE, log-loss, accuracy, NDCG)

### Explanations

- **TreeSHAP** -- polynomial-time exact Shapley values (replaces the previous brute-force method limited to 20-25 features)
- SHAP explanations work with all three estimators

### New Metrics

- `accuracy` -- classification accuracy
- `log_loss` -- binary cross-entropy loss
- `ndcg` -- normalized discounted cumulative gain (with optional `k` parameter)

### Benchmarks

- **Classification scenarios**: `breast_cancer`, `synthetic_classification`
- **Ranking scenario**: `synthetic_ranking`
- Task-type-aware benchmark runner with per-type metrics, factories, and markdown rendering
- Library adapter classes for cross-library ranking comparison (LightGBM, XGBoost, CatBoost)

### Polish

- Codebase-wide hardening pass (Tier 6)
- Integration tests for warm-start, TreeSHAP, multi-categorical, wide bins, configurability, and native runtime

## 0.1.2

- Zero-copy numpy prediction (75-105x prediction speedup)
- Dense native preprocessing path
- Stage timing output in benchmarks

## 0.1.1

- Expanded benchmark suite (5 regression scenarios)
- Dataset-aware training policy improvements

## 0.1.0

- Initial public release
- `GBMRegressor` with squared-error objective
- Deterministic CPU training with Rayon parallelism
- SHAP explanations (brute-force, 20-feature limit)
- Purged time-series and panel cross-validation splits
- Native artifact prediction
- macOS arm64 and Linux x86_64 wheels
