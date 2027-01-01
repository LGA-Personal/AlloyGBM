# Current limitations

What AlloyGBM does not do yet, or does with caveats, as of the `main` branch
(package version 1.1.1). Fixed limitations are recorded in the
[changelog](changelog.md), not here.

## Release and platforms

- Wheels are built for Linux x86_64 and macOS arm64 only. Windows and other
  platforms need a source build with Rust.
- CPU only. The engine has a backend abstraction, but no GPU backend exists.

## Performance

- **Parallel scaling is well short of linear.** On a 10-core machine at
  250k rows by 50 features (measured for the 1.0 readiness review), `n_jobs=1`
  took 4.64 s and all threads 2.40 s
  (LightGBM: 1.44 s). Single-threaded work is competitive; thread utilization
  is the main gap against peer libraries.
- **Small-data overhead.** Fixed per-round cost dominates below roughly 10k
  rows, and automatic rounds train many small steps plus a refit, so default
  fits on small data take several times longer than a fixed 100 rounds.
- **Era splitting** rebuilds per-era histograms at every node and is typically
  3 to 9 times slower than standard training.
- **Exact feature bundling** reduces memory traffic but not fit time.

## Correctness caveats

- `predict_from_artifact` does not handle models with categorical features,
  multiclass classifiers, or `continuous_binning_strategy="rank"` (it raises),
  and reads artifacts exported before 1.1.0 as bin indices. Use
  `save_model` / `load_model` or pickle for those.
- `load_model` does not restore `rounds_completed_`, `stop_reason_`,
  `max_depth_`, `fit_timing_`, `diagnostics_per_round_` or
  `factor_exposure_diagnostics_`.
- `GBMRanker.score` returns R² against relevance labels, which is rarely
  meaningful for ranking.
- `store_node_stats=True` saves node statistics that no Python API reads yet.

## Feature coverage

- **Joint `MultiLabelGBMRanker`** supports a subset of parameters: no
  `eval_set` or early stopping, callbacks, `sample_weight`, linear leaves,
  `lambda_l1`, monotone constraints, feature weights, `colsample_bynode`,
  split-score noise, quantized gradients, gradient-regularized Newton or
  feature bundling; `yetirank` and `rank:ndcg_smoothed` are unavailable; native
  categorical splits need dense integer IDs with at most 64 categories. See
  [GBMRanker](user/gbmranker.md#joint-mode).
- **`MultiLabelGBMRanker`** does not use automatic rounds and has no `apply`.
- **Multiclass** classification has no `apply`, monotone constraints,
  `colsample_bynode < 1`, or GLM and quantile objectives. Vector leaves do not
  combine with MorphBoost, linear leaves, DRO leaves, `split_penalty`
  neutralization, interaction constraints or native categorical splits.
- **`GBMClassifier`** has no `scale_pos_weight`; use `sample_weight`.
- **`GBMRanker.fit`** has no `time_limit`.
- **Pairwise and listwise ranking objectives** ignore `sample_weight`.
- **`neutralization="pre_target"`** is regression with squared error only, and
  rejects `eval_set`. **`exposure_penalty`** skips quantile leaf refinement.
- **Benchmark-orthogonal boosting** (`benchmark_mode`) is available on
  `GBMRegressor` and binary `GBMClassifier` only (not `GBMRanker`,
  `MultiLabelGBMRanker` or multiclass), and not with DART, linear leaves or
  monotone constraints; steering (`"split"`, `"both"`) also rejects the
  `quantile` objective (use `"leaf"` for quantile). Orthogonality is exact in
  the era-mean sense on the training rows, not inside every era. The optional
  gain penalty (`benchmark_split_penalty > 0`) also rules out era splitting,
  `split_penalty` neutralization and quantized gradients.
- **DRO leaves** are a robust leaf update, not a full distributionally robust
  guarantee. In joint `MultiLabelGBMRanker`, split selection ignores DRO unless
  `dro_robust_split=True` (experimental).
- **Monotone constraints** do not combine with DART, linear leaves, multiclass,
  or native categorical splits on the constrained feature.
- **Inputs**: no sparse matrices; object and string columns must be converted
  to pandas `category` dtype or passed through the categorical parameters.
- **Rank binning** stores every distinct training value per feature in the
  saved model, which makes files large and embeds training feature values.
- **The refit wrappers** (`alloygbm.refit`) are experimental and are not full
  scikit-learn estimators.
- The Rust crates are internal and not published to crates.io.
