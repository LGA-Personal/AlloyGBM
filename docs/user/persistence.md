# Saving models

## Choosing a format

| Format | Write | Read | Keeps |
| --- | --- | --- | --- |
| Model file | `model.save_model(path)` | `GBMRegressor.load_model(path)` (also `GBMClassifier`, `GBMRanker`) | Parameters, binning borders, category mappings, training history and the native artifact |
| Pickle | `pickle.dump(model, f)` | `pickle.load(f)` | Everything, including all fitted attributes |
| Raw artifact | `model.artifact_bytes`, `model.save_artifact(path)` | `GBMRegressor.predict_from_artifact(payload, X)` | Trees and the feature binning; no category mappings or training history |

Use `save_model` / `load_model` or pickle to serve a model. Both predict exactly
like the original. A raw artifact also predicts like the original, except for
the model types listed under [Predicting from an artifact](#predicting-from-an-artifact).

### Model file

`save_model` writes a single file: the bytes `AGBP`, a JSON metadata header
(constructor parameters, binning borders, category mappings, training history)
and the native artifact. No file extension is required; this documentation
uses `.agbp`.

`load_model` returns a fitted estimator. It does not restore
`rounds_completed_`, `stop_reason_`, `max_depth_`, `fit_timing_`,
`diagnostics_per_round_` or `factor_exposure_diagnostics_`; pickle keeps them.

### Pickle

Estimators pickle with all fitted state. The pickled class path is the public
one (`alloygbm.regressor.GBMRegressor`). A model with a callable custom
objective cannot be pickled.

### MultiLabelGBMRanker

`MultiLabelGBMRanker.save_model` / `load_model` write a bundle (`MLRK`, format
version 3). In independent mode the bundle contains pickled sub-models, so
loading runs `pickle.loads`: **only load files you trust**, as with any pickle.

## Raw artifacts

`artifact_bytes` is the native model artifact: the bytes `AGBM` followed by
versioned sections (trees, predictor layout, and optional sections for
categorical splits, linear-leaf coefficients, DART weights, multi-output
leaves, MorphBoost, DRO, neutralization and exposure-penalty metadata, node
statistics and feature baselines). Readers skip section kinds they do not
recognize, so newer optional sections do not break older readers. From 1.1.0,
the first stable release, a 1.x artifact stays readable by every later 1.x
release.

The trees store split thresholds as **bin indices**. From 1.1.0,
`artifact_bytes` and `save_artifact` add a *feature binning* section that
records how raw values map to those bins (the quantile cuts, the linear
bounds, or that features were already integer bins). Category mappings still
live only in the Python model.

### Predicting from an artifact

`predict_from_artifact` serves a model from its bytes alone, without the
estimator or pickle:

```python
payload = model.artifact_bytes          # or read a file from save_artifact
predictions = GBMRegressor.predict_from_artifact(payload, X_new)
```

`X_new` holds the same raw feature values you would pass to `predict`, and the
result (a list) matches `predict`. Classifiers return the positive-class
probability. It raises a `ValueError` for models it cannot reproduce from the
bytes: models with categorical features (their category mappings are in the
estimator), multiclass classifiers, and `continuous_binning_strategy="rank"`.
Use `save_model` / `load_model` or pickle for those.

Bytes exported before 1.1.0 have no feature binning section. For those,
`predict_from_artifact` reads `X` as bin indices, as older versions did, and
warns; re-export the bytes from the fitted model to predict on raw values.

## Continuing training

Two ways to add rounds to an existing model:

- `warm_start=True`: calling `fit` again on a fitted estimator keeps its trees
  and trains `n_estimators` **new** rounds on top.
- `fit(..., init_model=other_model)`: start from a different fitted model's
  trees and train `n_estimators` new rounds. `init_model` takes priority over
  `warm_start`.

```python
base = GBMRegressor(n_estimators=100, seed=7).fit(X, y)
more = GBMRegressor(n_estimators=50, seed=7).fit(X, y, init_model=base)
# more holds 150 rounds
```

Rules:

- With `n_estimators="auto"`, a continued fit trains a fixed 100 rounds and
  reuses the earlier fit's learning rate. Pass an integer to control it.
- `n_estimators_` and `rounds_completed_` count only the latest fit's rounds.
- The continued model must use the same objective and binning strategy.
  Changing a binning or feature-bundling parameter with `set_params` discards
  the fitted model, so the next `fit` starts from scratch.
- DART models can be continued; the tree weights carry over, and new rounds
  start fresh dropout bookkeeping.
- Neutralized models can be continued if you pass the same
  `factor_exposures` as the first fit and keep `neutralization`,
  `factor_neutralization_lambda` and `factor_penalty` unchanged. A mismatch
  raises.
- MorphBoost continues its gradient statistics, but a continued fit is not
  identical to one longer fit, because the leaf shrinkage schedule depends on
  each fit's round count.
- Joint `MultiLabelGBMRanker` takes `warm_start=True` and `init_model` in its
  constructor; see [GBMRanker](gbmranker.md#joint-mode).
