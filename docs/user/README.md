# User guide

These pages are also published at
[alloygbm.readthedocs.io](https://alloygbm.readthedocs.io/en/latest/).

Getting started:

1. [Installation](installation.md)
2. [Quickstart](quickstart.md)
3. [Automatic defaults](defaults.md)

Estimators and data:

- [GBMRegressor](gbmregressor.md): objectives, fitting, prediction intervals
- [GBMClassifier](gbmclassifier.md): binary and multiclass
- [GBMRanker and MultiLabelGBMRanker](gbmranker.md)
- [Data handling](data.md): inputs, missing values, binning, categoricals
- [Saving models](persistence.md): files, pickle, artifacts, continued training
- [Time-aware validation](validation.md)
- [Hyperparameter tuning](tuning.md)
- [Explanations](explanations.md): SHAP values and importances

Advanced training:

- [Specialized training modes](special-modes.md): GOSS, DART, MVS, monotone
  constraints, linear leaves, DRO leaves, factor neutralization, era splitting
- [MorphBoost](morphboost.md)
- [Grow-then-refine (experimental)](refit.md)

Reference:

- [Parameter reference](parameters.md)
- [Benchmarks](benchmarks.md)
- [Current limitations](../limitations.md)
- [Changelog](../../CHANGELOG.md)
