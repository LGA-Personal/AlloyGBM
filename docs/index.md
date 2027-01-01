# AlloyGBM

AlloyGBM is a gradient-boosted decision tree library with a Rust core and a
scikit-learn-style Python API. It covers regression, binary and multiclass
classification, and learning-to-rank, and adds tools aimed at time-ordered and
panel data: purged cross-validation splits, time-aware automatic round
selection, era-aware split scoring, factor neutralization and
benchmark-orthogonal boosting.

```python
from alloygbm import GBMRegressor

model = GBMRegressor(seed=7)      # rounds, depth and regularization chosen automatically
model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

:::{note}
**Release status.** The latest release is **1.2.0**. These pages describe
the `main` branch, which may include changes that are not released yet; the
[changelog](changelog.md) lists them under *Unreleased*.
:::

## Where to start

- New to AlloyGBM: [Installation](user/installation.md), then
  [Quickstart](user/quickstart.md).
- Wondering what the defaults do: [Automatic defaults](user/defaults.md).
- Looking up a parameter: [Parameter reference](user/parameters.md).
- Working with time series or panels: [Time-aware validation](user/validation.md).

```{toctree}
:maxdepth: 2
:caption: User guide

user/installation
user/quickstart
user/defaults
user/gbmregressor
user/gbmclassifier
user/gbmranker
user/data
user/persistence
user/validation
user/tuning
user/explanations
```

```{toctree}
:maxdepth: 2
:caption: Advanced training

user/special-modes
user/morphboost
user/refit
```

```{toctree}
:maxdepth: 2
:caption: Reference

user/parameters
api
user/benchmarks
limitations
architecture
changelog
```
