# AlloyGBM

AlloyGBM is a gradient-boosted decision tree library with a Rust core and a
scikit-learn-style Python API. It covers regression, binary and multiclass
classification, and learning-to-rank, and adds tools aimed at time-ordered and
panel data: purged cross-validation splits, time-aware automatic round
selection, era-aware split scoring and factor neutralization.

```python
from alloygbm import GBMRegressor

model = GBMRegressor(seed=7)      # rounds, depth and regularization chosen automatically
model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

:::{note}
**Release status.** These pages describe the `main` branch, whose package
version is `1.1.0`. Version 1.1.0 has **not been published yet** (a 1.0.0
release was prepared but never published): the latest release on PyPI is
**0.12.10** (July 2026), and many features and defaults described here are
newer than that release. Install from source to get them
(see [Installation](user/installation.md)), and see the
[changelog](changelog.md) for what changed since 0.12.10.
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
