# AlloyGBM

[![CI](https://github.com/LGA-Personal/AlloyGBM/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/LGA-Personal/AlloyGBM/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/alloygbm.svg)](https://pypi.org/project/alloygbm/)
[![Python versions](https://img.shields.io/pypi/pyversions/alloygbm.svg)](https://pypi.org/project/alloygbm/)
[![Documentation Status](https://readthedocs.org/projects/alloygbm/badge/?version=latest)](https://alloygbm.readthedocs.io/en/latest/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

AlloyGBM is a gradient-boosted decision tree library with a Rust core and a
scikit-learn-style Python API. It covers regression (including Poisson, Gamma,
Tweedie and quantile objectives), binary and multiclass classification, and
learning-to-rank, with tools aimed at time-ordered and panel data.

```python
from alloygbm import GBMRegressor

model = GBMRegressor(seed=7)        # rounds, depth and regularization chosen from the data
model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

> **Release status.** The `main` branch is version 1.1.0, which has **not been
> published yet** (a 1.0.0 release was prepared but never published). The
> latest release on PyPI is **0.12.10** (July 2026), and most of what this
> README and the documentation describe is newer than that release. Install
> from source to use it. See the [changelog](CHANGELOG.md) for what changed
> since 0.12.10.

## Highlights

- **Good defaults without tuning.** The round count is chosen by early
  stopping on a holdout (the newest periods when you pass `time_index`), and
  depth, leaf size, subsampling and leaf regularization adapt to the objective
  and data. [How the defaults work](docs/user/defaults.md).
- **Estimators:** `GBMRegressor`, `GBMClassifier`, `GBMRanker` and
  `MultiLabelGBMRanker`, compatible with scikit-learn `clone`, pipelines and
  model selection.
- **Time-ordered data:** purged cross-validation splits, time-aware
  categorical encoding, era-aware split scoring, and factor neutralization
  against known exposures.
- **Explanations:** exact TreeSHAP values and interaction values for every
  model type.
- **Prediction intervals:** split conformal and LoBoost local conformal
  intervals.
- **Tuning:** per-round callbacks, an Optuna pruning callback, and support for
  scikit-learn search tools.
- **Training options:** missing values, sample weights, native categorical
  splits, monotone and interaction constraints, GOSS, DART and MVS sampling,
  linear leaves, robust (DRO) leaves, MorphBoost, and warm starts.
- **Deterministic:** a fixed `seed` gives identical models across runs and
  thread counts.

## Installation

From source (Rust 1.92+ and Python 3.11+):

```bash
git clone https://github.com/LGA-Personal/AlloyGBM.git
cd AlloyGBM
python -m pip install --upgrade maturin
maturin develop --manifest-path bindings/python/Cargo.toml --release
```

`pip install alloygbm` installs the older 0.12.10 release. See
[Installation](docs/user/installation.md).

## Examples

```python
from alloygbm import GBMClassifier, GBMRanker

clf = GBMClassifier(seed=7).fit(X_train, labels_train)      # binary or multiclass
proba = clf.predict_proba(X_test)

ranker = GBMRanker(ranking_objective="rank:ndcg", seed=7)
ranker.fit(X_train, relevance_train, group=query_ids_train)
scores = ranker.predict(X_test)
```

The [Quickstart](docs/user/quickstart.md) has runnable versions, and
[examples/](examples/) has end-to-end scripts.

## Documentation

- Hosted docs: [alloygbm.readthedocs.io](https://alloygbm.readthedocs.io/en/latest/)
- User guide in this repository: [docs/user/](docs/user/README.md)
- [Parameter reference](docs/user/parameters.md)
- [Current limitations](docs/limitations.md)
- [Changelog](CHANGELOG.md)
- Benchmarks: [docs/user/benchmarks.md](docs/user/benchmarks.md) and
  [benchmarks/README.md](benchmarks/README.md)

## Performance in brief

In the 1.0 readiness benchmarks (September 2026, fixed shared
hyperparameters), AlloyGBM won 5 of 15 curated scenarios against XGBoost,
LightGBM and CatBoost and placed in the top two on 11. Speed is its weaker
axis: per-round overhead dominates on small data, and parallel scaling
(about 1.9x on 10 cores) trails the peer libraries. Details and caveats are in
[the benchmarks page](docs/user/benchmarks.md) and
[current limitations](docs/limitations.md).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, tests and documentation
conventions, [SECURITY.md](SECURITY.md) for reporting vulnerabilities, and the
[release checklist](docs/reference/release_checklist.md) for cutting a
release.

## License

MIT. See [LICENSE](LICENSE).
