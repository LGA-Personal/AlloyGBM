# Installation

## Requirements

- Python 3.11 or newer.
- NumPy 1.24 or newer (installed automatically).
- Optional: scikit-learn, for `clone`, pipelines, model selection and the
  estimator checks; pandas, for DataFrame input with named and categorical
  columns.

## From PyPI

```bash
pip install alloygbm
```

The latest release on PyPI is **0.12.10**. It predates most of what this
documentation describes (automatic rounds and depth, the current auto policy,
quantile binning by default, callbacks, conformal intervals and more). To use
the current `main` branch (version 1.1.0, not yet published), install from
source.

Published wheels cover Linux x86_64 (manylinux2014) and macOS arm64. Other
platforms build from the source distribution, which needs a Rust toolchain.

## From source

You need Rust 1.92 or newer (`rustup` reads the pinned version from
`rust-toolchain.toml`) and [maturin](https://www.maturin.rs/):

```bash
git clone https://github.com/LGA-Personal/AlloyGBM.git
cd AlloyGBM
python -m pip install --upgrade maturin
maturin develop --manifest-path bindings/python/Cargo.toml --release
```

`maturin develop` builds the native extension and installs it into the active
virtual environment. To build a wheel instead:

```bash
maturin build --manifest-path bindings/python/Cargo.toml --release
```

## Check the install

```python
import alloygbm

print(alloygbm.__version__)
info = alloygbm.native_runtime_info()
print(info.name, info.version)   # the loaded native extension
```

If the import
fails, reinstall rather than mixing a source checkout with an older installed
wheel.
