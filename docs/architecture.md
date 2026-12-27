# Architecture

This page is for contributors and for readers who want to know how AlloyGBM is
put together. Users do not need it.

## Components

AlloyGBM is a Rust workspace plus a Python package:

| Crate / package | Role |
| --- | --- |
| `crates/core` | Shared data types: datasets, binned matrices, histograms, training parameters, leaf types, validation, and the artifact format. |
| `crates/engine` | Training: the `Trainer`, objectives (`ObjectiveOps`), tree growth, sampling (GOSS, DART, MVS), MorphBoost state, factor neutralization, the joint multi-output trainer, and artifact assembly. |
| `crates/backend_cpu` | The CPU backend (`BackendOps`): histogram building and split search, including SIMD scans for DRO, MorphBoost and era splitting, and the linear-leaf solve. |
| `crates/predictor` | Loads artifacts and predicts, applying the post-transform (sigmoid, softmax, `exp`). Includes a QuickScorer evaluator for batch prediction and the soft-routing passes used by `alloygbm.refit`. |
| `crates/shap` | TreeSHAP values, interaction values and global importance. |
| `crates/categorical` | Target and frequency encoding helpers. |
| `bindings/python/src` | The PyO3 extension module `alloygbm._alloygbm`: parameter parsing, binning, categorical preparation, and training, prediction and SHAP entry points. |
| `bindings/python/alloygbm` | The Python package: estimators, automatic rounds, validation splits, metrics, callbacks, conformal intervals and the refit wrappers. |

The workspace forbids `unsafe` code. Only the Python package is a public API;
the crates are internal and are not published.

## Training pipeline

1. **Python validation.** The estimator checks parameters (at `fit`, so
   `clone` and `set_params` never raise), converts `X` to a dense float array,
   resolves categorical columns and, for `n_estimators="auto"`, plans the
   holdout and refit.
2. **Binning.** Numeric features are bucketed (quantile, linear or rank
   borders, at most 65,535 bins with one reserved for missing values) into a
   `BinnedMatrix` stored in 8-bit or 16-bit columns. Categorical columns are
   target-encoded into ordered bins or prepared for native partition splits.
3. **Training.** The engine resolves the training policy, then runs boosting
   rounds: compute gradients, sample rows, grow a tree level-wise or
   leaf-wise from histograms (building the smaller child and subtracting it
   from the parent for the larger one), solve leaf values, and update
   predictions. Each fit runs in its own Rayon thread pool sized by `n_jobs`,
   with results independent of the thread count.
4. **Artifact.** The trained model is serialized into a binary artifact.
5. **Prediction.** A native predictor handle is built from the artifact and
   cached on the estimator. Python bins new rows with the stored borders and
   category mappings before calling it.

![Training pipeline](_static/training_pipeline.png)

## Leaf values

Standard leaves take one Newton step:
`leaf = -learning_rate * G / (H + lambda_l2)`, with `G` and `H` the leaf's
gradient and Hessian sums (`lambda_l1` soft-thresholds `G`). DRO leaves add a
noise-dependent threshold, linear leaves solve a small ridge system, vector
leaves solve one step per class, and quantile leaves are replaced by empirical
residual quantiles.

## Artifact format

An artifact starts with the magic bytes `AGBM`, a header with a JSON metadata
block (objective, feature count, format version and similar), and a table of
sections. Each section has a numeric kind:

| Kind | Section |
| --- | --- |
| 1 | Trees |
| 2 | Predictor layout |
| 3 | SHAP auxiliary data |
| 4 | Categorical state |
| 5 | Node statistics (`store_node_stats`) |
| 6 | Multiclass trees |
| 7 | Native categorical splits |
| 8 | MorphBoost metadata |
| 9 | Linear-leaf coefficients |
| 10 | DRO metadata |
| 11 | Feature baseline (linear-leaf SHAP) |
| 12 | DART tree weights |
| 13 | Multi-output leaf values |
| 14 | Neutralization metadata |
| 15 | Exposure-penalty metadata |
| 16 | Feature binning (added by `artifact_bytes` / `save_artifact` from 1.1.0) |

Only the trees and predictor layout are required. Readers skip unknown kinds,
the metadata JSON is decoded by key and ignores unknown fields, and the loader
caps section counts, payload sizes and per-tree node counts before
allocating. Split thresholds are stored as bin indices. The feature binning
section (exported artifacts only) records the binning borders so that
`predict_from_artifact` can convert raw values; category mappings are kept by
the Python model (see [Saving models](user/persistence.md)).

![Tree node structure](_static/tree_node_structure.png)
