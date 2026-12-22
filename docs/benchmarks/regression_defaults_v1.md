# Regression Defaults v1: leaf floor, row subsampling, no small-data round cap, depth 4

- Harness: `benchmarks/regression_defaults.py` (generated regression
  families at 600, 2,000 and 6,000 rows, test RMSE on a 25% split, every arm
  fitted as a user calls it: `fit(X, y)` with automatic rounds).
- Base build: main `f60e94f`. Candidate: this branch.
- Environment: Linux x86_64 container, one thread per fit, Python 3.13,
  LightGBM 4.7.0, XGBoost 3.4.1, CatBoost 1.2.10 (each at its own defaults).
- Raw records: [`data/regression_defaults_v1/`](data/regression_defaults_v1/).

## Protocol

Candidates were chosen on eight **tune** families only (Friedman 1 and 2,
sparse linear, additive sines, a Zipf-distributed categorical, step
functions, small wide data, heteroscedastic noise; 3 sizes x 3 seeds). The
chosen policy was then scored **once** on eight **held-out** families built
from different generators (Friedman 3, heavy-tailed noise, three-way
products, low-cardinality categoricals that change a numeric slope, hinge
sums, weak signal, sparse binary features) plus scikit-learn's `diabetes`
(3 sizes x 5 seeds). No task comes from TabArena, OpenML-CC18 or
OpenML-CTR23. The OpenML development suite (`benchmarks/dev_suite.py`) was
unreachable from the environment, so this calibration has not been
repeated on real data yet.

## What changed

Under `training_policy="auto"`, for the regression family (squared error,
quantile, GLM and custom objectives):

| Rule | Before | After |
|---|---|---|
| Minimum rows per leaf | 1 below 1,024 rows, then 4 / 8 / 16 | `min(20, rows / 20)` at every size (20 from 400 rows) |
| Row subsample | none below 2,048 rows, then 0.9 (0.8 from 16,384) | 0.8 at every size |
| Small, wide data (< 1,024 rows, < 64 rows per feature) | rounds capped at 96 | no cap (automatic rounds stop on the holdout) |

An explicit `min_data_in_leaf` above 1, or `row_subsample` below 1, still
wins. Classification and ranking are unchanged.
`ALLOYGBM_EXPERIMENT_LEGACY_REGRESSION_POLICY=1` restores the old rules.

## Tune suite (24 datasets x 3 seeds, ratio to the old defaults)

Single-knob screen, then combinations (geometric mean of test RMSE ratios;
lower is better):

| Arm | Ratio | Improved / 24 |
|---|---:|---:|
| `min_data_in_leaf=20` | 0.953 | 23 |
| `row_subsample=0.8` | 0.971 | 23 |
| `max_depth=4` | 0.946 | 23 |
| `lambda_l2=3` | 0.999 | 14 |
| `random_strength=1` | 0.985 | 19 |
| `col_subsample=0.8` | 1.014 | 16 |
| leaf 20 + subsample 0.8 (with the 96-round cap) | 0.933 (depth 5) | 23 |
| **leaf 20 + subsample 0.8, no cap (this change)** | **0.921** | **23** |
| same, `max_depth=4` | 0.907 | 24 |
| CatBoost defaults | 0.891 | 20 |
| LightGBM defaults | 0.960 | 12 |
| XGBoost defaults | 1.062 | 3 |

Split noise (`random_strength` 0.5 or 1) on top of the new rules was neutral
to slightly worse (1.000 and 1.001), so it is not part of the change.

## Held-out suite (22 datasets x 5 seeds, ratio to the old defaults)

| Arm | Ratio | Improved | Regressed | Worst | Wilcoxon p |
|---|---:|---:|---:|---:|---:|
| **New defaults** | **0.965** | 19 | 3 | 1.013 | 0.0002 |
| New defaults + `max_depth=4` | 0.956 | 20 | 2 | 1.030 | <0.0001 |
| LightGBM defaults | 0.969 | 11 | 11 | 1.180 | 0.34 |
| XGBoost defaults | 1.033 | 8 | 14 | 1.192 | 0.08 |
| CatBoost defaults | 0.881 | 18 | 4 | 1.027 | 0.0002 |

Per family (ratio to the old defaults):

| Family | New | New + depth 4 | LightGBM | CatBoost |
|---|---:|---:|---:|---:|
| diabetes (real) | 0.952 | 0.952 | 1.010 | 0.984 |
| friedman3 | 0.984 | 0.979 | 0.997 | 0.934 |
| heavy_tail | 0.984 | 0.978 | 0.995 | 0.940 |
| hinges | 0.957 | 0.932 | 0.968 | 0.936 |
| low_card_interactions | 0.980 | 0.966 | 0.810 | 0.722 |
| products | 0.897 | 0.917 | 0.997 | 0.682 |
| sparse_binary | 0.962 | 0.933 | 0.983 | 0.959 |
| weak_signal | 0.995 | 0.990 | 1.035 | 1.023 |

The new defaults now match LightGBM's (geomean 0.996 of LightGBM's RMSE)
and beat XGBoost's (0.934). CatBoost's defaults remain about 9% ahead, most
of it on two families: categoricals that change a numeric slope (where
native categorical handling helps; AlloyGBM's `max_cat_threshold` defaults
to 0, so these columns are target-encoded) and smooth three-way products.

Median fit time on the held-out suite went from 0.20 s to 0.21 s.

## Other regression objectives

A spot check on five tune families x 3 sizes x 2 seeds, re-targeted:
Poisson deviance improved on 15 of 15 cells and pinball loss (alpha 0.8)
on 14 of 15 (worst +0.1%).

## `max_depth="auto"`

`max_depth` now defaults to `"auto"`: depth 4 for regression objectives
under `training_policy="auto"` (standard training, constant leaves) and the
long-standing 6 everywhere else, including every classifier and ranking
objective. An explicit integer always wins, and `max_depth_` reports the
depth a fit used. Re-running the held-out suite with the final build gives
exactly the "new defaults + `max_depth=4`" row above: 0.956 of the old
defaults' RMSE (20 of 22 datasets better, worst +3.0%), 0.987 of LightGBM's,
0.925 of XGBoost's and 1.085 of CatBoost's.
