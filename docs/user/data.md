# Data handling

## Inputs

`X` must be dense and two-dimensional: a NumPy array, a list of rows, or a
pandas DataFrame. Numeric dtypes are converted to floating point.

- **Missing values.** NaN in `X` is supported. Each feature gets a dedicated
  missing-value bin, and every split learns whether missing values go left or
  right. A split whose training rows had no missing values sends them to the
  side that held more rows, so values that are missing only at prediction
  time still land somewhere sensible. This holds for every estimator,
  including vector-leaf multiclass trees and the joint multi-label ranker.
- **Rejected inputs.** Sparse matrices, infinite values in `X`, complex
  numbers, empty arrays and one-dimensional `X` raise before training. `y` must
  be finite: NaN in `y` raises.
- **Strings.** Object and string columns are not encoded automatically and
  raise. Use pandas `category` dtype or the categorical parameters below.
- **Feature names.** When `X` is a DataFrame with string column names, they are
  kept in `feature_names_in_` and used by `feature_importances`.
- **Sample weights.** `fit(..., sample_weight=w)` weights each row's loss. A
  weight of 0 is the same as leaving the row out; an all-zero vector raises.
  The pairwise and listwise ranking objectives ignore `sample_weight` with a
  warning (see [GBMRanker](gbmranker.md)).

## Binning

Before training, every numeric feature is bucketed into at most
`continuous_binning_max_bins` bins (default 256, range 3 to 65,535). One bin is
reserved for missing values, so the default leaves 255 bins for data. Trees
split on bin boundaries, and the boundaries are saved with the model so
prediction bins new rows the same way. Up to 256 bins the binned matrix uses
one byte per value; above that it uses two.

`continuous_binning_strategy` chooses the boundaries:

- **`"quantile"`** (default): LightGBM-style greedy borders. A feature with no
  more distinct values than data bins gets one bin per value. Otherwise a value
  holding at least an equal share of the rows gets its own bin, and the rest of
  the budget is spread evenly over the remaining rows. Each border sits halfway
  between two neighbouring training values.
- **`"linear"`**: equal-width bins between the feature's minimum and maximum.
- **`"rank"`**: bins by rank. The saved model keeps every distinct training
  value of each feature, so files are much larger and contain the training
  feature values; prefer `"quantile"` unless you need it.

`feature_quantile_cut_methods_` reports, per feature, whether its quantile
borders were computed exactly or from a sample.

Two settings refine quantile binning:

- `quantile_sketch_max_rows`: compute borders from a deterministic, evenly
  spread sample of at most this many rows. Useful on very large data; `None`
  (default) sorts every row.
- `tail_bin_fraction` (default `0.0`, at most `0.5`): reserve that share of the
  data bins for the outer 2% of rows on each side, split evenly between the two
  tails. It helps when the extremes carry signal (heavy-tailed targets, rare
  events) and costs resolution in the middle of the distribution. It only takes
  effect with at least 16 data bins and 100 rows.

## Categorical features

AlloyGBM handles categorical columns in one of two ways:

- **Target encoding** (default): each category is replaced by a smoothed
  average of the target, and the encoded values become ordered bins.
- **Native partition splits**: when a column has between 2 and
  `max_cat_threshold` categories, splits send any subset of categories left
  (found by sorting categories by gradient statistics, as LightGBM does).
  `max_cat_threshold=0` (default) disables this, so every categorical column
  is target-encoded.

### Marking columns as categorical

- **pandas:** columns with `category` dtype are detected automatically, as long
  as you set neither `categorical_feature_indices` nor
  `categorical_feature_index`.
- **Explicitly:** pass `categorical_feature_indices=[...]` and give the raw
  labels to `fit` as `categorical_feature_values_list` (one list of labels per
  categorical column, in the same order) or, for a single column,
  `categorical_feature_values`. The corresponding columns of `X` must still be
  numeric; a code such as the category's position in sorted label order works.

```python
model = GBMRegressor(categorical_feature_indices=[1])
model.fit(X, y, categorical_feature_values_list=[city_labels])
```

`categorical_feature_index` (single column) is the older form of the same
setting. Setting both raises.

### Target encoding

- **Out-of-fold by default.** With `categorical_encoding_folds=5`, each
  training row is encoded from the other four folds, so its own target never
  reaches its encoded value. Prediction and `eval_set` rows use statistics from
  all training rows. `0` encodes in-sample, as releases before 1.0 did.
- `categorical_smoothing` (default 20) pulls rare categories toward the global
  mean; `categorical_min_samples_leaf` sets the minimum rows behind a
  category's statistic.
- `categorical_time_aware=True` encodes each row only from earlier periods and
  requires `fit(..., time_index=...)` (and `eval_time_index` with an
  `eval_set`). Folds are not used in this mode.
- **Multiclass:** each encoded column becomes one column per class (the
  smoothed rate of that class within the category). SHAP values and
  `feature_importances` add those columns back into the original feature.

### Categories at prediction time

For target-encoded columns:

- Labels (DataFrame columns of category, object or string dtype, and strings
  in lists) are looked up by label, so `"7e46"` matches the category `"7e46"`.
  A label that is not found but reads as a number is then looked up by value.
- Numeric values are looked up by value when the training categories were
  numbers, so `2.0` matches the category `"2"`.
- When the training categories are not numbers, a numeric value `k` means the
  `k`-th training category in sorted label order.
- Unseen categories get the global target mean. NaN gets the missing-category
  value if training saw missing values, and the global mean otherwise.

Native splits use the same lookup rules: labels by label, numeric values by
value when the training categories were numbers, and otherwise a numeric value
`k` means the `k`-th category in sorted label order. Unseen categories and NaN
follow the split's missing-value direction.

### Limits

- Native splits need the category count to fit in the bin range; a column with
  more categories than data bins raises.
- Native splits are not used with `multiclass_strategy="vector_leaves"`.
- Joint `MultiLabelGBMRanker` uses native splits only for columns whose values
  are dense integer IDs `0..K-1` with `K` at most 64; other columns are treated
  as numeric.

## Exact feature bundling

`feature_bundling="exact"` stores groups of mutually exclusive sparse numeric
columns, such as one-hot blocks, in shared columns during training. Trees,
importances, SHAP and saved models still use the original features, and a
bundled fit produces a byte-identical model to the same fit without bundling.
`feature_bundling_diagnostics_` reports whether bundling activated, the
original and effective feature counts, bundles, skipped features and
conflicts.

- It needs each column's zero to land in bin 0. The default quantile binning
  and linear binning do this for columns without negative values; `"rank"` and
  columns with negative values do not. When no bundle forms, training runs
  unbundled and a `UserWarning` says so.
- It skips categorical, constrained, missing-valued, all-zero and more than
  25%-occupied columns.
- It reduces memory traffic but usually not fit time, because histograms are
  still built per original feature.
- Joint `MultiLabelGBMRanker` does not support it.
