# Explanations

AlloyGBM computes exact TreeSHAP values natively, for every estimator.

## SHAP values

```python
import numpy as np
from alloygbm import GBMRegressor

rng = np.random.default_rng(0)
X = rng.normal(size=(500, 4))
y = X[:, 0] + X[:, 1] * X[:, 2]
model = GBMRegressor(seed=7).fit(X, y)

values = model.shap_values(X[:5])                        # 5 rows x 4 features
expected, values = model.shap_values(X[:5], include_expected_value=True)
np.allclose(np.sum(values, axis=1) + expected, model.predict(X[:5]), atol=1e-4)
```

For every row, the contributions plus the expected value add up to the model's
raw output (within about `1e-5 + 1e-4 * |output|`). What "raw output" means
depends on the model:

| Model | Units of the contributions | Return type |
| --- | --- | --- |
| Regression (squared error, quantile), ranking objectives | the prediction | nested list, rows x features |
| GLM objectives (`poisson`, `gamma`, `tweedie`) | log scale: `exp(sum + expected) == predict` | nested list |
| Binary `GBMClassifier` | log-odds of the second class | nested list |
| Multiclass `GBMClassifier` | per-class logits; softmax of the sums gives `predict_proba` | list of one matrix per class (and one expected value per class) |
| `MultiLabelGBMRanker` (both modes) | per-label scores | list of one NumPy array per label |

Wrap the single-output result in `np.asarray(...)` if you want an array.

## Interaction values

`shap_interaction_values(X, include_expected_value=False)` returns, for each
row, a features-by-features matrix (per class or label for multi-output
models):

- symmetric: `values[r][i][j] == values[r][j][i]`;
- each row of the matrix sums to the SHAP value: `sum_j values[r][i][j] ==
  shap_values(X)[r][i]`;
- the whole matrix plus the expected value gives the raw output.

The diagonal is feature `i`'s main effect and the off-diagonal entries are the
pairwise interaction effects. All estimators support it, including multiclass,
`MultiLabelGBMRanker` and linear leaves (where the linear part of each leaf is
credited to the diagonal).

## Feature importances

```python
model.feature_importances(X)        # [("f0", 0.81), ("f2", 0.30), ...]
```

`feature_importances(X, method="shap")` returns `(feature_name, importance)`
pairs sorted from most to least important, where importance is the mean
absolute SHAP value over the rows of `X` (averaged over classes or labels for
multi-output models). Names come from `feature_names_in_` when the model was
fit on a DataFrame, and are `f0`, `f1`, ... otherwise. `"shap"` is the only
method; there is no split-count or gain importance. Multiclass models fold
per-class categorical encoding columns back into their original feature.

`MultiLabelGBMRanker` in independent mode does not support
`feature_importances` yet (it raises); compute it from `shap_values`.

## Linear leaves

With `leaf_model="linear"`, each leaf's constant part is attributed by TreeSHAP
and the linear part `w_j * (z_j(x) - z_j(baseline))` is credited to the
regressor features, using a feature baseline stored in the model. The training
data is not needed, and contributions stay exactly additive.

## How it is computed

Values and interactions use TreeSHAP evaluated by Gauss-Legendre quadrature
(4 to 32 nodes, chosen from tree depth), which is exact for the polynomials
involved and much faster than the classic recursive algorithm, especially for
interactions. Trees whose paths involve more than 64 distinct features fall
back to the recursive TreeSHAP of Lundberg et al. (2020). There is no limit on the number of features.
Explanations run outside the Python GIL and are not affected by `n_jobs`.
