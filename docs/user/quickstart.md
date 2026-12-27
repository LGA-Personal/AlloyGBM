# Quickstart

Every example on this page runs as written once AlloyGBM and NumPy are
installed. They use small synthetic data so you can paste them into a Python
session.

## Regression

```python
import numpy as np
from alloygbm import GBMRegressor, rmse

rng = np.random.default_rng(0)
X = rng.normal(size=(2000, 5))
y = 2.0 * X[:, 0] + np.sin(3.0 * X[:, 1]) + 0.1 * rng.normal(size=2000)
X_train, X_test, y_train, y_test = X[:1600], X[1600:], y[:1600], y[1600:]

model = GBMRegressor(seed=7)
model.fit(X_train, y_train)

pred = model.predict(X_test)          # 1-D numpy array
print("test RMSE:", rmse(y_test, pred))
print("rounds:", model.n_estimators_, "depth:", model.max_depth_)
print(model.auto_rounds_["mode"])     # "holdout"
```

With the defaults, AlloyGBM holds out 10% of the training rows, trains at
learning rate 0.05 until the holdout stops improving, then refits on all rows.
Depth, leaf size and subsampling come from the auto training policy. See
[Automatic defaults](defaults.md) for exactly what is chosen and how to turn it
off.

## Your own validation set

Pass `eval_set` and the automatic round count uses it directly, with no
internal holdout and no refit:

```python
model = GBMRegressor(seed=7)
model.fit(X_train, y_train, eval_set=(X_test, y_test))
print(model.auto_rounds_["mode"])     # "eval_set"
print(model.best_iteration_, model.best_score_)
```

`best_score_` is the objective's validation loss (mean squared error for
regression), not RMSE.

To train a fixed number of rounds instead, pass integers:

```python
model = GBMRegressor(n_estimators=300, learning_rate=0.05, seed=7)
model.fit(X_train, y_train)
```

With an integer `n_estimators`, `early_stopping_rounds` requires an
`eval_set`.

## Classification

`GBMClassifier` handles binary and multiclass targets. Labels can be numbers,
booleans or strings; `classes_` keeps them in sorted order.

```python
from alloygbm import GBMClassifier, accuracy, log_loss

labels = np.where(X[:, 0] + 0.5 * X[:, 2] > 0, "yes", "no")
clf = GBMClassifier(seed=7)
clf.fit(X_train, labels[:1600])

print(clf.classes_)                   # ['no' 'yes']
proba = clf.predict_proba(X_test)     # shape (n_rows, 2), columns follow classes_
pred = clf.predict(X_test)            # original labels
print("accuracy:", np.mean(pred == labels[1600:]))

# alloygbm.log_loss expects 0/1 targets and P(class 1)
y01 = (labels[1600:] == "yes").astype(int)
print("log loss:", log_loss(y01, proba[:, 1]))
```

With three or more classes the classifier switches to softmax; see
[GBMClassifier](gbmclassifier.md).

## Learning to rank

`GBMRanker` needs `group`: either a query ID for every row, or LightGBM-style
group sizes. Rows do not have to be sorted by group.

```python
from alloygbm import GBMRanker, ndcg

n_queries, per_query = 200, 10
Xr = rng.normal(size=(n_queries * per_query, 5))
relevance = np.clip(np.round(Xr[:, 0] + rng.normal(scale=0.5, size=len(Xr))), 0, 3)
query_id = np.repeat(np.arange(n_queries), per_query)

ranker = GBMRanker(ranking_objective="rank:ndcg", seed=7)
ranker.fit(Xr, relevance, group=query_id)

scores = ranker.predict(Xr)
print("NDCG@10:", ndcg(relevance, scores, group=query_id, k=10))
```

`alloygbm.ndcg` expects the rows of each group to be contiguous, as they are
here. See [GBMRanker](gbmranker.md) for all objectives and for
`MultiLabelGBMRanker`.

## Missing values

NaN in `X` is allowed: each feature gets a dedicated missing-value bin and
every split learns which side missing values go to.

```python
X_missing = X_train.copy()
X_missing[::7, 1] = np.nan
GBMRegressor(seed=7).fit(X_missing, y_train).predict(X_missing[:5])
```

Infinite values in `X`, and NaN or infinite values in `y`, are rejected.

## Save and load

```python
import pickle

model.save_model("model.agbp")
loaded = GBMRegressor.load_model("model.agbp")
assert np.array_equal(loaded.predict(X_test), model.predict(X_test))

restored = pickle.loads(pickle.dumps(model))
```

See [Saving models](persistence.md) for the file formats and what each one
keeps.

## Explanations

```python
contributions = model.shap_values(X_test[:3])      # list of rows, one value per feature
importances = model.feature_importances(X_test)    # mean |SHAP| per feature
print(importances[:3])
```

See [Explanations](explanations.md).

## Next steps

- [Automatic defaults](defaults.md): what the `"auto"` settings do.
- [Parameter reference](parameters.md): every constructor parameter.
- [Time-aware validation](validation.md): purged splits for time series and panels.
- [Hyperparameter tuning](tuning.md): scikit-learn search, Optuna and other tools.
