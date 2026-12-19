"""Out-of-fold target encoding (default) and one-vs-rest multiclass encoding."""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest
from alloygbm import GBMClassifier, GBMRegressor, _multiclass_encoding


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _rare_category_regression(n: int = 3000, seed: int = 0):
    """Target depends on x0 only; the category is pure noise with many rare levels."""
    rng = np.random.default_rng(seed)
    levels = rng.integers(0, n // 2, n)
    X = pd.DataFrame({"x0": rng.normal(size=n), "c": pd.Categorical(levels)})
    y = 2.0 * X["x0"].to_numpy() + rng.normal(0, 1.0, n)
    return X, y


def _nominal_multiclass(n: int = 2400, seed: int = 0, levels: int = 30, k: int = 4):
    rng = np.random.default_rng(seed)
    cat = rng.integers(0, levels, n)
    class_logits = rng.normal(0, 2.5, (levels, k))
    x = rng.normal(size=(n, 2))
    logits = class_logits[cat] + np.outer(x[:, 0], np.linspace(-1, 1, k))
    p = _softmax(logits)
    y = (p.cumsum(axis=1) > rng.random(n)[:, None]).argmax(axis=1)
    X = pd.DataFrame(
        {"x0": x[:, 0], "c": pd.Categorical([f"L{v}" for v in cat]), "x1": x[:, 1]}
    )
    return X, y


# ── Parameter surface ────────────────────────────────────────────────────


def test_categorical_encoding_folds_parameter_surface():
    model = GBMRegressor()
    assert model.get_params()["categorical_encoding_folds"] == 5
    assert "categorical_encoding_folds=5" in repr(model)
    model.set_params(categorical_encoding_folds=0)
    assert model.categorical_encoding_folds == 0
    assert "categorical_encoding_folds=5" in repr(GBMClassifier())
    for bad in (1, -2, 2.5, True):
        with pytest.raises(ValueError, match="categorical_encoding_folds"):
            GBMRegressor(categorical_encoding_folds=bad).fit([[0.0], [1.0]], [0.0, 1.0])


# ── Single-output out-of-fold encoding ───────────────────────────────────


def test_out_of_fold_encoding_does_not_memorize_rare_categories():
    X, y = _rare_category_regression()
    fit = {"n_estimators": 60, "learning_rate": 0.1, "max_depth": 4, "seed": 0}
    in_sample = GBMRegressor(categorical_encoding_folds=0, **fit).fit(X, y)
    oof = GBMRegressor(**fit).fit(X, y)

    def train_rmse(model):
        return float(np.sqrt(np.mean((model.predict(X) - y) ** 2)))

    # In-sample encoding hands each singleton category its own label, so the
    # model fits training noise through the category column.
    assert train_rmse(in_sample) < train_rmse(oof) - 0.05
    X_test, y_test = _rare_category_regression(seed=1)
    test_rmse = lambda m: float(np.sqrt(np.mean((m.predict(X_test) - y_test) ** 2)))
    assert test_rmse(oof) < test_rmse(in_sample)


def test_out_of_fold_encoding_is_deterministic_across_n_jobs():
    X, y = _rare_category_regression(n=1200)
    a = GBMRegressor(n_estimators=20, seed=3, n_jobs=1).fit(X, y).predict(X)
    b = GBMRegressor(n_estimators=20, seed=3, n_jobs=4).fit(X, y).predict(X)
    np.testing.assert_array_equal(a, b)


# ── Multiclass one-vs-rest encoding ──────────────────────────────────────


def test_multiclass_target_encoding_uses_one_column_per_class():
    X, y = _nominal_multiclass()
    model = GBMClassifier(n_estimators=40, learning_rate=0.1, seed=0).fit(X, y)
    state = model._ovr_target_encoding_
    assert state is not None and state["n_classes"] == 4
    assert [f["index"] for f in state["features"]] == [1]
    assert model.n_features_in_ == 3
    assert list(model.feature_names_in_) == ["x0", "c", "x1"]
    assert model._n_features_in == 3 + 3  # three appended class columns
    proba = model.predict_proba(X)
    assert proba.shape == (len(X), 4)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)


def test_multiclass_one_vs_rest_beats_class_index_encoding():
    X_all, y_all = _nominal_multiclass(seed=0, n=6000)
    X, y = X_all.iloc[:2400], y_all[:2400]
    X_test, y_test = X_all.iloc[2400:], y_all[2400:]

    def test_loss(model):
        p = np.clip(model.predict_proba(X_test), 1e-12, 1.0)
        return float(-np.mean(np.log(p[np.arange(len(y_test)), y_test])))

    fit = {"n_estimators": 80, "learning_rate": 0.1, "max_depth": 4, "seed": 0}
    legacy = GBMClassifier(categorical_encoding_folds=0, **fit).fit(X, y)
    assert legacy._ovr_target_encoding_ is None
    ovr = GBMClassifier(**fit).fit(X, y)
    assert test_loss(ovr) < test_loss(legacy) - 0.02


def test_multiclass_encoding_with_eval_set_and_unseen_categories():
    X_all, y_all = _nominal_multiclass(n=3000)
    X, y = X_all.iloc[:2400], y_all[:2400]
    X_val, y_val = X_all.iloc[2400:], y_all[2400:]
    model = GBMClassifier(n_estimators=300, early_stopping_rounds=10, seed=0)
    model.fit(X, y, eval_set=(X_val, y_val))
    assert (
        model.n_estimators_ < 300
    )  # validation (encoded with full statistics) stopped it
    unseen = X_val.copy()
    unseen["c"] = pd.Categorical(["never-seen"] * len(unseen))
    assert np.all(np.isfinite(model.predict_proba(unseen)))
    with_nan = X_val.copy()
    with_nan.loc[::3, "c"] = np.nan
    assert np.all(np.isfinite(model.predict_proba(with_nan)))


def test_multiclass_encoding_survives_pickle_and_save_load(tmp_path):
    X, y = _nominal_multiclass()
    model = GBMClassifier(n_estimators=20, seed=0).fit(X, y)
    expected = model.predict_proba(X)
    restored = pickle.loads(pickle.dumps(model))
    assert restored.n_features_in_ == 3
    np.testing.assert_allclose(
        restored.predict_proba(X), expected, rtol=1e-6, atol=1e-7
    )
    path = tmp_path / "model.alloy"
    model.save_model(str(path))
    loaded = GBMClassifier.load_model(str(path))
    assert loaded.n_features_in_ == 3
    np.testing.assert_allclose(loaded.predict_proba(X), expected, rtol=1e-6, atol=1e-7)


def test_multiclass_encoding_shap_is_folded_and_additive():
    X, y = _nominal_multiclass(n=600)
    model = GBMClassifier(n_estimators=15, max_depth=3, seed=0).fit(X, y)
    expected, values = model.shap_values(X, include_expected_value=True)
    values = [np.asarray(v) for v in values]
    assert len(values) == 4 and values[0].shape == (len(X), 3)
    logits = np.stack([values[c].sum(axis=1) + expected[c] for c in range(4)], axis=1)
    np.testing.assert_allclose(
        _softmax(logits), model.predict_proba(X), atol=1e-5, rtol=1e-4
    )

    interactions = [np.asarray(v) for v in model.shap_interaction_values(X.iloc[:50])]
    assert interactions[0].shape == (50, 3, 3)
    np.testing.assert_allclose(interactions[0].sum(axis=2), values[0][:50], atol=1e-4)

    importances = model.feature_importances(X)
    assert sorted(name for name, _ in importances) == ["c", "x0", "x1"]


def test_multiclass_encoding_with_ndarray_and_explicit_indices():
    X, y = _nominal_multiclass(n=1500)
    codes = X["c"].cat.codes.to_numpy().astype(np.float64)
    arr = np.column_stack([X["x0"].to_numpy(), codes, X["x1"].to_numpy()])
    model = GBMClassifier(n_estimators=30, seed=0, categorical_feature_indices=[1]).fit(
        arr, y, categorical_feature_values_list=[[str(int(v)) for v in codes]]
    )
    assert model.categorical_feature_indices == [1]  # constructor param restored
    assert model._ovr_target_encoding_ is not None
    proba = model.predict_proba(arr)
    assert proba.shape == (1500, 4)
    accuracy = float(np.mean(proba.argmax(axis=1) == y))
    assert accuracy > 0.5


def test_multiclass_native_and_encoded_columns_together():
    X, y = _nominal_multiclass(n=1800)
    rng = np.random.default_rng(1)
    X["small"] = pd.Categorical(rng.choice(["a", "b", "c"], len(X)))
    model = GBMClassifier(n_estimators=20, seed=0, max_cat_threshold=8).fit(X, y)
    # "c" has 30 levels (target-encoded per class); "small" has 3 (native splits).
    assert [f["index"] for f in model._ovr_target_encoding_["features"]] == [1]
    assert model._native_cat_mappings_ and 3 in model._native_cat_mappings_
    assert np.all(np.isfinite(model.predict_proba(X)))


def test_multiclass_encoding_extends_feature_level_constraints():
    X, y = _nominal_multiclass(n=900)
    model = GBMClassifier(
        n_estimators=10,
        seed=0,
        feature_weights=[1.0, 0.5, 1.0],
        interaction_constraints=[[0, 1], [2]],
    ).fit(X, y)
    assert model.feature_weights == [1.0, 0.5, 1.0]
    assert model.interaction_constraints == [[0, 1], [2]]
    with pytest.raises(ValueError, match="target-encoded categorical"):
        GBMClassifier(n_estimators=5, monotone_constraints=[0, 1, 0]).fit(X, y)


def test_fold_assignment_is_balanced():
    folds = _multiclass_encoding.out_of_fold_assignment(103, 5, 11)
    np.testing.assert_array_equal(
        folds, _multiclass_encoding.out_of_fold_assignment(103, 5, 11)
    )
    counts = np.bincount(folds, minlength=5)
    assert set(counts.tolist()) <= {20, 21}


def test_one_vs_rest_training_values_exclude_own_label():
    # Singleton categories: out of fold there is nothing to learn from, so
    # every training value is a class prior, never the row's own one-hot.
    labels = np.arange(60) % 3
    values = [f"c{i}" for i in range(60)]
    train, state = _multiclass_encoding.fit_feature(
        values, labels, 3, folds=5, seed=0, smoothing=0.0, min_samples_leaf=1
    )
    assert not np.any(np.isclose(train, 1.0))
    assert np.allclose(state["unknown"], [1 / 3] * 3)
    assert state["categories"]["c0"] == [1.0, 0.0, 0.0]


# ── Review follow-ups ────────────────────────────────────────────────────


def _record_encoder_calls(monkeypatch):
    calls = []
    original = _multiclass_encoding.fit_feature

    def recording(values, labels, n_classes, **kwargs):
        train, state = original(values, labels, n_classes, **kwargs)
        calls.append(
            {
                "values": list(values),
                "labels": np.asarray(labels).copy(),
                "train": train,
            }
        )
        return train, state

    monkeypatch.setattr(_multiclass_encoding, "fit_feature", recording)
    return calls


def _holdout_split(model, y, time_index=None):
    targets = np.asarray(y, dtype=np.float64)
    return model._auto_rounds_split(targets, None, time_index)


def test_auto_rounds_holdout_labels_do_not_reach_training_encodings(monkeypatch):
    X, y = _nominal_multiclass(n=1200)
    calls = _record_encoder_calls(monkeypatch)
    model = GBMClassifier(seed=0)  # n_estimators="auto": internal holdout, then refit
    model.fit(X, y)
    assert model.auto_rounds_["mode"] == "holdout"
    assert [len(c["labels"]) for c in calls] == [
        len(X) - model.auto_rounds_["validation_rows"],
        len(X),
    ]

    train_idx, valid_idx = _holdout_split(model, y)
    assert len(valid_idx) == model.auto_rounds_["validation_rows"]
    # The holdout pass encodes only its training rows: neither the held-out
    # labels nor the held-out categories reach the encoder.
    np.testing.assert_array_equal(calls[0]["labels"], y[train_idx])
    np.testing.assert_array_equal(
        calls[0]["values"], [X["c"].iloc[i] for i in train_idx]
    )


def test_time_split_holdout_encodes_only_earlier_periods(monkeypatch):
    X, y = _nominal_multiclass(n=1200)
    time_index = np.repeat(np.arange(12), 100)
    calls = _record_encoder_calls(monkeypatch)
    model = GBMClassifier(seed=0).fit(X, y, time_index=time_index)
    assert model.auto_rounds_["holdout_split"] == "latest_periods"
    train_idx, valid_idx = _holdout_split(model, y, time_index)
    assert time_index[train_idx].max() < time_index[valid_idx].min()
    assert len(calls[0]["labels"]) == len(train_idx)
    np.testing.assert_array_equal(
        calls[0]["values"], [X["c"].iloc[i] for i in train_idx]
    )
    assert len(calls[-1]["labels"]) == len(X)


def test_multiclass_encoded_feature_importances_match_folded_shap():
    X, y = _nominal_multiclass(n=800)
    X = X[["c", "x0", "x1"]]  # put the encoded column first
    model = GBMClassifier(n_estimators=20, max_depth=3, seed=0).fit(X, y)
    importances = model.feature_importances(X)
    shap = [np.abs(np.asarray(v)).mean(axis=0) for v in model.shap_values(X)]
    expected = np.mean(shap, axis=0)
    scores = dict(importances)
    for i, name in enumerate(["c", "x0", "x1"]):
        assert scores[name] == pytest.approx(expected[i], rel=1e-6)
    assert [s for _, s in importances] == sorted(
        (s for _, s in importances), reverse=True
    )


def test_regressor_feature_importances_name_the_right_columns():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"noise": rng.normal(size=500), "signal": rng.normal(size=500)})
    y = 5.0 * X["signal"].to_numpy() + 0.01 * rng.normal(size=500)
    model = GBMRegressor(n_estimators=30, seed=0).fit(X, y)
    importances = model.feature_importances(X)
    assert importances[0][0] == "signal"
    assert dict(importances)["signal"] > 10 * dict(importances)["noise"]


def test_out_of_fold_folds_are_capped_at_the_row_count():
    labels = np.array([0, 1, 2, 0, 1])
    values = ["a", "a", "b", "b", "c"]
    capped, _ = _multiclass_encoding.fit_feature(
        values, labels, 3, folds=5, seed=0, smoothing=1.0, min_samples_leaf=1
    )
    many, _ = _multiclass_encoding.fit_feature(
        values, labels, 3, folds=10_000, seed=0, smoothing=1.0, min_samples_leaf=1
    )
    np.testing.assert_array_equal(capped, many)


def test_multiclass_encoding_counts_against_time_limit(monkeypatch):
    import time

    X, y = _nominal_multiclass(n=600)
    original = _multiclass_encoding.fit_feature

    def slow(*args, **kwargs):
        time.sleep(0.6)
        return original(*args, **kwargs)

    monkeypatch.setattr(_multiclass_encoding, "fit_feature", slow)
    with pytest.raises(TimeoutError):
        GBMClassifier(n_estimators=10, seed=0).fit(X, y, time_limit=0.3)


# ── Explicit category values in the automatic-rounds holdout ─────────────


def _record_native_fits(monkeypatch):
    from alloygbm._regressor._core import _GBMEstimatorCore

    calls = []
    original = _GBMEstimatorCore._fit_once

    def recording(self, X, y, **kwargs):
        calls.append({"X": X, "kwargs": kwargs})
        return original(self, X, y, **kwargs)

    monkeypatch.setattr(_GBMEstimatorCore, "_fit_once", recording)
    return calls


def _explicit_value_cases():
    X, y = _nominal_multiclass(n=1200)
    names = X["c"].astype(str).to_numpy()
    arr_codes = X["c"].cat.codes.to_numpy().astype(np.float64)
    # Placeholders: the X column carries nothing; the categories come only
    # from categorical_feature_values_list.
    placeholders = np.column_stack(
        [X["x0"].to_numpy(), np.zeros(len(X)), X["x1"].to_numpy()]
    )
    # Stable numeric codes, with one category that appears only in validation.
    codes = np.column_stack([X["x0"].to_numpy(), arr_codes, X["x1"].to_numpy()])
    return y, names, {"placeholders": placeholders, "codes": codes}


@pytest.mark.parametrize("layout", ["placeholders", "codes"])
def test_auto_holdout_maps_validation_by_explicit_category_values(monkeypatch, layout):
    y, names, layouts = _explicit_value_cases()
    arr = layouts[layout]
    probe = GBMClassifier(seed=0, categorical_feature_indices=[1])
    train_idx, valid_idx = _holdout_split(probe, y)
    values = names.copy()
    if layout == "codes":
        # "L0a" exists only among the holdout's validation rows and sorts
        # near the front, so its stable code shifts every later category's
        # position within the training subset.
        values[valid_idx[:40]] = "L0a"
        arr = arr.copy()
        arr[:, 1] = np.unique(values, return_inverse=True)[1]

    calls = _record_native_fits(monkeypatch)
    model = GBMClassifier(seed=0, categorical_feature_indices=[1]).fit(
        arr, y, categorical_feature_values_list=[list(values)]
    )
    assert model.auto_rounds_["mode"] == "holdout"
    holdout = calls[0]
    _, feature = _multiclass_encoding.fit_feature(
        values[train_idx],
        y[train_idx],
        4,
        folds=5,
        seed=0 + 7919 * 1,
        smoothing=float(model.categorical_smoothing),
        min_samples_leaf=int(model.categorical_min_samples_leaf),
    )
    expected = _multiclass_encoding.encode_values(values[valid_idx], feature)
    eval_X = np.asarray(holdout["kwargs"]["eval_set"][0], dtype=np.float64)
    got = np.column_stack([eval_X[:, 1], eval_X[:, 3:]])
    np.testing.assert_allclose(got, expected, rtol=1e-6)
    if layout == "codes":
        # The validation-only category gets the training subset's class priors.
        priors = np.bincount(y[train_idx], minlength=4) / len(train_idx)
        np.testing.assert_allclose(got[:40], np.tile(priors, (40, 1)), rtol=1e-5)


def test_auto_holdout_passes_explicit_values_to_the_native_validation_split(
    monkeypatch,
):
    rng = np.random.default_rng(3)
    n = 1500
    cat = rng.integers(0, 40, n)
    effect = rng.normal(0, 1.5, 40)
    y = (effect[cat] + rng.normal(size=n) > 0).astype(int)
    values = [f"L{v}" for v in cat]
    X = np.column_stack([rng.normal(size=n), np.zeros(n)])  # placeholder column

    calls = _record_native_fits(monkeypatch)
    model = GBMClassifier(seed=0, categorical_feature_indices=[1]).fit(
        X, y, categorical_feature_values_list=[values]
    )
    assert model.auto_rounds_["mode"] == "holdout"
    _, valid_idx = _holdout_split(model, y)
    passed = calls[0]["kwargs"]["eval_categorical_feature_values_list"]
    assert [list(v) for v in passed] == [[values[i] for i in valid_idx]]
    assert "eval_categorical_feature_values_list" not in calls[-1]["kwargs"]


def test_multiclass_importances_are_the_same_in_batches(monkeypatch):
    X, y = _nominal_multiclass(n=700)
    model = GBMClassifier(n_estimators=15, max_depth=3, seed=0).fit(X, y)
    whole = dict(model.feature_importances(X))
    monkeypatch.setattr(GBMClassifier, "_IMPORTANCE_BATCH_ROWS", 128)
    batched = dict(model.feature_importances(X))
    assert whole.keys() == batched.keys()
    for name, score in whole.items():
        assert batched[name] == pytest.approx(score, rel=1e-9)


def test_out_of_fold_memory_stays_linear_with_many_folds_and_categories():
    # 10,000 unique categories x 10 classes x 10,000 folds used to need a
    # dense (folds x categories x classes) array of about 8 GB.
    import tracemalloc

    n = 10_000
    rng = np.random.default_rng(0)
    values = [f"id{i}" for i in range(n)]
    labels = rng.integers(0, 10, n)
    tracemalloc.start()
    train, _ = _multiclass_encoding.fit_feature(
        values, labels, 10, folds=10_000, seed=0, smoothing=1.0, min_samples_leaf=1
    )
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert train.shape == (n, 10)
    assert peak < 200 * 1024 * 1024


def test_sparse_fold_cells_match_a_dense_reference():
    rng = np.random.default_rng(1)
    n, k, folds = 400, 3, 7
    values = [f"c{v}" for v in rng.integers(0, 25, n)]
    labels = rng.integers(0, k, n)
    train, _ = _multiclass_encoding.fit_feature(
        values, labels, k, folds=folds, seed=5, smoothing=2.0, min_samples_leaf=1
    )
    fold = _multiclass_encoding.out_of_fold_assignment(n, folds, 5)
    onehot = np.eye(k)[labels]
    vals = np.asarray(values)
    expected = np.empty((n, k))
    for i in range(n):
        out = fold != fold[i]
        prior = onehot[out].mean(axis=0)
        same = out & (vals == vals[i])
        count = same.sum()
        expected[i] = (
            (onehot[same].sum(axis=0) + 2.0 * prior) / (count + 2.0) if count else prior
        )
    np.testing.assert_allclose(train, expected, rtol=1e-5, atol=1e-6)


def test_multiclass_importances_accept_row_iterators(monkeypatch):
    X, y = _nominal_multiclass(n=500)
    arr = np.column_stack([X["x0"], X["c"].cat.codes, X["x1"]]).astype(np.float64)
    values = [str(v) for v in X["c"]]
    model = GBMClassifier(n_estimators=10, seed=0, categorical_feature_indices=[1]).fit(
        arr, y, categorical_feature_values_list=[values]
    )
    monkeypatch.setattr(GBMClassifier, "_IMPORTANCE_BATCH_ROWS", 64)
    from_array = dict(model.feature_importances(arr))
    rows = [list(row) for row in arr]
    from_list = dict(model.feature_importances(rows))
    from_iter = dict(model.feature_importances(iter(rows)))
    for name, score in from_array.items():
        assert from_list[name] == pytest.approx(score, rel=1e-9)
        assert from_iter[name] == pytest.approx(score, rel=1e-9)
