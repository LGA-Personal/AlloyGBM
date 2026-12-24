"""Tests for alloygbm.refit (grow-then-refine prototype)."""

from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("scipy")

from alloygbm import GBMClassifier, GBMRegressor  # noqa: E402
from alloygbm.refit import (  # noqa: E402
    RefitGBMClassifier,
    RefitGBMRegressor,
    SoftEnsemble,
    TreeStructure,
    _loss_and_grad,
    feature_scales,
    refit_leaf_values,
    refit_tree_scales,
)


def _regression(n=400, p=5, seed=0, nan=True):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, p))
    y = np.sin(2 * X[:, 0]) + X[:, 1] * X[:, 2] + 0.3 * r.normal(size=n)
    if nan:
        X[r.random((n, p)) < 0.05] = np.nan
    return X, y


def _classification(n=400, k=2, seed=0):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, 5))
    logits = np.column_stack([X[:, 0] * (j + 1) - X[:, 1] * j + X[:, 2] * X[:, 3] * (j % 2) for j in range(k)])
    if k == 2:
        y = (r.random(n) < 1 / (1 + np.exp(-(logits[:, 1] - logits[:, 0])))).astype(int)
    else:
        p = np.exp(logits - logits.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        y = np.array([r.choice(k, p=row) for row in p])
    return X, y


def _softmax(raw):
    e = np.exp(raw - raw.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


# ── Tree structure matches the native predictor ─────────────────────────


def test_structure_reproduces_regression_predictions():
    X, y = _regression()
    model = GBMRegressor(n_estimators=30, seed=0).fit(X, y)
    structure = TreeStructure.from_model(model)
    matrix = model._predictor_input_matrix(X)
    np.testing.assert_allclose(structure.raw_predict(matrix)[:, 0], model.predict(X), atol=1e-4)
    assert structure.n_leaves == int(np.sum(structure.children < 0))


def test_structure_reproduces_binary_and_multiclass_probabilities():
    X, y = _classification(k=2)
    model = GBMClassifier(n_estimators=30, seed=0).fit(X, y)
    s = TreeStructure.from_model(model)
    raw = s.raw_predict(model._predictor_input_matrix(X))[:, 0]
    np.testing.assert_allclose(1 / (1 + np.exp(-raw)), model.predict_proba(X)[:, 1], atol=1e-5)

    X, y = _classification(k=3)
    model = GBMClassifier(n_estimators=20, seed=0).fit(X, y)
    s = TreeStructure.from_model(model)
    assert s.output_count == 3
    raw = s.raw_predict(model._predictor_input_matrix(X))
    np.testing.assert_allclose(_softmax(raw), model.predict_proba(X), atol=1e-5)


def test_structure_handles_native_categorical_splits():
    r = np.random.default_rng(3)
    n = 500
    cat = r.integers(0, 6, n)
    X = np.column_stack([r.normal(size=n), cat.astype(float)])
    y = np.array([0.0, 2.0, -1.0, 1.0, 3.0, -2.0])[cat] + X[:, 0] + 0.1 * r.normal(size=n)
    model = GBMRegressor(
        n_estimators=20, seed=0, categorical_feature_indices=[1], max_cat_threshold=8
    ).fit(X, y, categorical_feature_values_list=[[str(c) for c in cat]])
    s = TreeStructure.from_model(model)
    assert s.is_categorical.any()
    matrix = model._predictor_input_matrix(X)
    np.testing.assert_allclose(s.raw_predict(matrix)[:, 0], model.predict(X), atol=1e-4)


def test_linear_leaves_are_rejected():
    X, y = _regression(nan=False)
    model = GBMRegressor(n_estimators=5, seed=0, leaf_model="linear").fit(X, y)
    with pytest.raises(NotImplementedError):
        TreeStructure.from_model(model)


# ── Stage (a): hard refits ───────────────────────────────────────────────


@pytest.mark.parametrize("task", ["squared", "logistic", "softmax"])
def test_leaf_refit_limits_and_training_loss(task):
    if task == "squared":
        X, y = _regression()
        model = GBMRegressor(n_estimators=30, seed=0).fit(X, y)
        y_enc = y
    else:
        X, y = _classification(k=2 if task == "logistic" else 3)
        model = GBMClassifier(n_estimators=20, seed=0).fit(X, y)
        y_enc = y.astype(float)
    s = TreeStructure.from_model(model)
    matrix = model._predictor_input_matrix(X)
    z = s.leaf_matrix(matrix)

    def train_loss(values):
        return _loss_and_grad(task, s.raw_predict(matrix, values), y_enc, np.ones(len(y_enc)))[0]

    np.testing.assert_array_equal(refit_leaf_values(s, z, y_enc, task, math.inf), s.leaf_value)
    stiff = refit_leaf_values(s, z, y_enc, task, 1e6)
    assert np.max(np.abs(stiff - s.leaf_value)) < 1e-3
    loose = refit_leaf_values(s, z, y_enc, task, 0.01)
    assert train_loss(loose) < train_loss(s.leaf_value)
    scaled = refit_tree_scales(s, z, y_enc, task, 1.0)
    assert train_loss(scaled) <= train_loss(s.leaf_value) + 1e-9


# ── Stage (b): soft splits ───────────────────────────────────────────────


def test_soft_ensemble_tiny_temperature_matches_hard_routing():
    X, y = _regression()
    model = GBMRegressor(n_estimators=15, seed=0).fit(X, y)
    s = TreeStructure.from_model(model)
    matrix = model._predictor_input_matrix(X)
    soft = SoftEnsemble(s, feature_scales(matrix), 1e-7, dtype=np.float64)
    np.testing.assert_allclose(soft.raw_predict(matrix), s.raw_predict(matrix), atol=1e-6)


@pytest.mark.parametrize("task", ["squared", "softmax"])
def test_soft_ensemble_gradient_matches_finite_differences(task):
    if task == "squared":
        X, y = _regression(n=120)
        model = GBMRegressor(n_estimators=4, max_depth=3, seed=0).fit(X, y)
        y_enc = y
    else:
        X, y = _classification(n=150, k=3)
        model = GBMClassifier(n_estimators=3, max_depth=3, seed=0).fit(X, y)
        y_enc = y.astype(float)
    s = TreeStructure.from_model(model)
    matrix = model._predictor_input_matrix(X)
    soft = SoftEnsemble(s, feature_scales(matrix), 0.5, dtype=np.float64, n_threads=1, batch_rows=64)
    rng = np.random.default_rng(0)
    v = s.leaf_value + 0.05 * rng.normal(size=s.n_leaves)
    t = soft.t0 + 0.05 * rng.normal(size=s.n_nodes)
    w = np.ones(len(y_enc))

    def loss_at(vv, tt):
        return soft._loss_grad_batch(matrix, y_enc, w, task, tt, vv)[0]

    _, gv, gt = soft._loss_grad_batch(matrix, y_enc, w, task, t, v)
    eps = 1e-6
    for i in rng.choice(s.n_leaves, size=min(6, s.n_leaves), replace=False):
        e = np.zeros_like(v)
        e[i] = eps
        assert gv[i] == pytest.approx((loss_at(v + e, t) - loss_at(v - e, t)) / (2 * eps), rel=1e-4, abs=1e-6)
    for i in np.nonzero(soft.trainable)[0][:6]:
        e = np.zeros_like(t)
        e[i] = eps
        assert gt[i] == pytest.approx((loss_at(v, t + e) - loss_at(v, t - e)) / (2 * eps), rel=1e-4, abs=1e-6)


def test_soft_fit_lowers_regularized_training_loss():
    X, y = _regression(n=300)
    model = GBMRegressor(n_estimators=10, seed=0).fit(X, y)
    s = TreeStructure.from_model(model)
    matrix = model._predictor_input_matrix(X)
    soft = SoftEnsemble(s, feature_scales(matrix), 0.1, n_threads=1)
    before = np.mean((soft.raw_predict(matrix)[:, 0] - y) ** 2)
    soft.fit(matrix, y, "squared", 0.1, max_iter=30)
    after = np.mean((soft.raw_predict(matrix)[:, 0] - y) ** 2)
    assert after < before


def test_soft_fit_with_frozen_thresholds_only_moves_leaves():
    X, y = _regression(n=300)
    model = GBMRegressor(n_estimators=10, seed=0).fit(X, y)
    s = TreeStructure.from_model(model)
    matrix = model._predictor_input_matrix(X)
    soft = SoftEnsemble(s, feature_scales(matrix), 0.2, n_threads=1, train_thresholds=False)
    soft.fit(matrix, y, "squared", 1.0, max_iter=20)
    np.testing.assert_array_equal(soft.threshold, soft.t0)
    assert np.any(soft.leaf_value != s.leaf_value)


# ── Native engine matches the numpy reference ───────────────────────────


@pytest.mark.parametrize("task", ["squared", "logistic", "softmax"])
def test_native_soft_engine_matches_numpy(task):
    if task == "squared":
        X, y = _regression(n=300)
        model = GBMRegressor(n_estimators=12, seed=0).fit(X, y)
        y_enc = y
    else:
        X, y = _classification(n=300, k=2 if task == "logistic" else 3)
        model = GBMClassifier(n_estimators=8, seed=0).fit(X, y)
        y_enc = y.astype(float)
    s = TreeStructure.from_model(model)
    assert s.native is not None
    matrix = model._predictor_input_matrix(X)
    scale = feature_scales(matrix)
    ref = SoftEnsemble(s, scale, 0.2, backend="numpy", train_thresholds=False, n_threads=1, dtype=np.float64)
    nat = SoftEnsemble(s, scale, 0.2, backend="native", train_thresholds=False, prune=0.0)
    np.testing.assert_allclose(nat.raw_predict(matrix), ref.raw_predict(matrix), atol=1e-5)
    ref.fit(matrix, y_enc, task, 1.0, max_iter=200)
    nat.fit(matrix, y_enc, task, 1.0, max_iter=200)
    w = np.ones(len(y_enc))
    loss_ref = _loss_and_grad(task, ref.raw_predict(matrix), y_enc, w)[0]
    loss_nat = _loss_and_grad(task, nat.raw_predict(matrix), y_enc, w)[0]
    assert loss_nat == pytest.approx(loss_ref, rel=1e-3)
    # Hard routing through the engine equals the predictor.
    hard = s.native.soft_predict_raw(matrix, s.leaf_value, s.hard_inv_tau(), 0.0)
    np.testing.assert_allclose(hard, s.raw_predict(matrix, hard_native=False), atol=1e-5)


def test_native_hard_leaf_refit_matches_numpy():
    X, y = _classification(n=300, k=3)
    model = GBMClassifier(n_estimators=8, seed=0).fit(X, y)
    s = TreeStructure.from_model(model)
    matrix = model._predictor_input_matrix(X)
    z = s.leaf_matrix(matrix)
    y_enc = y.astype(float)
    a = refit_leaf_values(s, z, y_enc, "softmax", 1.0, backend="numpy")
    b = refit_leaf_values(s, z, y_enc, "softmax", 1.0, matrix=matrix, backend="native")
    w = np.ones(len(y_enc))
    la = _loss_and_grad("softmax", s.raw_predict(matrix, a), y_enc, w)[0]
    lb = _loss_and_grad("softmax", s.raw_predict(matrix, b), y_enc, w)[0]
    assert lb == pytest.approx(la, rel=1e-3)


def test_native_leaf_indices_match_numpy():
    X, y = _classification(n=300, k=3)
    model = GBMClassifier(n_estimators=8, seed=0).fit(X, y)
    s = TreeStructure.from_model(model)
    matrix = model._predictor_input_matrix(X)
    native = s.leaf_indices(matrix)
    handle, s.native = s.native, None
    try:
        np.testing.assert_array_equal(native, s.leaf_indices(matrix))
    finally:
        s.native = handle


def test_native_squared_leaf_refit_matches_conjugate_gradients():
    X, y = _regression(n=400)
    model = GBMRegressor(n_estimators=20, seed=0).fit(X, y)
    s = TreeStructure.from_model(model)
    matrix = model._predictor_input_matrix(X)
    z = s.leaf_matrix(matrix)
    for lam in (0.3, 10.0):
        exact = refit_leaf_values(s, z, y, "squared", lam, backend="numpy")
        native = refit_leaf_values(s, z, y, "squared", lam, matrix=matrix, backend="auto")
        np.testing.assert_allclose(native, exact, atol=1e-4)


def test_warm_started_leaf_refits_reach_the_same_optimum():
    X, y = _classification(n=300, k=3)
    model = GBMClassifier(n_estimators=8, seed=0).fit(X, y)
    s = TreeStructure.from_model(model)
    matrix = model._predictor_input_matrix(X)
    z = s.leaf_matrix(matrix)
    y_enc = y.astype(float)
    cold = refit_leaf_values(s, z, y_enc, "softmax", 1.0, matrix=matrix)
    start = refit_leaf_values(s, z, y_enc, "softmax", 30.0, matrix=matrix)
    warm = refit_leaf_values(s, z, y_enc, "softmax", 1.0, matrix=matrix, init=start)
    np.testing.assert_allclose(warm, cold, atol=1e-3)
    def soft(init=None):
        ensemble = SoftEnsemble(s, feature_scales(matrix), 0.2, train_thresholds=False)
        return ensemble.fit(matrix, y_enc, "softmax", 1.0, z=z, init=init).leaf_value

    soft_cold, soft_warm = soft(), soft(cold)
    np.testing.assert_allclose(soft_warm, soft_cold, atol=1e-3)


def test_refit_estimator_pickles_and_predicts_the_same():
    import pickle

    X, y = _regression(n=300)
    model = RefitGBMRegressor(
        GBMRegressor(n_estimators=10, seed=0), lambdas=(1.0,), temperatures=(0.2,), min_improvement=-1.0
    ).fit(X, y)
    assert model.selected_.startswith(("soft", "leaves"))
    clone = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(clone.predict(X[:30]), model.predict(X[:30]), atol=1e-9)


# ── Estimators ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("mode", ["leaves", "trees", "soft"])
def test_refit_regressor_end_to_end(mode):
    X, y = _regression(n=300)
    model = RefitGBMRegressor(
        GBMRegressor(n_estimators=15, seed=0), mode=mode, lambdas=(1.0, 10.0), temperatures=(0.1,), max_iter=20
    ).fit(X, y)
    pred = model.predict(X[:50])
    assert pred.shape == (50,)
    assert np.all(np.isfinite(pred))
    assert model.selected_ in model.selection_scores_
    # The gate never keeps a candidate that scored worse than the plain model.
    assert model.selection_scores_[model.selected_] <= model.selection_scores_["base"]


def test_refit_falls_back_to_base_when_no_candidate_clears_the_gate():
    X, y = _regression(n=300)
    model = RefitGBMRegressor(GBMRegressor(n_estimators=15, seed=0), mode="leaves", min_improvement=0.99).fit(X, y)
    assert model.selected_ == "base"
    np.testing.assert_allclose(model.predict(X), model.base_model_.predict(X), atol=1e-4)


@pytest.mark.parametrize("k", [2, 3])
def test_refit_classifier_end_to_end(k):
    X, y = _classification(n=300, k=k)
    labels = np.array(["a", "b", "c"])[y]
    model = RefitGBMClassifier(
        GBMClassifier(n_estimators=10, seed=0), mode="leaves", lambdas=(1.0,), max_iter=20
    ).fit(X, labels)
    proba = model.predict_proba(X[:40])
    assert proba.shape == (40, k)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-9)
    assert set(model.predict(X[:40])) <= set(labels)


def test_refit_passes_fit_params_and_weights():
    r = np.random.default_rng(1)
    n = 300
    cat = r.integers(0, 5, n)
    X = np.column_stack([r.normal(size=n), cat.astype(float)])
    y = cat * 0.5 + X[:, 0] + 0.2 * r.normal(size=n)
    model = RefitGBMRegressor(
        GBMRegressor(n_estimators=10, seed=0, categorical_feature_indices=[1]), mode="trees", lambdas=(1.0,)
    ).fit(X, y, categorical_feature_values_list=[[str(c) for c in cat]], sample_weight=np.full(n, 2.0))
    assert np.all(np.isfinite(model.predict(X)))


def test_refit_skips_ensembles_above_the_leaf_cap():
    X, y = _regression(n=300)
    model = RefitGBMRegressor(GBMRegressor(n_estimators=10, seed=0), max_refit_leaves=5).fit(X, y)
    assert model.selected_ == "base"
    assert "max_refit_leaves" in model.skipped_reason_
    assert list(model.selection_scores_) == ["base"]
    np.testing.assert_allclose(model.predict(X), model.base_model_.predict(X), atol=1e-4)


def test_refit_rechecks_the_leaf_cap_on_the_all_rows_model(monkeypatch):
    import alloygbm.refit as refit_module

    X, y = _regression(n=300)
    original = refit_module.TreeStructure.from_model.__func__
    calls = []

    def from_model(cls, model):
        structure = original(cls, model)
        calls.append(structure)
        if len(calls) == 2:  # the all-rows model grows past the cap
            structure.n_leaves = 10_000
        return structure

    monkeypatch.setattr(refit_module.TreeStructure, "from_model", classmethod(from_model))
    model = RefitGBMRegressor(
        GBMRegressor(n_estimators=10, seed=0), mode="leaves", lambdas=(1.0,), min_improvement=-1.0,
        max_refit_leaves=5_000,
    ).fit(X, y)
    assert len(calls) == 2
    assert model.selected_ == "base"
    assert "10000 leaves" in model.skipped_reason_
    assert model.refit_state_["kind"] == "hard"
    np.testing.assert_allclose(model.refit_state_["leaf_value"], calls[1].leaf_value)


def test_split_keeps_every_class_in_the_inner_rows():
    y = np.array([0.0] * 9 + [1.0] * 9 + [2.0])
    model = RefitGBMClassifier(validation_fraction=0.6, random_state=0)
    train_idx, val_idx = model._split(y)
    assert set(y[train_idx]) == {0.0, 1.0, 2.0}
    assert len(set(train_idx) & set(val_idx)) == 0
    assert len(train_idx) + len(val_idx) == len(y)


def test_slice_fit_params_only_slices_per_row_kwargs():
    idx = np.array([0, 2])
    out = RefitGBMRegressor._slice_fit_params(
        {"sample_weight": [1.0, 2.0, 3.0], "eval_metric": ["a", "b", "c"], "time_limit": None,
         "categorical_feature_values_list": [["x", "y", "z"]]},
        idx,
    )
    np.testing.assert_array_equal(out["sample_weight"], [1.0, 3.0])
    assert out["eval_metric"] == ["a", "b", "c"]
    assert out["time_limit"] is None
    assert out["categorical_feature_values_list"] == [["x", "z"]]


def test_invalid_mode_raises():
    X, y = _regression(n=100)
    with pytest.raises(ValueError):
        RefitGBMRegressor(GBMRegressor(n_estimators=3), mode="bogus").fit(X, y)
