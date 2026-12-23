"""Tests for Minimal Variance Sampling (boosting_mode="mvs", mvs_reg)."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
from sklearn.base import clone

from alloygbm import GBMClassifier, GBMRanker, GBMRegressor, MultiLabelGBMRanker
from alloygbm.evaluation import rmse


def _regression_data(n_rows: int = 1_500, n_features: int = 10, seed: int = 20261223):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_rows, n_features)).astype(np.float32)
    noise = 0.1 * rng.normal(size=n_rows)
    y = (1.5 * X[:, 0] - 0.8 * X[:, 1] + 0.4 * X[:, 2] ** 2 + noise).astype(np.float32)
    return X, y


def _classification_data(
    n_rows: int = 1_500, n_features: int = 10, n_classes: int = 2, seed: int = 20261224
):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_rows, n_features)).astype(np.float32)
    if n_classes == 2:
        logits = 1.4 * X[:, 0] - 1.1 * X[:, 1] + 0.5 * X[:, 2]
        y = (logits + 0.25 * rng.normal(size=n_rows) > 0.0).astype(np.int32)
    else:
        scores = np.stack(
            [
                1.5 * X[:, 0] - 0.7 * X[:, 1],
                -1.2 * X[:, 0] + 1.3 * X[:, 1],
                0.6 * X[:, 2] - 0.8 * X[:, 3],
                -0.5 * X[:, 2] + 0.9 * X[:, 4],
            ][:n_classes],
            axis=1,
        )
        scores += 0.2 * rng.normal(size=scores.shape)
        y = np.argmax(scores, axis=1).astype(np.int32)
    return X, y


def _ranking_data(n_groups: int = 20, group_size: int = 20, seed: int = 20261225):
    rng = np.random.default_rng(seed)
    n_rows = n_groups * group_size
    X = rng.normal(size=(n_rows, 8)).astype(np.float32)
    group = np.repeat(np.arange(n_groups, dtype=np.int32), group_size)
    y = (X[:, 0] - 0.5 * X[:, 1] + 0.1 * rng.normal(size=n_rows)).astype(np.float32)
    y2 = (-0.7 * X[:, 0] + 1.1 * X[:, 2] + 0.1 * rng.normal(size=n_rows)).astype(np.float32)
    return X, y, np.column_stack([y, y2]).astype(np.float32), group


def test_mvs_regressor_fit_predict_save_load_pickle_clone_set_params(tmp_path):
    X, y = _regression_data()
    model = GBMRegressor(
        n_estimators=25,
        max_depth=4,
        learning_rate=0.1,
        boosting_mode="mvs",
        row_subsample=0.4,
        mvs_reg=0.5,
        seed=7,
        deterministic=True,
    )
    assert "mvs_reg=0.5" in repr(model)
    model.fit(X, y)
    preds = np.asarray(model.predict(X), dtype=np.float64)
    assert preds.shape == (len(X),)
    assert np.all(np.isfinite(preds))

    # save_model / load_model
    path = tmp_path / "mvs_reg.agbm"
    model.save_model(str(path))
    loaded = GBMRegressor.load_model(str(path))
    assert loaded.boosting_mode == "mvs"
    assert loaded.mvs_reg == 0.5
    np.testing.assert_array_equal(preds, np.asarray(loaded.predict(X), dtype=np.float64))

    # pickle
    unpickled = pickle.loads(pickle.dumps(model))
    assert unpickled.boosting_mode == "mvs"
    assert unpickled.mvs_reg == 0.5
    np.testing.assert_array_equal(preds, np.asarray(unpickled.predict(X), dtype=np.float64))

    # clone + set_params
    cloned = clone(model)
    assert cloned.get_params()["boosting_mode"] == "mvs"
    assert cloned.get_params()["mvs_reg"] == 0.5
    cloned.set_params(mvs_reg=None)
    assert cloned.get_params()["mvs_reg"] is None
    cloned.fit(X, y)
    assert np.all(np.isfinite(cloned.predict(X)))


def test_mvs_classifier_binary_and_multiclass(tmp_path):
    for n_classes in (2, 4):
        X, y = _classification_data(n_classes=n_classes)
        clf = GBMClassifier(
            n_estimators=15,
            max_depth=4,
            learning_rate=0.1,
            boosting_mode="mvs",
            row_subsample=0.4,
            mvs_reg=None if n_classes == 2 else 0.25,
            seed=13,
            deterministic=True,
        )
        assert "mvs_reg=" in repr(clf)
        clf.fit(X, y)
        proba = np.asarray(clf.predict_proba(X), dtype=np.float64)
        assert proba.shape == (len(X), n_classes)
        assert np.all(np.isfinite(proba))
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)

        path = tmp_path / f"mvs_clf_{n_classes}.agbm"
        clf.save_model(str(path))
        loaded = GBMClassifier.load_model(str(path))
        np.testing.assert_array_equal(proba, np.asarray(loaded.predict_proba(X), dtype=np.float64))

        unpickled = pickle.loads(pickle.dumps(clf))
        np.testing.assert_array_equal(proba, np.asarray(unpickled.predict_proba(X), dtype=np.float64))


def test_mvs_ranker_and_multi_label_ranker(tmp_path):
    X, y, y_multi, group = _ranking_data()

    # GBMRanker
    ranker = GBMRanker(
        n_estimators=12,
        max_depth=3,
        learning_rate=0.1,
        ranking_objective="queryrmse",
        boosting_mode="mvs",
        row_subsample=0.5,
        mvs_reg=0.1,
        seed=17,
        deterministic=True,
    )
    assert "mvs_reg=0.1" in repr(ranker)
    ranker.fit(X, y, group=group)
    preds = np.asarray(ranker.predict(X), dtype=np.float64)
    assert np.all(np.isfinite(preds))
    path = tmp_path / "mvs_ranker.agbm"
    ranker.save_model(str(path))
    loaded_ranker = GBMRanker.load_model(str(path))
    np.testing.assert_array_equal(preds, np.asarray(loaded_ranker.predict(X), dtype=np.float64))

    # MultiLabelGBMRanker independent & joint
    for mode in ("independent", "joint"):
        ml = MultiLabelGBMRanker(
            n_estimators=10,
            max_depth=3,
            learning_rate=0.1,
            ranking_objective="queryrmse",
            multi_label_mode=mode,
            boosting_mode="mvs",
            row_subsample=0.5,
            mvs_reg=0.2 if mode == "joint" else None,
            seed=23,
        )
        ml.fit(X, y_multi, group=group)
        ml_preds = np.asarray(ml.predict(X), dtype=np.float64)
        assert ml_preds.shape == y_multi.shape
        assert np.all(np.isfinite(ml_preds))

        ml_path = tmp_path / f"mvs_ml_{mode}.alloy"
        ml.save_model(str(ml_path))
        loaded_ml = MultiLabelGBMRanker.load_model(str(ml_path))
        loaded_params = loaded_ml.get_params()
        assert loaded_params["boosting_mode"] == "mvs"
        assert loaded_params["mvs_reg"] == (0.2 if mode == "joint" else None)
        np.testing.assert_allclose(ml_preds, np.asarray(loaded_ml.predict(X), dtype=np.float64))

        unpickled_ml = pickle.loads(pickle.dumps(ml))
        np.testing.assert_allclose(ml_preds, np.asarray(unpickled_ml.predict(X), dtype=np.float64))

        cloned_ml = clone(ml)
        cloned_ml.fit(X, y_multi, group=group)
        np.testing.assert_array_equal(ml_preds, np.asarray(cloned_ml.predict(X), dtype=np.float64))


def test_mvs_legacy_unpickle_defaults_mvs_reg_to_none():
    X, y = _regression_data(n_rows=200, n_features=4)
    model = GBMRegressor(n_estimators=5, seed=3).fit(X, y)
    state = model.__getstate__()
    assert "mvs_reg" in state
    del state["mvs_reg"]
    restored = GBMRegressor.__new__(GBMRegressor)
    restored.__setstate__(state)
    assert restored.mvs_reg is None
    np.testing.assert_array_equal(model.predict(X), restored.predict(X))


def test_mvs_determinism_across_repeats_and_n_jobs():
    X_reg, y_reg = _regression_data(n_rows=1_000, n_features=12)
    reg_artifacts = [
        GBMRegressor(
            n_estimators=15,
            max_depth=4,
            boosting_mode="mvs",
            row_subsample=0.35,
            mvs_reg=None,
            seed=99,
            deterministic=True,
            n_jobs=n_jobs,
        )
        .fit(X_reg, y_reg)
        .artifact_bytes
        for n_jobs in (1, 1, 4)
    ]
    assert reg_artifacts[0] == reg_artifacts[1]
    assert reg_artifacts[0] == reg_artifacts[2]

    X_mc, y_mc = _classification_data(n_rows=1_000, n_features=12, n_classes=4)
    mc_artifacts = [
        GBMClassifier(
            n_estimators=10,
            max_depth=4,
            boosting_mode="mvs",
            row_subsample=0.35,
            mvs_reg=0.1,
            seed=99,
            deterministic=True,
            n_jobs=n_jobs,
        )
        .fit(X_mc, y_mc)
        .artifact_bytes
        for n_jobs in (1, 1, 4)
    ]
    assert mc_artifacts[0] == mc_artifacts[1]
    assert mc_artifacts[0] == mc_artifacts[2]

    X_rk, _, y_multi, group = _ranking_data(n_groups=25, group_size=20)
    joint_artifacts = [
        MultiLabelGBMRanker(
            n_estimators=8,
            max_depth=3,
            ranking_objective="queryrmse",
            multi_label_mode="joint",
            boosting_mode="mvs",
            row_subsample=0.4,
            seed=99,
            n_jobs=n_jobs,
        )
        .fit(X_rk, y_multi, group=group)
        ._joint_artifact_bytes
        for n_jobs in (1, 1, 4)
    ]
    assert joint_artifacts[0] == joint_artifacts[1]
    assert joint_artifacts[0] == joint_artifacts[2]


@pytest.mark.parametrize("bad_reg", [-0.1, float("nan"), float("inf"), float("-inf"), True, False, np.bool_(True)])
def test_mvs_reg_validation_rejects_invalid_values(bad_reg):
    with pytest.raises(ValueError, match="mvs_reg"):
        GBMRegressor(boosting_mode="mvs", mvs_reg=bad_reg).fit(
            [[1.0], [2.0], [3.0]], [1.0, 2.0, 3.0]
        )

    model = GBMRegressor(boosting_mode="mvs")
    model.set_params(mvs_reg=bad_reg)
    with pytest.raises(ValueError, match="mvs_reg"):
        model.fit([[1.0], [2.0], [3.0]], [1.0, 2.0, 3.0])

    X, _, y_multi, group = _ranking_data(n_groups=3, group_size=4)
    with pytest.raises(ValueError, match="mvs_reg"):
        MultiLabelGBMRanker(
            n_estimators=2,
            ranking_objective="queryrmse",
            multi_label_mode="joint",
            boosting_mode="mvs",
            row_subsample=0.5,
            mvs_reg=bad_reg,
        ).fit(X, y_multi, group=group)


def test_invalid_boosting_mode_rejected():
    with pytest.raises(ValueError, match="boosting_mode"):
        GBMRegressor(boosting_mode="unknown_mode").fit(
            [[1.0], [2.0], [3.0]], [1.0, 2.0, 3.0]
        )


def test_mvs_standard_mode_ignores_mvs_reg_and_stays_identical():
    X, y = _regression_data(n_rows=400, n_features=6)
    a = GBMRegressor(n_estimators=10, boosting_mode="standard", row_subsample=0.5, seed=5).fit(X, y)
    b = GBMRegressor(
        n_estimators=10, boosting_mode="standard", row_subsample=0.5, mvs_reg=2.0, seed=5
    ).fit(X, y)
    assert a.artifact_bytes == b.artifact_bytes


def test_mvs_accuracy_sanity_vs_baseline_and_uniform():
    X, y = _regression_data(n_rows=2_500, n_features=10, seed=42)
    X_tr, X_te = X[:2_000], X[2_000:]
    y_tr, y_te = y[:2_000], y[2_000:]
    baseline_rmse = float(rmse(y_te, np.full_like(y_te, float(np.mean(y_tr)))))

    mvs = GBMRegressor(
        n_estimators=80,
        max_depth=4,
        learning_rate=0.08,
        boosting_mode="mvs",
        row_subsample=0.3,
        seed=7,
    ).fit(X_tr, y_tr)
    uniform = GBMRegressor(
        n_estimators=80,
        max_depth=4,
        learning_rate=0.08,
        boosting_mode="standard",
        row_subsample=0.3,
        seed=7,
    ).fit(X_tr, y_tr)

    mvs_rmse = float(rmse(y_te, np.asarray(mvs.predict(X_te), dtype=np.float64)))
    uniform_rmse = float(rmse(y_te, np.asarray(uniform.predict(X_te), dtype=np.float64)))
    assert mvs_rmse < baseline_rmse * 0.45, f"mvs={mvs_rmse:.4f}, baseline={baseline_rmse:.4f}"
    assert mvs_rmse <= uniform_rmse * 1.15, f"mvs={mvs_rmse:.4f}, uniform={uniform_rmse:.4f}"


def test_mvs_feature_combinations():
    X, y = _regression_data(n_rows=800, n_features=6, seed=101)

    for label, kwargs in (
        ("auto_rounds", dict(n_estimators="auto", max_depth=4)),
        ("linear_leaf", dict(n_estimators=10, max_depth=3, leaf_model="linear")),
        ("quantile", dict(n_estimators=12, max_depth=4, objective="quantile", quantile_alpha=0.8)),
        ("morph", dict(n_estimators=12, max_depth=4, training_mode="morph", morph_rate=0.2)),
        ("reg_zero", dict(n_estimators=12, max_depth=4, mvs_reg=0.0)),
    ):
        model = GBMRegressor(
            boosting_mode="mvs",
            row_subsample=0.4,
            seed=31,
            deterministic=True,
            **kwargs,
        ).fit(X, y)
        preds = np.asarray(model.predict(X), dtype=np.float64)
        assert preds.shape == (len(X),), label
        assert np.all(np.isfinite(preds)), label
        if label == "reg_zero":
            assert model.mvs_reg == 0.0


def test_mvs_warns_when_noop_at_row_subsample_one():
    X, y = _regression_data(n_rows=200, n_features=4, seed=13)
    with pytest.warns(UserWarning, match="boosting_mode='mvs' has no effect"):
        GBMRegressor(
            n_estimators=5,
            boosting_mode="mvs",
            training_policy="manual",
            row_subsample=1.0,
            seed=7,
            deterministic=True,
        ).fit(X, y)

    X_rk, _, y_multi, group = _ranking_data(n_groups=10, group_size=10)
    with pytest.warns(UserWarning, match="boosting_mode='mvs' has no effect"):
        MultiLabelGBMRanker(
            n_estimators=4,
            max_depth=3,
            ranking_objective="queryrmse",
            multi_label_mode="joint",
            boosting_mode="mvs",
            row_subsample=1.0,
            seed=7,
        ).fit(X_rk, y_multi, group=group)
