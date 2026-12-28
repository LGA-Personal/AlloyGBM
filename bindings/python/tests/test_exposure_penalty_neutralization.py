"""End-to-end tests for spectral-normalized, LR-damped exposure_penalty neutralization."""

from __future__ import annotations

import pickle
import struct
import tempfile
from pathlib import Path

import numpy as np
import pytest
from sklearn.base import clone

from alloygbm import GBMClassifier, GBMRanker, GBMRegressor, MultiLabelGBMRanker


def _parse_section_kinds(artifact_bytes: bytes) -> list[int]:
    """Parse section kind IDs from a v1 AGBM binary artifact header."""
    assert artifact_bytes[:4] == b"AGBM", "not an AGBM artifact"
    format_version, section_count, _meta_len = struct.unpack_from("<III", artifact_bytes, 4)
    assert format_version == 1
    kinds = []
    offset = 16
    for _ in range(section_count):
        kind, _sec_offset, _sec_len = struct.unpack_from("<IQQ", artifact_bytes, offset)
        kinds.append(kind)
        offset += 20
    return kinds


def _abs_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.std() == 0.0 or b.std() == 0.0:
        return 0.0
    return float(abs(np.corrcoef(a, b)[0, 1]))


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    denom = float(np.sum((y_true - y_true.mean()) ** 2))
    if denom == 0.0:
        return 0.0
    return float(1.0 - np.sum((y_true - y_pred) ** 2) / denom)


def _synthetic_alpha_data(n_rows: int = 600, seed: int = 42):
    rng = np.random.default_rng(seed)
    f0 = rng.normal(size=n_rows)
    x1 = rng.uniform(-1.0, 1.0, size=n_rows)
    x2 = rng.normal(size=n_rows)
    X = np.column_stack([f0, x1, x2]).astype(np.float32)
    nl = np.sin(3.0 * x1)
    y = (2.0 * f0 + nl + rng.normal(scale=0.1, size=n_rows)).astype(np.float32)
    F = f0.reshape(-1, 1).astype(np.float32)
    return X, y, F, f0, nl


def test_exposure_penalty_shrinks_linear_factor_and_preserves_nonlinear_signal():
    X, y, F, f0, nl = _synthetic_alpha_data()
    corrs = {}
    r2_nl = {}
    for penalty in (0.0, 2.0, 20.0):
        model = GBMRegressor(
            n_estimators=60,
            max_depth=4,
            learning_rate=0.05,
            lambda_l2=1.0,
            min_data_in_leaf=5,
            training_policy="manual",
            neutralization="exposure_penalty",
            factor_penalty=penalty,
            seed=7,
            deterministic=True,
        )
        model.fit(X, y, factor_exposures=F)
        preds = model.predict(X)
        corrs[penalty] = _abs_corr(preds, f0)
        r2_nl[penalty] = _r2(nl, preds - np.mean(preds))
        assert 14 not in _parse_section_kinds(model.artifact_bytes)

    assert corrs[2.0] < corrs[0.0], corrs
    assert corrs[20.0] < corrs[2.0], corrs
    assert corrs[20.0] < 0.25, corrs
    # LR damping keeps orthogonal nonlinear signal learnable even at high penalty.
    assert r2_nl[20.0] > 0.65, r2_nl


def test_exposure_penalty_lr_damping_learns_orthogonal_signal_at_small_lr():
    rng = np.random.default_rng(11)
    n = 400
    f0 = rng.normal(size=n)
    x1 = rng.uniform(-1.0, 1.0, size=n)
    X = np.column_stack([f0, x1]).astype(np.float32)
    y = np.sin(3.0 * x1).astype(np.float32)
    F = f0.reshape(-1, 1).astype(np.float32)

    model = GBMRegressor(
        n_estimators=80,
        max_depth=4,
        learning_rate=0.05,
        lambda_l2=1.0,
        min_data_in_leaf=5,
        training_policy="manual",
        neutralization="exposure_penalty",
        factor_penalty=5.0,
        seed=3,
        deterministic=True,
    )
    model.fit(X, y, factor_exposures=F)
    preds = model.predict(X)
    assert _r2(y, preds) > 0.85
    assert _abs_corr(preds, f0) < 0.15


def test_exposure_penalty_feature_only_and_zero_penalty_parity():
    X, y, _, f0, _ = _synthetic_alpha_data(n_rows=400, seed=5)
    base = GBMRegressor(
        n_estimators=20,
        max_depth=3,
        learning_rate=0.1,
        training_policy="manual",
        neutralization="none",
        seed=9,
        deterministic=True,
    ).fit(X, y)
    zero = GBMRegressor(
        n_estimators=20,
        max_depth=3,
        learning_rate=0.1,
        training_policy="manual",
        neutralization="exposure_penalty",
        factor_penalty=0.0,
        seed=9,
        deterministic=True,
    ).fit(X, y)
    assert base.artifact_bytes == zero.artifact_bytes

    active = GBMRegressor(
        n_estimators=40,
        max_depth=3,
        learning_rate=0.05,
        training_policy="manual",
        neutralization="exposure_penalty",
        factor_penalty=10.0,
        seed=9,
        deterministic=True,
    ).fit(X, y)
    assert active.artifact_bytes != base.artifact_bytes
    assert 14 not in _parse_section_kinds(active.artifact_bytes)
    assert _abs_corr(active.predict(X), f0) < _abs_corr(base.predict(X), f0)


def test_exposure_penalty_per_era_handles_rotating_factor_signs():
    rng = np.random.default_rng(19)
    n_eras = 6
    per_era = 120
    n = n_eras * per_era
    eras = np.repeat(np.arange(n_eras, dtype=np.int64), per_era)
    f0 = rng.normal(size=n)
    x1 = rng.uniform(-1.0, 1.0, size=n)
    signs = np.where(eras % 2 == 0, 1.0, -1.0)
    era_ind = signs.astype(np.float32)
    X = np.column_stack([f0, x1, era_ind]).astype(np.float32)
    y = (2.0 * signs * f0 + np.sin(3.0 * x1) + rng.normal(scale=0.1, size=n)).astype(np.float32)
    F = f0.reshape(-1, 1).astype(np.float32)

    m_global = GBMRegressor(
        n_estimators=60,
        max_depth=4,
        learning_rate=0.05,
        lambda_l2=1.0,
        training_policy="manual",
        neutralization="exposure_penalty",
        factor_penalty=15.0,
        neutralization_per_era=False,
        seed=21,
        deterministic=True,
    ).fit(X, y, factor_exposures=F, time_index=eras)
    m_per_era = GBMRegressor(
        n_estimators=60,
        max_depth=4,
        learning_rate=0.05,
        lambda_l2=1.0,
        training_policy="manual",
        neutralization="exposure_penalty",
        factor_penalty=15.0,
        neutralization_per_era=True,
        seed=21,
        deterministic=True,
    ).fit(X, y, factor_exposures=F, time_index=eras)

    p_g = m_global.predict(X)
    p_e = m_per_era.predict(X)
    mean_abs_corr_global = float(
        np.mean([_abs_corr(p_g[eras == e], f0[eras == e]) for e in range(n_eras)])
    )
    mean_abs_corr_era = float(
        np.mean([_abs_corr(p_e[eras == e], f0[eras == e]) for e in range(n_eras)])
    )
    assert mean_abs_corr_era < mean_abs_corr_global, (mean_abs_corr_era, mean_abs_corr_global)
    assert 14 not in _parse_section_kinds(m_per_era.artifact_bytes)


def test_exposure_penalty_determinism_across_repeats_and_n_jobs():
    X, y, F, _, _ = _synthetic_alpha_data(n_rows=320, seed=31)
    eras = np.repeat(np.arange(4, dtype=np.int64), 80)

    for per_era in (False, True):
        for exposures in (None, F):
            fit_kw = {"time_index": eras} if per_era else {}
            if exposures is not None:
                fit_kw["factor_exposures"] = exposures
            a = GBMRegressor(
                n_estimators=20,
                max_depth=3,
                learning_rate=0.1,
                training_policy="manual",
                neutralization="exposure_penalty",
                factor_penalty=5.0,
                neutralization_per_era=per_era,
                seed=77,
                deterministic=True,
                n_jobs=1,
            ).fit(X, y, **fit_kw)
            b = GBMRegressor(
                n_estimators=20,
                max_depth=3,
                learning_rate=0.1,
                training_policy="manual",
                neutralization="exposure_penalty",
                factor_penalty=5.0,
                neutralization_per_era=per_era,
                seed=77,
                deterministic=True,
                n_jobs=1,
            ).fit(X, y, **fit_kw)
            c = GBMRegressor(
                n_estimators=20,
                max_depth=3,
                learning_rate=0.1,
                training_policy="manual",
                neutralization="exposure_penalty",
                factor_penalty=5.0,
                neutralization_per_era=per_era,
                seed=77,
                deterministic=True,
                n_jobs=4,
            ).fit(X, y, **fit_kw)
            assert a.artifact_bytes == b.artifact_bytes
            assert a.artifact_bytes == c.artifact_bytes

    # Joint multi-output determinism across n_jobs=1 vs n_jobs=4.
    y_multi = np.column_stack([y, -0.5 * y]).astype(np.float32)
    j1 = MultiLabelGBMRanker(
        multi_label_mode="joint",
        ranking_objective="squared_error",
        n_estimators=15,
        max_depth=3,
        learning_rate=0.1,
        neutralization="exposure_penalty",
        factor_penalty=5.0,
        neutralization_per_era=True,
        seed=77,
        n_jobs=1,
    ).fit(X, y_multi, time_index=eras)
    j4 = MultiLabelGBMRanker(
        multi_label_mode="joint",
        ranking_objective="squared_error",
        n_estimators=15,
        max_depth=3,
        learning_rate=0.1,
        neutralization="exposure_penalty",
        factor_penalty=5.0,
        neutralization_per_era=True,
        seed=77,
        n_jobs=4,
    ).fit(X, y_multi, time_index=eras)
    assert j1._joint_artifact_bytes == j4._joint_artifact_bytes
    assert 14 not in _parse_section_kinds(j1._joint_artifact_bytes)


def test_exposure_penalty_all_estimators_and_objectives():
    rng = np.random.default_rng(101)
    n = 240
    X = rng.normal(size=(n, 4)).astype(np.float32)
    F = X[:, :1].copy()
    eras = np.repeat(np.arange(4, dtype=np.int64), n // 4)
    groups = np.repeat(np.arange(12, dtype=np.int32), n // 12)

    # Poisson
    y_pois = rng.poisson(np.exp(0.3 * X[:, 0] + 0.4 * np.sin(X[:, 1]))).astype(np.float32)
    m_pois = GBMRegressor(
        objective="poisson",
        n_estimators=12,
        max_depth=3,
        learning_rate=0.1,
        training_policy="manual",
        neutralization="exposure_penalty",
        factor_penalty=3.0,
        seed=1,
    ).fit(X, y_pois)
    assert np.all(np.isfinite(m_pois.predict(X)))

    # Quantile
    y_reg = (X[:, 0] + np.sin(X[:, 1])).astype(np.float32)
    m_q = GBMRegressor(
        objective="quantile",
        quantile_alpha=0.5,
        n_estimators=12,
        max_depth=3,
        learning_rate=0.1,
        training_policy="manual",
        neutralization="exposure_penalty",
        factor_penalty=3.0,
        neutralization_per_era=True,
        seed=1,
    ).fit(X, y_reg, time_index=eras)
    assert np.all(np.isfinite(m_q.predict(X)))

    # Linear leaves
    m_lin = GBMRegressor(
        leaf_model="linear",
        n_estimators=8,
        max_depth=2,
        learning_rate=0.1,
        training_policy="manual",
        neutralization="exposure_penalty",
        factor_penalty=2.0,
        seed=1,
    ).fit(X, y_reg, factor_exposures=F)
    assert np.all(np.isfinite(m_lin.predict(X)))

    # Binary classifier
    y_bin = (X[:, 0] + np.sin(2.0 * X[:, 1]) > 0.0).astype(np.int32)
    m_bin = GBMClassifier(
        n_estimators=12,
        max_depth=3,
        learning_rate=0.1,
        training_policy="manual",
        neutralization="exposure_penalty",
        factor_penalty=3.0,
        seed=1,
    ).fit(X, y_bin)
    assert m_bin.predict_proba(X).shape == (n, 2)

    # Multiclass classifier (per_class_trees and vector_leaves)
    y_mc = (np.argmax(np.column_stack([X[:, 0], X[:, 1], -X[:, 0] - X[:, 1]]), axis=1)).astype(
        np.int32
    )
    for strat in ("per_class_trees", "vector_leaves"):
        m_mc = GBMClassifier(
            n_estimators=8,
            max_depth=2,
            learning_rate=0.1,
            training_policy="manual",
            multiclass_strategy=strat,
            neutralization="exposure_penalty",
            factor_penalty=2.0,
            neutralization_per_era=True,
            seed=1,
        ).fit(X, y_mc, time_index=eras)
        assert m_mc.predict_proba(X).shape == (n, 3)

    # Ranker
    y_rank = rng.integers(0, 4, size=n).astype(np.float32)
    m_rank = GBMRanker(
        ranking_objective="rank:ndcg",
        n_estimators=10,
        max_depth=3,
        learning_rate=0.1,
        training_policy="manual",
        neutralization="exposure_penalty",
        factor_penalty=3.0,
        neutralization_per_era=True,
        seed=1,
    ).fit(X, y_rank, group=groups, time_index=eras)
    assert np.all(np.isfinite(m_rank.predict(X)))

    # MultiLabelGBMRanker independent + joint
    y_multi = np.column_stack([y_rank, np.roll(y_rank, 1)]).astype(np.float32)
    for mode in ("independent", "joint"):
        m_ml = MultiLabelGBMRanker(
            multi_label_mode=mode,
            ranking_objective="rank:ndcg",
            n_estimators=8,
            max_depth=3,
            learning_rate=0.1,
            neutralization="exposure_penalty",
            factor_penalty=2.0,
            neutralization_per_era=True,
            seed=1,
        ).fit(X, y_multi, group=groups, time_index=eras)
        preds = m_ml.predict(X)
        assert preds.shape == (n, 2)
        assert np.all(np.isfinite(preds))
        if mode == "joint":
            assert 14 not in _parse_section_kinds(m_ml._joint_artifact_bytes)


def test_exposure_penalty_validation_errors():
    X, y, F, _, _ = _synthetic_alpha_data(n_rows=60, seed=1)
    y_multi = np.column_stack([y, y]).astype(np.float32)

    for bad_fp in (True, False, np.bool_(True), -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="factor_penalty"):
            GBMRegressor(
                neutralization="exposure_penalty", factor_penalty=bad_fp
            )._validate_hyperparameters()

    for bad_pe in (0, 1, "true", None):
        with pytest.raises(ValueError, match="neutralization_per_era"):
            GBMRegressor(
                neutralization="exposure_penalty", neutralization_per_era=bad_pe
            )._validate_hyperparameters()

    with pytest.raises(ValueError, match="neutralization_per_era"):
        GBMRegressor(
            neutralization="none", neutralization_per_era=True
        )._validate_hyperparameters()

    with pytest.raises(ValueError, match="neutralization_per_era"):
        GBMRegressor(
            neutralization="per_round_gradient", neutralization_per_era=True
        )._validate_hyperparameters()

    with pytest.raises(ValueError, match="factor_penalty"):
        GBMRegressor(neutralization="none", factor_penalty=1.0)._validate_hyperparameters()

    with pytest.raises(ValueError, match="factor_penalty"):
        GBMRegressor(
            neutralization="per_round_gradient", factor_penalty=1.0
        )._validate_hyperparameters()

    with pytest.raises(ValueError, match="time_index"):
        GBMRegressor(
            n_estimators=3,
            neutralization="exposure_penalty",
            factor_penalty=1.0,
            neutralization_per_era=True,
        ).fit(X, y, factor_exposures=F)

    with pytest.raises(ValueError, match="neutralization_per_era"):
        MultiLabelGBMRanker(
            multi_label_mode="joint",
            ranking_objective="squared_error",
            n_estimators=3,
            neutralization="none",
            neutralization_per_era=True,
        ).fit(X, y_multi)

    with pytest.raises(ValueError, match="time_index"):
        MultiLabelGBMRanker(
            multi_label_mode="joint",
            ranking_objective="squared_error",
            n_estimators=3,
            neutralization="exposure_penalty",
            factor_penalty=1.0,
            neutralization_per_era=True,
        ).fit(X, y_multi)

    with pytest.raises(ValueError, match="factor_penalty"):
        MultiLabelGBMRanker(
            multi_label_mode="joint",
            ranking_objective="squared_error",
            n_estimators=3,
            neutralization="exposure_penalty",
            factor_penalty=True,
        ).fit(X, y_multi)


def test_exposure_penalty_persistence_clone_set_params_and_warm_start():
    X, y, _, _, _ = _synthetic_alpha_data(n_rows=120, seed=17)
    eras = np.repeat(np.arange(4, dtype=np.int64), 30)

    model = GBMRegressor(
        n_estimators=10,
        max_depth=3,
        learning_rate=0.1,
        training_policy="manual",
        neutralization="exposure_penalty",
        factor_penalty=4.0,
        neutralization_per_era=True,
        seed=5,
        deterministic=True,
    )
    cloned = clone(model)
    assert cloned.get_params()["neutralization_per_era"] is True
    assert "neutralization_per_era=True" in repr(cloned)

    model.fit(X, y, time_index=eras)
    preds = model.predict(X)

    # Pickle roundtrip
    unpickled = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(unpickled.predict(X), preds)
    assert unpickled.neutralization_per_era is True

    # Legacy unpickling (missing neutralization_per_era and _fit_neutralization_per_era)
    state = model.__getstate__()
    state.pop("neutralization_per_era", None)
    state.pop("_fit_neutralization_per_era", None)
    legacy = GBMRegressor.__new__(GBMRegressor)
    legacy.__setstate__(state)
    assert legacy.neutralization_per_era is False
    np.testing.assert_allclose(legacy.predict(X), preds)

    # save_model / load_model roundtrip
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.agbm"
        model.save_model(path)
        loaded = GBMRegressor.load_model(path)
        np.testing.assert_allclose(loaded.predict(X), preds)
        assert loaded.neutralization_per_era is True
        assert loaded._fitted_neutralization_per_era() is True

    # set_params validation on mismatch
    m_bad = clone(model)
    m_bad.set_params(neutralization="none", factor_penalty=0.0)
    with pytest.raises(ValueError, match="neutralization_per_era"):
        m_bad._validate_hyperparameters()

    # Warm-start mismatch checks
    with pytest.raises(ValueError, match="neutralization_per_era"):
        GBMRegressor(
            n_estimators=15,
            max_depth=3,
            learning_rate=0.1,
            training_policy="manual",
            neutralization="exposure_penalty",
            factor_penalty=4.0,
            neutralization_per_era=False,
            seed=5,
        ).fit(X, y, init_model=model)

    with pytest.raises(ValueError, match="factor_penalty"):
        GBMRegressor(
            n_estimators=15,
            max_depth=3,
            learning_rate=0.1,
            training_policy="manual",
            neutralization="exposure_penalty",
            factor_penalty=9.0,
            neutralization_per_era=True,
            seed=5,
        ).fit(X, y, init_model=model, time_index=eras)

    # Matching warm-start succeeds without explicit factor_exposures.
    continued = GBMRegressor(
        n_estimators=5,
        max_depth=3,
        learning_rate=0.1,
        training_policy="manual",
        neutralization="exposure_penalty",
        factor_penalty=4.0,
        neutralization_per_era=True,
        seed=5,
    ).fit(X, y, init_model=model, time_index=eras)
    assert np.all(np.isfinite(continued.predict(X)))


def test_exposure_penalty_skips_target_encoded_categorical_columns():
    rng = np.random.default_rng(303)
    n = 480
    f0 = rng.normal(size=n)
    x1 = rng.uniform(-1.0, 1.0, size=n)
    y = (2.0 * f0 + np.sin(3.0 * x1) + rng.normal(scale=0.1, size=n)).astype(np.float32)

    # High-cardinality categorical strongly correlated with f0 / y.
    buckets = np.clip(np.digitize(f0, np.linspace(-2.5, 2.5, 19)), 0, 19)
    cats_correlated = [f"cat_{int(b)}" for b in buckets]
    cats_constant = ["cat_0"] * n

    # Numeric placeholder column 2 is overwritten by target encoding when max_cat_threshold=0.
    X = np.column_stack([f0, x1, np.zeros(n)]).astype(np.float32)

    common = dict(
        n_estimators=30,
        max_depth=3,
        learning_rate=0.05,
        lambda_l2=1.0,
        min_data_in_leaf=5,
        training_policy="manual",
        categorical_feature_indices=[2],
        max_cat_threshold=0,
        # Prevent splits on column 2 so any prediction difference can only come
        # from SpectralExposureNeutralizer reading column 2's encoded bin IDs.
        feature_weights=[1.0, 1.0, 0.0],
        neutralization="exposure_penalty",
        factor_penalty=10.0,
        seed=13,
        deterministic=True,
    )
    m_te = GBMRegressor(**common).fit(X, y, categorical_feature_values_list=[cats_correlated])
    m_const = GBMRegressor(**common).fit(X, y, categorical_feature_values_list=[cats_constant])
    np.testing.assert_array_equal(m_te.predict(X), m_const.predict(X))
    assert m_te.artifact_bytes == m_const.artifact_bytes

    # Confirm numerical factor exposure still shrinks when target-encoded cat is present.
    m_none = GBMRegressor(
        n_estimators=40,
        max_depth=3,
        learning_rate=0.05,
        lambda_l2=1.0,
        min_data_in_leaf=5,
        training_policy="manual",
        categorical_feature_indices=[2],
        max_cat_threshold=0,
        neutralization="none",
        seed=13,
        deterministic=True,
    ).fit(X, y, categorical_feature_values_list=[cats_correlated])
    m_pen = GBMRegressor(
        n_estimators=40,
        max_depth=3,
        learning_rate=0.05,
        lambda_l2=1.0,
        min_data_in_leaf=5,
        training_policy="manual",
        categorical_feature_indices=[2],
        max_cat_threshold=0,
        neutralization="exposure_penalty",
        factor_penalty=20.0,
        seed=13,
        deterministic=True,
    ).fit(X, y, categorical_feature_values_list=[cats_correlated])
    assert _abs_corr(m_pen.predict(X), f0) < _abs_corr(m_none.predict(X), f0)


def test_exposure_penalty_quantile_shrinks_exposure():
    X, y, F, f0, _ = _synthetic_alpha_data(n_rows=600, seed=55)
    corrs = {}
    for penalty in (0.0, 2.0, 20.0):
        model = GBMRegressor(
            objective="quantile",
            quantile_alpha=0.5,
            n_estimators=60,
            max_depth=4,
            learning_rate=0.05,
            lambda_l2=1.0,
            min_data_in_leaf=5,
            training_policy="manual",
            neutralization="exposure_penalty",
            factor_penalty=penalty,
            seed=7,
            deterministic=True,
        )
        model.fit(X, y, factor_exposures=F)
        preds = model.predict(X)
        assert np.all(np.isfinite(preds))
        corrs[penalty] = _abs_corr(preds, f0)
    assert corrs[2.0] < corrs[0.0], corrs
    assert corrs[20.0] < corrs[2.0], corrs


def test_exposure_penalty_with_exact_feature_bundling():
    rng = np.random.default_rng(71)
    n = 400
    f0 = rng.uniform(0.0, 1.0, size=n)
    x1 = rng.uniform(0.0, 1.0, size=n)
    # 6 mutually exclusive one-hot columns (~83% zeros each) so EFB bundles them cleanly.
    width = 6
    sparse = np.zeros((n, width), dtype=np.float32)
    active = np.arange(n) % width
    sparse[np.arange(n), active] = 1.0
    X = np.column_stack([f0, x1, sparse]).astype(np.float32)
    y = (2.0 * f0 + np.sin(3.0 * x1) + 0.1 * (active - 2.5)).astype(np.float32)

    m_none = GBMRegressor(
        n_estimators=30,
        max_depth=3,
        learning_rate=0.05,
        training_policy="manual",
        feature_bundling="exact",
        neutralization="none",
        seed=9,
        deterministic=True,
    ).fit(X, y)
    m_off = GBMRegressor(
        n_estimators=30,
        max_depth=3,
        learning_rate=0.05,
        training_policy="manual",
        feature_bundling="off",
        neutralization="exposure_penalty",
        factor_penalty=15.0,
        seed=9,
        deterministic=True,
    ).fit(X, y)
    m_pen = GBMRegressor(
        n_estimators=30,
        max_depth=3,
        learning_rate=0.05,
        training_policy="manual",
        feature_bundling="exact",
        neutralization="exposure_penalty",
        factor_penalty=15.0,
        seed=9,
        deterministic=True,
    ).fit(X, y)
    assert m_pen.feature_bundling_diagnostics_["active"] is True
    assert m_pen.feature_bundling_diagnostics_["bundle_count"] >= 1
    assert 14 not in _parse_section_kinds(m_pen.artifact_bytes)
    np.testing.assert_allclose(m_pen.predict(X), m_off.predict(X), rtol=1e-5, atol=1e-5)
    assert _abs_corr(m_pen.predict(X), f0) < _abs_corr(m_none.predict(X), f0)


def test_exposure_penalty_weighted_zero_rows_and_nans_feature_only():
    X, y, _, f0, _ = _synthetic_alpha_data(n_rows=400, seed=88)
    rng = np.random.default_rng(89)
    X_nan = X.copy()
    X_nan[rng.random(X_nan.shape) < 0.05] = np.nan
    weights = rng.uniform(0.5, 2.0, size=len(y)).astype(np.float32)
    weights[::10] = 0.0

    m1 = GBMRegressor(
        n_estimators=30,
        max_depth=3,
        learning_rate=0.05,
        training_policy="manual",
        neutralization="exposure_penalty",
        factor_penalty=15.0,
        seed=11,
        deterministic=True,
        n_jobs=1,
    ).fit(X_nan, y, sample_weight=weights)
    m4 = GBMRegressor(
        n_estimators=30,
        max_depth=3,
        learning_rate=0.05,
        training_policy="manual",
        neutralization="exposure_penalty",
        factor_penalty=15.0,
        seed=11,
        deterministic=True,
        n_jobs=4,
    ).fit(X_nan, y, sample_weight=weights)
    assert m1.artifact_bytes == m4.artifact_bytes
    preds = m1.predict(X_nan)
    assert np.all(np.isfinite(preds))

    m_none = GBMRegressor(
        n_estimators=30,
        max_depth=3,
        learning_rate=0.05,
        training_policy="manual",
        neutralization="none",
        seed=11,
        deterministic=True,
    ).fit(X_nan, y, sample_weight=weights)
    pos = weights > 0.0
    assert _abs_corr(preds[pos], f0[pos]) < _abs_corr(m_none.predict(X_nan)[pos], f0[pos])


def test_joint_exposure_penalty_save_load_and_warm_start_per_era_mismatch():
    X, y, _, _, _ = _synthetic_alpha_data(n_rows=120, seed=97)
    y_multi = np.column_stack([y, -0.5 * y]).astype(np.float32)
    eras = np.repeat(np.arange(4, dtype=np.int64), 30)

    model = MultiLabelGBMRanker(
        multi_label_mode="joint",
        ranking_objective="squared_error",
        n_estimators=8,
        max_depth=3,
        learning_rate=0.1,
        neutralization="exposure_penalty",
        factor_penalty=5.0,
        neutralization_per_era=True,
        seed=19,
    ).fit(X, y_multi, time_index=eras)
    preds = model.predict(X)

    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "joint_exposure.alloy")
        model.save_model(path)
        loaded = MultiLabelGBMRanker.load_model(path)
        np.testing.assert_allclose(loaded.predict(X), preds)
        assert loaded._per_label_kwargs["neutralization"] == "exposure_penalty"
        assert loaded._per_label_kwargs["neutralization_per_era"] is True
        assert 14 not in _parse_section_kinds(loaded._joint_artifact_bytes)

        with pytest.raises(ValueError, match="neutralization_per_era"):
            MultiLabelGBMRanker(
                multi_label_mode="joint",
                ranking_objective="squared_error",
                n_estimators=4,
                max_depth=3,
                learning_rate=0.1,
                neutralization="exposure_penalty",
                factor_penalty=5.0,
                neutralization_per_era=False,
                warm_start=True,
                init_model=loaded,
                seed=19,
            ).fit(X, y_multi)

        resumed = MultiLabelGBMRanker(
            multi_label_mode="joint",
            ranking_objective="squared_error",
            n_estimators=4,
            max_depth=3,
            learning_rate=0.1,
            neutralization="exposure_penalty",
            factor_penalty=5.0,
            neutralization_per_era=True,
            warm_start=True,
            init_model=loaded,
            seed=19,
        ).fit(X, y_multi, time_index=eras)
        assert resumed.predict(X).shape == (len(X), 2)
        assert np.all(np.isfinite(resumed.predict(X)))


def _exposure_penalty_record(artifact_bytes: bytes) -> dict | None:
    """Decode the kind-15 ExposurePenaltyMetadata section, if present."""
    _version, section_count, _meta_len = struct.unpack_from("<III", artifact_bytes, 4)
    record = None
    for index in range(section_count):
        kind, sec_offset, sec_len = struct.unpack_from("<IQQ", artifact_bytes, 16 + 20 * index)
        if kind != 15:
            continue
        assert record is None, "at most one ExposurePenaltyMetadata section"
        assert sec_len == 11
        version, flags, penalty, ridge_lambda = struct.unpack_from(
            "<HBff", artifact_bytes, sec_offset
        )
        assert version == 1
        record = {
            "per_era": bool(flags & 0b01),
            "feature_only": bool(flags & 0b10),
            "penalty": penalty,
            "ridge_lambda": ridge_lambda,
        }
    return record


def test_saved_model_records_exposure_penalty_settings_and_round_trips():
    X, y, F, _, _ = _synthetic_alpha_data(n_rows=240, seed=101)
    eras = np.repeat(np.arange(4, dtype=np.int64), 60)

    per_era = GBMRegressor(
        n_estimators=12,
        max_depth=3,
        learning_rate=0.1,
        neutralization="exposure_penalty",
        factor_penalty=7.5,
        neutralization_per_era=True,
        seed=23,
    ).fit(X, y, factor_exposures=F, time_index=eras)
    record = _exposure_penalty_record(per_era.artifact_bytes)
    assert record is not None
    assert record["per_era"] is True
    assert record["feature_only"] is False
    assert record["penalty"] == pytest.approx(7.5)
    kinds = _parse_section_kinds(per_era.artifact_bytes)
    assert 14 not in kinds
    assert kinds.count(15) == 1

    preds = per_era.predict(X)
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "exposure_penalty.agbp")
        per_era.save_model(path)
        loaded = GBMRegressor.load_model(path)
    assert loaded.artifact_bytes == per_era.artifact_bytes
    assert _exposure_penalty_record(loaded.artifact_bytes) == record
    assert loaded.neutralization == "exposure_penalty"
    assert loaded.factor_penalty == pytest.approx(7.5)
    assert loaded.neutralization_per_era is True
    np.testing.assert_array_equal(loaded.predict(X), preds)

    unpickled = pickle.loads(pickle.dumps(per_era))
    assert _exposure_penalty_record(unpickled.artifact_bytes) == record
    np.testing.assert_array_equal(unpickled.predict(X), preds)

    feature_only = GBMRegressor(
        n_estimators=8,
        max_depth=3,
        neutralization="exposure_penalty",
        factor_penalty=2.0,
        seed=23,
    ).fit(X, y)
    feature_record = _exposure_penalty_record(feature_only.artifact_bytes)
    assert feature_record is not None
    assert feature_record["per_era"] is False
    assert feature_record["feature_only"] is True
    assert feature_record["penalty"] == pytest.approx(2.0)

    plain = GBMRegressor(n_estimators=8, max_depth=3, seed=23).fit(X, y)
    assert _exposure_penalty_record(plain.artifact_bytes) is None


def test_multiclass_and_joint_artifacts_record_exposure_penalty_settings():
    X, y, F, _, _ = _synthetic_alpha_data(n_rows=240, seed=103)
    labels = np.digitize(y, np.quantile(y, [0.33, 0.66])).astype(np.int64)
    clf = GBMClassifier(
        n_estimators=6,
        max_depth=3,
        neutralization="exposure_penalty",
        factor_penalty=3.0,
        seed=29,
    ).fit(X, labels, factor_exposures=F)
    clf_record = _exposure_penalty_record(clf.artifact_bytes)
    assert clf_record is not None
    assert clf_record["feature_only"] is False
    assert clf_record["penalty"] == pytest.approx(3.0)

    eras = np.repeat(np.arange(4, dtype=np.int64), 60)
    y_multi = np.column_stack([y, -0.5 * y]).astype(np.float32)
    joint = MultiLabelGBMRanker(
        multi_label_mode="joint",
        ranking_objective="squared_error",
        n_estimators=6,
        max_depth=3,
        neutralization="exposure_penalty",
        factor_penalty=4.0,
        neutralization_per_era=True,
        seed=31,
    ).fit(X, y_multi, time_index=eras)
    joint_record = _exposure_penalty_record(joint._joint_artifact_bytes)
    assert joint_record is not None
    assert joint_record["per_era"] is True
    assert joint_record["feature_only"] is True
    assert joint_record["penalty"] == pytest.approx(4.0)
