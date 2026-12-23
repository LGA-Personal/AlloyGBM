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
