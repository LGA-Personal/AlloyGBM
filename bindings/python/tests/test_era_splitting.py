"""Tests for Era Splitting & Directional Era Splitting (DeLise, arXiv:2309.14496)."""

from __future__ import annotations

import pickle
import tempfile
from pathlib import Path

import numpy as np
import pytest
from sklearn.base import clone

from alloygbm import GBMClassifier, GBMRanker, GBMRegressor, MultiLabelGBMRanker

ACTIVE_MODES = ("mean", "boltzmann", "directional", "directional_gain")


def _make_panel(seed: int = 0, n_eras: int = 8, rows_per_era: int = 24):
    rng = np.random.default_rng(seed)
    n_rows = n_eras * rows_per_era
    eras = np.repeat(np.arange(n_eras, dtype=np.int64), rows_per_era)
    X = rng.normal(size=(n_rows, 5)).astype(np.float32)
    y_reg = (1.5 * X[:, 0] - 0.8 * X[:, 1] + 0.1 * rng.normal(size=n_rows)).astype(
        np.float32
    )
    y_bin = (y_reg > np.median(y_reg)).astype(np.int64)
    y_mc = np.digitize(y_reg, np.quantile(y_reg, [0.33, 0.67])).astype(np.int64)
    # Two query groups per era for ranking.
    group = np.repeat(np.arange(n_eras * 2, dtype=np.int64), rows_per_era // 2)
    y_rank = np.argsort(np.argsort(y_reg)) % 4
    return X, y_reg, y_bin, y_mc, y_rank, eras, group


@pytest.mark.parametrize("mode", ACTIVE_MODES)
def test_regressor_all_active_modes_and_time_index_fallback(mode: str) -> None:
    X, y_reg, _, _, _, eras, _ = _make_panel()
    extra = {"era_split_beta": -2.0} if mode == "boltzmann" else {}

    m_eras = GBMRegressor(
        n_estimators=6,
        max_depth=3,
        learning_rate=0.1,
        seed=7,
        deterministic=True,
        era_split_mode=mode,
        era_split_buckets=6,
        era_split_min_eras=2,
        **extra,
    )
    m_eras.fit(X, y_reg, eras=eras)

    m_time = clone(m_eras)
    m_time.fit(X, y_reg, time_index=eras)

    assert m_eras.artifact_bytes == m_time.artifact_bytes
    preds = m_eras.predict(X)
    assert preds.shape == (len(X),)
    assert np.all(np.isfinite(preds))


@pytest.mark.parametrize("mode", ACTIVE_MODES)
def test_classifier_binary_and_multiclass(mode: str) -> None:
    X, _, y_bin, y_mc, _, eras, _ = _make_panel(seed=1)
    extra = {"era_split_beta": -1.5} if mode == "boltzmann" else {}

    clf_bin = GBMClassifier(
        n_estimators=5,
        max_depth=3,
        learning_rate=0.1,
        seed=3,
        deterministic=True,
        era_split_mode=mode,
        **extra,
    )
    clf_bin.fit(X, y_bin, eras=eras)
    proba_bin = clf_bin.predict_proba(X)
    assert proba_bin.shape == (len(X), 2)
    assert np.allclose(proba_bin.sum(axis=1), 1.0, atol=1e-5)

    clf_mc = GBMClassifier(
        n_estimators=5,
        max_depth=3,
        learning_rate=0.1,
        seed=3,
        deterministic=True,
        era_split_mode=mode,
        **extra,
    )
    clf_mc.fit(X, y_mc, time_index=eras)
    proba_mc = clf_mc.predict_proba(X)
    assert proba_mc.shape == (len(X), 3)
    assert np.allclose(proba_mc.sum(axis=1), 1.0, atol=1e-5)


@pytest.mark.parametrize("mode", ACTIVE_MODES)
def test_ranker_with_shuffled_groups_and_eras(mode: str) -> None:
    X, _, _, _, y_rank, eras, group = _make_panel(seed=2)
    rng = np.random.default_rng(99)
    # Shuffle query-group order while preserving within-group row order,
    # since rank:ndcg breaks tied initial scores by within-group position
    # even when era_split_mode="none".
    grp_order = rng.permutation(np.unique(group))
    perm = np.concatenate([np.where(group == g)[0] for g in grp_order])
    extra = {"era_split_beta": -1.0} if mode == "boltzmann" else {}

    r_sorted = GBMRanker(
        ranking_objective="rank:ndcg",
        n_estimators=5,
        max_depth=3,
        learning_rate=0.1,
        seed=5,
        deterministic=True,
        era_split_mode=mode,
        **extra,
    )
    r_sorted.fit(X, y_rank, group=group, eras=eras)

    r_perm = clone(r_sorted)
    r_perm.fit(X[perm], y_rank[perm], group=group[perm], eras=eras[perm])

    preds_sorted = r_sorted.predict(X)
    preds_perm = r_perm.predict(X)
    assert preds_perm.shape == (len(X),)
    assert np.all(np.isfinite(preds_perm))
    np.testing.assert_allclose(preds_sorted, preds_perm, rtol=1e-5, atol=1e-5)
    assert r_sorted.artifact_bytes == r_perm.artifact_bytes


def test_auto_rounds_holdout_with_eras() -> None:
    from alloygbm._regressor import _auto_rounds

    X, y_reg, _, _, _, eras, _ = _make_panel(seed=4, n_eras=12, rows_per_era=25)
    model = GBMRegressor(
        n_estimators="auto",
        max_depth=3,
        seed=11,
        deterministic=True,
        era_split_mode="directional_gain",
        era_split_buckets=6,
    )
    model.fit(X, y_reg, eras=eras)
    assert model.rounds_completed_ >= 1
    assert np.all(np.isfinite(model.predict(X)))
    assert model.auto_rounds_["mode"] == "holdout"
    assert model.auto_rounds_["holdout_split"] == "latest_periods"
    _, expected_valid = _auto_rounds.time_holdout_split(
        eras, _auto_rounds.AUTO_VALIDATION_FRACTION
    )
    assert model.auto_rounds_["validation_rows"] == len(expected_valid)


def test_determinism_repeats_and_n_jobs() -> None:
    X, y_reg, _, _, _, eras, _ = _make_panel(seed=5, n_eras=10, rows_per_era=40)
    kwargs = dict(
        n_estimators=8,
        max_depth=4,
        learning_rate=0.1,
        seed=17,
        deterministic=True,
        era_split_mode="directional_gain",
        era_split_buckets=8,
        era_split_min_eras=2,
        era_split_directional_power=1.5,
    )
    a = GBMRegressor(n_jobs=1, **kwargs).fit(X, y_reg, eras=eras)
    b = GBMRegressor(n_jobs=1, **kwargs).fit(X, y_reg, eras=eras)
    c = GBMRegressor(n_jobs=4, **kwargs).fit(X, y_reg, eras=eras)
    assert a.artifact_bytes == b.artifact_bytes
    assert a.artifact_bytes == c.artifact_bytes

    # Default era_split_mode="none" matches omitted kwargs byte-identically.
    d_default = GBMRegressor(n_estimators=5, max_depth=3, seed=7).fit(X, y_reg)
    d_none = GBMRegressor(
        n_estimators=5, max_depth=3, seed=7, era_split_mode="none"
    ).fit(X, y_reg)
    assert d_default.artifact_bytes == d_none.artifact_bytes


def test_regime_shift_prefers_persistent_feature_in_python() -> None:
    num_eras = 10
    rows_per_era = 40
    X_rows = []
    y_rows = []
    eras = []
    for era in range(num_eras):
        f0_eff = 50.0 if era == 0 else -2.0
        f1_eff = 2.2
        for r in range(rows_per_era):
            f0 = float(r % 2)
            f1 = float((r // 2) % 2)
            y = (f0_eff if f0 == 1.0 else -f0_eff) + (f1_eff if f1 == 1.0 else -f1_eff)
            X_rows.append([f0, f1])
            y_rows.append(y)
            eras.append(era)
    X = np.asarray(X_rows, dtype=np.float32)
    y = np.asarray(y_rows, dtype=np.float32)
    eras_arr = np.asarray(eras, dtype=np.int64)

    # Probe prediction difference across f0 vs f1 on 1-stump tree (max_depth=1).
    def feature_swing(model: GBMRegressor, col: int) -> float:
        p0 = model.predict(np.array([[0.0, 0.0]], dtype=np.float32))[0]
        probe = np.array([[1.0, 0.0]] if col == 0 else [[0.0, 1.0]], dtype=np.float32)
        return float(abs(model.predict(probe)[0] - p0))

    std = GBMRegressor(
        n_estimators=1,
        max_depth=1,
        learning_rate=1.0,
        seed=0,
        training_policy="manual",
    ).fit(X, y)
    assert feature_swing(std, 0) > 0.0 and feature_swing(std, 1) == 0.0

    for mode, extra in (
        ("directional", {}),
        ("directional_gain", {}),
        ("boltzmann", {"era_split_beta": -2.0}),
    ):
        m = GBMRegressor(
            n_estimators=1,
            max_depth=1,
            learning_rate=1.0,
            seed=0,
            training_policy="manual",
            era_split_mode=mode,
            era_split_buckets=10,
            **extra,
        ).fit(X, y, eras=eras_arr)
        assert feature_swing(m, 1) > 0.0 and feature_swing(m, 0) == 0.0, mode


def test_regime_shift_directional_improves_unseen_eras_auto_policy() -> None:
    """Default auto-policy test: directional beats none on unseen shifted eras."""
    rng = np.random.default_rng(42)
    n_train_eras, n_test_eras, rows_per_era = 15, 5, 200
    n_eras = n_train_eras + n_test_eras
    X = rng.normal(size=(n_eras * rows_per_era, 12)).astype(np.float32)
    eras = np.repeat(np.arange(n_eras, dtype=np.int64), rows_per_era)
    y = np.zeros(len(X), dtype=np.float32)
    w = np.array([0.65, 0.55, -0.50, 0.45], dtype=np.float32)
    for e in range(n_eras):
        sl = slice(e * rows_per_era, (e + 1) * rows_per_era)
        xe = X[sl]
        ye = xe[:, 3:7] @ w
        for j, spike_era in enumerate((2, 6, 11)):
            ye += (4.5 if e == spike_era else -0.35) * xe[:, j]
        ye += rng.normal(scale=0.5, size=rows_per_era).astype(np.float32)
        y[sl] = ye

    tr = eras < n_train_eras
    te = ~tr
    base = GBMRegressor(n_estimators=40, max_depth=4, seed=7, deterministic=True).fit(
        X[tr], y[tr]
    )
    dir_model = GBMRegressor(
        n_estimators=40,
        max_depth=4,
        seed=7,
        deterministic=True,
        era_split_mode="directional",
        era_split_buckets=15,
        era_split_min_eras=3,
    ).fit(X[tr], y[tr], eras=eras[tr])
    rmse_base = float(np.sqrt(np.mean((base.predict(X[te]) - y[te]) ** 2)))
    rmse_dir = float(np.sqrt(np.mean((dir_model.predict(X[te]) - y[te]) ** 2)))
    assert rmse_dir < rmse_base, f"expected directional ({rmse_dir:.4f}) < none ({rmse_base:.4f})"


def test_pickle_legacy_unpickle_save_load_clone_and_set_params() -> None:
    X, y_reg, _, _, _, eras, _ = _make_panel(seed=6)
    model = GBMRegressor(
        n_estimators=5,
        max_depth=3,
        seed=9,
        era_split_mode="boltzmann",
        era_split_buckets=5,
        era_split_min_eras=2,
        era_split_beta=-1.0,
        era_split_directional_power=2.0,
    ).fit(X, y_reg, eras=eras)
    preds = model.predict(X)

    # Pickle round-trip
    restored = pickle.loads(pickle.dumps(model))
    assert np.allclose(restored.predict(X), preds)
    assert restored.era_split_mode == "boltzmann"
    assert restored.era_split_beta == -1.0

    # Legacy unpickling (missing era_split_* attributes)
    state = model.__getstate__()
    for key in (
        "era_split_mode",
        "era_split_buckets",
        "era_split_min_eras",
        "era_split_beta",
        "era_split_directional_power",
    ):
        state.pop(key, None)
    legacy = GBMRegressor.__new__(GBMRegressor)
    legacy.__setstate__(state)
    assert legacy.era_split_mode == "none"
    assert legacy.era_split_buckets == 64
    assert legacy.era_split_min_eras == 2
    assert legacy.era_split_beta == 0.0
    assert legacy.era_split_directional_power == 1.0
    assert np.allclose(legacy.predict(X), preds)

    # save_model / load_model
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.alloy"
        model.save_model(path)
        loaded = GBMRegressor.load_model(path)
        assert np.allclose(loaded.predict(X), preds)

    # clone + set_params invalidation with !=
    cloned = clone(model)
    assert cloned.get_params()["era_split_mode"] == "boltzmann"
    assert "era_split_mode='boltzmann'" in repr(model)
    # Same value does not invalidate fitted state
    model.set_params(era_split_mode="boltzmann", era_split_beta=-1.0)
    assert model._is_fitted
    # Different value invalidates fitted state
    model.set_params(era_split_mode="mean")
    assert not model._is_fitted


def test_validation_errors() -> None:
    X, y_reg, _, y_mc, y_rank, eras, group = _make_panel(seed=7)

    # Missing both eras and time_index
    with pytest.raises(ValueError, match="eras.*time_index"):
        GBMRegressor(n_estimators=2, era_split_mode="mean").fit(X, y_reg)

    # Invalid mode / buckets / min_eras / beta / power / bools
    for bad_kwargs in (
        {"era_split_mode": "invalid"},
        {"era_split_mode": True},
        {"era_split_mode": "mean", "era_split_buckets": 0},
        {"era_split_mode": "mean", "era_split_buckets": 257},
        {"era_split_mode": "mean", "era_split_buckets": True},
        {"era_split_mode": "mean", "era_split_min_eras": 0},
        {"era_split_mode": "mean", "era_split_min_eras": False},
        {"era_split_mode": "boltzmann", "era_split_beta": float("nan")},
        {"era_split_mode": "boltzmann", "era_split_beta": float("inf")},
        {"era_split_mode": "boltzmann", "era_split_beta": True},
        {"era_split_mode": "directional_gain", "era_split_directional_power": 0.0},
        {"era_split_mode": "directional_gain", "era_split_directional_power": -1.0},
        {"era_split_mode": "directional_gain", "era_split_directional_power": float("nan")},
        {"era_split_mode": "directional_gain", "era_split_directional_power": False},
    ):
        with pytest.raises(ValueError):
            GBMRegressor(n_estimators=2, **bad_kwargs).fit(X, y_reg, eras=eras)

    # Invalid eras shapes/dtypes (including mixed bool+int sequences)
    for bad_eras in (
        eras.reshape(-1, 1),
        eras[:-1],
        eras.astype(np.float32),
        np.zeros(len(X), dtype=bool),
        [True] * len(X),
        [1] * (len(X) - 1) + [True],
        tuple([0] * (len(X) - 1) + [False]),
    ):
        with pytest.raises(ValueError):
            GBMRegressor(n_estimators=2, era_split_mode="mean").fit(
                X, y_reg, eras=bad_eras
            )
    with pytest.raises(ValueError, match="boolean"):
        GBMRegressor._validate_eras([1, True], 2)
    with pytest.raises(ValueError, match="boolean"):
        GBMRegressor._validate_eras((0, False, 1), 3)

    # Incompatible modes
    with pytest.raises(ValueError, match="linear"):
        GBMRegressor(n_estimators=2, era_split_mode="mean", leaf_model="linear").fit(
            X, y_reg, eras=eras
        )
    with pytest.raises(ValueError, match="morph"):
        GBMRegressor(n_estimators=2, era_split_mode="mean", training_mode="morph").fit(
            X, y_reg, eras=eras
        )
    with pytest.raises(ValueError, match="quantized"):
        GBMRegressor(n_estimators=2, era_split_mode="mean", quantized_grad=True).fit(
            X, y_reg, eras=eras
        )
    with pytest.raises(ValueError, match="dro"):
        GBMRegressor(
            n_estimators=2,
            era_split_mode="mean",
            leaf_solver="dro",
            dro_radius=0.05,
        ).fit(X, y_reg, eras=eras)
    exposures = np.ones((len(X), 1), dtype=np.float32)
    with pytest.raises(ValueError, match="split_penalty"):
        GBMRegressor(
            n_estimators=2,
            era_split_mode="mean",
            neutralization="split_penalty",
            factor_penalty=0.5,
        ).fit(X, y_reg, eras=eras, factor_exposures=exposures)
    with pytest.raises(ValueError, match="vector_leaves"):
        GBMClassifier(
            n_estimators=2,
            era_split_mode="mean",
            multiclass_strategy="vector_leaves",
        ).fit(X, y_mc, eras=eras)

    # Joint multi-label ranker rejects era_split_mode
    y_multi = np.column_stack([y_rank, y_rank])
    with pytest.raises(NotImplementedError):
        MultiLabelGBMRanker(
            n_estimators=2,
            multi_label_mode="joint",
            era_split_mode="mean",
        ).fit(X, y_multi, group=group)
    # Independent mode supports eras cleanly
    ind = MultiLabelGBMRanker(
        n_estimators=2,
        max_depth=2,
        multi_label_mode="independent",
        era_split_mode="directional",
    ).fit(X, y_multi, group=group, eras=eras)
    assert ind.predict(X).shape == y_multi.shape


def test_tree_growth_leaf_single_bucket_and_dro_zero() -> None:
    X, y_reg, _, _, _, eras, _ = _make_panel(seed=8)

    leaf_model = GBMRegressor(
        n_estimators=5,
        max_depth=3,
        max_leaves=8,
        tree_growth="leaf",
        seed=4,
        deterministic=True,
        era_split_mode="directional_gain",
        era_split_buckets=4,
    ).fit(X, y_reg, eras=eras)
    leaf_preds = leaf_model.predict(X)
    assert leaf_preds.shape == (len(X),)
    assert np.all(np.isfinite(leaf_preds))

    one_bucket = GBMRegressor(
        n_estimators=4,
        max_depth=3,
        seed=4,
        deterministic=True,
        era_split_mode="mean",
        era_split_buckets=1,
        era_split_min_eras=1,
    ).fit(X, y_reg, eras=eras)
    one_preds = one_bucket.predict(X)
    assert one_preds.shape == (len(X),)
    assert np.all(np.isfinite(one_preds))

    dro_zero = GBMRegressor(
        n_estimators=4,
        max_depth=3,
        seed=4,
        deterministic=True,
        era_split_mode="mean",
        leaf_solver="dro",
        dro_radius=0.0,
    ).fit(X, y_reg, eras=eras)
    dro_preds = dro_zero.predict(X)
    assert dro_preds.shape == (len(X),)
    assert np.all(np.isfinite(dro_preds))
