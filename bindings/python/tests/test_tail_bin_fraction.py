"""Tests for tail-aware 8-bit quantile binning (tail_bin_fraction)."""

from __future__ import annotations

import inspect
import pickle
import tempfile
from pathlib import Path

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.metrics import average_precision_score

from alloygbm import GBMClassifier, GBMRanker, GBMRegressor, MultiLabelGBMRanker
from alloygbm._alloygbm import (
    train_joint_multi_label_ranker,
    train_regression_artifact,
    train_regression_artifact_dense,
    train_regression_artifact_dense_with_summary,
    train_regression_artifact_dense_with_summary_bytes,
    train_regression_artifact_with_summary,
)


def _tail_distributions(seed: int = 42, n: int = 4000) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    normal = rng.normal(size=n).astype(np.float32)
    skewed = rng.lognormal(mean=0.0, sigma=2.0, size=n).astype(np.float32)
    zero_inflated = np.where(
        rng.random(n) < 0.6,
        0.0,
        rng.exponential(scale=10.0, size=n) ** 2,
    ).astype(np.float32)
    heavy_both = (
        np.sign(rng.normal(size=n))
        * (rng.pareto(a=1.5, size=n) + 0.1)
    ).astype(np.float32)
    return {
        "normal": normal,
        "skewed": skewed,
        "zero_inflated": zero_inflated,
        "heavy_both": heavy_both,
    }


def test_default_tail_bin_fraction_is_byte_identical_to_explicit_zero():
    rng = np.random.default_rng(0)
    X = rng.lognormal(mean=0.0, sigma=1.8, size=(600, 4)).astype(np.float32)
    y = (np.log1p(X[:, 0]) + 0.5 * X[:, 1] + rng.normal(0, 0.2, size=600)).astype(
        np.float32
    )

    default_model = GBMRegressor(
        n_estimators=10,
        learning_rate=0.1,
        max_depth=4,
        seed=7,
        deterministic=True,
    ).fit(X, y)
    zero_model = GBMRegressor(
        n_estimators=10,
        learning_rate=0.1,
        max_depth=4,
        seed=7,
        deterministic=True,
        tail_bin_fraction=0.0,
    ).fit(X, y)

    assert default_model.tail_bin_fraction == 0.0
    assert default_model.get_params()["tail_bin_fraction"] == 0.0
    assert "tail_bin_fraction=0.0" in repr(default_model)
    assert "tail_bin_fraction" in inspect.signature(GBMRegressor.__init__).parameters
    assert "tail_bin_fraction" in inspect.signature(GBMClassifier.__init__).parameters
    assert "tail_bin_fraction" in inspect.signature(GBMRanker.__init__).parameters
    assert default_model.artifact_bytes == zero_model.artifact_bytes
    assert default_model._continuous_feature_quantile_cuts == zero_model._continuous_feature_quantile_cuts


def test_native_bridge_signatures_expose_tail_bin_fraction():
    for fn in (
        train_regression_artifact,
        train_regression_artifact_dense,
        train_regression_artifact_with_summary,
        train_regression_artifact_dense_with_summary,
        train_regression_artifact_dense_with_summary_bytes,
        train_joint_multi_label_ranker,
    ):
        param = inspect.signature(fn).parameters["tail_bin_fraction"]
        assert param.default == 0.0


@pytest.mark.parametrize("tail_frac", [0.0, 0.1, 0.2, 0.5])
@pytest.mark.parametrize("dist_name", ["normal", "skewed", "zero_inflated", "heavy_both"])
def test_rust_and_python_mirror_quantile_cuts_match_exactly(tail_frac: float, dist_name: str):
    col = _tail_distributions()[dist_name]
    X = col.reshape(-1, 1)
    y = np.linspace(0.0, 1.0, len(col), dtype=np.float32)

    model = GBMRegressor(
        n_estimators=1,
        learning_rate=0.1,
        max_depth=2,
        continuous_binning_strategy="quantile",
        continuous_binning_max_bins=256,
        tail_bin_fraction=tail_frac,
        seed=1,
    ).fit(X, y)

    rust_cuts = model._continuous_feature_quantile_cuts[0]
    py_dense_cuts = GBMRegressor._derive_dense_feature_quantile_cuts(
        col.tolist(),
        len(col),
        1,
        256,
        tail_bin_fraction=tail_frac,
    )[0]
    py_row_cuts = GBMRegressor._derive_continuous_feature_quantile_cuts(
        X.tolist(),
        256,
        tail_bin_fraction=tail_frac,
    )[0]

    assert len(rust_cuts) <= 254
    assert all(a < b for a, b in zip(rust_cuts, rust_cuts[1:]))
    assert py_dense_cuts == rust_cuts
    assert py_row_cuts == rust_cuts


@pytest.mark.parametrize("bad", [-0.01, 0.51, float("nan"), float("inf"), float("-inf"), True, False])
def test_invalid_tail_bin_fraction_raises_value_error(bad):
    X = np.linspace(0.0, 1.0, 40, dtype=np.float32).reshape(-1, 1)
    y = X[:, 0]
    y_bin = (y > 0.5).astype(np.int32)
    group = np.repeat(np.arange(4), 10).astype(np.int64)

    with pytest.raises(ValueError, match="tail_bin_fraction"):
        GBMRegressor(n_estimators=1, tail_bin_fraction=bad).fit(X, y)

    with pytest.raises(ValueError, match="tail_bin_fraction"):
        GBMClassifier(n_estimators=1, tail_bin_fraction=bad).fit(X, y_bin)

    with pytest.raises(ValueError, match="tail_bin_fraction"):
        GBMRanker(n_estimators=1, tail_bin_fraction=bad).fit(X, y, group=group)

    with pytest.raises(ValueError, match="tail_bin_fraction"):
        MultiLabelGBMRanker(tail_bin_fraction=bad)

    m_ok = MultiLabelGBMRanker()
    with pytest.raises(ValueError, match="tail_bin_fraction"):
        m_ok.set_params(tail_bin_fraction=bad)

    m_reg = GBMRegressor(n_estimators=2, learning_rate=0.1, max_depth=2).fit(X, y)
    m_reg.set_params(tail_bin_fraction=bad)
    with pytest.raises(ValueError, match="tail_bin_fraction"):
        m_reg.fit(X, y)


@pytest.mark.parametrize("bad", [-0.01, 0.51, float("nan"), float("inf"), float("-inf")])
def test_joint_native_bridge_rejects_invalid_tail_bin_fraction(bad: float):
    X = np.linspace(0.0, 1.0, 12, dtype=np.float32)
    y = [float(i % 2) for i in range(12)]
    with pytest.raises(ValueError, match="tail_bin_fraction"):
        train_joint_multi_label_ranker(
            X.tolist(),
            12,
            1,
            [y, y],
            2,
            ["queryrmse", "queryrmse"],
            [0] * 6 + [1] * 6,
            1,
            0.1,
            0,
            2,
            1,
            0.0,
            tail_bin_fraction=bad,
        )


def test_end_to_end_estimators_pickle_save_clone_and_set_params():
    rng = np.random.default_rng(123)
    n = 300
    X = np.column_stack(
        [
            rng.lognormal(0.0, 1.5, size=n),
            rng.normal(size=n),
            np.where(rng.random(n) < 0.5, 0.0, rng.exponential(5.0, size=n)),
        ]
    ).astype(np.float32)
    y_reg = (X[:, 0] > np.quantile(X[:, 0], 0.9)).astype(np.float32) + rng.normal(
        0, 0.1, size=n
    ).astype(np.float32)
    y_bin = (X[:, 0] > np.quantile(X[:, 0], 0.85)).astype(np.int32)
    group = np.repeat(np.arange(30), 10).astype(np.int64)
    y_ml = np.column_stack([y_reg, y_bin.astype(np.float32)])

    with tempfile.TemporaryDirectory() as tmpdir:
        for est, y, fit_kw in (
            (GBMRegressor(n_estimators=6, learning_rate=0.1, max_depth=3, tail_bin_fraction=0.2, seed=5), y_reg, {}),
            (GBMClassifier(n_estimators=6, learning_rate=0.1, max_depth=3, tail_bin_fraction=0.2, seed=5), y_bin, {}),
            (GBMRanker(n_estimators=6, learning_rate=0.1, max_depth=3, tail_bin_fraction=0.2, seed=5), y_reg, {"group": group}),
        ):
            assert "tail_bin_fraction=0.2" in repr(est)
            cloned = clone(est)
            assert cloned.get_params()["tail_bin_fraction"] == 0.2

            est.fit(X, y, **fit_kw)
            preds = np.asarray(est.predict(X))

            unpickled = pickle.loads(pickle.dumps(est))
            assert unpickled.tail_bin_fraction == 0.2
            np.testing.assert_allclose(unpickled.predict(X), preds)

            model_path = Path(tmpdir) / f"{type(est).__name__}.agbp"
            est.save_model(str(model_path))
            loaded = type(est).load_model(str(model_path))
            assert loaded.tail_bin_fraction == 0.2
            np.testing.assert_allclose(loaded.predict(X), preds)

            # Re-setting to an equal value (different object identity) keeps fitted state.
            est.set_params(tail_bin_fraction=float("0.2"))
            assert est._is_fitted

            # Changing tail_bin_fraction invalidates fitted state.
            est.set_params(tail_bin_fraction=0.1)
            assert not est._is_fitted

        # int 0 equal to default float 0.0 keeps fitted state.
        m_zero = GBMRegressor(n_estimators=3, learning_rate=0.1, max_depth=2, seed=5).fit(X, y_reg)
        m_zero.set_params(tail_bin_fraction=0)
        assert m_zero._is_fitted

        # MultiLabelGBMRanker independent + joint (pickle + save_model/load_model)
        for mode in ("independent", "joint"):
            ml = MultiLabelGBMRanker(
                n_estimators=4,
                learning_rate=0.1,
                max_depth=3,
                multi_label_mode=mode,
                ranking_objective="queryrmse",
                tail_bin_fraction=0.2,
                seed=5,
            )
            assert ml.tail_bin_fraction == 0.2
            ml.fit(X, y_ml, group=group)
            preds = np.asarray(ml.predict(X))
            assert preds.shape == y_ml.shape
            ml_unpickled = pickle.loads(pickle.dumps(ml))
            assert ml_unpickled.tail_bin_fraction == 0.2
            np.testing.assert_allclose(ml_unpickled.predict(X), preds)

            ml_path = Path(tmpdir) / f"ml_{mode}.mlrk"
            ml.save_model(str(ml_path))
            ml_loaded = MultiLabelGBMRanker.load_model(str(ml_path))
            assert ml_loaded.tail_bin_fraction == 0.2
            np.testing.assert_allclose(ml_loaded.predict(X), preds)


def test_spike_min_max_and_center_preserve_full_budget_and_mirror():
    min_spike = np.concatenate(
        [np.zeros(49_500, dtype=np.float32), np.arange(1, 501, dtype=np.float32)]
    )
    max_spike = np.concatenate(
        [np.arange(-500, 0, dtype=np.float32), np.zeros(49_500, dtype=np.float32)]
    )
    center_spike = np.concatenate(
        [
            np.arange(-200, 0, dtype=np.float32),
            np.zeros(49_600, dtype=np.float32),
            np.arange(1, 201, dtype=np.float32),
        ]
    )

    for name, col in (
        ("min_spike", min_spike),
        ("max_spike", max_spike),
        ("center_spike", center_spike),
    ):
        X = col.reshape(-1, 1)
        y = np.zeros(len(col), dtype=np.float32)
        model = GBMRegressor(
            n_estimators=1,
            learning_rate=0.1,
            max_depth=2,
            continuous_binning_strategy="quantile",
            continuous_binning_max_bins=256,
            tail_bin_fraction=0.2,
            seed=0,
        ).fit(X, y)
        rust_cuts = model._continuous_feature_quantile_cuts[0]
        py_cuts = GBMRegressor._derive_dense_feature_quantile_cuts(
            col.tolist(), len(col), 1, 256, tail_bin_fraction=0.2
        )[0]
        assert len(rust_cuts) == 254, f"{name}: expected 254 cuts, got {len(rust_cuts)}"
        assert all(a < b for a, b in zip(rust_cuts, rust_cuts[1:]))
        assert py_cuts == rust_cuts


def test_boundary_cases_nan_rows_and_mirror_parity():
    cases = [
        # (name, column, max_bins, tail_bin_fraction)
        (
            "min_bins_max_tail",
            (np.arange(100, dtype=np.float32) ** 2 * 0.1 + 0.125),
            17,
            0.5,
        ),
        (
            "exact_100_rows",
            np.linspace(0.25, 99.25, 100, dtype=np.float32),
            17,
            0.2,
        ),
        (
            "tail_bins_clamp_one",
            np.linspace(0.25, 999.25, 1000, dtype=np.float32),
            256,
            1e-6,
        ),
        (
            "nans_drop_below_100",
            np.concatenate(
                [
                    np.linspace(0.25, 98.25, 99, dtype=np.float32),
                    np.full(21, np.nan, dtype=np.float32),
                ]
            ),
            17,
            0.5,
        ),
    ]
    for name, col, max_bins, tail_frac in cases:
        X = col.reshape(-1, 1)
        y = np.zeros(len(col), dtype=np.float32)
        model = GBMRegressor(
            n_estimators=1,
            learning_rate=0.1,
            max_depth=2,
            continuous_binning_strategy="quantile",
            continuous_binning_max_bins=max_bins,
            tail_bin_fraction=tail_frac,
            seed=0,
        ).fit(X, y)
        rust_cuts = model._continuous_feature_quantile_cuts[0]
        py_cuts = GBMRegressor._derive_dense_feature_quantile_cuts(
            col.tolist(), len(col), 1, max_bins, tail_bin_fraction=tail_frac
        )[0]
        assert len(rust_cuts) <= max_bins - 2, f"{name}: too many cuts"
        assert all(a < b for a, b in zip(rust_cuts, rust_cuts[1:])), f"{name}: unsorted"
        assert py_cuts == rust_cuts, f"{name}: Rust/Python mirror mismatch"


@pytest.mark.parametrize(
    "env_var",
    [
        "ALLOYGBM_EXPERIMENT_EQUAL_FREQUENCY_BINS",
        "ALLOYGBM_EXPERIMENT_GREEDY_LOG_SUM_BINS",
    ],
)
def test_experimental_border_methods_unaffected_by_tail_bin_fraction(monkeypatch, env_var: str):
    monkeypatch.setenv(env_var, "1")
    col = _tail_distributions()["skewed"]
    X = col.reshape(-1, 1)
    y = np.linspace(0.0, 1.0, len(col), dtype=np.float32)

    base = GBMRegressor(
        n_estimators=1,
        learning_rate=0.1,
        max_depth=2,
        continuous_binning_max_bins=256,
        tail_bin_fraction=0.0,
        seed=0,
    ).fit(X, y)
    tail = GBMRegressor(
        n_estimators=1,
        learning_rate=0.1,
        max_depth=2,
        continuous_binning_max_bins=256,
        tail_bin_fraction=0.2,
        seed=0,
    ).fit(X, y)

    assert tail._continuous_feature_quantile_cuts == base._continuous_feature_quantile_cuts
    py_base = GBMRegressor._derive_dense_feature_quantile_cuts(
        col.tolist(), len(col), 1, 256, tail_bin_fraction=0.0
    )
    py_tail = GBMRegressor._derive_dense_feature_quantile_cuts(
        col.tolist(), len(col), 1, 256, tail_bin_fraction=0.2
    )
    assert py_tail == py_base


@pytest.mark.parametrize("estimator_cls", [GBMRegressor, GBMClassifier, GBMRanker])
def test_legacy_unpickling_defaults_tail_bin_fraction_to_zero(estimator_cls):
    est = estimator_cls(tail_bin_fraction=0.2)
    state = est.__getstate__()
    state.pop("tail_bin_fraction", None)
    restored = estimator_cls.__new__(estimator_cls)
    restored.__setstate__(state)
    assert restored.tail_bin_fraction == 0.0


def test_tail_bin_fraction_deterministic_across_n_jobs():
    rng = np.random.default_rng(77)
    n = 1500
    X = np.column_stack(
        [
            rng.lognormal(0.0, 2.0, size=n),
            rng.normal(size=n),
            np.sign(rng.normal(size=n)) * (rng.pareto(1.8, size=n) + 0.1),
        ]
    ).astype(np.float32)
    y = (np.log1p(X[:, 0]) + 0.3 * X[:, 1] + rng.normal(0, 0.2, size=n)).astype(
        np.float32
    )

    m1 = GBMRegressor(
        n_estimators=12,
        learning_rate=0.1,
        max_depth=4,
        tail_bin_fraction=0.2,
        seed=99,
        deterministic=True,
        n_jobs=1,
    ).fit(X, y)
    m4 = GBMRegressor(
        n_estimators=12,
        learning_rate=0.1,
        max_depth=4,
        tail_bin_fraction=0.2,
        seed=99,
        deterministic=True,
        n_jobs=4,
    ).fit(X, y)

    assert m1.artifact_bytes == m4.artifact_bytes


def test_tail_bin_fraction_improves_top_tail_signal():
    # A feature with 20,000 rows where the true signal is concentrated strictly
    # inside the top 1% tail (above the 99th percentile). Standard 255-bin
    # greedy quantile cuts give only ~2-3 bins to the top 1%, blurring the step;
    # tail_bin_fraction=0.2 allocates ~25 bins to the top 2%.
    rng = np.random.default_rng(2026)
    n_train, n_test = 20_000, 10_000

    def sample(n: int):
        x = rng.lognormal(mean=0.0, sigma=2.0, size=(n, 1)).astype(np.float32)
        return x

    X_train = sample(n_train)
    X_test = sample(n_test)

    # Sharp threshold at the 99.5th percentile and a second jump at 99.8th.
    q_995 = float(np.quantile(X_train[:, 0], 0.995))
    q_998 = float(np.quantile(X_train[:, 0], 0.998))
    y_train_reg = (
        10.0 * (X_train[:, 0] >= q_995) + 20.0 * (X_train[:, 0] >= q_998)
    ).astype(np.float32)
    y_test_reg = (
        10.0 * (X_test[:, 0] >= q_995) + 20.0 * (X_test[:, 0] >= q_998)
    ).astype(np.float32)

    y_train_bin = (X_train[:, 0] >= q_995).astype(np.int32)
    y_test_bin = (X_test[:, 0] >= q_995).astype(np.int32)

    reg_base = GBMRegressor(
        n_estimators=40,
        learning_rate=0.1,
        max_depth=3,
        min_data_in_leaf=5,
        tail_bin_fraction=0.0,
        seed=0,
    ).fit(X_train, y_train_reg)
    reg_tail = GBMRegressor(
        n_estimators=40,
        learning_rate=0.1,
        max_depth=3,
        min_data_in_leaf=5,
        tail_bin_fraction=0.2,
        seed=0,
    ).fit(X_train, y_train_reg)

    rmse_base = float(np.sqrt(np.mean((reg_base.predict(X_test) - y_test_reg) ** 2)))
    rmse_tail = float(np.sqrt(np.mean((reg_tail.predict(X_test) - y_test_reg) ** 2)))
    assert rmse_tail < rmse_base, f"expected tail RMSE {rmse_tail} < base RMSE {rmse_base}"

    clf_base = GBMClassifier(
        n_estimators=40,
        learning_rate=0.1,
        max_depth=3,
        min_data_in_leaf=5,
        tail_bin_fraction=0.0,
        seed=0,
    ).fit(X_train, y_train_bin)
    clf_tail = GBMClassifier(
        n_estimators=40,
        learning_rate=0.1,
        max_depth=3,
        min_data_in_leaf=5,
        tail_bin_fraction=0.2,
        seed=0,
    ).fit(X_train, y_train_bin)

    ap_base = float(average_precision_score(y_test_bin, clf_base.predict_proba(X_test)[:, 1]))
    ap_tail = float(average_precision_score(y_test_bin, clf_tail.predict_proba(X_test)[:, 1]))
    assert ap_tail > ap_base, f"expected tail PR-AUC {ap_tail} > base PR-AUC {ap_base}"
