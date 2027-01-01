"""Tests for benchmark-orthogonal boosting (``benchmark_mode``, ``benchmark_budget``)."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
from sklearn.base import clone

from alloygbm import GBMClassifier, GBMRegressor


def _panel(seed: int = 0, n_eras: int = 20, rows_per_era: int = 60):
    """Target = benchmark-aligned signal + orthogonal signal + noise."""
    rng = np.random.default_rng(seed)
    n = n_eras * rows_per_era
    eras = np.repeat(np.arange(n_eras, dtype=np.int64), rows_per_era)
    X = rng.normal(size=(n, 6))
    aligned = X[:, 0] + 0.5 * X[:, 1]
    orthogonal = np.sin(2.0 * X[:, 2]) + 0.5 * X[:, 3] * X[:, 4]
    y = aligned + orthogonal + 0.5 * rng.normal(size=n)
    benchmark = aligned + 0.3 * rng.normal(size=n)
    return X, y, benchmark, eras, orthogonal


def _era_mean_cov(pred, benchmark, eras, weights=None):
    """Era-mean weighted covariance with the era-standardized benchmark."""
    pred = np.asarray(pred, dtype=np.float64)
    benchmark = np.asarray(benchmark, dtype=np.float64)
    w_all = np.ones_like(pred) if weights is None else np.asarray(weights, float)
    out = []
    for e in np.unique(eras):
        m = eras == e
        w = w_all[m] / w_all[m].sum()
        b = benchmark[m] - np.sum(w * benchmark[m])
        b = b / np.sqrt(np.sum(w * b * b))
        p = pred[m] - np.sum(w * pred[m])
        out.append(np.sum(w * p * b))
    return float(np.mean(out))


def _era_mean_corr(pred, benchmark, eras):
    return float(
        np.mean(
            [np.corrcoef(pred[eras == e], benchmark[eras == e])[0, 1] for e in np.unique(eras)]
        )
    )


def _model(**kwargs):
    base = dict(
        n_estimators=40,
        learning_rate=0.1,
        max_depth=4,
        seed=3,
        deterministic=True,
    )
    base.update(kwargs)
    return GBMRegressor(**base)


def test_default_is_off_and_unchanged() -> None:
    X, y, _, eras, _ = _panel()
    plain = _model().fit(X, y, eras=eras)
    explicit = _model(benchmark_mode="none", benchmark_budget=0.0).fit(X, y, eras=eras)
    assert plain.artifact_bytes == explicit.artifact_bytes
    assert plain.get_params()["benchmark_mode"] == "none"
    assert plain.get_params()["benchmark_budget"] == 0.0


@pytest.mark.parametrize("n_estimators", [1, 5, 40])
def test_zero_budget_makes_every_prefix_orthogonal(n_estimators: int) -> None:
    X, y, benchmark, eras, _ = _panel()
    model = _model(n_estimators=n_estimators, benchmark_mode="leaf")
    model.fit(X, y, eras=eras, benchmark=benchmark)
    pred = model.predict(X)
    scale = np.mean([np.std(pred[eras == e]) for e in np.unique(eras)])
    assert scale > 0
    assert abs(_era_mean_cov(pred, benchmark, eras)) < 1e-3 * scale

    plain = _model(n_estimators=n_estimators).fit(X, y, eras=eras).predict(X)
    assert _era_mean_corr(plain, benchmark, eras) > 0.5


def test_orthogonal_signal_recovery_beats_plain_model() -> None:
    X, y, benchmark, eras, orthogonal = _panel(n_eras=30, rows_per_era=100)
    plain = _model(n_estimators=120, learning_rate=0.05).fit(X, y, eras=eras)
    ortho = _model(n_estimators=120, learning_rate=0.05, benchmark_mode="leaf").fit(
        X, y, eras=eras, benchmark=benchmark
    )
    plain_recovery = _era_mean_corr(plain.predict(X), orthogonal, eras)
    ortho_recovery = _era_mean_corr(ortho.predict(X), orthogonal, eras)
    assert ortho_recovery > plain_recovery + 0.05


def test_multi_column_benchmark_is_orthogonal_to_every_column() -> None:
    X, y, benchmark, eras, _ = _panel()
    second = X[:, 2] + 0.1 * np.random.default_rng(9).normal(size=len(y))
    bench2 = np.column_stack([benchmark, second])
    model = _model(benchmark_mode="leaf").fit(X, y, eras=eras, benchmark=bench2)
    pred = model.predict(X)
    scale = np.mean([np.std(pred[eras == e]) for e in np.unique(eras)])
    for k in range(2):
        assert abs(_era_mean_cov(pred, bench2[:, k], eras)) < 1e-3 * scale


def test_sample_weights_enter_the_covariance() -> None:
    X, y, benchmark, eras, _ = _panel()
    weights = np.random.default_rng(4).uniform(0.2, 3.0, size=len(y))
    model = _model(benchmark_mode="leaf").fit(
        X, y, eras=eras, benchmark=benchmark, sample_weight=weights
    )
    pred = model.predict(X)
    scale = np.std(pred)
    assert abs(_era_mean_cov(pred, benchmark, eras, weights)) < 1e-3 * scale


def test_time_index_is_used_when_eras_are_missing() -> None:
    X, y, benchmark, eras, _ = _panel()
    by_eras = _model(benchmark_mode="leaf").fit(X, y, eras=eras, benchmark=benchmark)
    by_time = _model(benchmark_mode="leaf").fit(X, y, time_index=eras, benchmark=benchmark)
    np.testing.assert_allclose(by_eras.predict(X), by_time.predict(X), rtol=1e-5, atol=1e-6)


def test_without_eras_the_whole_set_is_one_era() -> None:
    X, y, benchmark, _, _ = _panel()
    model = _model(benchmark_mode="leaf").fit(X, y, benchmark=benchmark)
    pred = model.predict(X)
    one_era = np.zeros(len(y), dtype=np.int64)
    assert abs(_era_mean_cov(pred, benchmark, one_era)) < 1e-3 * np.std(pred)


@pytest.mark.parametrize("cap", [0.2, 0.4])
def test_fixed_budget_caps_the_model_correlation(cap: float) -> None:
    X, y, benchmark, eras, _ = _panel()
    model = _model(benchmark_mode="leaf", benchmark_budget=cap).fit(
        X, y, eras=eras, benchmark=benchmark
    )
    corr = _era_mean_corr(model.predict(X), benchmark, eras)
    assert corr <= cap + 0.05
    assert corr >= cap - 0.1  # the target signal pulls it up to the cap


def test_linear_schedule_list_and_callable_agree() -> None:
    X, y, benchmark, eras, _ = _panel()
    n = 20
    schedule = [0.5 * i / (n - 1) for i in range(n)]
    kw = dict(n_estimators=n, benchmark_mode="leaf")
    as_tuple = _model(benchmark_budget=(0.0, 0.5), **kw).fit(
        X, y, eras=eras, benchmark=benchmark
    )
    as_list = _model(benchmark_budget=schedule, **kw).fit(X, y, eras=eras, benchmark=benchmark)
    as_callable = _model(
        benchmark_budget=lambda i, total: 0.5 * i / (total - 1), **kw
    ).fit(X, y, eras=eras, benchmark=benchmark)
    np.testing.assert_allclose(as_tuple.predict(X), as_list.predict(X), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(
        as_tuple.predict(X), as_callable.predict(X), rtol=1e-6, atol=1e-7
    )


def test_schedule_loosening_raises_correlation_and_tightening_pulls_it_back() -> None:
    X, y, benchmark, eras, _ = _panel()
    loose_late = _model(benchmark_mode="leaf", benchmark_budget=(0.0, 0.6)).fit(
        X, y, eras=eras, benchmark=benchmark
    )
    strict_late = _model(benchmark_mode="leaf", benchmark_budget=(0.6, 0.0)).fit(
        X, y, eras=eras, benchmark=benchmark
    )
    loose_corr = _era_mean_corr(loose_late.predict(X), benchmark, eras)
    strict_corr = _era_mean_corr(strict_late.predict(X), benchmark, eras)
    assert loose_corr > 0.4
    # The cap ends at 0, so the last trees pull the model back to orthogonal.
    assert abs(strict_corr) < 0.08


@pytest.mark.parametrize("target", [0.0, 0.3, -0.2])
def test_adaptive_budget_steers_to_the_target(target: float) -> None:
    X, y, benchmark, eras, _ = _panel()
    model = _model(benchmark_mode="leaf", benchmark_budget={"target_corr": target}).fit(
        X, y, eras=eras, benchmark=benchmark
    )
    corr = _era_mean_corr(model.predict(X), benchmark, eras)
    assert abs(corr - target) < 0.06


def test_binary_classifier_margin_is_orthogonal() -> None:
    X, y, benchmark, eras, _ = _panel()
    labels = (y > np.median(y)).astype(int)
    model = GBMClassifier(
        n_estimators=30, learning_rate=0.1, max_depth=4, seed=1, deterministic=True,
        benchmark_mode="leaf",
    ).fit(X, labels, eras=eras, benchmark=benchmark)
    proba = np.clip(model.predict_proba(X)[:, 1], 1e-7, 1 - 1e-7)
    margin = np.log(proba / (1 - proba))
    assert abs(_era_mean_cov(margin, benchmark, eras)) < 2e-3 * np.std(margin)


def test_auto_rounds_holdout_takes_benchmark_rows() -> None:
    X, y, benchmark, eras, _ = _panel(n_eras=40, rows_per_era=60)
    model = GBMRegressor(benchmark_mode="leaf", seed=2, deterministic=True)
    model.fit(X, y, eras=eras, benchmark=benchmark)
    pred = model.predict(X)
    assert abs(_era_mean_cov(pred, benchmark, eras)) < 1e-3 * np.std(pred)


def test_params_roundtrip_clone_and_pickle() -> None:
    X, y, benchmark, eras, _ = _panel()
    model = _model(benchmark_mode="leaf", benchmark_budget={"target_corr": 0.1})
    assert clone(model).get_params()["benchmark_budget"] == {"target_corr": 0.1}
    model.set_params(benchmark_budget=(0.0, 0.2))
    assert model.benchmark_budget == (0.0, 0.2)
    assert "benchmark_mode='leaf'" in repr(model)
    model.fit(X, y, eras=eras, benchmark=benchmark)
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict(X), model.predict(X))
    assert restored.benchmark_mode == "leaf"


@pytest.mark.parametrize(
    "budget",
    [-0.1, float("nan"), (0.1,), (0.1, -1.0), [], [0.1, -0.2], {"target": 0.1},
     {"target_corr": 2.0}, "strict", True],
)
def test_invalid_budgets_are_rejected(budget) -> None:
    X, y, benchmark, eras, _ = _panel()
    # Parameters are validated at fit, following scikit-learn.
    with pytest.raises(ValueError, match="benchmark_budget"):
        _model(benchmark_mode="leaf", benchmark_budget=budget).fit(
            X, y, eras=eras, benchmark=benchmark
        )
    with pytest.raises(ValueError, match="benchmark_budget"):
        _model().set_params(benchmark_budget=budget).fit(X, y)


def test_invalid_mode_is_rejected() -> None:
    X, y, _, _, _ = _panel()
    with pytest.raises(ValueError, match="benchmark_mode"):
        _model(benchmark_mode="orthogonal").fit(X, y)


def test_callable_budget_result_is_checked() -> None:
    X, y, benchmark, eras, _ = _panel()
    model = _model(benchmark_mode="leaf", benchmark_budget=lambda i, n: -1.0)
    with pytest.raises(ValueError, match="benchmark_budget"):
        model.fit(X, y, eras=eras, benchmark=benchmark)


def test_input_errors() -> None:
    X, y, benchmark, eras, _ = _panel()
    with pytest.raises(ValueError, match="benchmark_mode='none'"):
        _model().fit(X, y, benchmark=benchmark)
    with pytest.raises(ValueError, match="requires fit"):
        _model(benchmark_mode="leaf").fit(X, y)
    with pytest.raises(ValueError, match="rows"):
        _model(benchmark_mode="leaf").fit(X, y, benchmark=benchmark[:-1])
    bad = benchmark.copy()
    bad[3] = np.nan
    with pytest.raises(ValueError, match="finite"):
        _model(benchmark_mode="leaf").fit(X, y, benchmark=bad)


@pytest.mark.parametrize(
    "extra, message",
    [
        ({"boosting_mode": "dart"}, "dart"),
        ({"leaf_model": "linear"}, "linear"),
        ({"monotone_constraints": [1, 0, 0, 0, 0, 0]}, "monotone"),
    ],
)
def test_unsupported_combinations_raise(extra, message) -> None:
    X, y, benchmark, eras, _ = _panel()
    with pytest.raises(ValueError, match=message):
        _model(benchmark_mode="leaf", **extra).fit(X, y, eras=eras, benchmark=benchmark)


def test_multiclass_is_rejected() -> None:
    X, y, benchmark, eras, _ = _panel()
    labels = np.digitize(y, np.quantile(y, [0.33, 0.67]))
    with pytest.raises(Exception, match="multiclass"):
        GBMClassifier(n_estimators=5, benchmark_mode="leaf").fit(
            X, labels, eras=eras, benchmark=benchmark
        )


# ── Split search (benchmark_mode="split" / "both") ─────────────────────────


@pytest.mark.parametrize("penalty", [0.0, 3.0])
def test_split_mode_steers_splits_away_from_the_benchmark(penalty: float) -> None:
    X, y, benchmark, eras, _ = _panel(n_eras=30, rows_per_era=100)
    kw = dict(n_estimators=1, max_depth=1, learning_rate=0.5, training_policy="manual")
    plain = _model(**kw).fit(X, y, eras=eras)
    split = _model(benchmark_mode="split", benchmark_split_penalty=penalty, **kw).fit(
        X, y, eras=eras, benchmark=benchmark
    )
    # A one-split tree: the plain model splits on the benchmark's feature, the
    # steered one on a feature the benchmark does not explain.
    assert abs(np.corrcoef(plain.predict(X), X[:, 0])[0, 1]) > 0.5
    assert abs(_era_mean_corr(split.predict(X), benchmark, eras)) < 0.05


def test_split_steering_matches_a_neutralized_target_for_squared_error() -> None:
    # For squared error with a zero budget, steering each round's gradient is
    # the in-loop form of fitting the per-era neutralized target.
    X, y, benchmark, eras, orthogonal = _panel(n_eras=30, rows_per_era=100)
    kw = dict(n_estimators=120, learning_rate=0.05)
    neutral_y = np.empty_like(y)
    for e in np.unique(eras):
        m = eras == e
        b = benchmark[m] - benchmark[m].mean()
        v = y[m] - y[m].mean()
        neutral_y[m] = v - (b @ v) / (b @ b) * b
    pre = _model(**kw).fit(X, neutral_y, eras=eras)
    split = _model(benchmark_mode="split", **kw).fit(X, y, eras=eras, benchmark=benchmark)
    plain = _model(**kw).fit(X, y, eras=eras)
    split_corr = _era_mean_corr(split.predict(X), benchmark, eras)
    assert abs(split_corr) < 0.15 < _era_mean_corr(plain.predict(X), benchmark, eras)
    np.testing.assert_allclose(
        _era_mean_corr(split.predict(X), orthogonal, eras),
        _era_mean_corr(pre.predict(X), orthogonal, eras),
        atol=0.03,
    )


def test_split_steering_respects_a_positive_cap_softly() -> None:
    X, y, benchmark, eras, _ = _panel()
    model = _model(benchmark_mode="split", benchmark_budget=0.3).fit(
        X, y, eras=eras, benchmark=benchmark
    )
    corr = _era_mean_corr(model.predict(X), benchmark, eras)
    assert 0.15 < corr < 0.45


def test_split_steering_binary_classifier() -> None:
    X, y, benchmark, eras, _ = _panel()
    labels = (y > np.median(y)).astype(int)
    kw = dict(n_estimators=40, learning_rate=0.1, max_depth=4, seed=1, deterministic=True)
    plain = GBMClassifier(**kw).fit(X, labels, eras=eras)
    split = GBMClassifier(benchmark_mode="split", **kw).fit(
        X, labels, eras=eras, benchmark=benchmark
    )

    def margin(model):
        p = np.clip(model.predict_proba(X)[:, 1], 1e-7, 1 - 1e-7)
        return np.log(p / (1 - p))

    assert abs(_era_mean_corr(margin(split), benchmark, eras)) < 0.5 * _era_mean_corr(
        margin(plain), benchmark, eras
    )


def test_both_is_exactly_orthogonal_and_recovers_at_least_as_much() -> None:
    X, y, benchmark, eras, orthogonal = _panel(n_eras=30, rows_per_era=100)
    kw = dict(n_estimators=120, learning_rate=0.05)
    leaf = _model(benchmark_mode="leaf", **kw).fit(X, y, eras=eras, benchmark=benchmark)
    both = _model(benchmark_mode="both", **kw).fit(X, y, eras=eras, benchmark=benchmark)
    pred = both.predict(X)
    assert abs(_era_mean_cov(pred, benchmark, eras)) < 1e-3 * np.std(pred)
    assert _era_mean_corr(pred, orthogonal, eras) > (
        _era_mean_corr(leaf.predict(X), orthogonal, eras) + 0.05
    )


def test_split_penalty_by_depth_tuple_matches_list() -> None:
    X, y, benchmark, eras, _ = _panel()
    kw = dict(max_depth=4, benchmark_mode="split")
    as_tuple = _model(benchmark_split_penalty=(4.0, 1.0), **kw).fit(
        X, y, eras=eras, benchmark=benchmark
    )
    as_list = _model(benchmark_split_penalty=[4.0, 3.0, 2.0, 1.0], **kw).fit(
        X, y, eras=eras, benchmark=benchmark
    )
    assert as_tuple.artifact_bytes == as_list.artifact_bytes
    flat = _model(benchmark_split_penalty=1.0, **kw).fit(X, y, eras=eras, benchmark=benchmark)
    assert flat.artifact_bytes != as_list.artifact_bytes
    off = _model(benchmark_split_penalty=0.0, **kw).fit(X, y, eras=eras, benchmark=benchmark)
    assert off.artifact_bytes != flat.artifact_bytes


@pytest.mark.parametrize("penalty", [-1.0, float("inf"), (1.0,), [], [1.0, -2.0], "high"])
def test_invalid_split_penalties_are_rejected(penalty) -> None:
    X, y, benchmark, eras, _ = _panel()
    with pytest.raises(ValueError, match="benchmark_split_penalty"):
        _model(benchmark_mode="split", benchmark_split_penalty=penalty).fit(
            X, y, eras=eras, benchmark=benchmark
        )


@pytest.mark.parametrize(
    "extra, message",
    [
        ({"era_split_mode": "directional"}, "era_split_mode"),
        ({"neutralization": "split_penalty", "factor_penalty": 1.0}, "split_penalty"),
        ({"quantized_grad": True}, "quantized"),
    ],
)
def test_split_mode_unsupported_combinations_raise(extra, message) -> None:
    X, y, benchmark, eras, _ = _panel()
    fit_kwargs = {"eras": eras, "benchmark": benchmark}
    if "factor_penalty" in extra:
        fit_kwargs["factor_exposures"] = X[:, :2]
    with pytest.raises(ValueError, match=message):
        _model(benchmark_mode="split", benchmark_split_penalty=1.0, **extra).fit(
            X, y, **fit_kwargs
        )


def test_steering_alone_combines_with_era_splitting() -> None:
    X, y, benchmark, eras, _ = _panel()
    model = _model(benchmark_mode="both", era_split_mode="directional").fit(
        X, y, eras=eras, benchmark=benchmark
    )
    pred = model.predict(X)
    assert abs(_era_mean_cov(pred, benchmark, eras)) < 1e-3 * np.std(pred)


def test_step_schedule_ending_at_zero_pulls_the_model_back() -> None:
    X, y, benchmark, eras, _ = _panel()
    model = _model(
        n_estimators=40, benchmark_mode="leaf", benchmark_budget=[0.5] * 20 + [0.0]
    ).fit(X, y, eras=eras, benchmark=benchmark)
    pred = model.predict(X)
    assert abs(_era_mean_cov(pred, benchmark, eras)) < 1e-3 * np.std(pred)


def test_ranker_rejects_benchmark_mode_clearly() -> None:
    from alloygbm import GBMRanker

    X, y, _, _, _ = _panel()
    group = np.repeat(np.arange(len(y) // 20), 20)
    with pytest.raises(ValueError, match="not supported for GBMRanker"):
        GBMRanker(n_estimators=3, benchmark_mode="leaf").fit(X, np.round(y) % 3, group=group)


def test_multiclass_is_rejected_before_training() -> None:
    X, y, benchmark, eras, _ = _panel()
    labels = np.digitize(y, np.quantile(y, [0.33, 0.67]))
    with pytest.raises(ValueError, match="multiclass"):
        GBMClassifier(n_estimators=5, benchmark_mode="leaf").fit(
            X, labels, eras=eras, benchmark=benchmark
        )


def test_short_benchmark_with_auto_rounds_raises_value_error() -> None:
    X, y, benchmark, eras, _ = _panel(n_eras=40, rows_per_era=60)
    with pytest.raises(ValueError, match="rows"):
        GBMRegressor(benchmark_mode="leaf").fit(X, y, eras=eras, benchmark=benchmark[:-5])


def test_schedule_with_auto_rounds_needs_explicit_n_estimators() -> None:
    X, y, benchmark, eras, _ = _panel(n_eras=40, rows_per_era=60)
    with pytest.raises(ValueError, match="explicit integer n_estimators"):
        GBMRegressor(benchmark_mode="leaf", benchmark_budget=(0.0, 0.3)).fit(
            X, y, eras=eras, benchmark=benchmark
        )


@pytest.mark.parametrize("penalty", [2.0, (0.0, 2.0), [0.0, 1.0]])
def test_split_penalty_with_leaf_mode_is_rejected(penalty) -> None:
    X, y, benchmark, eras, _ = _panel()
    with pytest.raises(ValueError, match="only applies"):
        _model(benchmark_mode="leaf", benchmark_split_penalty=penalty).fit(
            X, y, eras=eras, benchmark=benchmark
        )


@pytest.mark.parametrize("penalty", [0.0, 2.0])
def test_split_mode_round_zero_honors_positive_cap(penalty: float) -> None:
    X, y, benchmark, eras, _ = _panel(n_eras=30, rows_per_era=100)
    kw = dict(
        n_estimators=1,
        max_depth=1,
        learning_rate=0.5,
        training_policy="manual",
        benchmark_mode="split",
        benchmark_split_penalty=penalty,
    )
    strict = _model(benchmark_budget=0.0, **kw).fit(X, y, eras=eras, benchmark=benchmark)
    relaxed = _model(benchmark_budget=0.5, **kw).fit(X, y, eras=eras, benchmark=benchmark)
    strict_corr = abs(_era_mean_corr(strict.predict(X), benchmark, eras))
    relaxed_corr = abs(_era_mean_corr(relaxed.predict(X), benchmark, eras))
    assert strict_corr < 0.05
    assert relaxed_corr > strict_corr + 0.2


def test_steering_rejects_quantile_objective() -> None:
    X, y, benchmark, eras, _ = _panel()
    with pytest.raises(ValueError, match="quantile"):
        _model(benchmark_mode="split", objective="quantile").fit(
            X, y, eras=eras, benchmark=benchmark
        )


def test_split_penalty_tuple_follows_the_resolved_depth() -> None:
    X, y, benchmark, eras, _ = _panel()
    # max_depth="auto" resolves to the tree's real depth, so the tuple's last
    # value lands on the deepest level.
    kw = dict(benchmark_mode="split", max_depth="auto")
    probe = _model(**kw)
    depth = probe._resolved_max_depth()
    values = [4.0 + (1.0 - 4.0) * d / (depth - 1) for d in range(depth)]
    as_tuple = _model(benchmark_split_penalty=(4.0, 1.0), **kw).fit(
        X, y, eras=eras, benchmark=benchmark
    )
    as_list = _model(benchmark_split_penalty=values, **kw).fit(
        X, y, eras=eras, benchmark=benchmark
    )
    assert as_tuple.artifact_bytes == as_list.artifact_bytes


def test_split_steering_survives_confident_binary_rows() -> None:
    X, y, benchmark, eras, _ = _panel()
    labels = (y > np.median(y)).astype(int)
    model = GBMClassifier(
        n_estimators=200, learning_rate=0.3, max_depth=6, seed=1, deterministic=True,
        benchmark_mode="both", benchmark_budget=0.2,
    ).fit(X, labels, eras=eras, benchmark=benchmark)
    proba = model.predict_proba(X)[:, 1]
    assert np.all(np.isfinite(proba))
