"""Synthetic financial alpha + linear risk-factor benchmark for exposure_penalty.

Usage:
    .venv/bin/python benchmarks/exposure_neutralization.py
"""

from __future__ import annotations

import numpy as np

from alloygbm import GBMRegressor


def _abs_corr(a: np.ndarray, b: np.ndarray) -> float:
    return float(abs(np.corrcoef(a, b)[0, 1]))


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sum((y_true - y_true.mean()) ** 2))
    return float(1.0 - np.sum((y_true - y_pred) ** 2) / denom)


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def run_global_benchmark() -> None:
    rng = np.random.default_rng(2026)
    n_train, n_test = 2400, 1200
    n = n_train + n_test

    f0 = rng.normal(size=n)
    f1 = 0.7 * f0 + 0.714 * rng.normal(size=n)  # correlated risk factor
    a0 = rng.uniform(-1.5, 1.5, size=n)
    a1 = rng.normal(size=n)
    noise = rng.normal(scale=0.25, size=n)

    alpha = np.sin(2.5 * a0) + 0.5 * np.tanh(1.5 * a1)
    y = 1.8 * f0 + 0.9 * f1 + alpha + noise
    X = np.column_stack([f0, f1, a0, a1]).astype(np.float32)
    F = np.column_stack([f0, f1]).astype(np.float32)

    X_tr, X_te = X[:n_train], X[n_train:]
    y_tr, y_te = y[:n_train].astype(np.float32), y[n_train:].astype(np.float32)
    F_tr = F[:n_train]
    alpha_te = alpha[n_train:]
    f0_te, f1_te = f0[n_train:], f1[n_train:]

    configs = [
        ("none", dict(neutralization="none", factor_penalty=0.0), False),
        ("per_round_gradient", dict(neutralization="per_round_gradient", factor_penalty=0.0), True),
        ("split_penalty (1.0)", dict(neutralization="split_penalty", factor_penalty=1.0), True),
        ("exposure_penalty (1.0)", dict(neutralization="exposure_penalty", factor_penalty=1.0), True),
        ("exposure_penalty (5.0)", dict(neutralization="exposure_penalty", factor_penalty=5.0), True),
        ("exposure_penalty (20.0)", dict(neutralization="exposure_penalty", factor_penalty=20.0), True),
        ("exposure_penalty feat-only (5.0)", dict(neutralization="exposure_penalty", factor_penalty=5.0), False),
    ]

    print("=== Global Alpha + Correlated Risk-Factor Benchmark ===")
    print(f"{'Mode':<34} {'|corr f0|':>10} {'|corr f1|':>10} {'Alpha R2':>10} {'RMSE(y)':>10}")
    for name, nz_kw, pass_f in configs:
        model = GBMRegressor(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.05,
            lambda_l2=1.0,
            min_data_in_leaf=10,
            training_policy="manual",
            seed=42,
            deterministic=True,
            **nz_kw,
        )
        model.fit(X_tr, y_tr, factor_exposures=F_tr if pass_f else None)
        pred = model.predict(X_te)
        print(
            f"{name:<34} {_abs_corr(pred, f0_te):>10.4f} {_abs_corr(pred, f1_te):>10.4f} "
            f"{_r2(alpha_te, pred - pred.mean()):>10.4f} {_rmse(y_te, pred):>10.4f}"
        )


def run_multi_era_benchmark() -> None:
    rng = np.random.default_rng(2027)
    n_eras_tr, n_eras_te, per_era = 8, 4, 300
    n_eras = n_eras_tr + n_eras_te
    n = n_eras * per_era

    eras = np.repeat(np.arange(n_eras, dtype=np.int64), per_era)
    signs = np.where(eras % 2 == 0, 1.0, -1.0)
    f0 = rng.normal(size=n)
    a0 = rng.uniform(-1.5, 1.5, size=n)
    noise = rng.normal(scale=0.25, size=n)

    alpha = np.sin(2.5 * a0)
    y = 2.0 * signs * f0 + alpha + noise
    X = np.column_stack([f0, a0, signs]).astype(np.float32)
    F = f0.reshape(-1, 1).astype(np.float32)

    tr = eras < n_eras_tr
    te = ~tr

    configs = [
        ("none", dict(neutralization="none", factor_penalty=0.0, neutralization_per_era=False)),
        ("exposure_penalty global (10.0)", dict(neutralization="exposure_penalty", factor_penalty=10.0, neutralization_per_era=False)),
        ("exposure_penalty per_era (10.0)", dict(neutralization="exposure_penalty", factor_penalty=10.0, neutralization_per_era=True)),
        ("exposure_penalty per_era (20.0)", dict(neutralization="exposure_penalty", factor_penalty=20.0, neutralization_per_era=True)),
    ]

    print("\n=== Multi-Era Rotating Risk-Factor Benchmark ===")
    print(f"{'Mode':<34} {'Mean|corr|':>11} {'Alpha R2':>10} {'RMSE(y)':>10}")
    for name, nz_kw in configs:
        model = GBMRegressor(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.05,
            lambda_l2=1.0,
            min_data_in_leaf=10,
            training_policy="manual",
            seed=42,
            deterministic=True,
            **nz_kw,
        )
        fe_arg = F[tr] if nz_kw["neutralization"] != "none" else None
        model.fit(X[tr], y[tr].astype(np.float32), factor_exposures=fe_arg, time_index=eras[tr])
        pred = model.predict(X[te])
        mean_era_corr = float(
            np.mean([_abs_corr(pred[eras[te] == e], f0[te][eras[te] == e]) for e in range(n_eras_tr, n_eras)])
        )
        print(
            f"{name:<34} {mean_era_corr:>11.4f} "
            f"{_r2(alpha[te], pred - pred.mean()):>10.4f} {_rmse(y[te], pred):>10.4f}"
        )


if __name__ == "__main__":
    run_global_benchmark()
    run_multi_era_benchmark()
