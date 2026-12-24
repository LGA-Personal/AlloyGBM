"""Benchmark tail_bin_fraction=0.0 vs 0.2 on tail-signal and bulk-signal workloads.

Includes a bulk-signal Student-t counterexample demonstrating that reserving part
of the 8-bit data-bin budget for the fixed 2% extreme tails can degrade RMSE when
the target depends on the central bulk rather than the tails.

Usage:
    .venv/bin/python benchmarks/tail_bin_fraction.py
"""

from __future__ import annotations

import time

import numpy as np
from sklearn.metrics import average_precision_score

from alloygbm import GBMClassifier, GBMRegressor


def run_binary_tail_benchmark() -> None:
    rng = np.random.default_rng(2026)
    n_train, n_test = 50_000, 20_000
    n_features = 8

    def make_x(n: int) -> np.ndarray:
        cols = [rng.lognormal(mean=0.0, sigma=2.0, size=n) for _ in range(2)]
        cols.extend(rng.normal(size=n) for _ in range(n_features - 2))
        return np.column_stack(cols).astype(np.float32)

    X_train = make_x(n_train)
    X_test = make_x(n_test)

    # True event rate ~1%: positive when heavy-tailed feature 0 exceeds 99.2th percentile
    # or feature 1 exceeds 99.7th percentile (with mild label noise).
    t0 = float(np.quantile(X_train[:, 0], 0.992))
    t1 = float(np.quantile(X_train[:, 1], 0.997))
    t0_mid = float(np.quantile(X_train[:, 0], 0.988))

    def make_y(X: np.ndarray) -> np.ndarray:
        logit = -6.0 + 9.0 * (X[:, 0] >= t0) + 7.0 * (X[:, 1] >= t1) + 2.5 * (X[:, 0] >= t0_mid)
        p = 1.0 / (1.0 + np.exp(-logit))
        return (rng.random(len(X)) < p).astype(np.int32)

    y_train = make_y(X_train)
    y_test = make_y(X_test)
    print(f"=== Imbalanced Tail-Signal Binary (n_train={n_train}, pos_rate={y_train.mean():.4f}) ===")
    for frac in (0.0, 0.2):
        start = time.perf_counter()
        clf = GBMClassifier(
            n_estimators=80,
            learning_rate=0.08,
            max_depth=4,
            min_data_in_leaf=5,
            tail_bin_fraction=frac,
            seed=42,
            deterministic=True,
        ).fit(X_train, y_train)
        elapsed = time.perf_counter() - start
        probs = clf.predict_proba(X_test)[:, 1]
        ap = average_precision_score(y_test, probs)
        print(f"  tail_bin_fraction={frac:.1f}: PR-AUC={ap:.5f}, fit_time={elapsed:.3f}s")


def run_regression_tail_benchmark() -> None:
    rng = np.random.default_rng(1337)
    n_train, n_test = 50_000, 20_000
    n_features = 8

    def make_x(n: int) -> np.ndarray:
        cols = [rng.lognormal(mean=0.0, sigma=2.2, size=n) for _ in range(2)]
        cols.extend(rng.normal(size=n) for _ in range(n_features - 2))
        return np.column_stack(cols).astype(np.float32)

    X_train = make_x(n_train)
    X_test = make_x(n_test)

    q990 = float(np.quantile(X_train[:, 0], 0.990))
    q996 = float(np.quantile(X_train[:, 0], 0.996))
    q999 = float(np.quantile(X_train[:, 0], 0.999))
    q005 = float(np.quantile(X_train[:, 1], 0.005))

    def make_y(X: np.ndarray) -> np.ndarray:
        y = (
            0.5 * X[:, 2]
            + 5.0 * (X[:, 0] >= q990)
            + 12.0 * (X[:, 0] >= q996)
            + 25.0 * (X[:, 0] >= q999)
            - 10.0 * (X[:, 1] <= q005)
            + rng.normal(0.0, 0.3, size=len(X))
        )
        return y.astype(np.float32)

    y_train = make_y(X_train)
    y_test = make_y(X_test)
    tail_mask = (X_test[:, 0] >= q990) | (X_test[:, 1] <= q005)
    print(f"=== Heavy-Tailed Regression (n_train={n_train}, tail_eval_frac={tail_mask.mean():.4f}) ===")
    for frac in (0.0, 0.2):
        start = time.perf_counter()
        reg = GBMRegressor(
            n_estimators=80,
            learning_rate=0.08,
            max_depth=4,
            min_data_in_leaf=5,
            tail_bin_fraction=frac,
            seed=42,
            deterministic=True,
        ).fit(X_train, y_train)
        elapsed = time.perf_counter() - start
        preds = reg.predict(X_test)
        rmse_all = float(np.sqrt(np.mean((preds - y_test) ** 2)))
        rmse_tail = float(np.sqrt(np.mean((preds[tail_mask] - y_test[tail_mask]) ** 2)))
        print(
            f"  tail_bin_fraction={frac:.1f}: RMSE={rmse_all:.5f}, "
            f"tail_RMSE={rmse_tail:.5f}, fit_time={elapsed:.3f}s"
        )


def run_bulk_signal_counterexample() -> None:
    rng = np.random.default_rng(7)
    n_train, n_test = 50_000, 20_000
    n_features = 8

    def make_x(n: int) -> np.ndarray:
        return rng.standard_t(df=3, size=(n, n_features)).astype(np.float32)

    X_train = make_x(n_train)
    X_test = make_x(n_test)

    def make_y(X: np.ndarray) -> np.ndarray:
        y = np.sin(X[:, 0]) + (X[:, 1] * X[:, 2]) / 5.0 + rng.normal(0.0, 0.2, size=len(X))
        return y.astype(np.float32)

    y_train = make_y(X_train)
    y_test = make_y(X_test)
    print(f"=== Bulk-Signal Counterexample (Student-t df=3, n_train={n_train}) ===")
    for frac in (0.0, 0.2):
        start = time.perf_counter()
        reg = GBMRegressor(
            n_estimators=80,
            learning_rate=0.08,
            max_depth=4,
            min_data_in_leaf=5,
            tail_bin_fraction=frac,
            seed=42,
            deterministic=True,
        ).fit(X_train, y_train)
        elapsed = time.perf_counter() - start
        preds = reg.predict(X_test)
        rmse_all = float(np.sqrt(np.mean((preds - y_test) ** 2)))
        print(f"  tail_bin_fraction={frac:.1f}: RMSE={rmse_all:.5f}, fit_time={elapsed:.3f}s")


if __name__ == "__main__":
    run_binary_tail_benchmark()
    run_regression_tail_benchmark()
    run_bulk_signal_counterexample()
