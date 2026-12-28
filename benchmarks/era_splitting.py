"""Benchmark Era Splitting & Directional Era Splitting on a 20-era regime-shift panel.

15 training eras, 5 unseen future test eras.
Features:
  - 3 spurious single-era regime features (huge effect in 1 train era each, flipped/zero elsewhere)
  - 5 persistent signal features (consistent moderate effect in all 20 eras)
  - 12 pure Gaussian noise features

Usage:
    .venv/bin/python benchmarks/era_splitting.py
"""

from __future__ import annotations

import time

import numpy as np

from alloygbm import GBMRegressor


def generate_regime_panel(
    seed: int = 42,
    n_train_eras: int = 15,
    n_test_eras: int = 5,
    rows_per_era: int = 400,
):
    rng = np.random.default_rng(seed)
    n_eras = n_train_eras + n_test_eras
    n_rows = n_eras * rows_per_era
    n_features = 20  # 3 spurious + 5 persistent + 12 noise
    X = rng.normal(size=(n_rows, n_features)).astype(np.float32)
    eras = np.repeat(np.arange(n_eras, dtype=np.int64), rows_per_era)
    y = np.zeros(n_rows, dtype=np.float32)

    persistent_weights = np.array([0.65, 0.55, -0.50, 0.45, -0.40], dtype=np.float32)
    for e in range(n_eras):
        sl = slice(e * rows_per_era, (e + 1) * rows_per_era)
        xe = X[sl]
        ye = xe[:, 3:8] @ persistent_weights
        # Spurious features 0, 1, 2 spike hard in single train eras and flip sign otherwise.
        for j, spike_era in enumerate((2, 6, 11)):
            if e == spike_era:
                ye += 4.2 * xe[:, j]
            else:
                ye -= 0.35 * xe[:, j]
        # Nonlinear interaction on persistent features
        ye += 0.30 * np.tanh(xe[:, 3] * xe[:, 4])
        ye += rng.normal(scale=0.6, size=rows_per_era).astype(np.float32)
        y[sl] = ye

    train_mask = eras < n_train_eras
    test_mask = ~train_mask
    return (
        X[train_mask],
        y[train_mask],
        eras[train_mask],
        X[test_mask],
        y[test_mask],
        eras[test_mask],
    )


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, eras: np.ndarray):
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    corrs = []
    for e in np.unique(eras):
        m = eras == e
        if np.std(y_pred[m]) > 1e-12 and np.std(y_true[m]) > 1e-12:
            corrs.append(float(np.corrcoef(y_true[m], y_pred[m])[0, 1]))
        else:
            corrs.append(0.0)
    mean_corr = float(np.mean(corrs))
    std_corr = float(np.std(corrs))
    sharpe = mean_corr / std_corr if std_corr > 1e-12 else float("inf")
    return rmse, mean_corr, sharpe


def main() -> None:
    X_tr, y_tr, era_tr, X_te, y_te, era_te = generate_regime_panel()
    configs = [
        ("none", dict(era_split_mode="none")),
        ("mean", dict(era_split_mode="mean", era_split_buckets=15, era_split_min_eras=3)),
        (
            "boltzmann (beta=-2.0)",
            dict(
                era_split_mode="boltzmann",
                era_split_buckets=15,
                era_split_min_eras=3,
                era_split_beta=-2.0,
            ),
        ),
        (
            "directional",
            dict(era_split_mode="directional", era_split_buckets=15, era_split_min_eras=3),
        ),
        (
            "directional_gain",
            dict(
                era_split_mode="directional_gain",
                era_split_buckets=15,
                era_split_min_eras=3,
                era_split_directional_power=1.0,
            ),
        ),
    ]

    print(
        f"{'mode':<24} {'RMSE':>8} {'MeanCorr':>10} {'CorrSharpe':>12} {'FitTime(s)':>11}"
    )
    print("-" * 70)
    for label, extra in configs:
        model = GBMRegressor(
            n_estimators=60,
            max_depth=4,
            learning_rate=0.08,
            min_data_in_leaf=20,
            lambda_l2=1.0,
            seed=42,
            deterministic=True,
            n_jobs=4,
            **extra,
        )
        t0 = time.perf_counter()
        if extra["era_split_mode"] == "none":
            model.fit(X_tr, y_tr)
        else:
            model.fit(X_tr, y_tr, eras=era_tr)
        elapsed = time.perf_counter() - t0
        preds = model.predict(X_te)
        rmse, mean_corr, sharpe = evaluate(y_te, preds, era_te)
        print(f"{label:<24} {rmse:>8.4f} {mean_corr:>10.4f} {sharpe:>12.2f} {elapsed:>11.3f}")


if __name__ == "__main__":
    main()
