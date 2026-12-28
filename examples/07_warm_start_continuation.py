"""Warm-start: resume training from a saved model.

Two common patterns:

1.  ``warm_start=True`` — fit the same estimator instance again; each
    later ``fit`` adds ``n_estimators`` new rounds to the existing trees.
2.  ``fit(..., init_model=<previous>)`` — start a new estimator from a
    previously fitted model's trees and add ``n_estimators`` rounds.

Both produce a model whose ensemble is the original trees followed by the
new ones.  The example passes an explicit ``n_estimators``: with the
default ``"auto"``, a continued fit always adds a fixed 100 rounds.
``n_estimators_`` counts only the latest fit's rounds, so the total tree
count is read from ``apply(X)``.
"""

from __future__ import annotations

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

from alloygbm import GBMRegressor, rmse


def main() -> None:
    data = fetch_california_housing(as_frame=False)
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=7
    )

    # Phase 1: train exactly 100 rounds.
    model = GBMRegressor(
        learning_rate=0.05,
        n_estimators=100,
        warm_start=True,
        deterministic=True,
        seed=7,
    )
    model.fit(X_train, y_train)
    phase1_rmse = rmse(y_test, model.predict(X_test))
    phase1_trees = model.apply(X_test[:1]).shape[1]

    # Phase 2: with warm_start=True, fitting again adds n_estimators
    # (here 100) new rounds on top of the existing trees.
    model.fit(X_train, y_train)
    phase2_rmse = rmse(y_test, model.predict(X_test))
    phase2_trees = model.apply(X_test[:1]).shape[1]

    # Pattern 2: continue a different estimator from the phase-1 trees.
    base = GBMRegressor(learning_rate=0.05, n_estimators=100, seed=7).fit(
        X_train, y_train
    )
    continued = GBMRegressor(learning_rate=0.05, n_estimators=50, seed=7).fit(
        X_train, y_train, init_model=base
    )
    continued_trees = continued.apply(X_test[:1]).shape[1]

    print(f"phase 1: trees={phase1_trees:>3}, test RMSE={phase1_rmse:.4f}")
    print(f"phase 2: trees={phase2_trees:>3}, test RMSE={phase2_rmse:.4f}")
    print(f"phase 2 added {phase2_trees - phase1_trees} trees to the ensemble.")
    print(
        f"init_model: base 100 trees + 50 new = {continued_trees} trees, "
        f"test RMSE={rmse(y_test, continued.predict(X_test)):.4f}"
    )


if __name__ == "__main__":
    main()
