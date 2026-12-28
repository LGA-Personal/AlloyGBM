"""Calibrate regression defaults on generated tasks, with held-out families.

``default_quality.py`` measures each library at its own defaults on a fixed
dozen datasets. Choosing new defaults on those same datasets would grade the
change on the data that picked it. This script keeps the two apart:

* **Tune families** are the only tasks a candidate is chosen on.
* **Held-out families** use different generators (different response
  shapes, noise models and feature types) plus scikit-learn's bundled
  ``diabetes``. They are scored once, after the candidate is fixed.

Every family is generated at three sizes and several seeds, so a candidate
has to help across shapes rather than on one dataset. Every arm is fitted the
way a user calls it, ``fit(X, y)`` with automatic rounds (internal holdout,
then refit), and scored by test RMSE on a 25% split. None of these tasks come
from TabArena, OpenML-CC18 or OpenML-CTR23.

    python benchmarks/regression_defaults.py run --suite tune \
        --arms base mdl20=min_data_in_leaf:20 --output tune.json
    python benchmarks/regression_defaults.py report tune.json --baseline base
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

SIZES = (600, 2000, 6000)


# ── Feature helpers ──────────────────────────────────────────────────────


def _noise_features(r, n, k):
    return r.normal(size=(n, k))


def _with_categories(X, columns):
    """Append integer-coded categorical columns (float codes, like ordinal data)."""
    return np.column_stack([X] + [np.asarray(c, dtype=float) for c in columns])


# ── Tune families ────────────────────────────────────────────────────────


def tune_friedman1(r, n):
    from sklearn.datasets import make_friedman1

    noise = r.choice([0.5, 1.0, 3.0])
    X, y = make_friedman1(n, 10 + int(r.integers(0, 10)), noise=noise, random_state=int(r.integers(1 << 30)))
    return X, y


def tune_friedman2(r, n):
    from sklearn.datasets import make_friedman2

    X, y = make_friedman2(n, noise=float(r.choice([10.0, 60.0, 150.0])), random_state=int(r.integers(1 << 30)))
    return np.column_stack([X, _noise_features(r, n, 4)]), y


def tune_linear_sparse(r, n):
    from sklearn.datasets import make_regression

    p = int(r.choice([10, 30, 60]))
    X, y = make_regression(
        n, p, n_informative=max(3, p // 5), noise=float(r.choice([5.0, 20.0, 60.0])),
        random_state=int(r.integers(1 << 30)),
    )
    return X, y


def tune_additive_sines(r, n):
    p = 8
    X = r.uniform(-2, 2, size=(n, p))
    freq = r.uniform(0.5, 3.0, 4)
    y = sum(np.sin(freq[j] * X[:, j]) for j in range(4)) + r.normal(0, r.choice([0.2, 0.5, 1.0]), n)
    return X, y


def tune_zipf_category(r, n):
    levels = int(r.choice([50, 500, 2000]))
    w = 1.0 / np.arange(1, levels + 1) ** 1.1
    cat = r.choice(levels, n, p=w / w.sum())
    effect = r.normal(0, 0.7, levels)
    X = r.normal(size=(n, 6))
    y = X[:, 0] - 0.7 * X[:, 1] * (X[:, 2] > 0) + effect[cat] + r.normal(0, 1.0, n)
    return _with_categories(X, [cat]), y, [6]


def tune_step_function(r, n):
    X = r.uniform(0, 1, size=(n, 8))
    cuts = r.uniform(0.2, 0.8, 4)
    y = (
        2.0 * (X[:, 0] > cuts[0])
        + 1.5 * (X[:, 1] > cuts[1]) * (X[:, 2] > cuts[2])
        - 1.0 * (X[:, 3] > cuts[3])
        + r.normal(0, r.choice([0.3, 0.8]), n)
    )
    return X, y


def tune_small_wide(r, n):
    n = min(n, 800)
    p = int(r.choice([40, 80]))
    X = r.normal(size=(n, p))
    beta = np.zeros(p)
    beta[:6] = r.normal(0, 1, 6)
    y = X @ beta + 0.5 * np.tanh(X[:, 0] * X[:, 1]) + r.normal(0, r.choice([0.5, 2.0]), n)
    return X, y


def tune_heteroscedastic(r, n):
    X = r.normal(size=(n, 6))
    mean = 2 * X[:, 0] + np.abs(X[:, 1]) - X[:, 2] ** 2 / 2
    y = mean + r.normal(0, 1, n) * (0.3 + np.abs(X[:, 3]))
    return X, y


TUNE = {
    "friedman1": tune_friedman1,
    "friedman2": tune_friedman2,
    "linear_sparse": tune_linear_sparse,
    "additive_sines": tune_additive_sines,
    "zipf_category": tune_zipf_category,
    "step_function": tune_step_function,
    "small_wide": tune_small_wide,
    "heteroscedastic": tune_heteroscedastic,
}


# ── Held-out families (never used to choose a candidate) ────────────────


def held_friedman3(r, n):
    from sklearn.datasets import make_friedman3

    X, y = make_friedman3(n, noise=float(r.choice([0.05, 0.2])), random_state=int(r.integers(1 << 30)))
    return np.column_stack([X, _noise_features(r, n, 6)]), y


def held_heavy_tail(r, n):
    X = r.normal(size=(n, 10))
    y = np.exp(0.6 * X[:, 0]) + X[:, 1] * X[:, 2] + r.standard_t(3, n) * 0.7
    return X, y


def held_products(r, n):
    X = r.uniform(-1, 1, size=(n, 9))
    y = 3 * X[:, 0] * X[:, 1] * X[:, 2] + 2 * X[:, 3] * X[:, 4] + X[:, 5] + r.normal(0, 0.3, n)
    return X, y


def held_low_card_interactions(r, n):
    c1 = r.integers(0, 8, n)
    c2 = r.integers(0, 25, n)
    X = r.normal(size=(n, 5))
    slope = r.normal(0, 1, 8)
    y = slope[c1] * X[:, 0] + r.normal(0, 1, 25)[c2] + 0.5 * X[:, 1] + r.normal(0, 0.7, n)
    return _with_categories(X, [c1, c2]), y, [5, 6]


def held_hinges(r, n):
    X = r.normal(size=(n, 8))
    knots = r.normal(0, 0.7, 5)
    y = sum(np.maximum(0, X[:, j] - knots[j]) * (j + 1) / 2 for j in range(5))
    return X, y + r.normal(0, 0.5, n)


def held_weak_signal(r, n):
    X = r.normal(size=(n, 15))
    y = 0.4 * X[:, 0] + 0.3 * np.sin(2 * X[:, 1]) + 0.3 * (X[:, 2] > 0.5) + r.normal(0, 1.5, n)
    return X, y


def held_sparse_binary(r, n):
    p = 50
    X = (r.random((n, p)) < r.uniform(0.02, 0.3, p)).astype(float)
    w = r.normal(0, 1, p) * (r.random(p) < 0.3)
    y = X @ w + 1.5 * X[:, 0] * X[:, 1] + r.normal(0, 0.5, n)
    return X, y


def held_diabetes(r, n):
    from sklearn.datasets import load_diabetes

    X, y = load_diabetes(return_X_y=True)
    return X, y


HELD_OUT = {
    "friedman3": held_friedman3,
    "heavy_tail": held_heavy_tail,
    "products": held_products,
    "low_card_interactions": held_low_card_interactions,
    "hinges": held_hinges,
    "weak_signal": held_weak_signal,
    "sparse_binary": held_sparse_binary,
    "diabetes": held_diabetes,
}


def datasets(suite: str, seeds: list[int]):
    families = TUNE if suite == "tune" else HELD_OUT
    out = []
    for family in families:
        sizes = (442,) if family == "diabetes" else SIZES
        for n in sizes:
            for seed in seeds:
                out.append((suite, family, n, seed))
    return out


def build(suite, family, n, seed):
    families = TUNE if suite == "tune" else HELD_OUT
    r = np.random.default_rng([zlib.crc32(family.encode()), n, seed, 7 if suite == "tune" else 11])
    result = families[family](r, n)
    if len(result) == 3:
        X, y, cats = result
    else:
        (X, y), cats = result, []
    return np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64), cats


# ── Arms ─────────────────────────────────────────────────────────────────


def parse_arm(spec: str) -> tuple[str, str, dict]:
    """``name`` (builtin), or ``name=key:value,key:value`` for an AlloyGBM arm."""
    builtin = {
        "base": ("alloygbm", {}),
        "lightgbm": ("lightgbm", {}),
        "xgboost": ("xgboost", {}),
        "catboost": ("catboost", {}),
    }
    if "=" not in spec:
        library, params = builtin[spec]
        return spec, library, params
    name, rest = spec.split("=", 1)
    params = {}
    for item in filter(None, rest.split(",")):
        key, _, value = item.partition(":")
        try:
            params[key] = json.loads(value)
        except json.JSONDecodeError:
            params[key] = value
    return name, "alloygbm", params


def fit_one(job):
    (suite, family, n, seed), (name, library, params) = job
    import os


    # ``env.NAME:value`` entries set experiment environment variables for
    # this fit only (the native trainer reads them at fit time).
    env = {k[4:]: str(v) for k, v in params.items() if k.startswith("env.")}
    params = {k: v for k, v in params.items() if not k.startswith("env.")}
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        return _fit_one(suite, family, n, seed, name, library, params)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _fit_one(suite, family, n, seed, name, library, params):
    from sklearn.model_selection import train_test_split

    X, y, cats = build(suite, family, n, seed)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed)
    started = time.perf_counter()
    if library == "alloygbm":
        from alloygbm import GBMRegressor

        kwargs = dict(params)
        if cats:
            kwargs.setdefault("categorical_feature_indices", cats)
            fit_kwargs = {
                "categorical_feature_values_list": [[str(int(v)) for v in Xtr[:, c]] for c in cats]
            }
        else:
            fit_kwargs = {}
        model = GBMRegressor(seed=seed, n_jobs=1, **kwargs).fit(Xtr, ytr, **fit_kwargs)
        pred = model.predict(Xte)
    elif library == "lightgbm":
        import lightgbm as lgb

        model = lgb.LGBMRegressor(random_state=seed, n_jobs=1, verbose=-1)
        model.fit(Xtr, ytr, categorical_feature=cats or "auto")
        pred = model.predict(Xte)
    elif library == "xgboost":
        import xgboost as xgb

        model = xgb.XGBRegressor(random_state=seed, n_jobs=1).fit(Xtr, ytr)
        pred = model.predict(Xte)
    else:
        import catboost as cb

        model = cb.CatBoostRegressor(random_seed=seed, thread_count=1, verbose=0, allow_writing_files=False)
        if cats:
            import pandas as pd

            def frame(A):
                df = pd.DataFrame(A)
                for c in cats:
                    df[c] = df[c].astype(int).astype(str)
                return df

            model.fit(frame(Xtr), ytr, cat_features=cats)
            pred = model.predict(frame(Xte))
        else:
            model.fit(Xtr, ytr)
            pred = model.predict(Xte)
    rmse = float(np.sqrt(np.mean((np.asarray(pred, dtype=float) - yte) ** 2)))
    return {
        "suite": suite, "family": family, "n": n, "seed": seed, "arm": name,
        "rmse": rmse, "seconds": time.perf_counter() - started,
    }


def run(args):
    arms = [parse_arm(s) for s in args.arms]
    jobs = [(d, a) for d in datasets(args.suite, args.seeds) for a in arms]
    records = []
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(fit_one, job) for job in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            records.append(f.result())
            if i % 200 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    existing = []
    if args.output.exists() and args.append:
        existing = json.loads(args.output.read_text())["records"]
    args.output.write_text(json.dumps({"records": existing + records}, indent=0))
    print(f"wrote {len(records)} records to {args.output}")


def _wilcoxon(values):
    try:
        from scipy.stats import wilcoxon

        return float(wilcoxon(values).pvalue) if np.any(values) else 1.0
    except Exception:  # noqa: BLE001
        return float("nan")


def report(args):
    import pandas as pd

    records = []
    for path in args.files:
        records += json.loads(Path(path).read_text())["records"]
    df = pd.DataFrame(records).drop_duplicates(["suite", "family", "n", "seed", "arm"], keep="last")
    df["dataset"] = df.family + "@" + df.n.astype(str)
    pivot = df.pivot_table(index=["dataset", "seed"], columns="arm", values="rmse")
    base = pivot[args.baseline]
    rows = []
    for arm in pivot.columns:
        if arm == args.baseline:
            continue
        log_ratio = np.log(pivot[arm] / base)
        per_dataset = log_ratio.groupby(level="dataset").mean()
        rows.append({
            "arm": arm,
            "geomean_ratio": math.exp(per_dataset.mean()),
            "improved": int((per_dataset < 0).sum()),
            "regressed": int((per_dataset > 0).sum()),
            "worst_ratio": math.exp(per_dataset.max()),
            "wilcoxon_p": _wilcoxon(per_dataset.to_numpy()),
        })
    table = pd.DataFrame(rows).sort_values("geomean_ratio")
    print(f"vs {args.baseline} over {pivot.index.get_level_values('dataset').nunique()} datasets")
    print(table.round(4).to_string(index=False))
    if args.by_family:
        fam = df.assign(lr=np.log(df.rmse)).pivot_table(index="family", columns="arm", values="lr")
        print((np.exp(fam.sub(fam[args.baseline], axis=0))).round(3).to_string())


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--suite", choices=["tune", "held_out"], required=True)
    r.add_argument("--arms", nargs="+", required=True)
    r.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--output", type=Path, required=True)
    r.add_argument("--append", action="store_true")
    p = sub.add_parser("report")
    p.add_argument("files", nargs="+")
    p.add_argument("--baseline", default="base")
    p.add_argument("--by-family", action="store_true")
    args = parser.parse_args(argv)
    run(args) if args.cmd == "run" else report(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
