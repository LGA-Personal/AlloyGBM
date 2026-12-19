"""Offline proxy for TabArena's default and tuned arms.

TabArena itself needs its dataset downloads and AutoGluon; this script
reproduces the parts of its protocol that decide how a search space does,
on tasks that need no download:

* each task is split into train / validation / test (60 / 20 / 20);
* every fit early-stops on the validation split with the task metric
  (ROC AUC for binary, log loss for multiclass, RMSE for regression);
* the default arm is one fit with the public defaults;
* a tuned arm fits the default plus ``--configs`` sampled configs and keeps
  the one with the best validation score, then reports its test score;
* LightGBM, XGBoost and CatBoost run with AutoGluon-like defaults
  (learning rate 0.05, early stopping on the same validation split).

The tasks are sklearn's bundled datasets plus synthetic ones built to cover
what the TabArena pool mixes: numeric and categorical columns, binary,
multiclass and regression, 150 to 5,000 rows. Results are a proxy: they show
which space tunes better on this pool, not TabArena Elo.

    python benchmarks/tabarena/space_proxy.py --seeds 0 1 --configs 25 \
        --out /tmp/space_proxy.csv
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
import types
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

HPO_PATH = Path(__file__).parent / "submission" / "alloygbm" / "hpo.py"


def load_spaces():
    """Import ``hpo.py`` without TabArena installed."""
    for name in (
        "tabarena",
        "tabarena.models",
        "tabarena.models.alloygbm",
        "tabarena.models.alloygbm.model",
        "tabarena.utils",
        "tabarena.utils.config_utils",
    ):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["tabarena.models.alloygbm.model"].AlloyGBMModel = object
    sys.modules["tabarena.utils.config_utils"].CustomAGConfigGenerator = (
        lambda **_: None
    )
    spec = importlib.util.spec_from_file_location("alloy_hpo_space", HPO_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ── Tasks ────────────────────────────────────────────────────────────────


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _frame(x, cats=None):
    df = pd.DataFrame(x, columns=[f"x{i}" for i in range(x.shape[1])])
    for name, values in (cats or {}).items():
        df[name] = pd.Categorical([f"L{v}" for v in values])
    return df


def _zipf(r, n, levels, power=1.1):
    w = 1.0 / np.arange(1, levels + 1) ** power
    return r.choice(levels, n, p=w / w.sum())


def task_breast_cancer(seed):
    from sklearn.datasets import load_breast_cancer

    d = load_breast_cancer()
    return _frame(d.data), d.target, "binary"


def task_wine(seed):
    from sklearn.datasets import load_wine

    d = load_wine()
    return _frame(d.data), d.target, "multiclass"


def task_digits(seed):
    from sklearn.datasets import load_digits

    d = load_digits()
    return _frame(d.data.astype(float)), d.target, "multiclass"


def task_diabetes(seed):
    from sklearn.datasets import load_diabetes

    d = load_diabetes()
    return _frame(d.data), d.target, "regression"


def task_cls_informative(seed):
    from sklearn.datasets import make_classification

    x, y = make_classification(
        3000, 20, n_informative=8, n_redundant=4, flip_y=0.05, random_state=100 + seed
    )
    return _frame(x), y, "binary"


def task_cls_small_wide(seed):
    from sklearn.datasets import make_classification

    x, y = make_classification(
        600, 60, n_informative=10, flip_y=0.03, class_sep=0.8, random_state=200 + seed
    )
    return _frame(x), y, "binary"


def task_binary_interactions(seed):
    r = np.random.default_rng(300 + seed)
    n = 3000
    x = r.normal(size=(n, 10))
    f = 1.5 * np.sign(x[:, 0] * x[:, 1]) + np.sin(2 * x[:, 2]) + 0.5 * x[:, 3] ** 2 - 0.5
    y = (r.random(n) < 1 / (1 + np.exp(-f))).astype(int)
    return _frame(x), y, "binary"


def task_binary_zipf_category(seed):
    r = np.random.default_rng(400 + seed)
    n, levels = 4000, 2000
    cat = _zipf(r, n, levels)
    effect = r.normal(0, 0.5, levels)
    x = r.normal(size=(n, 6))
    f = 1.2 * x[:, 0] - 0.8 * x[:, 1] * (x[:, 2] > 0) + effect[cat]
    y = (r.random(n) < 1 / (1 + np.exp(-f))).astype(int)
    return _frame(x, {"c": cat}), y, "binary"


def task_binary_low_card(seed):
    r = np.random.default_rng(500 + seed)
    n = 2500
    c1, c2 = r.integers(0, 12, n), r.integers(0, 40, n)
    e1, e2 = r.normal(0, 1.0, 12), r.normal(0, 0.7, 40)
    x = r.normal(size=(n, 5))
    f = e1[c1] + e2[c2] + 0.8 * x[:, 0] - 0.6 * x[:, 1] * (c1 % 2)
    y = (r.random(n) < 1 / (1 + np.exp(-f))).astype(int)
    return _frame(x, {"c1": c1, "c2": c2}), y, "binary"


def task_multiclass_nominal(seed):
    r = np.random.default_rng(600 + seed)
    n, levels, k = 3000, 40, 5
    cat = r.integers(0, levels, n)
    logits = r.normal(0, 2.0, (levels, k))
    x = r.normal(size=(n, 4))
    p = _softmax(logits[cat] + 0.8 * np.outer(x[:, 0], np.linspace(-1, 1, k)))
    y = (p.cumsum(axis=1) > r.random(n)[:, None]).argmax(axis=1)
    return _frame(x, {"c": cat}), y, "multiclass"


def task_multiclass_numeric(seed):
    from sklearn.datasets import make_classification

    x, y = make_classification(
        3000,
        16,
        n_informative=8,
        n_classes=4,
        n_clusters_per_class=2,
        flip_y=0.05,
        random_state=700 + seed,
    )
    return _frame(x), y, "multiclass"


def task_multiclass_mixed(seed):
    r = np.random.default_rng(800 + seed)
    n, k = 2000, 3
    c1, c2 = r.integers(0, 6, n), _zipf(r, n, 300)
    x = r.normal(size=(n, 6))
    logits = (
        r.normal(0, 1.0, (6, k))[c1]
        + r.normal(0, 0.8, (300, k))[c2]
        + np.outer(np.tanh(x[:, 0] * x[:, 1]), [1.0, 0.0, -1.0])
        + np.outer(x[:, 2], [0.5, -0.5, 0.0])
    )
    y = (_softmax(logits).cumsum(axis=1) > r.random(n)[:, None]).argmax(axis=1)
    return _frame(x, {"c1": c1, "c2": c2}), y, "multiclass"


def task_friedman1(seed):
    from sklearn.datasets import make_friedman1

    x, y = make_friedman1(3000, 10, noise=1.0, random_state=900 + seed)
    return _frame(x), y, "regression"


def task_friedman3(seed):
    from sklearn.datasets import make_friedman3

    x, y = make_friedman3(2000, noise=0.1, random_state=1000 + seed)
    return _frame(x), y, "regression"


def task_regression_zipf_category(seed):
    r = np.random.default_rng(1100 + seed)
    n, levels = 4000, 2000
    cat = _zipf(r, n, levels)
    effect = r.normal(0, 0.5, levels)
    x = r.normal(size=(n, 6))
    y = 1.2 * x[:, 0] - 0.8 * x[:, 1] * (x[:, 2] > 0) + effect[cat] + r.normal(0, 1.0, n)
    return _frame(x, {"c": cat}), y, "regression"


def task_regression_heavy_tail(seed):
    r = np.random.default_rng(1200 + seed)
    n = 2500
    x = r.normal(size=(n, 12))
    c = r.integers(0, 20, n)
    y = (
        np.exp(0.6 * x[:, 0])
        + x[:, 1] * x[:, 2]
        + r.normal(0, 0.8, 20)[c]
        + r.standard_t(3, n) * 0.5
    )
    return _frame(x, {"c": c}), y, "regression"


TASKS = {
    "breast_cancer": task_breast_cancer,
    "cls_informative": task_cls_informative,
    "cls_small_wide": task_cls_small_wide,
    "binary_interactions": task_binary_interactions,
    "binary_zipf_category": task_binary_zipf_category,
    "binary_low_card": task_binary_low_card,
    "wine": task_wine,
    "digits": task_digits,
    "multiclass_nominal": task_multiclass_nominal,
    "multiclass_numeric": task_multiclass_numeric,
    "multiclass_mixed": task_multiclass_mixed,
    "diabetes": task_diabetes,
    "friedman1": task_friedman1,
    "friedman3": task_friedman3,
    "regression_zipf_category": task_regression_zipf_category,
    "regression_heavy_tail": task_regression_heavy_tail,
}


def split(task, seed):
    from sklearn.model_selection import train_test_split

    X, y, kind = TASKS[task](seed)
    strat = y if kind != "regression" else None
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=strat
    )
    strat = y_rest if kind != "regression" else None
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=0.25, random_state=seed, stratify=strat
    )
    return kind, (X_train, y_train), (X_val, y_val), (X_test, y_test)


# ── Metrics (higher is better throughout) ───────────────────────────────


def score(kind, y_true, prediction, n_classes=None):
    from sklearn.metrics import log_loss, mean_squared_error, roc_auc_score

    if kind == "binary":
        return float(roc_auc_score(y_true, prediction))
    if kind == "multiclass":
        return -float(log_loss(y_true, prediction, labels=list(range(n_classes))))
    return -float(np.sqrt(mean_squared_error(y_true, prediction)))


def _auc_callback(y_true, margins):
    from sklearn.metrics import roc_auc_score

    if np.unique(y_true).size < 2:
        return "roc_auc", 0.5, False
    return "roc_auc", 1.0 - float(roc_auc_score(y_true, margins)), False


# ── Fits ─────────────────────────────────────────────────────────────────


def fit_alloy(kind, params, train, val, test, n_classes):
    from alloygbm import GBMClassifier, GBMRegressor

    cls = GBMRegressor if kind == "regression" else GBMClassifier
    model = cls(**params, n_jobs=1)
    model.fit(
        train[0],
        train[1],
        eval_set=val,
        eval_metric=_auc_callback if kind == "binary" else None,
        time_limit=120.0,
    )
    return _scores(kind, model, val, test, n_classes)


def _scores(kind, model, val, test, n_classes):
    out = []
    for X, y in (val, test):
        if kind == "regression":
            pred = np.asarray(model.predict(X))
        else:
            pred = np.asarray(model.predict_proba(X))
            if kind == "binary":
                pred = pred[:, 1]
        out.append(score(kind, y, pred, n_classes))
    return out


def fit_lightgbm(kind, train, val, test, n_classes):
    import lightgbm as lgb

    cls = lgb.LGBMRegressor if kind == "regression" else lgb.LGBMClassifier
    model = cls(n_estimators=10000, learning_rate=0.05, verbose=-1, n_jobs=1)
    metric = {"binary": "auc", "multiclass": "multi_logloss", "regression": "rmse"}[kind]
    model.fit(
        train[0],
        train[1],
        eval_set=[val],
        eval_metric=metric,
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    return _scores(kind, model, val, test, n_classes)


def fit_xgboost(kind, train, val, test, n_classes):
    import xgboost as xgb

    cls = xgb.XGBRegressor if kind == "regression" else xgb.XGBClassifier
    metric = {"binary": "auc", "multiclass": "mlogloss", "regression": "rmse"}[kind]
    model = cls(
        n_estimators=10000,
        learning_rate=0.05,
        max_depth=6,
        tree_method="hist",
        enable_categorical=True,
        early_stopping_rounds=50,
        eval_metric=metric,
        n_jobs=1,
    )
    model.fit(train[0], train[1], eval_set=[val], verbose=False)
    return _scores(kind, model, val, test, n_classes)


def fit_catboost(kind, train, val, test, n_classes):
    from catboost import CatBoostClassifier, CatBoostRegressor

    cats = [c for c in train[0].columns if str(train[0][c].dtype) == "category"]

    def prep(X):
        X = X.copy()
        for c in cats:
            X[c] = X[c].astype(str)
        return X

    metric = {"binary": "AUC", "multiclass": "MultiClass", "regression": "RMSE"}[kind]
    cls = CatBoostRegressor if kind == "regression" else CatBoostClassifier
    model = cls(
        iterations=10000,
        learning_rate=0.05,
        eval_metric=metric,
        od_type="Iter",
        od_wait=50,
        use_best_model=True,
        verbose=False,
        thread_count=1,
        random_seed=0,
    )
    model.fit(prep(train[0]), train[1], cat_features=cats, eval_set=(prep(val[0]), val[1]))
    return _scores(kind, model, (prep(val[0]), val[1]), (prep(test[0]), test[1]), n_classes)


def run_job(job):
    task, seed, arm, index, params = job
    kind, train, val, test = split(task, seed)
    n_classes = len(np.unique(train[1])) if kind != "regression" else None
    started = time.perf_counter()
    try:
        if arm.startswith("alloy"):
            val_score, test_score = fit_alloy(kind, params, train, val, test, n_classes)
        else:
            fit = {"lightgbm": fit_lightgbm, "xgboost": fit_xgboost, "catboost": fit_catboost}[arm]
            val_score, test_score = fit(kind, train, val, test, n_classes)
        error = ""
    except Exception as exc:  # noqa: BLE001  # recorded, never silently dropped
        val_score = test_score = float("nan")
        error = f"{type(exc).__name__}: {exc}"[:200]
    return {
        "task": task,
        "kind": kind,
        "seed": seed,
        "arm": arm,
        "config": index,
        "val": val_score,
        "test": test_score,
        "seconds": time.perf_counter() - started,
        "error": error,
    }


def jobs_for(seeds, n_configs, tasks, legacy=False):
    spaces = load_spaces()
    v1 = spaces.sample_alloy_configs(n_configs)
    v2 = spaces.sample_alloy_auto_configs(n_configs)
    jobs = []
    if legacy:
        # The default and v1 arms as they ran before out-of-fold encoding
        # (in-sample target encoding, mean class index for multiclass).
        old = {"categorical_encoding_folds": 0}
        for task in tasks:
            for seed in seeds:
                jobs.append((task, seed, "alloy_default_legacy", 0, dict(old)))
                for i, params in enumerate(v1, start=1):
                    jobs.append((task, seed, "alloy_v1_legacy", i, {**params, **old}))
        return jobs
    for task in tasks:
        for seed in seeds:
            jobs.append((task, seed, "alloy_default", 0, {}))
            for i, params in enumerate(v1, start=1):
                jobs.append((task, seed, "alloy_v1", i, params))
            for i, params in enumerate(v2, start=1):
                jobs.append((task, seed, "alloy_v2", i, params))
            for arm in ("lightgbm", "xgboost", "catboost"):
                jobs.append((task, seed, arm, 0, {}))
    return jobs


def summarize(df):
    """Default and tuned arms per task/seed, with ranks and normalized error."""
    rows = []
    for (task, seed), g in df.groupby(["task", "seed"]):
        default = g[g.arm == "alloy_default"].iloc[0]
        entries = {"alloy_default": default.test}
        for space in ("alloy_v1", "alloy_v2"):
            pool = pd.concat([g[g.arm == "alloy_default"], g[g.arm == space]])
            pool = pool[np.isfinite(pool.val)]
            entries[f"{space}_tuned"] = pool.loc[pool.val.idxmax()].test
        for arm in ("lightgbm", "xgboost", "catboost"):
            entries[arm] = g[g.arm == arm].iloc[0].test
        kind = g.kind.iloc[0]
        for arm, value in entries.items():
            rows.append({"task": task, "seed": seed, "kind": kind, "arm": arm, "test": value})
    out = pd.DataFrame(rows)
    out["rank"] = out.groupby(["task", "seed"]).test.rank(ascending=False)
    best = out.groupby(["task", "seed"]).test.transform("max")
    worst = out.groupby(["task", "seed"]).test.transform("min")
    out["norm_error"] = (best - out.test) / (best - worst).replace(0, np.nan)
    return out


def elo(summary, k=32.0, rounds=200, anchor="lightgbm"):
    """Bradley-Terry ratings from per-task pairwise results (anchor = 1000)."""
    arms = sorted(summary.arm.unique())
    idx = {a: i for i, a in enumerate(arms)}
    games = []
    for _, g in summary.groupby(["task", "seed"]):
        vals = dict(zip(g.arm, g.test))
        for a in arms:
            for b in arms:
                if a < b:
                    s = 0.5 if vals[a] == vals[b] else float(vals[a] > vals[b])
                    games.append((idx[a], idx[b], s))
    rating = np.zeros(len(arms))
    for _ in range(rounds):
        grad = np.zeros(len(arms))
        for a, b, s in games:
            e = 1.0 / (1.0 + 10 ** ((rating[b] - rating[a]) / 400.0))
            grad[a] += s - e
            grad[b] -= s - e
        rating += k * grad / max(len(games) / len(arms), 1)
    rating += 1000.0 - rating[idx[anchor]]
    return dict(zip(arms, rating.round(0)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--configs", type=int, default=25)
    parser.add_argument("--tasks", nargs="*", default=list(TASKS))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--legacy",
        action="store_true",
        help="only run the default and v1 arms with in-sample target encoding",
    )
    parser.add_argument("--out", type=Path, default=Path("space_proxy.csv"))
    args = parser.parse_args()

    jobs = jobs_for(args.seeds, args.configs, args.tasks, legacy=args.legacy)
    results = []
    started = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run_job, job) for job in jobs]
        for done, future in enumerate(as_completed(futures), start=1):
            results.append(future.result())
            if done % 100 == 0:
                print(f"{done}/{len(jobs)} fits, {time.perf_counter() - started:.0f}s", flush=True)
    df = pd.DataFrame(results)
    df.to_csv(args.out, index=False)
    if args.legacy:
        print(f"wrote {len(df)} legacy fits; analyse them with the main run's CSV")
        return
    errors = df[df.error != ""]
    if len(errors):
        print(f"{len(errors)} failed fits:")
        print(errors.groupby(["arm", "error"]).size().to_string())

    summary = summarize(df)
    summary.to_csv(args.out.with_name(args.out.stem + "_summary.csv"), index=False)
    table = summary.groupby("arm").agg(
        mean_rank=("rank", "mean"), mean_norm_error=("norm_error", "mean")
    )
    table["elo"] = pd.Series(elo(summary))
    print(table.sort_values("mean_rank").round(3).to_string())
    by_kind = summary.pivot_table(index="arm", columns="kind", values="rank", aggfunc="mean")
    print(by_kind.round(2).to_string())
    print(f"total {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
