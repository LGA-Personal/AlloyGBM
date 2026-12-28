"""Category labels that parse as huge numbers (``"7e46"``, ``"3E44"``) must train.

Python reads ``float("7e46")`` as a finite double, but the categorical
placeholder crosses into Rust as f32, where it overflowed to infinity and the
native side rejected the row ("must not be infinite"). Such labels must behave
exactly like any other label: a model trained on them predicts the same as one
trained on the same labels with a non-numeric prefix (which keeps their sorted
order).
"""

from __future__ import annotations

import numpy as np
import pytest

pd = pytest.importorskip("pandas")

from alloygbm import GBMClassifier, GBMRanker, GBMRegressor  # noqa: E402
from alloygbm._regressor._quantization import _categorical_placeholder  # noqa: E402
from alloygbm.refit import RefitGBMClassifier, RefitGBMRegressor  # noqa: E402

MIXED = ["7e46", "3E44", "1e400", "-9e99", "abc", "12"]
NUMERIC_ONLY = ["7e46", "3E44", "-9e99", "12", "5"]


def _data(labels, n=400, seed=1):
    rng = np.random.default_rng(seed)
    cat = rng.choice(np.array(labels), n)
    effects = dict(zip(labels, np.linspace(-1.0, 2.0, len(labels))))
    num = rng.normal(size=n)
    y = num + np.array([effects[c] for c in cat]) + rng.normal(scale=0.1, size=n)
    return num, cat, y


def _frame(num, cat, prefix=""):
    return pd.DataFrame({"num": num, "cat": pd.Categorical([prefix + c for c in cat])})


def _targets(kind, y):
    if kind == "regression":
        return y
    if kind == "binary":
        return (y > np.median(y)).astype(int)
    return pd.qcut(y, 3, labels=False).astype(int)


CASES = [
    ("regressor", "regression", lambda: GBMRegressor(n_estimators=30, seed=0), "predict"),
    ("regressor_auto_rounds", "regression", lambda: GBMRegressor(seed=0), "predict"),
    ("classifier", "binary", lambda: GBMClassifier(n_estimators=30, seed=0), "predict_proba"),
    ("classifier_native", "binary", lambda: GBMClassifier(n_estimators=30, seed=0, max_cat_threshold=8), "predict_proba"),
    ("multiclass", "multiclass", lambda: GBMClassifier(n_estimators=30, seed=0), "predict_proba"),
    ("ranker", "multiclass", lambda: GBMRanker(n_estimators=30, seed=0), "predict"),
    (
        "refit_regressor",
        "regression",
        lambda: RefitGBMRegressor(base_estimator=GBMRegressor(n_estimators=30, seed=0)),
        "predict",
    ),
    (
        "refit_classifier",
        "binary",
        lambda: RefitGBMClassifier(base_estimator=GBMClassifier(n_estimators=30, seed=0)),
        "predict_proba",
    ),
]


@pytest.mark.parametrize("labels", [MIXED, NUMERIC_ONLY], ids=["mixed", "numeric_only"])
@pytest.mark.parametrize("name,kind,make,method", CASES, ids=[c[0] for c in CASES])
def test_overflowing_labels_match_prefixed_labels(labels, name, kind, make, method):
    num, cat, y = _data(labels)
    target = _targets(kind, y)
    fit_kwargs = {"group": np.repeat(np.arange(len(y) // 20), 20)} if name == "ranker" else {}

    outputs = []
    for prefix in ("", "c_"):
        model = make()
        model.fit(_frame(num, cat, prefix), target, **fit_kwargs)
        outputs.append(np.asarray(getattr(model, method)(_frame(num, cat, prefix))))

    assert np.all(np.isfinite(outputs[0]))
    np.testing.assert_array_equal(outputs[0], outputs[1])


def test_overflowing_label_seen_only_at_predict_time():
    num, cat, y = _data(["abc", "12", "xyz"])
    model = GBMRegressor(n_estimators=20, seed=0).fit(_frame(num, cat), y)
    test = _frame(num[:10], np.array(["7e46", "1e400", "-3E44", "abc", "12"] * 2))
    pred = model.predict(test)
    assert pred.shape == (10,)
    assert np.all(np.isfinite(pred))


def test_overflowing_labels_shap_values():
    num, cat, y = _data(MIXED)
    model = GBMRegressor(n_estimators=20, seed=0).fit(_frame(num, cat), y)
    shap = model.shap_values(_frame(num[:25], cat[:25]))
    assert np.all(np.isfinite(np.asarray(shap)))


@pytest.mark.parametrize(
    "value,expected",
    [
        ("7e46", 0.0),
        ("-3E44", 0.0),
        ("1e400", 0.0),
        ("inf", 0.0),
        ("nan", 0.0),
        (None, 0.0),
        ("abc", 0.0),
        ("12", 12.0),
        ("-1.5", -1.5),
        ("3.0e38", 3.0e38),
    ],
)
def test_categorical_placeholder_stays_in_f32_range(value, expected):
    assert _categorical_placeholder(value) == expected


def test_categorical_placeholder_boundaries():
    from alloygbm._regressor._quantization import _F32_MAX

    assert _categorical_placeholder(10**400) == 0.0  # float() raises OverflowError
    assert _categorical_placeholder(_F32_MAX) == _F32_MAX
    assert _categorical_placeholder(-_F32_MAX) == -_F32_MAX
    assert np.isfinite(np.float32(_categorical_placeholder(_F32_MAX)))


def test_multiclass_native_categorical_overflowing_labels():
    num, cat, y = _data(MIXED)
    target = _targets("multiclass", y)
    outputs = []
    for prefix in ("", "c_"):
        model = GBMClassifier(n_estimators=30, seed=0, max_cat_threshold=8)
        model.fit(_frame(num, cat, prefix), target)
        outputs.append(model.predict_proba(_frame(num, cat, prefix)))
    assert np.all(np.isfinite(outputs[0]))
    np.testing.assert_array_equal(outputs[0], outputs[1])


@pytest.mark.parametrize("max_cat_threshold", [0, 8], ids=["target_encoded", "native"])
def test_eval_set_with_overflowing_labels(max_cat_threshold):
    num, cat, y = _data(MIXED)
    train, val = slice(0, 300), slice(300, None)
    outputs = []
    for prefix in ("", "c_"):
        frame = _frame(num, cat, prefix)
        model = GBMRegressor(n_estimators=30, seed=0, max_cat_threshold=max_cat_threshold)
        model.fit(frame.iloc[train], y[train], eval_set=(frame.iloc[val], y[val]))
        outputs.append(model.predict(frame.iloc[val]))
    assert np.all(np.isfinite(outputs[0]))
    np.testing.assert_array_equal(outputs[0], outputs[1])


def test_native_categorical_unseen_overflowing_label_at_predict_time():
    num, cat, y = _data(["abc", "12", "xyz"])
    model = GBMClassifier(n_estimators=20, seed=0, max_cat_threshold=8).fit(
        _frame(num, cat), (y > np.median(y)).astype(int)
    )
    test = _frame(num[:10], np.array(["7e46", "1e400", "-3E44", "abc", "12"] * 2))
    proba = model.predict_proba(test)
    assert proba.shape == (10, 2)
    assert np.all(np.isfinite(proba))
