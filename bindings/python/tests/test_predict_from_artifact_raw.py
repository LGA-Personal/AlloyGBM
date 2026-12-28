"""predict_from_artifact on raw feature values (fixed in 1.1.0).

Before 1.1.0 the exported artifact had no record of the feature binning, so
``predict_from_artifact`` read raw values as bin indices and returned wrong
predictions (often one constant). The exported bytes now carry a
``FeatureBinning`` section.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from alloygbm import GBMClassifier, GBMRanker, GBMRegressor
from alloygbm import _alloygbm as native


def _regression_data(seed: int = 0, n: int = 400):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    X[rng.random(X.shape) < 0.03] = np.nan
    y = 2.0 * np.nan_to_num(X[:, 0]) + np.sin(np.nan_to_num(X[:, 1]))
    y = y + rng.normal(scale=0.1, size=n)
    return X, y


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"continuous_binning_strategy": "quantile"},
        {"continuous_binning_strategy": "linear"},
        {"continuous_binning_strategy": "linear", "continuous_binning_max_bins": 64},
        {"boosting_mode": "dart"},
        {"leaf_model": "linear"},
        {"tree_growth": "leaf", "max_leaves": 15},
    ],
)
def test_predict_from_artifact_matches_predict_on_raw_values(params):
    X, y = _regression_data()
    model = GBMRegressor(n_estimators=25, **params).fit(X, y)
    expected = model.predict(X[:100])
    actual = np.asarray(GBMRegressor.predict_from_artifact(model.artifact_bytes, X[:100]))
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
    # Not a constant: the pre-1.1.0 bug collapsed predictions to one value.
    assert np.std(actual) > 0.1


def test_predict_from_artifact_accepts_list_rows():
    X, y = _regression_data(seed=1)
    model = GBMRegressor(n_estimators=20).fit(X, y)
    rows = np.nan_to_num(X[:20]).tolist()
    actual = GBMRegressor.predict_from_artifact(model.artifact_bytes, rows)
    np.testing.assert_allclose(actual, model.predict(rows), rtol=1e-6, atol=1e-6)


def test_predict_from_artifact_prebinned_integer_features():
    rng = np.random.default_rng(2)
    X = rng.integers(0, 20, size=(400, 3))
    y = X[:, 0] + rng.normal(size=400)
    model = GBMRegressor(n_estimators=20).fit(X, y)
    assert native.artifact_feature_binning_strategy(model.artifact_bytes) == "prebinned"
    actual = GBMRegressor.predict_from_artifact(model.artifact_bytes, X[:50])
    np.testing.assert_allclose(actual, model.predict(X[:50]), rtol=1e-6, atol=1e-6)


def test_predict_from_artifact_binary_classifier_returns_probability():
    X, y = _regression_data(seed=3)
    model = GBMClassifier(n_estimators=20).fit(X, (y > 0).astype(int))
    actual = GBMClassifier.predict_from_artifact(model.artifact_bytes, X[:50])
    np.testing.assert_allclose(
        actual, model.predict_proba(X[:50])[:, 1], rtol=1e-6, atol=1e-6
    )


def test_predict_from_artifact_ranker():
    X, y = _regression_data(seed=4, n=600)
    group = np.repeat(np.arange(60), 10)
    model = GBMRanker(n_estimators=20).fit(X, (y > 0).astype(int), group=group)
    actual = GBMRanker.predict_from_artifact(model.artifact_bytes, X[:50])
    np.testing.assert_allclose(actual, model.predict(X[:50]), rtol=1e-6, atol=1e-6)


def test_save_artifact_writes_the_exported_bytes(tmp_path):
    X, y = _regression_data(seed=5)
    model = GBMRegressor(n_estimators=10).fit(X, y)
    path = tmp_path / "model.agbm"
    model.save_artifact(str(path))
    saved = path.read_bytes()
    assert saved == model.artifact_bytes
    actual = GBMRegressor.predict_from_artifact(saved, X[:30])
    np.testing.assert_allclose(actual, model.predict(X[:30]), rtol=1e-6, atol=1e-6)


def test_exported_artifact_loads_in_strict_native_predictor():
    X, y = _regression_data(seed=6)
    model = GBMRegressor(n_estimators=10).fit(X, y)
    native.NativePredictorHandle(model.artifact_bytes, strict=True)


def test_predict_from_artifact_rejects_categorical_models():
    rng = np.random.default_rng(7)
    frame = pd.DataFrame(
        {
            "a": rng.normal(size=300),
            "c": pd.Categorical(rng.choice(list("xyz"), size=300)),
        }
    )
    y = frame["a"].to_numpy() + (frame["c"] == "x").to_numpy()
    for params in ({}, {"max_cat_threshold": 8}):
        model = GBMRegressor(n_estimators=10, **params).fit(frame, y)
        with pytest.raises(ValueError, match="categorical features"):
            GBMRegressor.predict_from_artifact(model.artifact_bytes, frame[:5])


def test_predict_from_artifact_rejects_rank_binning():
    X, y = _regression_data(seed=8)
    model = GBMRegressor(n_estimators=10, continuous_binning_strategy="rank").fit(X, y)
    with pytest.raises(ValueError, match="rank"):
        GBMRegressor.predict_from_artifact(model.artifact_bytes, X[:5])


def test_predict_from_artifact_rejects_multiclass():
    X, _ = _regression_data(seed=9)
    labels = np.random.default_rng(9).integers(0, 3, size=len(X))
    model = GBMClassifier(n_estimators=10).fit(X, labels)
    with pytest.raises(ValueError, match="multiclass"):
        GBMClassifier.predict_from_artifact(model.artifact_bytes, X[:5])


def test_predict_from_artifact_warns_on_pre_1_1_artifacts():
    rng = np.random.default_rng(10)
    X = rng.integers(0, 20, size=(300, 3))
    y = X[:, 0] + rng.normal(size=300)
    model = GBMRegressor(n_estimators=10).fit(X, y)
    legacy_bytes = model._artifact_bytes  # internal bytes have no binning record
    assert native.artifact_feature_binning_strategy(legacy_bytes) is None
    with pytest.warns(UserWarning, match="before AlloyGBM 1.1.0"):
        GBMRegressor.predict_from_artifact(legacy_bytes, X[:5])


def test_save_model_and_pickle_are_unchanged():
    import pickle

    X, y = _regression_data(seed=11)
    model = GBMRegressor(n_estimators=10).fit(X, y)
    restored = pickle.loads(pickle.dumps(model))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        np.testing.assert_allclose(restored.predict(X[:20]), model.predict(X[:20]))


def test_predict_from_artifact_linear_binning_with_all_missing_column():
    """An all-NaN column has infinite bounds, which the JSON record can't hold."""
    X, y = _regression_data(seed=12)
    X[:, 2] = np.nan
    model = GBMRegressor(n_estimators=15, continuous_binning_strategy="linear").fit(X, y)
    assert native.artifact_feature_binning_strategy(model.artifact_bytes) == "linear"
    actual = GBMRegressor.predict_from_artifact(model.artifact_bytes, X[:50])
    np.testing.assert_allclose(actual, model.predict(X[:50]), rtol=1e-6, atol=1e-6)


def test_export_rejects_non_finite_binning_bounds():
    X, y = _regression_data(seed=13)
    model = GBMRegressor(n_estimators=5).fit(X, y)
    with pytest.raises(RuntimeError, match="finite"):
        native.artifact_with_feature_binning(
            model._artifact_bytes,
            "linear",
            mins=[0.0, 0.0, float("inf"), 0.0, 0.0],
            maxs=[1.0] * 5,
            max_data_bin=254,
        )


def test_unreadable_binning_section_raises_instead_of_falling_back():
    """A present but unreadable section must not be read as a pre-1.1.0 artifact."""
    X, y = _regression_data(seed=14)
    model = GBMRegressor(n_estimators=5).fit(X, y)
    payload = model.artifact_bytes
    # The feature binning section is appended last; bump its format version
    # to one this reader doesn't know (same length, so offsets stay valid).
    marker = b'"format_version":1,"strategy"'
    position = payload.rindex(marker)
    future = payload[:position] + b'"format_version":9,"strategy"' + payload[position + len(marker):]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="feature binning section"):
            GBMRegressor.predict_from_artifact(future, X[:5])
