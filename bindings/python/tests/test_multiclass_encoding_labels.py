"""Multiclass one-vs-rest target encoding: label lookup at prediction (1.1.0)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alloygbm import GBMClassifier


def test_default_string_dtype_is_looked_up_by_label():
    """pandas 3 gives text columns the "str" dtype; it must not be cast to float."""
    rng = np.random.default_rng(0)
    n = 600
    labels = np.array(list("abc"))[rng.integers(0, 3, size=n)]
    y = (labels == "a").astype(int) + 2 * (labels == "b")
    frame = pd.DataFrame({"c": pd.Categorical(labels), "x": rng.normal(size=n)})
    model = GBMClassifier(n_estimators=15).fit(frame, y)
    as_text = pd.DataFrame({"c": list("abc"), "x": np.zeros(3)})
    as_category = pd.DataFrame({"c": pd.Categorical(list("abc")), "x": np.zeros(3)})
    np.testing.assert_allclose(model.predict_proba(as_text), model.predict_proba(as_category))
    assert list(model.predict(as_text)) == [1, 2, 0]


def test_float_valued_category_column_matches_integer_labels():
    rng = np.random.default_rng(1)
    n = 600
    cat = rng.choice([3, 7, 11], size=n)
    y = (cat == 7).astype(int) + 2 * (cat == 11)
    frame = pd.DataFrame({"c": pd.Categorical(cat), "x": rng.normal(size=n)})
    model = GBMClassifier(n_estimators=15).fit(frame, y)
    floats = pd.DataFrame({"c": pd.Categorical([3.0, 7.0, 11.0]), "x": np.zeros(3)})
    ints = pd.DataFrame({"c": pd.Categorical([3, 7, 11]), "x": np.zeros(3)})
    np.testing.assert_allclose(model.predict_proba(floats), model.predict_proba(ints))
    assert list(model.predict(floats)) == [0, 1, 2]


def test_gain_importances_fold_target_encoded_columns():
    labels = np.tile(["a", "b", "c"], 100)
    cat_codes = np.tile([0, 1, 2], 100)
    X = pd.DataFrame({"category": pd.Categorical(labels), "constant": np.ones(len(labels))})
    model = GBMClassifier(n_estimators=8).fit(X, cat_codes)
    assert model._ovr_target_encoding_
    assert model.feature_importances_.shape == (model.n_features_in_,)
    np.testing.assert_allclose(model.feature_importances_, [1.0, 0.0])
