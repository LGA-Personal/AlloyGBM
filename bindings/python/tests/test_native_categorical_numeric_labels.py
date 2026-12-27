"""Native categorical splits with numeric labels (fixed in 1.1.0).

Prediction used to read numeric input as the category's position in sorted
label order even when the labels were numbers. A numpy value 7.0 therefore
meant "the 7th label", and DataFrame float columns and float list values
("7.0") never matched the label "7". Numeric values are now looked up by
value when the training labels are numbers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alloygbm import GBMRegressor

EFFECTS = {3: 0.0, 7: 5.0, 11: -5.0, 40: 10.0}


@pytest.fixture(scope="module")
def numeric_label_model():
    rng = np.random.default_rng(0)
    n = 2000
    cat = rng.choice(list(EFFECTS), size=n).astype(float)
    y = np.array([EFFECTS[int(c)] for c in cat]) + rng.normal(scale=0.1, size=n)
    X = np.c_[rng.normal(size=n), cat]
    model = GBMRegressor(
        n_estimators=40, max_cat_threshold=8, categorical_feature_indices=[1]
    ).fit(X, y, categorical_feature_values_list=[[str(int(c)) for c in cat]])
    assert model._native_cat_mappings_ is not None
    return model


def _expected():
    return np.array([EFFECTS[k] for k in (3, 7, 11, 40)])


def _rows():
    return np.c_[np.zeros(4), [3.0, 7.0, 11.0, 40.0]]


def test_numpy_input_is_looked_up_by_label_value(numeric_label_model):
    predictions = numeric_label_model.predict(_rows())
    np.testing.assert_allclose(predictions, _expected(), atol=0.5)


def test_dataframe_float_column_is_looked_up_by_label_value(numeric_label_model):
    predictions = numeric_label_model.predict(pd.DataFrame(_rows()))
    np.testing.assert_allclose(predictions, _expected(), atol=0.5)


def test_list_rows_with_floats_and_strings(numeric_label_model):
    np.testing.assert_allclose(
        numeric_label_model.predict(_rows().tolist()), _expected(), atol=0.5
    )
    string_rows = [[0.0, "3"], [0.0, "7"], [0.0, "11"], [0.0, "40"]]
    np.testing.assert_allclose(
        numeric_label_model.predict(string_rows), _expected(), atol=0.5
    )


def test_all_input_forms_agree(numeric_label_model):
    rows = _rows()
    numpy_pred = numeric_label_model.predict(rows)
    np.testing.assert_allclose(numeric_label_model.predict(pd.DataFrame(rows)), numpy_pred)
    np.testing.assert_allclose(numeric_label_model.predict(rows.tolist()), numpy_pred)


def test_unseen_numeric_label_follows_missing_direction(numeric_label_model):
    unseen = numeric_label_model.predict(np.array([[0.0, 99.0]]))
    missing = numeric_label_model.predict(np.array([[0.0, np.nan]]))
    np.testing.assert_allclose(unseen, missing)


def test_shap_values_add_up_to_predictions(numeric_label_model):
    rows = _rows()
    expected_value, shap = numeric_label_model.shap_values(rows, include_expected_value=True)
    reconstructed = expected_value + np.asarray(shap).sum(axis=1)
    np.testing.assert_allclose(reconstructed, numeric_label_model.predict(rows), atol=1e-3)


def test_category_dtype_with_numeric_labels():
    rng = np.random.default_rng(1)
    n = 2000
    cat = rng.choice(list(EFFECTS), size=n)
    y = np.array([EFFECTS[int(c)] for c in cat]) + rng.normal(scale=0.1, size=n)
    frame = pd.DataFrame({"a": rng.normal(size=n), "c": pd.Categorical(cat)})
    model = GBMRegressor(n_estimators=40, max_cat_threshold=8).fit(frame, y)
    as_category = pd.DataFrame(
        {"a": np.zeros(4), "c": pd.Categorical([3, 7, 11, 40])}
    )
    np.testing.assert_allclose(model.predict(as_category), _expected(), atol=0.5)
    np.testing.assert_allclose(model.predict(_rows()), _expected(), atol=0.5)


def test_string_labels_keep_positional_numeric_input():
    rng = np.random.default_rng(2)
    n = 2000
    labels = np.array(list("abcd"))[rng.integers(0, 4, size=n)]
    effects = {"a": 0.0, "b": 5.0, "c": -5.0, "d": 10.0}
    y = np.array([effects[label] for label in labels]) + rng.normal(scale=0.1, size=n)
    frame = pd.DataFrame({"x": rng.normal(size=n), "c": pd.Categorical(labels)})
    model = GBMRegressor(n_estimators=40, max_cat_threshold=8).fit(frame, y)
    expected = np.array([effects[label] for label in "abcd"])
    by_label = model.predict(
        pd.DataFrame({"x": np.zeros(4), "c": pd.Categorical(list("abcd"))})
    )
    np.testing.assert_allclose(by_label, expected, atol=0.5)
    # With non-numeric labels, numeric input is the position in sorted order.
    positional = model.predict(np.c_[np.zeros(4), [0.0, 1.0, 2.0, 3.0]])
    np.testing.assert_allclose(positional, by_label)


@pytest.mark.parametrize("max_cat_threshold", [0, 8])
def test_dataframe_default_string_dtype_is_looked_up_by_label(max_cat_threshold):
    """pandas 3 gives text columns the "str" dtype; it must not be cast to float."""
    rng = np.random.default_rng(3)
    n = 1000
    labels = np.array(list("abcd"))[rng.integers(0, 4, size=n)]
    y = (labels == "a") * 3.0 + rng.normal(scale=0.1, size=n)
    X = np.c_[np.zeros(n), rng.normal(size=n)]
    model = GBMRegressor(
        n_estimators=20,
        categorical_feature_indices=[0],
        max_cat_threshold=max_cat_threshold,
    ).fit(X, y, categorical_feature_values_list=[list(labels)])
    frame = pd.DataFrame({"c": list("abcd"), "x": np.zeros(4)})
    by_label = model.predict(frame)
    positional = model.predict(np.c_[[0.0, 1.0, 2.0, 3.0], np.zeros(4)])
    np.testing.assert_allclose(by_label, positional)
    assert by_label[0] > by_label[1] + 1.0


@pytest.mark.parametrize("max_cat_threshold", [0, 8])
def test_float_valued_category_column_matches_integer_labels(max_cat_threshold):
    """A category column holding 3.0 must find the training label "3"."""
    rng = np.random.default_rng(4)
    n = 1000
    cat = rng.choice([3, 7, 11], size=n)
    y = (cat == 7) * 3.0 + rng.normal(scale=0.1, size=n)
    frame = pd.DataFrame({"c": pd.Categorical(cat), "x": rng.normal(size=n)})
    model = GBMRegressor(n_estimators=20, max_cat_threshold=max_cat_threshold).fit(frame, y)
    float_categories = pd.DataFrame(
        {"c": pd.Categorical([3.0, 7.0, 11.0]), "x": np.zeros(3)}
    )
    int_categories = pd.DataFrame({"c": pd.Categorical([3, 7, 11]), "x": np.zeros(3)})
    np.testing.assert_allclose(model.predict(float_categories), model.predict(int_categories))


@pytest.mark.parametrize("max_cat_threshold", [0, 8])
def test_missing_category_seen_in_training_keeps_its_value(max_cat_threshold):
    """Fit reads categories through str(), so missing values train as "nan"."""
    rng = np.random.default_rng(5)
    n = 1500
    cat = rng.choice(["a", "b", None], size=n)
    effects = {"a": 0.0, "b": 5.0, None: -5.0}
    y = np.array([effects[c] for c in cat]) + rng.normal(scale=0.1, size=n)
    frame = pd.DataFrame({"x": rng.normal(size=n), "c": pd.Categorical(cat)})
    model = GBMRegressor(n_estimators=40, max_cat_threshold=max_cat_threshold).fit(
        frame, y
    )
    rows = pd.DataFrame(
        {"x": np.zeros(3), "c": pd.Categorical(["a", "b", None], categories=["a", "b"])}
    )
    np.testing.assert_allclose(model.predict(rows), [0.0, 5.0, -5.0], atol=0.6)


def test_object_none_category_with_list_rows():
    rng = np.random.default_rng(6)
    n = 1500
    cat = rng.choice(["a", "b", None], size=n)
    effects = {"a": 0.0, "b": 5.0, None: -5.0}
    y = np.array([effects[c] for c in cat]) + rng.normal(scale=0.1, size=n)
    X = np.c_[rng.normal(size=n), np.zeros(n)]
    model = GBMRegressor(
        n_estimators=40, max_cat_threshold=8, categorical_feature_indices=[1]
    ).fit(X, y, categorical_feature_values_list=[[str(c) for c in cat]])
    predictions = model.predict([[0.0, "a"], [0.0, "b"], [0.0, None]])
    np.testing.assert_allclose(predictions, [0.0, 5.0, -5.0], atol=0.6)


def test_nullable_integer_column_and_oversized_ints(numeric_label_model):
    frame = pd.DataFrame(
        {"x": [0.0, 0.0], "c": pd.array([7, pd.NA], dtype="Int64")}
    )
    predictions = numeric_label_model.predict(frame)
    assert predictions[0] == pytest.approx(EFFECTS[7], abs=0.5)
    missing = numeric_label_model.predict(np.array([[0.0, np.nan]]))
    assert predictions[1] == pytest.approx(missing[0])
    # A value too large for a float is an unseen category, not an error.
    oversized = numeric_label_model.predict([[0.0, 10**400]])
    np.testing.assert_allclose(oversized, missing)
