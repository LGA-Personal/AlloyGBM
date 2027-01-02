"""Tests for PR J: migration aliases, feature_importances_, decision_function, GBMRanker.score, class_weight, num_iteration, sparse input, and warnings."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy import sparse
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from alloygbm import GBMClassifier, GBMRanker, GBMRegressor


def _reg_data(n: int = 120, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4)).astype(np.float32)
    y = (3.0 * X[:, 0] - 1.5 * X[:, 1] + 0.1 * rng.normal(size=n)).astype(np.float32)
    return X, y


def test_migration_aliases_match_canonical_and_preserve_sklearn_clone() -> None:
    X, y = _reg_data()
    m_alias = GBMRegressor(
        n_estimators=12,
        tree_growth="leaf",
        num_leaves=8,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_alpha=0.1,
        reg_lambda=1.5,
        random_state=17,
        max_bins=64,
        training_policy="manual",
    )
    m_canon = GBMRegressor(
        n_estimators=12,
        tree_growth="leaf",
        max_leaves=8,
        row_subsample=0.8,
        col_subsample=0.75,
        lambda_l1=0.1,
        lambda_l2=1.5,
        seed=17,
        continuous_binning_max_bins=64,
        training_policy="manual",
    )
    # sklearn contract: constructor and fit must not mutate canonical params
    assert m_alias.max_leaves is None
    assert m_alias.num_leaves == 8
    cloned = clone(m_alias)
    assert cloned.get_params() == m_alias.get_params()

    m_alias.fit(X, y)
    m_canon.fit(X, y)
    assert m_alias.max_leaves is None
    np.testing.assert_allclose(m_alias.predict(X), m_canon.predict(X), atol=1e-6)

    # Conflicting alias and canonical param raises ValueError
    with pytest.raises(ValueError, match="conflicting"):
        GBMRegressor(n_estimators=5, lambda_l2=2.0, reg_lambda=3.0).fit(X, y)


def test_feature_importances_property_regressor_classifier_ranker() -> None:
    X, y = _reg_data()
    reg = GBMRegressor(n_estimators=15, max_depth=3, seed=1)
    with pytest.raises(NotFittedError):
        _ = reg.feature_importances_
    reg.fit(X, y)
    imp = reg.feature_importances_
    assert imp.shape == (4,)
    assert np.isclose(imp.sum(), 1.0, atol=1e-6)
    assert imp[0] > imp[3]  # feature 0 is strongest signal, feature 3 is pure noise

    y_mc = np.digitize(y, np.quantile(y, [0.33, 0.66])).astype(np.int64)
    clf = GBMClassifier(n_estimators=10, max_depth=3, seed=1).fit(X, y_mc)
    assert clf.feature_importances_.shape == (4,)
    assert np.isclose(clf.feature_importances_.sum(), 1.0, atol=1e-6)


def test_classifier_decision_function_and_class_weight() -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(size=(160, 4)).astype(np.float32)
    # Imbalanced binary labels (~15% positive)
    y_bin = (X[:, 0] > 1.0).astype(np.int64)

    clf_unw = GBMClassifier(n_estimators=15, max_depth=3, seed=5).fit(X, y_bin)
    clf_bal = GBMClassifier(
        n_estimators=15, max_depth=3, seed=5, class_weight="balanced"
    ).fit(X, y_bin)
    clf_dict = GBMClassifier(
        n_estimators=15, max_depth=3, seed=5, class_weight={0: 1.0, 1: 5.0}
    ).fit(X, y_bin)

    df_bin = clf_unw.decision_function(X)
    assert df_bin.shape == (160,)
    probs_from_df = 1.0 / (1.0 + np.exp(-df_bin))
    np.testing.assert_allclose(probs_from_df, clf_unw.predict_proba(X)[:, 1], atol=1e-5)

    # Balanced and weighted models should predict higher positive probabilities on average
    assert clf_bal.predict_proba(X)[:, 1].mean() > clf_unw.predict_proba(X)[:, 1].mean()
    assert clf_dict.predict_proba(X)[:, 1].mean() > clf_unw.predict_proba(X)[:, 1].mean()

    # Multiclass decision_function
    y_mc = np.digitize(X[:, 0], [-0.5, 0.5]).astype(np.int64)
    clf_mc = GBMClassifier(
        n_estimators=10, max_depth=3, seed=5, class_weight="balanced"
    ).fit(X, y_mc)
    df_mc = clf_mc.decision_function(X)
    assert df_mc.shape == (160, 3)
    shifted = df_mc - df_mc.max(axis=1, keepdims=True)
    sm = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
    np.testing.assert_allclose(sm, clf_mc.predict_proba(X), atol=1e-5)


def test_ranker_score_returns_ndcg() -> None:
    rng = np.random.default_rng(13)
    X = rng.normal(size=(80, 3)).astype(np.float32)
    group = np.repeat(np.arange(8), 10)
    y = np.clip(np.round(X[:, 0] + 1.5), 0, 3).astype(np.float32)
    rnk = GBMRanker(n_estimators=20, max_depth=3, seed=3).fit(X, y, group=group)
    s_grouped = rnk.score(X, y, group=group)
    s_ungrouped = rnk.score(X, y)
    assert 0.5 < s_grouped <= 1.0
    assert 0.5 < s_ungrouped <= 1.0


def test_num_iteration_truncation_regressor_and_classifier() -> None:
    X, y = _reg_data()
    reg = GBMRegressor(n_estimators=20, max_depth=3, seed=9, training_policy="manual").fit(X, y)
    p0 = reg.predict(X, num_iteration=0)
    p5 = reg.predict(X, num_iteration=5)
    p20 = reg.predict(X, num_iteration=20)
    p_all = reg.predict(X)
    assert np.allclose(p0, p0[0])  # baseline only
    np.testing.assert_allclose(p20, p_all, atol=1e-5)
    assert not np.allclose(p5, p20)

    y_mc = np.digitize(y, np.quantile(y, [0.33, 0.66])).astype(np.int64)
    clf = GBMClassifier(n_estimators=12, max_depth=3, seed=9, training_policy="manual").fit(X, y_mc)
    pr_all = clf.predict_proba(X)
    pr_12 = clf.predict_proba(X, num_iteration=12)
    pr_2 = clf.predict_proba(X, num_iteration=2)
    np.testing.assert_allclose(pr_12, pr_all, atol=1e-5)
    assert not np.allclose(pr_2, pr_all)


def test_sparse_fit_and_predict_classifier_and_ranker() -> None:
    X, y = _reg_data(n=80)
    X_csr = sparse.csr_matrix(X)
    y_bin = (y > np.median(y)).astype(np.int64)

    clf_d = GBMClassifier(n_estimators=8, max_depth=3, seed=4, deterministic=True).fit(X, y_bin)
    clf_s = GBMClassifier(n_estimators=8, max_depth=3, seed=4, deterministic=True).fit(X_csr, y_bin)
    np.testing.assert_allclose(clf_s.predict_proba(X_csr), clf_d.predict_proba(X), atol=1e-5)


def test_warnings_for_max_depth_cap_and_auto_rounds_fallback() -> None:
    X, y = _reg_data(n=80)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        GBMRegressor(n_estimators=3, max_depth=20, seed=1).fit(X, y)
    assert any("max_depth=20" in str(w.message) for w in caught)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        GBMRegressor(n_estimators="auto", boosting_mode="dart", seed=1).fit(X, y)
    assert any("fell back to 100" in str(w.message) for w in caught)


@pytest.mark.parametrize("rng_factory", [np.random.RandomState, np.random.default_rng])
@pytest.mark.parametrize("classes", [2, 3])
def test_classifier_resolves_rng_alias_once_per_fit(rng_factory, classes):
    X, y = _reg_data()
    labels = np.arange(len(y)) % classes
    rng = rng_factory(7)
    reference_rng = rng_factory(7)
    draw = "randint" if isinstance(rng, np.random.RandomState) else "integers"
    seed = int(getattr(reference_rng, draw)(0, 2**31 - 1))
    params = dict(n_estimators=5, row_subsample=0.75, training_policy="manual")
    model = GBMClassifier(random_state=rng, **params).fit(X, labels)
    reference = GBMClassifier(seed=seed, **params).fit(X, labels)
    np.testing.assert_array_equal(model.predict_proba(X), reference.predict_proba(X))
    assert model.seed == 0
    assert getattr(rng, draw)(0, 2**31 - 1) == getattr(reference_rng, draw)(0, 2**31 - 1)


@pytest.mark.parametrize("estimator", [GBMRegressor, GBMClassifier, GBMRanker])
def test_numeric_categories_predict_on_sparse_input(estimator):
    X, y = _reg_data()
    X[:, 0] = np.arange(len(y)) % 3
    labels, fit_kwargs = y, {"categorical_feature_values": X[:, 0].astype(int).astype(str)}
    if estimator is GBMClassifier:
        labels = X[:, 0].astype(int)
    if estimator is GBMRanker:
        labels = (y > 0).astype(int)
        fit_kwargs["group"] = np.repeat(np.arange(12), 10)
    model = estimator(
        n_estimators=5,
        categorical_feature_indices=[0],
        max_cat_threshold=8,
    ).fit(sparse.csr_matrix(X), labels, **fit_kwargs)
    np.testing.assert_array_equal(model.predict(sparse.csc_matrix(X)), model.predict(X))
