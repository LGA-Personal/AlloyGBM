"""Tests for the experimental unsupervised stage (alloygbm.unsupervised)."""

import inspect
import pickle

import numpy as np
import pytest

from alloygbm import ColumnResidualStage, GBMClassifier, GBMRegressor, UnsupervisedStageModel


def _diff_data(n, seed):
    """Target depends on x2 - x1, which the stage's residual of x2 exposes."""
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = x1 + 0.3 * rng.normal(size=n)
    x3 = 0.5 * x1 + rng.normal(size=n)
    noise = rng.normal(size=(n, 3))
    X = np.column_stack([x1, x2, x3, noise])
    y = np.sin(4.0 * (x2 - x1)) + 0.5 * x1 + 0.2 * rng.normal(size=n)
    return X, y


def _small_stage(**kw):
    params = dict(n_folds=3, n_estimators=40, seed=0)
    params.update(kw)
    return ColumnResidualStage(**params)


def test_stage_never_takes_labels():
    sig = inspect.signature(ColumnResidualStage.fit_transform)
    assert list(sig.parameters) == ["self", "X", "X_unlabeled"]


def test_stage_shapes_names_and_out_of_fold():
    X, _ = _diff_data(600, 0)
    st = _small_stage()
    F, Fu = st.fit_transform(X)
    assert Fu is None
    k = len(st.targets_)
    assert k >= 2  # x1 and x2 predict each other
    assert F.shape == (600, 2 * k + 1)
    assert len(st.feature_names()) == F.shape[1]
    assert st.feature_names()[-1] == "us_surprise"
    # pure-noise columns carry no structure and are skipped
    assert all(j in (0, 1, 2) for j in st.targets_)
    assert all(st.min_r2 <= r <= st.max_r2 for r in st.r2_.values())
    # transform of new rows uses averaged fold models: same width
    assert st.transform(X[:10]).shape == (10, F.shape[1])


def test_stage_skips_near_deterministic_columns():
    rng = np.random.default_rng(1)
    a = rng.normal(size=500)
    X = np.column_stack([a, 2.0 * a + 1e-6 * rng.normal(size=500), rng.normal(size=500)])
    st = _small_stage(max_r2=0.95)
    F, _ = st.fit_transform(X)
    assert 0 not in st.targets_ and 1 not in st.targets_
    assert F.shape[1] == 0 or F.shape[0] == 500


def test_stage_unlabeled_rows_and_determinism():
    X, _ = _diff_data(400, 2)
    U, _ = _diff_data(300, 3)
    F1, Fu1 = _small_stage().fit_transform(X, U)
    F2, Fu2 = _small_stage().fit_transform(X, U)
    assert Fu1.shape[0] == 300
    np.testing.assert_array_equal(F1, F2)
    np.testing.assert_array_equal(Fu1, Fu2)


def test_stage_handles_missing_values():
    X, _ = _diff_data(500, 4)
    X[::7, 1] = np.nan
    st = _small_stage()
    F, _ = st.fit_transform(X)
    assert F.shape[0] == 500
    assert np.isfinite(st.transform(np.nan_to_num(X[:5]))).all()


def test_stage_validation():
    with pytest.raises(ValueError):
        ColumnResidualStage(n_folds=1)
    with pytest.raises(ValueError):
        ColumnResidualStage(emit=("bogus",))
    with pytest.raises(ValueError):
        ColumnResidualStage(min_r2=0.9, max_r2=0.1)
    with pytest.raises(RuntimeError):
        ColumnResidualStage().transform(np.zeros((3, 2)))


def test_labels_do_not_change_stage_features():
    X, y = _diff_data(500, 5)
    a = UnsupervisedStageModel(GBMRegressor(n_estimators=20), stage=_small_stage(), gate=False)
    b = UnsupervisedStageModel(GBMRegressor(n_estimators=20), stage=_small_stage(), gate=False)
    a.fit(X, y)
    b.fit(X, np.random.default_rng(0).permutation(y))
    np.testing.assert_array_equal(a.stage_.transform(X[:50]), b.stage_.transform(X[:50]))


def test_stage_helps_when_target_depends_on_a_residual():
    X, y = _diff_data(3000, 6)
    Xte, yte = _diff_data(1000, 7)
    raw = GBMRegressor(seed=0, n_jobs=2).fit(X, y)
    staged = UnsupervisedStageModel(
        GBMRegressor(seed=0, n_jobs=2), stage_params=dict(n_jobs=2), gate=False
    ).fit(X, y)
    rmse = lambda p: float(np.sqrt(np.mean((p - yte) ** 2)))  # noqa: E731
    assert rmse(staged.predict(Xte)) < 0.95 * rmse(raw.predict(Xte))


def test_gate_with_eval_set_records_choice():
    X, y = _diff_data(800, 8)
    Xv, yv = _diff_data(200, 9)
    m = UnsupervisedStageModel(GBMRegressor(n_estimators=30), stage=_small_stage())
    m.fit(X, y, eval_set=(Xv, yv))
    assert m.gate_choice_ in ("raw", "stage")
    assert set(m.gate_losses_) == {"raw", "stage"}
    assert m.predict(Xv).shape == (200,)


def test_gate_without_eval_set_refits_on_all_rows():
    X, y = _diff_data(600, 10)
    m = UnsupervisedStageModel(GBMRegressor(n_estimators=30), stage=_small_stage())
    m.fit(X, y)
    assert m.gate_choice_ in ("raw", "stage")
    width = X.shape[1] + (0 if m.gate_choice_ == "raw" else len(m.stage_.feature_names()))
    assert m.estimator_.predict(np.zeros((2, width))).shape == (2,)


def test_classifier_and_transductive_prediction():
    X, y = _diff_data(700, 11)
    yc = (y > np.median(y)).astype(int)
    U, _ = _diff_data(150, 12)
    m = UnsupervisedStageModel(GBMClassifier(n_estimators=30), stage=_small_stage(), gate=True)
    m.fit(X, yc, X_unlabeled=U)
    p = m.predict_proba_unlabeled()
    assert p.shape == (150, 2)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, rtol=1e-5)
    assert m.predict_proba(U).shape == (150, 2)
    assert list(m.classes_) == [0, 1]


def test_pandas_input_appends_named_columns():
    pd = pytest.importorskip("pandas")
    X, y = _diff_data(500, 13)
    df = pd.DataFrame(X, columns=[f"c{i}" for i in range(X.shape[1])])
    df["flag"] = (X[:, 3] > 0).astype(int)
    m = UnsupervisedStageModel(GBMRegressor(n_estimators=20), stage=_small_stage(), gate=False)
    m.fit(df, y)
    aug = m._prepare(df.head(5))
    assert list(aug.columns[: df.shape[1]]) == list(df.columns)
    assert any(c.startswith("us_resid_c") for c in aug.columns)
    assert m.predict(df.head(5)).shape == (5,)


def test_custom_stage_protocol():
    class MeanStage:
        def fit_transform(self, X, X_unlabeled=None):
            self.mu = X.mean(axis=0)
            f = lambda A: (A - self.mu).sum(axis=1, keepdims=True)  # noqa: E731
            return f(X), (None if X_unlabeled is None else f(X_unlabeled))

        def transform(self, X):
            return (X - self.mu).sum(axis=1, keepdims=True)

    X, y = _diff_data(300, 14)
    m = UnsupervisedStageModel(GBMRegressor(n_estimators=10), stage=MeanStage(), gate=False)
    m.fit(X, y)
    assert m._stage_names == ["us_0"]
    assert m.predict(X[:3]).shape == (3,)


def test_pickle_roundtrip():
    X, y = _diff_data(400, 15)
    m = UnsupervisedStageModel(GBMRegressor(n_estimators=20), stage=_small_stage(), gate=False).fit(X, y)
    m2 = pickle.loads(pickle.dumps(m))
    np.testing.assert_allclose(m2.predict(X[:20]), m.predict(X[:20]))
