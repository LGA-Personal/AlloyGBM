"""MultiLabelGBMRanker.feature_importances (independent mode fixed in 1.1.0).

Independent mode used to raise "GBMRegressor native artifact is not
available" because the inherited method looked for a single artifact.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alloygbm import MultiLabelGBMRanker


def _data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 4))
    group = np.repeat(np.arange(40), 10)
    Y = np.c_[(X[:, 0] > 0).astype(int), (X[:, 1] > 0).astype(int)]
    return X, Y, group


@pytest.mark.parametrize("mode", ["independent", "joint"])
def test_feature_importances_is_mean_abs_shap_over_labels(mode):
    X, Y, group = _data()
    model = MultiLabelGBMRanker(n_estimators=10, multi_label_mode=mode).fit(
        X, Y, group=group
    )
    importances = model.feature_importances(X[:50])
    assert len(importances) == 4
    values = [value for _, value in importances]
    assert values == sorted(values, reverse=True)

    shap = model.shap_values(X[:50])
    expected = {
        f"f{j}": float(np.mean([np.abs(per_label[:, j]).mean() for per_label in shap]))
        for j in range(4)
    }
    for name, value in importances:
        assert value == pytest.approx(expected[name], rel=1e-4, abs=1e-6)
    # The two informative features come first.
    assert {name for name, _ in importances[:2]} == {"f0", "f1"}


def test_feature_importances_uses_dataframe_column_names():
    X, Y, group = _data()
    frame = pd.DataFrame(X, columns=["a", "b", "c", "d"])
    model = MultiLabelGBMRanker(n_estimators=10).fit(frame, Y, group=group)
    names = [name for name, _ in model.feature_importances(frame[:50])]
    assert sorted(names) == ["a", "b", "c", "d"]
    assert set(names[:2]) == {"a", "b"}


def test_feature_importances_rejects_unknown_method():
    X, Y, group = _data()
    model = MultiLabelGBMRanker(n_estimators=5).fit(X, Y, group=group)
    with pytest.raises(ValueError, match="expected 'shap'"):
        model.feature_importances(X[:10], method="gain")


def test_feature_importances_requires_fit():
    with pytest.raises(RuntimeError, match="must be fit"):
        MultiLabelGBMRanker().feature_importances([[0.0]])
