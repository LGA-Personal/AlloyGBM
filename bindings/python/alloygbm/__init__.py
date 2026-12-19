"""Public Python API for the AlloyGBM gradient-boosted decision tree library."""

__version__ = "1.0.0"

from ._alloygbm import native_runtime_info
from . import conformal
from .classifier import GBMClassifier
from .conformal import LoBoost, SplitConformal
from .evaluation import (
    accuracy,
    gamma_deviance,
    hit_rate,
    icir,
    log_loss,
    mae,
    multiclass_log_loss,
    ndcg,
    pearson_correlation,
    poisson_deviance,
    r2_score,
    rank_ic,
    rmse,
    tweedie_deviance,
)
from .multi_label_ranker import MultiLabelGBMRanker
from .ranker import GBMRanker
from .regressor import GBMRegressor
from . import unsupervised
from .unsupervised import ColumnResidualStage, UnsupervisedStageModel
from .validation import purged_panel_splits, purged_time_series_splits

__all__ = [
    "ColumnResidualStage",
    "GBMClassifier",
    "GBMRanker",
    "GBMRegressor",
    "LoBoost",
    "MultiLabelGBMRanker",
    "SplitConformal",
    "UnsupervisedStageModel",
    "__version__",
    "accuracy",
    "conformal",
    "gamma_deviance",
    "hit_rate",
    "icir",
    "log_loss",
    "mae",
    "multiclass_log_loss",
    "native_runtime_info",
    "ndcg",
    "pearson_correlation",
    "poisson_deviance",
    "purged_panel_splits",
    "purged_time_series_splits",
    "r2_score",
    "rank_ic",
    "rmse",
    "tweedie_deviance",
    "unsupervised",
]
