"""Python-facing estimator baseline scaffold for AlloyGBM."""

from __future__ import annotations

from .._fit_budget import fit_budget, native_budget_kwargs
from ..callbacks import (
    PHASE_AUTO_ROUNDS_HOLDOUT,
    PHASE_AUTO_ROUNDS_REFIT,
    callback_phase,
    callback_raised,
    fit_callbacks,
    native_callback_kwargs,
    validate_callbacks,
)

import contextlib
import math
import numbers
import time
import warnings
from numbers import Integral

import numpy as np

from .._sklearn_compat import _RegressorMixin, _check_is_fitted
from ._validation import _ValidationMixin, _resolved_training_policy_to_dict
from ._quantization import _QuantizationMixin
from ._shap import _ShapMixin
from ._persistence import _PersistenceMixin
from . import _auto_rounds, _base
from ._base import (
    _GBMEstimatorBase,
    _MAX_CONTINUOUS_QUANTIZED_BIN,
    _max_data_bin_for_max_bins,
    _MIN_CONTINUOUS_QUANTIZED_BINS,
    _VALID_CONTINUOUS_BINNING_STRATEGIES,
    _VALID_BOOSTING_MODES,
    _linear_tail_rank_enabled_from_env,
    _linear_tail_core_span_ratio_threshold_from_env,
    _diagnostics_to_dicts,
    _validate_quantile_alpha,
)


def _validate_random_strength(value: object) -> float | None:
    message = "random_strength must be None or a finite float >= 0"
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(message)
    try:
        strength = float(value)
    except (TypeError, ValueError):
        raise ValueError(message) from None
    if not math.isfinite(strength) or strength < 0.0:
        raise ValueError(message)
    return strength


_MULTICLASS_STRATEGIES = ("auto", "per_class_trees", "vector_leaves")


_MULTICLASS_HESSIANS = ("diagonal", "full", "abs_residual")


def _validate_multiclass_hessian(value: object) -> str:
    if not isinstance(value, str) or value not in _MULTICLASS_HESSIANS:
        raise ValueError(
            "multiclass_hessian must be 'diagonal', 'full' or 'abs_residual'"
        )
    return value


# Where ``multiclass_strategy="auto"`` switches to vector leaves. Set from a
# learning-curve sweep at default settings (500 to 20k training rows, 14
# multiclass datasets): the number of classes decided it, not rows or
# features. With 10+ classes vector leaves won at 1k rows and up (mnist -13 to
# -17% log loss, krkopt -1 to -3%, volkert -1 to -3%); with 3 to 7 classes
# they mostly lost (waveform +5%, nursery +3 to +6%, okcupid +1 to +2%).
# Below 1k rows they lost even with many classes (led24 +3%, and collins,
# soybean and micro-mass in the PMLB suite).
# Deepest tree the model format can store: node ids are heap-indexed and
# capped at 65,536 slots. Mirrors ``alloygbm_core::MAX_TREE_DEPTH``.
_MAX_TREE_DEPTH = 16

_AUTO_VECTOR_MIN_CLASSES = 10
_AUTO_VECTOR_MIN_ROWS = 1000


def _prefers_vector_leaves(rows: int, features: int, classes: int) -> bool:
    """Whether ``multiclass_strategy="auto"`` picks vector leaves."""
    del features  # did not separate wins from losses in the sweep
    return classes >= _AUTO_VECTOR_MIN_CLASSES and rows >= _AUTO_VECTOR_MIN_ROWS


_MULTICLASS_SKETCHES = ("none", "top_outputs", "random_sampling", "random_projection")


def _validate_multiclass_sketch(value: object) -> str:
    if not isinstance(value, str) or value not in _MULTICLASS_SKETCHES:
        raise ValueError(
            "multiclass_sketch must be 'none', 'top_outputs', 'random_sampling' "
            "or 'random_projection'"
        )
    return value


# ``max_depth="auto"``: depth 4 for regression objectives under the auto
# training policy (docs/benchmarks/regression_defaults_v1.md), the long-
# standing 6 everywhere else.
AUTO_MAX_DEPTH = "auto"
AUTO_MAX_DEPTH_REGRESSION = 4
DEFAULT_MAX_DEPTH = 6
_REGRESSION_FAMILY_OBJECTIVES = frozenset(
    {
        "squared_error",
        "poisson",
        "gamma",
        "tweedie",
        "quantile",
        "huber",
        "pseudo_huber",
        "absolute_error",
        "l1",
        "mae",
        "custom",
    }
)


def _validate_max_depth(value: object) -> int | str:
    """``"auto"`` or a positive integer."""
    if value == AUTO_MAX_DEPTH:
        return AUTO_MAX_DEPTH
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError('max_depth must be "auto" or an integer greater than 0')
    if int(value) <= 0:
        raise ValueError("max_depth must be greater than 0")
    return int(value)


def _validate_categorical_encoding_folds(value: object) -> int:
    """Folds for out-of-fold categorical target encoding (0 = in-sample)."""
    message = "categorical_encoding_folds must be 0 (in-sample encoding) or an integer >= 2"
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(message)
    folds = int(value)
    if folds == 1 or folds < 0:
        raise ValueError(message)
    return folds


def _validate_multiclass_sketch_dim(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError("multiclass_sketch_dim must be an integer >= 1")
    return int(value)


def _validate_multiclass_strategy(value: object) -> str:
    if not isinstance(value, str) or value not in _MULTICLASS_STRATEGIES:
        raise ValueError(
            "multiclass_strategy must be 'auto', 'per_class_trees' or 'vector_leaves'"
        )
    return value


_GLM_HESSIANS = ("exact", "bounded")
_GRN_FORMS = ("per_leaf", "per_row")


def _validate_glm_hessian(value: object) -> str:
    if value not in _GLM_HESSIANS:
        raise ValueError(f"glm_hessian must be one of {_GLM_HESSIANS}, got {value!r}")
    return str(value)


def _validate_grn_strength(value: object) -> float:
    message = "grn_strength must be a finite float >= 0"
    if isinstance(value, bool):
        raise ValueError(message)
    try:
        strength = float(value)
    except (TypeError, ValueError):
        raise ValueError(message) from None
    if not math.isfinite(strength) or strength < 0.0:
        raise ValueError(message)
    return strength


def _validate_mvs_reg(value: object) -> float | None:
    if value is None:
        return None
    message = "mvs_reg must be None or a finite float >= 0"
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(message)
    try:
        reg = float(value)
    except (TypeError, ValueError):
        raise ValueError(message) from None
    if not math.isfinite(reg) or reg < 0.0:
        raise ValueError(message)
    return reg


def _validate_bagging_temperature(value: object) -> float:
    message = "bagging_temperature must be a finite float >= 0"
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(message)
    try:
        temp = float(value)
    except (TypeError, ValueError):
        raise ValueError(message) from None
    if not math.isfinite(temp) or temp < 0.0:
        raise ValueError(message)
    return temp


def _validate_huber_delta(value: object) -> float:
    message = "huber_delta must be a finite float > 0"
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(message)
    try:
        delta = float(value)
    except (TypeError, ValueError):
        raise ValueError(message) from None
    if not math.isfinite(delta) or delta <= 0.0:
        raise ValueError(message)
    return delta


def _validate_path_smooth(value: object) -> float:
    message = "path_smooth must be a finite float >= 0"
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(message)
    try:
        smooth = float(value)
    except (TypeError, ValueError):
        raise ValueError(message) from None
    if not math.isfinite(smooth) or smooth < 0.0:
        raise ValueError(message)
    return smooth


def _validate_grn_form(value: object) -> str:
    if value not in _GRN_FORMS:
        raise ValueError(f"grn_form must be one of {_GRN_FORMS}, got {value!r}")
    return str(value)


def _validate_quantized_grad(value: object) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"quantized_grad must be a bool, got {value!r}")
    return value


_VALID_NEUTRALIZATION_MODES = (
    "none",
    "pre_target",
    "per_round_gradient",
    "split_penalty",
    "exposure_penalty",
)


def _validate_neutralization(value: object) -> str:
    nz = str(value)
    if nz not in _VALID_NEUTRALIZATION_MODES:
        raise ValueError(
            "neutralization must be 'none', 'pre_target', "
            "'per_round_gradient', 'split_penalty', or 'exposure_penalty'"
        )
    return nz


def _validate_factor_penalty(value: object) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("factor_penalty must be finite and >= 0, not bool")
    fp = float(value)  # type: ignore[arg-type]
    if not math.isfinite(fp) or fp < 0.0:
        raise ValueError("factor_penalty must be finite and >= 0")
    return fp


def _validate_neutralization_per_era(value: object) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"neutralization_per_era must be a bool, got {value!r}")
    return bool(value)


def _validate_quantized_grad_bits(value: object) -> int:
    message = "quantized_grad_bits must be an int in [2, 8]"
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(message)
    bits = int(value)
    if not 2 <= bits <= 8:
        raise ValueError(message)
    return bits


_ERA_SPLIT_MODES = ("none", "mean", "boltzmann", "directional", "directional_gain")


def _validate_era_split_mode(value: object) -> str:
    if not isinstance(value, str) or value not in _ERA_SPLIT_MODES:
        raise ValueError(
            f"era_split_mode must be one of {_ERA_SPLIT_MODES}, got {value!r}"
        )
    return value


def _validate_era_split_buckets(value: object) -> int:
    message = "era_split_buckets must be an integer in [1, 256]"
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(message)
    buckets = int(value)
    if not 1 <= buckets <= 256:
        raise ValueError(message)
    return buckets


def _validate_era_split_min_eras(value: object) -> int:
    message = "era_split_min_eras must be an integer >= 1"
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(message)
    min_eras = int(value)
    if min_eras < 1:
        raise ValueError(message)
    return min_eras


def _validate_era_split_beta(value: object) -> float:
    message = "era_split_beta must be a finite float"
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(message)
    try:
        beta = float(value)
    except (TypeError, ValueError):
        raise ValueError(message) from None
    if not math.isfinite(beta):
        raise ValueError(message)
    return beta


_BENCHMARK_MODES = ("none", "leaf", "split", "both")


def _validate_benchmark_mode(value: object) -> str:
    if value not in _BENCHMARK_MODES:
        raise ValueError(
            f"benchmark_mode must be one of {', '.join(repr(m) for m in _BENCHMARK_MODES)}, "
            f"got {value!r}"
        )
    return str(value)


def _validate_benchmark_budget(value: object) -> object:
    """Check the shape of ``benchmark_budget``; see ``_resolve_benchmark_budget``."""
    _describe_benchmark_budget(value)
    return value


def _check_budget_value(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"benchmark_budget {what} must be a number, got {value!r}")
    value = float(value)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"benchmark_budget {what} must be finite and >= 0, got {value!r}")
    return value


def _describe_benchmark_budget(value: object) -> str:
    """Validate ``benchmark_budget`` and return its kind.

    * a number ``>= 0``: a cap on the model's era-mean correlation with the
      benchmark (``0`` keeps every tree orthogonal to it);
    * ``(start, end)``: a cap that moves linearly from the first tree to the last;
    * a list of numbers: the cap after each tree (the last value repeats);
    * a callable ``f(tree_index, n_trees) -> float``: any cap schedule;
    * ``{"target_corr": c}``: adaptive, every tree's budget is set from the
      model so far so the model's era-mean correlation with the benchmark
      stays at ``c`` in ``[-1, 1]``.
    """
    if isinstance(value, dict):
        if set(value) != {"target_corr"}:
            raise ValueError(
                "benchmark_budget dict must be {'target_corr': value}, "
                f"got keys {sorted(value)}"
            )
        target = value["target_corr"]
        if isinstance(target, bool) or not isinstance(target, numbers.Real):
            raise ValueError("benchmark_budget target_corr must be a number")
        if not math.isfinite(float(target)) or not -1.0 <= float(target) <= 1.0:
            raise ValueError("benchmark_budget target_corr must be in [-1, 1]")
        return "adaptive"
    if callable(value):
        return "callable"
    if isinstance(value, tuple):
        if len(value) != 2:
            raise ValueError(
                "benchmark_budget tuple must be (start, end); use a list for a "
                "per-tree schedule"
            )
        _check_budget_value(value[0], "start")
        _check_budget_value(value[1], "end")
        return "linear"
    if isinstance(value, (list, np.ndarray)):
        values = list(np.asarray(value, dtype=object).ravel())
        if not values:
            raise ValueError("benchmark_budget schedule must not be empty")
        for item in values:
            _check_budget_value(item, "schedule value")
        return "schedule"
    _check_budget_value(value, "value")
    return "fixed"


def _validate_benchmark_split_penalty(value: object) -> object:
    """Check ``benchmark_split_penalty``: a number, ``(root, deepest)`` or a
    per-depth list, every value finite and ``>= 0``."""
    def check(item: object, what: str) -> float:
        if isinstance(item, bool) or not isinstance(item, numbers.Real):
            raise ValueError(f"benchmark_split_penalty {what} must be a number, got {item!r}")
        item = float(item)
        if not math.isfinite(item) or item < 0.0:
            raise ValueError(
                f"benchmark_split_penalty {what} must be finite and >= 0, got {item!r}"
            )
        return item

    if isinstance(value, tuple):
        if len(value) != 2:
            raise ValueError(
                "benchmark_split_penalty tuple must be (root, deepest); use a list "
                "for one value per depth"
            )
        check(value[0], "root")
        check(value[1], "deepest")
    elif isinstance(value, (list, np.ndarray)):
        values = list(np.asarray(value, dtype=object).ravel())
        if not values:
            raise ValueError("benchmark_split_penalty list must not be empty")
        for item in values:
            check(item, "value")
    else:
        check(value, "value")
    return value


def _resolve_benchmark_split_penalty(value: object, depth_levels: int) -> list[float]:
    """Per-depth penalties; the last value applies to every deeper node."""
    _validate_benchmark_split_penalty(value)
    if isinstance(value, tuple):
        root, deepest = float(value[0]), float(value[1])
        if depth_levels <= 1:
            return [root]
        return [
            root + (deepest - root) * d / (depth_levels - 1) for d in range(depth_levels)
        ]
    if isinstance(value, (list, np.ndarray)):
        return [float(v) for v in np.asarray(value, dtype=float).ravel()]
    return [float(value)]  # type: ignore[arg-type]


def _resolve_benchmark_budget(value: object, n_trees: int) -> dict:
    """Native kwargs for a validated ``benchmark_budget`` over ``n_trees``."""
    kind = _describe_benchmark_budget(value)
    if kind == "adaptive":
        return {"benchmark_target_corr": float(value["target_corr"])}  # type: ignore[index]
    if kind == "fixed":
        schedule = [float(value)]  # type: ignore[arg-type]
    elif kind == "linear":
        start, end = float(value[0]), float(value[1])  # type: ignore[index]
        if n_trees <= 1:
            schedule = [start]
        else:
            schedule = [
                start + (end - start) * i / (n_trees - 1) for i in range(n_trees)
            ]
    elif kind == "schedule":
        schedule = [float(v) for v in np.asarray(value, dtype=float).ravel()]
    else:
        schedule = [
            _check_budget_value(value(i, n_trees), f"callable result for tree {i}")  # type: ignore[operator]
            for i in range(n_trees)
        ]
    return {"benchmark_budget": schedule}


def _validate_era_split_directional_power(value: object) -> float:
    message = "era_split_directional_power must be a finite float > 0"
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(message)
    try:
        power = float(value)
    except (TypeError, ValueError):
        raise ValueError(message) from None
    if not math.isfinite(power) or power <= 0.0:
        raise ValueError(message)
    return power


def _validate_era_screen_top_q(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or int(value) < 1:
        raise ValueError("era_screen_top_q must be None or an integer >= 1")
    return int(value)


def _validate_era_max_depth(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or int(value) < 0:
        raise ValueError("era_max_depth must be None or an integer >= 0")
    return int(value)


def _validate_n_jobs(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError("n_jobs must be None, -1, or a positive integer")
    normalized = int(value)
    if normalized == -1 or normalized > 0:
        return normalized
    raise ValueError("n_jobs must be None, -1, or a positive integer")


def _validate_pl_split_candidates(value: object) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(
            "pl_split_candidates must be an integer between 0 and 4294967295"
        )
    normalized = int(value)
    if normalized < 0 or normalized > 0xFFFF_FFFF:
        raise ValueError(
            "pl_split_candidates must be an integer between 0 and 4294967295"
        )
    return normalized


def _validate_tail_bin_fraction(value: object) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("tail_bin_fraction must be a finite float in [0.0, 0.5]")
    try:
        normalized = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "tail_bin_fraction must be a finite float in [0.0, 0.5]"
        ) from exc
    if not math.isfinite(normalized) or not (0.0 <= normalized <= 0.5):
        raise ValueError("tail_bin_fraction must be a finite float in [0.0, 0.5]")
    return normalized


class _GBMEstimatorCore(
    _ValidationMixin,
    _QuantizationMixin,
    _ShapMixin,
    _PersistenceMixin,
    _GBMEstimatorBase,
):
    """Shared implementation for AlloyGBM's single-output estimators."""

    def _initialize_validation_probe(
        self,
        *,
        learning_rate: float | str = "auto",
        max_depth: int | str = "auto",
        n_estimators: int | str = "auto",
        row_subsample: float = 1.0,
        col_subsample: float = 1.0,
        colsample_bynode: float = 1.0,
        early_stopping_rounds: int | None = None,
        min_validation_improvement: float = 0.0,
        min_data_in_leaf: int = 1,
        lambda_l1: float = 0.0,
        lambda_l2: float = 0.0,
        min_child_hessian: float = 0.0,
        min_split_gain: float = 0.0,
        seed: int = 0,
        deterministic: bool = True,
        continuous_binning_strategy: str = "quantile",
        continuous_binning_max_bins: int = 256,
        quantile_sketch_max_rows: int | None = None,
        tail_bin_fraction: float = 0.0,
        feature_bundling: str = "off",
        categorical_feature_index: int | None = None,
        categorical_feature_indices: list[int] | None = None,
        training_policy: str = "auto",
        store_node_stats: bool = False,
        categorical_smoothing: float = 20.0,
        categorical_min_samples_leaf: int = 1,
        categorical_time_aware: bool = False,
        monotone_constraints: list[int] | dict[int, int] | None = None,
        feature_weights: list[float] | dict[int, float] | None = None,
        interaction_constraints: list[list[int]] | None = None,
        max_leaves: int | None = None,
        tree_growth: str = "level",
        warm_start: bool = False,
        objective: "str | None | object" = None,
        max_cat_threshold: int = 0,
        training_mode: str = "auto",
        morph_rate: float = 0.1,
        evolution_pressure: float = 0.2,
        morph_warmup_iters: int = 5,
        info_score_weight: float = 0.1,
        depth_penalty_base: float = 0.9,
        balance_penalty: bool = True,
        lr_schedule: str = "constant",
        lr_warmup_frac: float = 0.1,
        leaf_model: str = "constant",
        pl_split_candidates: int = 0,
        leaf_solver: str = "standard",
        dro_radius: float = 0.05,
        dro_metric: str = "wasserstein",
        neutralization: str = "none",
        factor_neutralization_lambda: float = 1e-6,
        factor_penalty: float = 0.0,
        neutralization_per_era: bool = False,
        factor_exposure_transform: str = "none",
        boosting_mode: str = "standard",
        goss_top_rate: float = 0.2,
        goss_other_rate: float = 0.1,
        dart_drop_rate: float = 0.1,
        dart_max_drop: int = 5,
        dart_normalize_type: str = "tree",
        dart_sample_type: str = "uniform",
        dart_skip_drop: float = 0.5,
        mvs_reg: float | None = None,
        bagging_temperature: float = 1.0,
        tweedie_variance_power: float = 1.5,
        poisson_max_delta_step: float = 0.7,
        quantile_alpha: float = 0.5,
        huber_delta: float = 1.0,
        path_smooth: float = 0.0,
        n_jobs: int | None = None,
        random_strength: float | None = None,
        multiclass_strategy: str = "auto",
        multiclass_hessian: str = "diagonal",
        glm_hessian: str = "exact",
        grn_strength: float = 0.0,
        grn_form: str = "per_leaf",
        quantized_grad: bool = False,
        quantized_grad_bits: int = 4,
        multiclass_sketch: str = "none",
        multiclass_sketch_dim: int = 5,
        era_split_mode: str = "none",
        era_split_buckets: int = 64,
        era_split_min_eras: int = 2,
        era_split_beta: float = 0.0,
        era_split_directional_power: float = 1.0,
        era_screen_top_q: int | None = None,
        era_max_depth: int | None = None,
        categorical_encoding_folds: int = 5,
        benchmark_mode: str = "none",
        benchmark_budget: object = 0.0,
        benchmark_split_penalty: object = 0.0,
        num_leaves: int | None = None,
        subsample: float | None = None,
        colsample_bytree: float | None = None,
        reg_alpha: float | None = None,
        reg_lambda: float | None = None,
        random_state: object = None,
        max_bins: int | None = None,
        colsample_bylevel: float = 1.0,
        extra_trees: bool = False,
        cat_l2: float = 0.0,
        cat_smooth: float = 0.0,
        min_data_per_group: int = 1,
        max_cat_to_onehot: int = 0,
    ) -> None:
        learning_rate = _auto_rounds.validate_learning_rate(learning_rate)
        max_depth = _validate_max_depth(max_depth)
        n_estimators = _auto_rounds.validate_n_estimators(n_estimators)
        if not (0.0 < row_subsample <= 1.0):
            raise ValueError("row_subsample must be in (0.0, 1.0]")
        if not (0.0 < col_subsample <= 1.0):
            raise ValueError("col_subsample must be in (0.0, 1.0]")
        if not (0.0 < colsample_bynode <= 1.0):
            raise ValueError("colsample_bynode must be in (0.0, 1.0]")
        if early_stopping_rounds is not None and int(early_stopping_rounds) <= 0:
            raise ValueError("early_stopping_rounds must be greater than 0 when set")
        if min_validation_improvement < 0.0:
            raise ValueError("min_validation_improvement must be >= 0")
        if int(min_data_in_leaf) <= 0:
            raise ValueError("min_data_in_leaf must be greater than 0")
        if lambda_l1 < 0.0:
            raise ValueError("lambda_l1 must be >= 0")
        if lambda_l2 < 0.0:
            raise ValueError("lambda_l2 must be >= 0")
        if min_child_hessian < 0.0:
            raise ValueError("min_child_hessian must be >= 0")
        if not math.isfinite(min_split_gain) or min_split_gain < 0.0:
            raise ValueError("min_split_gain must be a finite value >= 0")
        if categorical_feature_index is not None and int(categorical_feature_index) < 0:
            raise ValueError("categorical_feature_index must be >= 0 when set")
        if categorical_feature_indices is not None:
            if not isinstance(categorical_feature_indices, (list, tuple)):
                raise TypeError("categorical_feature_indices must be a list of ints")
            for idx in categorical_feature_indices:
                if int(idx) < 0:
                    raise ValueError(
                        "all values in categorical_feature_indices must be >= 0"
                    )
            if len(set(int(i) for i in categorical_feature_indices)) != len(
                categorical_feature_indices
            ):
                raise ValueError(
                    "categorical_feature_indices must not contain duplicates"
                )
        if categorical_feature_index is not None and categorical_feature_indices is not None:
            raise ValueError(
                "categorical_feature_index and categorical_feature_indices are mutually exclusive; use categorical_feature_indices for multiple columns"
            )
        if categorical_smoothing < 0.0:
            raise ValueError("categorical_smoothing must be >= 0")
        if int(categorical_min_samples_leaf) <= 0:
            raise ValueError("categorical_min_samples_leaf must be greater than 0")
        if training_policy not in {"auto", "manual"}:
            raise ValueError("training_policy must be 'auto' or 'manual'")
        if continuous_binning_strategy not in _VALID_CONTINUOUS_BINNING_STRATEGIES:
            raise ValueError(
                "continuous_binning_strategy must be one of: "
                + ", ".join(sorted(_VALID_CONTINUOUS_BINNING_STRATEGIES))
            )
        max_bins = int(continuous_binning_max_bins)
        if not (
            _MIN_CONTINUOUS_QUANTIZED_BINS
            <= max_bins
            <= (_MAX_CONTINUOUS_QUANTIZED_BIN + 1)
        ):
            raise ValueError(
                "continuous_binning_max_bins must be in "
                f"[{_MIN_CONTINUOUS_QUANTIZED_BINS}, {_MAX_CONTINUOUS_QUANTIZED_BIN + 1}]"
            )
        sketch_max_rows = (
            int(quantile_sketch_max_rows)
            if quantile_sketch_max_rows is not None
            else None
        )
        if sketch_max_rows is not None and sketch_max_rows <= 0:
            raise ValueError("quantile_sketch_max_rows must be greater than 0 when set")
        normalized_tail_bin_fraction = _validate_tail_bin_fraction(tail_bin_fraction)
        if feature_bundling not in {"off", "exact"}:
            raise ValueError("feature_bundling must be 'off' or 'exact'")
        if monotone_constraints is not None:
            if isinstance(monotone_constraints, dict):
                for v in monotone_constraints.values():
                    if int(v) not in (-1, 0, 1):
                        raise ValueError(
                            "monotone_constraints values must be -1, 0, or +1"
                        )
            else:
                for v in monotone_constraints:
                    if int(v) not in (-1, 0, 1):
                        raise ValueError(
                            "monotone_constraints values must be -1, 0, or +1"
                        )
        if feature_weights is not None:
            vals = (
                feature_weights.values()
                if isinstance(feature_weights, dict)
                else feature_weights
            )
            for w in vals:
                if not math.isfinite(float(w)) or float(w) < 0.0:
                    raise ValueError(
                        "feature_weights values must be finite and >= 0"
                    )
        if interaction_constraints is not None:
            if not isinstance(interaction_constraints, (list, tuple)):
                raise TypeError(
                    "interaction_constraints must be a sequence of feature-index groups"
                )
            if len(interaction_constraints) > 64:
                raise ValueError(
                    "interaction_constraints supports at most 64 groups "
                    f"(got {len(interaction_constraints)})"
                )
            for gi, group in enumerate(interaction_constraints):
                if not isinstance(group, (list, tuple)) or len(group) == 0:
                    raise ValueError(
                        f"interaction_constraints group {gi} must be a non-empty "
                        "sequence of feature indices"
                    )
                seen: set[int] = set()
                for f in group:
                    fi = int(f)
                    if fi < 0:
                        raise ValueError(
                            f"interaction_constraints group {gi} contains negative "
                            f"feature index {fi}"
                        )
                    if fi in seen:
                        raise ValueError(
                            f"interaction_constraints group {gi} contains duplicate "
                            f"feature index {fi}"
                        )
                    seen.add(fi)
        if max_leaves is not None:
            if int(max_leaves) < 2:
                raise ValueError(
                    "max_leaves must be >= 2 when set"
                )
        _VALID_TREE_GROWTH = {"level", "leaf", "symmetric"}
        if tree_growth not in _VALID_TREE_GROWTH:
            raise ValueError(
                "tree_growth must be one of: " + ", ".join(sorted(_VALID_TREE_GROWTH))
            )
        if tree_growth == "leaf" and max_leaves is None:
            raise ValueError(
                "max_leaves must be set when tree_growth='leaf'"
            )
        if objective is not None and not callable(objective) and not isinstance(objective, str):
            raise TypeError(
                "objective must be a string, a callable, or None"
            )
        if isinstance(objective, str) and objective == "tweedie":
            if not isinstance(tweedie_variance_power, (int, float)) or not (
                1.0 < float(tweedie_variance_power) < 2.0
            ):
                raise ValueError(
                    "tweedie_variance_power must satisfy 1 < p < 2 when objective='tweedie' "
                    f"(got {tweedie_variance_power!r})"
                )
        if (
            not math.isfinite(float(poisson_max_delta_step))
            or float(poisson_max_delta_step) < 0.0
        ):
            raise ValueError("poisson_max_delta_step must be finite and >= 0")
        _validate_quantile_alpha(quantile_alpha)
        if int(max_cat_threshold) < 0:
            raise ValueError("max_cat_threshold must be >= 0")
        # "auto" delegates the split-criterion choice to AlloyGBM and today
        # resolves to the standard criterion (i.e. same behaviour as
        # "manual"); it may become adaptive in a future release. "manual" is
        # the commitment to the standard criterion across upgrades.
        if training_mode not in ("auto", "manual", "morph"):
            raise ValueError(
                f"training_mode must be 'auto', 'manual', or 'morph', got {training_mode!r}"
            )
        if not (0.0 <= float(morph_rate) <= 1.0):
            raise ValueError("morph_rate must be in [0.0, 1.0]")
        if not (0.0 <= float(evolution_pressure) <= 1.0):
            raise ValueError("evolution_pressure must be in [0.0, 1.0]")
        if int(morph_warmup_iters) < 0:
            raise ValueError("morph_warmup_iters must be >= 0")
        if lr_schedule not in ("constant", "warmup_cosine"):
            raise ValueError(
                f"lr_schedule must be 'constant' or 'warmup_cosine', got {lr_schedule!r}"
            )
        if not (0.0 <= float(lr_warmup_frac) <= 1.0):
            raise ValueError("lr_warmup_frac must be in [0.0, 1.0]")
        # lr_warmup_frac is only meaningful when lr_schedule == "warmup_cosine".
        # We treat 0.1 as the inert default and reject any other value with a
        # non-warmup-cosine schedule (matches the Rust-side validation contract
        # and prevents silent drops in the bridge).
        if lr_schedule != "warmup_cosine" and float(lr_warmup_frac) != 0.1:
            raise ValueError(
                f"lr_warmup_frac={lr_warmup_frac} is only valid with "
                f"lr_schedule='warmup_cosine'; got lr_schedule='{lr_schedule}'"
            )
        if not (0.0 <= float(info_score_weight) <= 1.0):
            raise ValueError("info_score_weight must be in [0.0, 1.0]")
        # depth_penalty_base must be strictly > 0 (matches the Rust core
        # validation: morph_config.depth_penalty_base must be in (0, 1]).
        if not (0.0 < float(depth_penalty_base) <= 1.0):
            raise ValueError("depth_penalty_base must be in (0.0, 1.0]")
        if str(leaf_model) not in ("constant", "linear"):
            raise ValueError(
                f"leaf_model must be 'constant' or 'linear', got {leaf_model!r}"
            )
        normalized_pl_split_candidates = _validate_pl_split_candidates(
            pl_split_candidates
        )
        if str(leaf_solver) not in ("standard", "dro"):
            raise ValueError(
                f"leaf_solver must be 'standard' or 'dro', got {leaf_solver!r}"
            )
        if not math.isfinite(float(dro_radius)) or float(dro_radius) < 0.0:
            raise ValueError("dro_radius must be finite and >= 0")
        if str(dro_metric) != "wasserstein":
            raise ValueError(
                f"dro_metric must be 'wasserstein', got {dro_metric!r}"
            )
        if str(leaf_solver) == "dro" and str(leaf_model) != "constant":
            raise ValueError(
                "leaf_solver='dro' requires leaf_model='constant'"
            )
        normalized_neutralization = _validate_neutralization(neutralization)
        if (
            not math.isfinite(float(factor_neutralization_lambda))
            or float(factor_neutralization_lambda) < 0.0
        ):
            raise ValueError("factor_neutralization_lambda must be finite and >= 0")
        normalized_factor_penalty = _validate_factor_penalty(factor_penalty)
        normalized_neutralization_per_era = _validate_neutralization_per_era(
            neutralization_per_era
        )
        if str(factor_exposure_transform) not in ("none", "center", "standardize"):
            raise ValueError(
                "factor_exposure_transform must be 'none', 'center', or 'standardize'"
            )
        if (
            normalized_neutralization not in ("split_penalty", "exposure_penalty")
            and normalized_factor_penalty != 0.0
        ):
            raise ValueError(
                "factor_penalty is only valid with neutralization='split_penalty' or 'exposure_penalty'"
            )
        if normalized_neutralization_per_era and normalized_neutralization != "exposure_penalty":
            raise ValueError(
                "neutralization_per_era is only valid with neutralization='exposure_penalty'"
            )
        if normalized_neutralization == "split_penalty" and str(leaf_model) == "linear":
            raise ValueError(
                "neutralization='split_penalty' requires leaf_model='constant'"
            )
        if str(boosting_mode) not in _VALID_BOOSTING_MODES:
            raise ValueError(
                "boosting_mode must be one of: "
                + ", ".join(sorted(_VALID_BOOSTING_MODES))
                + f", got {boosting_mode!r}"
            )
        if str(boosting_mode) == "goss":
            if not (0.0 < float(goss_top_rate) < 1.0):
                raise ValueError(
                    "boosting_mode='goss' requires goss_top_rate in (0, 1)"
                )
            if not (0.0 < float(goss_other_rate) < 1.0):
                raise ValueError(
                    "boosting_mode='goss' requires goss_other_rate in (0, 1)"
                )
            if float(goss_top_rate) + float(goss_other_rate) > 1.0:
                raise ValueError(
                    "boosting_mode='goss' requires goss_top_rate + goss_other_rate <= 1.0"
                )
        if str(boosting_mode) == "dart":
            # v0.9.0: DART is fully wired through the single-output trainer
            # (regression / binary classification / single-label ranking).
            # Multiclass DART is rejected at fit time; warm-start + DART
            # is rejected at fit time.
            if not (0.0 < float(dart_drop_rate) < 1.0):
                raise ValueError(
                    "boosting_mode='dart' requires dart_drop_rate in (0, 1), "
                    f"got {dart_drop_rate}"
                )
            if int(dart_max_drop) < 1:
                raise ValueError(
                    "boosting_mode='dart' requires dart_max_drop >= 1, "
                    f"got {dart_max_drop}"
                )
            if str(dart_normalize_type) not in {"tree", "forest"}:
                raise ValueError(
                    "boosting_mode='dart' requires "
                    "dart_normalize_type in {'tree', 'forest'}, "
                    f"got {dart_normalize_type!r}"
                )
            if str(dart_sample_type) not in {"uniform", "weighted"}:
                raise ValueError(
                    "boosting_mode='dart' requires "
                    "dart_sample_type in {'uniform', 'weighted'}, "
                    f"got {dart_sample_type!r}"
                )
            skip_drop_value = float(dart_skip_drop)
            if not math.isfinite(skip_drop_value) or not 0.0 <= skip_drop_value <= 1.0:
                raise ValueError(
                    "dart_skip_drop must be a finite value in [0.0, 1.0], "
                    f"got {dart_skip_drop!r}"
                )

        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.n_estimators = n_estimators
        self.row_subsample = float(row_subsample)
        self.col_subsample = float(col_subsample)
        self.colsample_bynode = float(colsample_bynode)
        self.early_stopping_rounds = (
            int(early_stopping_rounds)
            if early_stopping_rounds is not None
            else None
        )
        self.min_validation_improvement = float(min_validation_improvement)
        self.min_data_in_leaf = int(min_data_in_leaf)
        self.lambda_l1 = float(lambda_l1)
        self.lambda_l2 = float(lambda_l2)
        self.min_child_hessian = float(min_child_hessian)
        self.min_split_gain = float(min_split_gain)
        self.seed = int(seed)
        self.deterministic = bool(deterministic)
        self.continuous_binning_strategy = str(continuous_binning_strategy)
        self.continuous_binning_max_bins = max_bins
        self.quantile_sketch_max_rows = sketch_max_rows
        self.tail_bin_fraction = normalized_tail_bin_fraction
        self.feature_bundling = str(feature_bundling)
        self.categorical_feature_index = (
            int(categorical_feature_index)
            if categorical_feature_index is not None
            else None
        )
        self.categorical_feature_indices = (
            [int(i) for i in categorical_feature_indices]
            if categorical_feature_indices is not None
            else None
        )
        self.training_policy = str(training_policy)
        self.store_node_stats = bool(store_node_stats)
        self.categorical_smoothing = float(categorical_smoothing)
        self.categorical_min_samples_leaf = int(categorical_min_samples_leaf)
        self.categorical_time_aware = bool(categorical_time_aware)
        self.monotone_constraints = (
            monotone_constraints if monotone_constraints is not None else None
        )
        self.feature_weights = (
            feature_weights if feature_weights is not None else None
        )
        self.interaction_constraints = (
            [list(map(int, g)) for g in interaction_constraints]
            if interaction_constraints is not None
            else None
        )
        self.max_leaves = int(max_leaves) if max_leaves is not None else None
        self.tree_growth = str(tree_growth)
        self.warm_start = bool(warm_start)
        self.objective = objective
        self.max_cat_threshold = int(max_cat_threshold)
        self.training_mode = str(training_mode)
        self.morph_rate = float(morph_rate)
        self.evolution_pressure = float(evolution_pressure)
        self.morph_warmup_iters = int(morph_warmup_iters)
        self.info_score_weight = float(info_score_weight)
        self.depth_penalty_base = float(depth_penalty_base)
        self.balance_penalty = bool(balance_penalty)
        self.lr_schedule = str(lr_schedule)
        self.lr_warmup_frac = float(lr_warmup_frac)
        self.leaf_model = str(leaf_model)
        self.pl_split_candidates = normalized_pl_split_candidates
        self.leaf_solver = str(leaf_solver)
        self.dro_radius = float(dro_radius)
        self.dro_metric = str(dro_metric)
        self.neutralization = normalized_neutralization
        self.factor_neutralization_lambda = float(factor_neutralization_lambda)
        self.factor_penalty = normalized_factor_penalty
        self.neutralization_per_era = normalized_neutralization_per_era
        self.factor_exposure_transform = str(factor_exposure_transform)
        # v0.8.0+: per-round boosting strategy.  Default "standard" is
        # byte-identical to v0.7.5 behaviour.  "goss" enables
        # gradient-based one-side sampling.  v0.9.0+: "dart" enables
        # Dropouts-meet-MART for single-output objectives.
        self.boosting_mode = str(boosting_mode)
        self.goss_top_rate = float(goss_top_rate)
        self.goss_other_rate = float(goss_other_rate)
        self.dart_drop_rate = float(dart_drop_rate)
        self.dart_max_drop = int(dart_max_drop)
        self.dart_normalize_type = str(dart_normalize_type)
        self.dart_sample_type = str(dart_sample_type)
        self.dart_skip_drop = float(dart_skip_drop)
        self.mvs_reg = _validate_mvs_reg(mvs_reg)
        self.bagging_temperature = _validate_bagging_temperature(bagging_temperature)
        self.tweedie_variance_power = float(tweedie_variance_power)
        self.poisson_max_delta_step = float(poisson_max_delta_step)
        self.quantile_alpha = float(quantile_alpha)
        self.huber_delta = _validate_huber_delta(huber_delta)
        self.path_smooth = _validate_path_smooth(path_smooth)
        self.n_jobs = _validate_n_jobs(n_jobs)
        self.random_strength = _validate_random_strength(random_strength)
        self.multiclass_strategy = _validate_multiclass_strategy(multiclass_strategy)
        self.multiclass_hessian = _validate_multiclass_hessian(multiclass_hessian)
        self.glm_hessian = _validate_glm_hessian(glm_hessian)
        self.grn_strength = _validate_grn_strength(grn_strength)
        self.grn_form = _validate_grn_form(grn_form)
        self.quantized_grad = _validate_quantized_grad(quantized_grad)
        self.quantized_grad_bits = _validate_quantized_grad_bits(quantized_grad_bits)
        self.multiclass_sketch = _validate_multiclass_sketch(multiclass_sketch)
        self.multiclass_sketch_dim = _validate_multiclass_sketch_dim(multiclass_sketch_dim)
        self.era_split_mode = _validate_era_split_mode(era_split_mode)
        self.era_split_buckets = _validate_era_split_buckets(era_split_buckets)
        self.era_split_min_eras = _validate_era_split_min_eras(era_split_min_eras)
        self.era_split_beta = _validate_era_split_beta(era_split_beta)
        self.era_split_directional_power = _validate_era_split_directional_power(
            era_split_directional_power
        )
        self.era_screen_top_q = _validate_era_screen_top_q(era_screen_top_q)
        self.era_max_depth = _validate_era_max_depth(era_max_depth)
        self.categorical_encoding_folds = _validate_categorical_encoding_folds(
            categorical_encoding_folds
        )
        self.benchmark_mode = _validate_benchmark_mode(benchmark_mode)
        self.benchmark_budget = _validate_benchmark_budget(benchmark_budget)
        self.benchmark_split_penalty = _validate_benchmark_split_penalty(
            benchmark_split_penalty
        )
        self.num_leaves = num_leaves
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.random_state = random_state
        self.max_bins = max_bins
        if not (isinstance(colsample_bylevel, (int, float)) and not isinstance(colsample_bylevel, bool) and np.isfinite(colsample_bylevel) and 0.0 < float(colsample_bylevel) <= 1.0):
            raise ValueError("colsample_bylevel must be in (0.0, 1.0]")
        self.colsample_bylevel = float(colsample_bylevel)
        if not isinstance(extra_trees, (bool, np.bool_)):
            raise ValueError("extra_trees must be a bool")
        self.extra_trees = bool(extra_trees)
        if not (isinstance(cat_l2, (int, float)) and not isinstance(cat_l2, bool) and np.isfinite(cat_l2) and float(cat_l2) >= 0.0):
            raise ValueError("cat_l2 must be finite and >= 0.0")
        self.cat_l2 = float(cat_l2)
        if not (isinstance(cat_smooth, (int, float)) and not isinstance(cat_smooth, bool) and np.isfinite(cat_smooth) and float(cat_smooth) >= 0.0):
            raise ValueError("cat_smooth must be finite and >= 0.0")
        self.cat_smooth = float(cat_smooth)
        if isinstance(min_data_per_group, bool) or not isinstance(min_data_per_group, (int, np.integer)) or int(min_data_per_group) < 1:
            raise ValueError("min_data_per_group must be an integer >= 1")
        self.min_data_per_group = int(min_data_per_group)
        if isinstance(max_cat_to_onehot, bool) or not isinstance(max_cat_to_onehot, (int, np.integer)) or int(max_cat_to_onehot) < 0:
            raise ValueError("max_cat_to_onehot must be an integer >= 0")
        self.max_cat_to_onehot = int(max_cat_to_onehot)
        self._fit_neutralization: str | None = None
        self._fit_factor_neutralization_lambda: float | None = None
        self._fit_factor_penalty: float | None = None
        self._fit_neutralization_per_era: bool | None = None
        self._is_fitted = False
        self._artifact_bytes: bytes | None = None
        self._native_predictor_handle: object | None = None
        self._float_thresholds_converted: bool = False
        self._n_features_in = 0
        self._uses_continuous_binning = False
        self._continuous_feature_mins: list[float] | None = None
        self._continuous_feature_maxs: list[float] | None = None
        self._continuous_feature_sorted_values: list[list[float]] | None = None
        self._continuous_feature_quantile_cuts: list[list[float]] | None = None
        self._continuous_feature_linear_rank_flags: list[bool] | None = None
        self._native_cat_mappings_: dict[int, dict[str, int]] | None = None
        self._target_encoding_bins_: dict[int, dict] | None = None

    def __init__(
        self,
        *,
        learning_rate: float | str = "auto",
        max_depth: int | str = "auto",
        n_estimators: int | str = "auto",
        row_subsample: float = 1.0,
        col_subsample: float = 1.0,
        colsample_bynode: float = 1.0,
        early_stopping_rounds: int | None = None,
        min_validation_improvement: float = 0.0,
        min_data_in_leaf: int = 1,
        lambda_l1: float = 0.0,
        lambda_l2: float = 0.0,
        min_child_hessian: float = 0.0,
        min_split_gain: float = 0.0,
        seed: int = 0,
        deterministic: bool = True,
        continuous_binning_strategy: str = "quantile",
        continuous_binning_max_bins: int = 256,
        quantile_sketch_max_rows: int | None = None,
        tail_bin_fraction: float = 0.0,
        feature_bundling: str = "off",
        categorical_feature_index: int | None = None,
        categorical_feature_indices: list[int] | None = None,
        training_policy: str = "auto",
        store_node_stats: bool = False,
        categorical_smoothing: float = 20.0,
        categorical_min_samples_leaf: int = 1,
        categorical_time_aware: bool = False,
        monotone_constraints: list[int] | dict[int, int] | None = None,
        feature_weights: list[float] | dict[int, float] | None = None,
        interaction_constraints: list[list[int]] | None = None,
        max_leaves: int | None = None,
        tree_growth: str = "level",
        warm_start: bool = False,
        objective: "str | None | object" = None,
        max_cat_threshold: int = 0,
        training_mode: str = "auto",
        morph_rate: float = 0.1,
        evolution_pressure: float = 0.2,
        morph_warmup_iters: int = 5,
        info_score_weight: float = 0.1,
        depth_penalty_base: float = 0.9,
        balance_penalty: bool = True,
        lr_schedule: str = "constant",
        lr_warmup_frac: float = 0.1,
        leaf_model: str = "constant",
        pl_split_candidates: int = 0,
        leaf_solver: str = "standard",
        dro_radius: float = 0.05,
        dro_metric: str = "wasserstein",
        neutralization: str = "none",
        factor_neutralization_lambda: float = 1e-6,
        factor_penalty: float = 0.0,
        neutralization_per_era: bool = False,
        factor_exposure_transform: str = "none",
        boosting_mode: str = "standard",
        goss_top_rate: float = 0.2,
        goss_other_rate: float = 0.1,
        dart_drop_rate: float = 0.1,
        dart_max_drop: int = 5,
        dart_normalize_type: str = "tree",
        dart_sample_type: str = "uniform",
        dart_skip_drop: float = 0.5,
        mvs_reg: float | None = None,
        bagging_temperature: float = 1.0,
        tweedie_variance_power: float = 1.5,
        poisson_max_delta_step: float = 0.7,
        quantile_alpha: float = 0.5,
        huber_delta: float = 1.0,
        path_smooth: float = 0.0,
        n_jobs: int | None = None,
        random_strength: float | None = None,
        multiclass_strategy: str = "auto",
        multiclass_hessian: str = "diagonal",
        glm_hessian: str = "exact",
        grn_strength: float = 0.0,
        grn_form: str = "per_leaf",
        quantized_grad: bool = False,
        quantized_grad_bits: int = 4,
        multiclass_sketch: str = "none",
        multiclass_sketch_dim: int = 5,
        era_split_mode: str = "none",
        era_split_buckets: int = 64,
        era_split_min_eras: int = 2,
        era_split_beta: float = 0.0,
        era_split_directional_power: float = 1.0,
        era_screen_top_q: int | None = None,
        era_max_depth: int | None = None,
        categorical_encoding_folds: int = 5,
        benchmark_mode: str = "none",
        benchmark_budget: object = 0.0,
        benchmark_split_penalty: object = 0.0,
        num_leaves: int | None = None,
        subsample: float | None = None,
        colsample_bytree: float | None = None,
        reg_alpha: float | None = None,
        reg_lambda: float | None = None,
        random_state: object = None,
        max_bins: int | None = None,
        colsample_bylevel: float = 1.0,
        extra_trees: bool = False,
        cat_l2: float = 0.0,
        cat_smooth: float = 0.0,
        min_data_per_group: int = 1,
        max_cat_to_onehot: int = 0,
    ) -> None:
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.n_estimators = n_estimators
        self.row_subsample = row_subsample
        self.col_subsample = col_subsample
        self.colsample_bynode = colsample_bynode
        self.early_stopping_rounds = early_stopping_rounds
        self.min_validation_improvement = min_validation_improvement
        self.min_data_in_leaf = min_data_in_leaf
        self.lambda_l1 = lambda_l1
        self.lambda_l2 = lambda_l2
        self.min_child_hessian = min_child_hessian
        self.min_split_gain = min_split_gain
        self.seed = seed
        self.deterministic = deterministic
        self.continuous_binning_strategy = continuous_binning_strategy
        self.continuous_binning_max_bins = continuous_binning_max_bins
        self.quantile_sketch_max_rows = quantile_sketch_max_rows
        self.tail_bin_fraction = tail_bin_fraction
        self.feature_bundling = feature_bundling
        self.categorical_feature_index = categorical_feature_index
        self.categorical_feature_indices = categorical_feature_indices
        self.training_policy = training_policy
        self.store_node_stats = store_node_stats
        self.categorical_smoothing = categorical_smoothing
        self.categorical_min_samples_leaf = categorical_min_samples_leaf
        self.categorical_time_aware = categorical_time_aware
        self.monotone_constraints = monotone_constraints
        self.feature_weights = feature_weights
        self.interaction_constraints = interaction_constraints
        self.max_leaves = max_leaves
        self.tree_growth = tree_growth
        self.warm_start = warm_start
        self.objective = objective
        self.max_cat_threshold = max_cat_threshold
        self.training_mode = training_mode
        self.morph_rate = morph_rate
        self.evolution_pressure = evolution_pressure
        self.morph_warmup_iters = morph_warmup_iters
        self.info_score_weight = info_score_weight
        self.depth_penalty_base = depth_penalty_base
        self.balance_penalty = balance_penalty
        self.lr_schedule = lr_schedule
        self.lr_warmup_frac = lr_warmup_frac
        self.leaf_model = leaf_model
        self.pl_split_candidates = pl_split_candidates
        self.leaf_solver = leaf_solver
        self.dro_radius = dro_radius
        self.dro_metric = dro_metric
        self.neutralization = neutralization
        self.factor_neutralization_lambda = factor_neutralization_lambda
        self.factor_penalty = factor_penalty
        self.neutralization_per_era = neutralization_per_era
        self.factor_exposure_transform = factor_exposure_transform
        self.boosting_mode = boosting_mode
        self.goss_top_rate = goss_top_rate
        self.goss_other_rate = goss_other_rate
        self.dart_drop_rate = dart_drop_rate
        self.dart_max_drop = dart_max_drop
        self.dart_normalize_type = dart_normalize_type
        self.dart_sample_type = dart_sample_type
        self.dart_skip_drop = dart_skip_drop
        self.mvs_reg = mvs_reg
        self.bagging_temperature = bagging_temperature
        self.tweedie_variance_power = tweedie_variance_power
        self.poisson_max_delta_step = poisson_max_delta_step
        self.quantile_alpha = quantile_alpha
        self.huber_delta = huber_delta
        self.path_smooth = path_smooth
        self.n_jobs = n_jobs
        self.random_strength = random_strength
        self.multiclass_strategy = multiclass_strategy
        self.multiclass_hessian = multiclass_hessian
        self.glm_hessian = glm_hessian
        self.grn_strength = grn_strength
        self.grn_form = grn_form
        self.quantized_grad = quantized_grad
        self.quantized_grad_bits = quantized_grad_bits
        self.multiclass_sketch = multiclass_sketch
        self.multiclass_sketch_dim = multiclass_sketch_dim
        self.era_split_mode = era_split_mode
        self.era_split_buckets = era_split_buckets
        self.era_split_min_eras = era_split_min_eras
        self.era_split_beta = era_split_beta
        self.era_split_directional_power = era_split_directional_power
        self.era_screen_top_q = era_screen_top_q
        self.era_max_depth = era_max_depth
        self.categorical_encoding_folds = categorical_encoding_folds
        self.benchmark_mode = benchmark_mode
        self.benchmark_budget = benchmark_budget
        self.benchmark_split_penalty = benchmark_split_penalty
        self.num_leaves = num_leaves
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.random_state = random_state
        self.max_bins = max_bins
        self.colsample_bylevel = colsample_bylevel
        self.extra_trees = extra_trees
        self.cat_l2 = cat_l2
        self.cat_smooth = cat_smooth
        self.min_data_per_group = min_data_per_group
        self.max_cat_to_onehot = max_cat_to_onehot
        self._fit_neutralization: str | None = None
        self._fit_factor_neutralization_lambda: float | None = None
        self._fit_factor_penalty: float | None = None
        self._fit_neutralization_per_era: bool | None = None
        self._is_fitted = False
        self._artifact_bytes: bytes | None = None
        self._native_predictor_handle: object | None = None
        self._float_thresholds_converted = False
        self._n_features_in = 0
        self._uses_continuous_binning = False
        self._continuous_feature_mins: list[float] | None = None
        self._continuous_feature_maxs: list[float] | None = None
        self._continuous_feature_sorted_values: list[list[float]] | None = None
        self._continuous_feature_quantile_cuts: list[list[float]] | None = None
        self._continuous_feature_linear_rank_flags: list[bool] | None = None
        self._native_cat_mappings_: dict[int, dict[str, int]] | None = None
        self._target_encoding_bins_: dict[int, dict] | None = None

    def __repr__(self) -> str:
        return (
            "GBMRegressor("
            f"learning_rate={self.learning_rate!r}, "
            f"max_depth={self.max_depth!r}, "
            f"n_estimators={self.n_estimators!r}, "
            f"row_subsample={self.row_subsample}, "
            f"col_subsample={self.col_subsample}, "
            f"colsample_bynode={self.colsample_bynode}, "
            f"early_stopping_rounds={self.early_stopping_rounds}, "
            f"min_validation_improvement={self.min_validation_improvement}, "
            f"min_data_in_leaf={self.min_data_in_leaf}, "
            f"lambda_l1={self.lambda_l1}, "
            f"lambda_l2={self.lambda_l2}, "
            f"min_child_hessian={self.min_child_hessian}, "
            f"min_split_gain={self.min_split_gain}, "
            f"seed={self.seed}, "
            f"deterministic={self.deterministic}, "
            f"continuous_binning_strategy='{self.continuous_binning_strategy}', "
            f"continuous_binning_max_bins={self.continuous_binning_max_bins}, "
            f"quantile_sketch_max_rows={self.quantile_sketch_max_rows}, "
            f"tail_bin_fraction={self.tail_bin_fraction}, "
            f"feature_bundling='{self.feature_bundling}', "
            f"categorical_feature_index={self.categorical_feature_index}, "
            f"categorical_feature_indices={self.categorical_feature_indices}, "
            f"training_policy='{self.training_policy}', "
            f"store_node_stats={self.store_node_stats}, "
            f"categorical_smoothing={self.categorical_smoothing}, "
            f"categorical_min_samples_leaf={self.categorical_min_samples_leaf}, "
            f"categorical_time_aware={self.categorical_time_aware}, "
            f"monotone_constraints={self.monotone_constraints}, "
            f"feature_weights={self.feature_weights}, "
            f"interaction_constraints={self.interaction_constraints}, "
            f"max_leaves={self.max_leaves}, "
            f"tree_growth='{self.tree_growth}', "
            f"warm_start={self.warm_start}, "
            f"objective={self.objective!r}, "
            f"max_cat_threshold={self.max_cat_threshold}, "
            f"training_mode='{self.training_mode}', "
            f"morph_rate={self.morph_rate}, "
            f"evolution_pressure={self.evolution_pressure}, "
            f"morph_warmup_iters={self.morph_warmup_iters}, "
            f"info_score_weight={self.info_score_weight}, "
            f"depth_penalty_base={self.depth_penalty_base}, "
            f"balance_penalty={self.balance_penalty}, "
            f"lr_schedule='{self.lr_schedule}', "
            f"lr_warmup_frac={self.lr_warmup_frac}, "
            f"leaf_model='{self.leaf_model}', "
            f"pl_split_candidates={self.pl_split_candidates}, "
            f"leaf_solver='{self.leaf_solver}', "
            f"dro_radius={self.dro_radius}, "
            f"dro_metric='{self.dro_metric}', "
            f"neutralization='{self.neutralization}', "
            f"factor_neutralization_lambda={self.factor_neutralization_lambda}, "
            f"factor_penalty={self.factor_penalty}, "
            f"neutralization_per_era={self.neutralization_per_era}, "
            f"factor_exposure_transform='{self.factor_exposure_transform}', "
            f"boosting_mode='{self.boosting_mode}', "
            f"goss_top_rate={self.goss_top_rate}, "
            f"goss_other_rate={self.goss_other_rate}, "
            f"dart_drop_rate={self.dart_drop_rate}, "
            f"dart_max_drop={self.dart_max_drop}, "
            f"dart_normalize_type='{self.dart_normalize_type}', "
            f"dart_sample_type='{self.dart_sample_type}', "
            f"dart_skip_drop={self.dart_skip_drop}, "
            f"mvs_reg={self.mvs_reg}, "
            f"bagging_temperature={self.bagging_temperature}, "
            f"poisson_max_delta_step={self.poisson_max_delta_step}, "
            f"quantile_alpha={self.quantile_alpha}, "
            f"huber_delta={self.huber_delta}, "
            f"path_smooth={self.path_smooth}, "
            f"n_jobs={self.n_jobs}, "
            f"random_strength={self.random_strength}, "
            f"multiclass_strategy='{self.multiclass_strategy}', "
            f"multiclass_hessian='{self.multiclass_hessian}', "
            f"glm_hessian='{self.glm_hessian}', "
            f"grn_strength={self.grn_strength}, "
            f"grn_form='{self.grn_form}', "
            f"quantized_grad={self.quantized_grad}, "
            f"quantized_grad_bits={self.quantized_grad_bits}, "
            f"multiclass_sketch='{self.multiclass_sketch}', "
            f"multiclass_sketch_dim={self.multiclass_sketch_dim}, "
            f"era_split_mode='{self.era_split_mode}', "
            f"era_split_buckets={self.era_split_buckets}, "
            f"era_split_min_eras={self.era_split_min_eras}, "
            f"era_split_beta={self.era_split_beta}, "
            f"era_split_directional_power={self.era_split_directional_power}, "
            f"era_screen_top_q={self.era_screen_top_q}, "
            f"era_max_depth={self.era_max_depth}, "
            f"categorical_encoding_folds={self.categorical_encoding_folds}, "
            f"benchmark_mode='{self.benchmark_mode}', "
            f"benchmark_budget={self.benchmark_budget!r}, "
            f"benchmark_split_penalty={self.benchmark_split_penalty!r}, "
            f"colsample_bylevel={self.colsample_bylevel}, "
            f"extra_trees={self.extra_trees}, "
            f"cat_l2={self.cat_l2}, "
            f"cat_smooth={self.cat_smooth}, "
            f"min_data_per_group={self.min_data_per_group}, "
            f"max_cat_to_onehot={self.max_cat_to_onehot}"
            ")"
        )

    def get_params(self, deep: bool = True) -> dict:
        """Return estimator parameters in sklearn-compatible shape."""
        del deep  # Not used until nested estimators exist.
        return {
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "n_estimators": self.n_estimators,
            "row_subsample": self.row_subsample,
            "col_subsample": self.col_subsample,
            "colsample_bynode": self.colsample_bynode,
            "early_stopping_rounds": self.early_stopping_rounds,
            "min_validation_improvement": self.min_validation_improvement,
            "min_data_in_leaf": self.min_data_in_leaf,
            "lambda_l1": self.lambda_l1,
            "lambda_l2": self.lambda_l2,
            "min_child_hessian": self.min_child_hessian,
            "min_split_gain": self.min_split_gain,
            "seed": self.seed,
            "deterministic": self.deterministic,
            "continuous_binning_strategy": self.continuous_binning_strategy,
            "continuous_binning_max_bins": self.continuous_binning_max_bins,
            "quantile_sketch_max_rows": self.quantile_sketch_max_rows,
            "tail_bin_fraction": self.tail_bin_fraction,
            "feature_bundling": self.feature_bundling,
            "categorical_feature_index": self.categorical_feature_index,
            "categorical_feature_indices": self.categorical_feature_indices,
            "training_policy": self.training_policy,
            "store_node_stats": self.store_node_stats,
            "categorical_smoothing": self.categorical_smoothing,
            "categorical_min_samples_leaf": self.categorical_min_samples_leaf,
            "categorical_time_aware": self.categorical_time_aware,
            "monotone_constraints": self.monotone_constraints,
            "feature_weights": self.feature_weights,
            "interaction_constraints": self.interaction_constraints,
            "max_leaves": self.max_leaves,
            "tree_growth": self.tree_growth,
            "warm_start": self.warm_start,
            "objective": self.objective,
            "max_cat_threshold": self.max_cat_threshold,
            "training_mode": self.training_mode,
            "morph_rate": self.morph_rate,
            "evolution_pressure": self.evolution_pressure,
            "morph_warmup_iters": self.morph_warmup_iters,
            "info_score_weight": self.info_score_weight,
            "depth_penalty_base": self.depth_penalty_base,
            "balance_penalty": self.balance_penalty,
            "lr_schedule": self.lr_schedule,
            "lr_warmup_frac": self.lr_warmup_frac,
            "leaf_model": self.leaf_model,
            "pl_split_candidates": self.pl_split_candidates,
            "leaf_solver": self.leaf_solver,
            "dro_radius": self.dro_radius,
            "dro_metric": self.dro_metric,
            "neutralization": self.neutralization,
            "factor_neutralization_lambda": self.factor_neutralization_lambda,
            "factor_penalty": self.factor_penalty,
            "neutralization_per_era": self.neutralization_per_era,
            "factor_exposure_transform": self.factor_exposure_transform,
            "boosting_mode": self.boosting_mode,
            "goss_top_rate": self.goss_top_rate,
            "goss_other_rate": self.goss_other_rate,
            "dart_drop_rate": self.dart_drop_rate,
            "dart_max_drop": self.dart_max_drop,
            "dart_normalize_type": self.dart_normalize_type,
            "dart_sample_type": self.dart_sample_type,
            "dart_skip_drop": self.dart_skip_drop,
            "mvs_reg": self.mvs_reg,
            "bagging_temperature": self.bagging_temperature,
            "tweedie_variance_power": self.tweedie_variance_power,
            "poisson_max_delta_step": self.poisson_max_delta_step,
            "quantile_alpha": self.quantile_alpha,
            "huber_delta": self.huber_delta,
            "path_smooth": self.path_smooth,
            "n_jobs": self.n_jobs,
            "random_strength": self.random_strength,
            "multiclass_strategy": self.multiclass_strategy,
            "multiclass_hessian": self.multiclass_hessian,
            "glm_hessian": self.glm_hessian,
            "grn_strength": self.grn_strength,
            "grn_form": self.grn_form,
            "quantized_grad": self.quantized_grad,
            "quantized_grad_bits": self.quantized_grad_bits,
            "multiclass_sketch": self.multiclass_sketch,
            "multiclass_sketch_dim": self.multiclass_sketch_dim,
            "era_split_mode": self.era_split_mode,
            "era_split_buckets": self.era_split_buckets,
            "era_split_min_eras": self.era_split_min_eras,
            "era_split_beta": self.era_split_beta,
            "era_split_directional_power": self.era_split_directional_power,
            "era_screen_top_q": self.era_screen_top_q,
            "era_max_depth": self.era_max_depth,
            "categorical_encoding_folds": self.categorical_encoding_folds,
            "benchmark_mode": self.benchmark_mode,
            "benchmark_budget": self.benchmark_budget,
            "benchmark_split_penalty": self.benchmark_split_penalty,
            "num_leaves": self.num_leaves,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "reg_alpha": self.reg_alpha,
            "reg_lambda": self.reg_lambda,
            "random_state": self.random_state,
            "max_bins": self.max_bins,
            "colsample_bylevel": self.colsample_bylevel,
            "extra_trees": self.extra_trees,
            "cat_l2": self.cat_l2,
            "cat_smooth": self.cat_smooth,
            "min_data_per_group": self.min_data_per_group,
            "max_cat_to_onehot": self.max_cat_to_onehot,
        }

    def _validate_parameter_updates(self, **params: object) -> "_GBMEstimatorCore":
        """Validate parameter values on an isolated probe estimator."""
        allowed = {
            "learning_rate",
            "max_depth",
            "n_estimators",
            "row_subsample",
            "col_subsample",
            "colsample_bynode",
            "early_stopping_rounds",
            "min_validation_improvement",
            "min_data_in_leaf",
            "lambda_l1",
            "lambda_l2",
            "min_child_hessian",
            "min_split_gain",
            "seed",
            "deterministic",
            "continuous_binning_strategy",
            "continuous_binning_max_bins",
            "quantile_sketch_max_rows",
            "tail_bin_fraction",
            "feature_bundling",
            "categorical_feature_index",
            "categorical_feature_indices",
            "training_policy",
            "store_node_stats",
            "categorical_smoothing",
            "categorical_min_samples_leaf",
            "categorical_time_aware",
            "monotone_constraints",
            "feature_weights",
            "interaction_constraints",
            "max_leaves",
            "tree_growth",
            "warm_start",
            "objective",
            "max_cat_threshold",
            "training_mode",
            "morph_rate",
            "evolution_pressure",
            "morph_warmup_iters",
            "info_score_weight",
            "depth_penalty_base",
            "balance_penalty",
            "lr_schedule",
            "lr_warmup_frac",
            "leaf_model",
            "pl_split_candidates",
            "leaf_solver",
            "dro_radius",
            "dro_metric",
            "neutralization",
            "factor_neutralization_lambda",
            "factor_penalty",
            "neutralization_per_era",
            "factor_exposure_transform",
            "boosting_mode",
            "goss_top_rate",
            "goss_other_rate",
            "dart_drop_rate",
            "dart_max_drop",
            "dart_normalize_type",
            "dart_sample_type",
            "dart_skip_drop",
            "mvs_reg",
            "bagging_temperature",
            "tweedie_variance_power",
            "poisson_max_delta_step",
            "quantile_alpha",
            "huber_delta",
            "path_smooth",
            "n_jobs",
            "random_strength",
            "multiclass_strategy",
            "multiclass_hessian",
            "glm_hessian",
            "grn_strength",
            "grn_form",
            "quantized_grad",
            "quantized_grad_bits",
            "multiclass_sketch",
            "multiclass_sketch_dim",
            "era_split_mode",
            "era_split_buckets",
            "era_split_min_eras",
            "era_split_beta",
            "era_split_directional_power",
            "era_screen_top_q",
            "era_max_depth",
            "categorical_encoding_folds",
            "benchmark_mode",
            "benchmark_budget",
            "benchmark_split_penalty",
            "num_leaves",
            "subsample",
            "colsample_bytree",
            "reg_alpha",
            "reg_lambda",
            "random_state",
            "max_bins",
            "colsample_bylevel",
            "extra_trees",
            "cat_l2",
            "cat_smooth",
            "min_data_per_group",
            "max_cat_to_onehot",
        }
        unknown = sorted(set(params) - allowed)
        if unknown:
            raise ValueError(f"Unknown parameter(s): {', '.join(unknown)}")

        if (
            "neutralization" in params
            or "factor_neutralization_lambda" in params
            or "factor_penalty" in params
            or "neutralization_per_era" in params
            or "factor_exposure_transform" in params
            or "leaf_model" in params
        ):
            candidate_neutralization = _validate_neutralization(
                params.get("neutralization", self.neutralization)
            )
            candidate_factor_neutralization_lambda = float(
                params.get(
                    "factor_neutralization_lambda",
                    self.factor_neutralization_lambda,
                )
            )
            if (
                not math.isfinite(candidate_factor_neutralization_lambda)
                or candidate_factor_neutralization_lambda < 0.0
            ):
                raise ValueError("factor_neutralization_lambda must be finite and >= 0")
            candidate_factor_penalty = _validate_factor_penalty(
                params.get("factor_penalty", self.factor_penalty)
            )
            candidate_neutralization_per_era = _validate_neutralization_per_era(
                params.get("neutralization_per_era", self.neutralization_per_era)
            )
            candidate_factor_exposure_transform = str(
                params.get("factor_exposure_transform", self.factor_exposure_transform)
            )
            if candidate_factor_exposure_transform not in (
                "none",
                "center",
                "standardize",
            ):
                raise ValueError(
                    "factor_exposure_transform must be 'none', 'center', or 'standardize'"
                )
            candidate_leaf_model = str(params.get("leaf_model", self.leaf_model))
            if (
                candidate_neutralization not in ("split_penalty", "exposure_penalty")
                and candidate_factor_penalty != 0.0
            ):
                raise ValueError(
                    "factor_penalty is only valid with neutralization='split_penalty' or 'exposure_penalty'"
                )
            if (
                candidate_neutralization_per_era
                and candidate_neutralization != "exposure_penalty"
            ):
                raise ValueError(
                    "neutralization_per_era is only valid with neutralization='exposure_penalty'"
                )
            if (
                candidate_neutralization == "split_penalty"
                and candidate_leaf_model == "linear"
            ):
                raise ValueError(
                    "neutralization='split_penalty' requires leaf_model='constant'"
                )

        if "learning_rate" in params:
            self.learning_rate = _auto_rounds.validate_learning_rate(params["learning_rate"])

        if "max_depth" in params:
            self.max_depth = _validate_max_depth(params["max_depth"])

        if "n_estimators" in params:
            self.n_estimators = _auto_rounds.validate_n_estimators(params["n_estimators"])

        if "n_jobs" in params:
            self.n_jobs = _validate_n_jobs(params["n_jobs"])

        if "random_strength" in params:
            self.random_strength = _validate_random_strength(params["random_strength"])

        if "multiclass_strategy" in params:
            self.multiclass_strategy = _validate_multiclass_strategy(
                params["multiclass_strategy"]
            )
        if "multiclass_hessian" in params:
            self.multiclass_hessian = _validate_multiclass_hessian(
                params["multiclass_hessian"]
            )
        if "glm_hessian" in params:
            self.glm_hessian = _validate_glm_hessian(params["glm_hessian"])

        if "grn_strength" in params:
            self.grn_strength = _validate_grn_strength(params["grn_strength"])

        if "grn_form" in params:
            self.grn_form = _validate_grn_form(params["grn_form"])

        if "quantized_grad" in params:
            self.quantized_grad = _validate_quantized_grad(params["quantized_grad"])

        if "quantized_grad_bits" in params:
            self.quantized_grad_bits = _validate_quantized_grad_bits(
                params["quantized_grad_bits"]
            )

        if "multiclass_sketch" in params:
            self.multiclass_sketch = _validate_multiclass_sketch(params["multiclass_sketch"])
        if "multiclass_sketch_dim" in params:
            self.multiclass_sketch_dim = _validate_multiclass_sketch_dim(
                params["multiclass_sketch_dim"]
            )
        if "era_split_mode" in params:
            self.era_split_mode = _validate_era_split_mode(params["era_split_mode"])
        if "era_split_buckets" in params:
            self.era_split_buckets = _validate_era_split_buckets(
                params["era_split_buckets"]
            )
        if "era_split_min_eras" in params:
            self.era_split_min_eras = _validate_era_split_min_eras(
                params["era_split_min_eras"]
            )
        if "era_split_beta" in params:
            self.era_split_beta = _validate_era_split_beta(params["era_split_beta"])
        if "era_split_directional_power" in params:
            self.era_split_directional_power = _validate_era_split_directional_power(
                params["era_split_directional_power"]
            )
        if "era_screen_top_q" in params:
            self.era_screen_top_q = _validate_era_screen_top_q(
                params["era_screen_top_q"]
            )
        if "era_max_depth" in params:
            self.era_max_depth = _validate_era_max_depth(params["era_max_depth"])
        if "categorical_encoding_folds" in params:
            self.categorical_encoding_folds = _validate_categorical_encoding_folds(
                params["categorical_encoding_folds"]
            )
        if "benchmark_mode" in params:
            self.benchmark_mode = _validate_benchmark_mode(params["benchmark_mode"])
        if "benchmark_budget" in params:
            self.benchmark_budget = _validate_benchmark_budget(params["benchmark_budget"])
        if "benchmark_split_penalty" in params:
            self.benchmark_split_penalty = _validate_benchmark_split_penalty(
                params["benchmark_split_penalty"]
            )
        for _alias_name in (
            "num_leaves",
            "subsample",
            "colsample_bytree",
            "reg_alpha",
            "reg_lambda",
            "random_state",
            "max_bins",
        ):
            if _alias_name in params:
                setattr(self, _alias_name, params[_alias_name])

        if "row_subsample" in params:
            row_subsample = float(params["row_subsample"])
            if not (0.0 < row_subsample <= 1.0):
                raise ValueError("row_subsample must be in (0.0, 1.0]")
            self.row_subsample = row_subsample

        if "col_subsample" in params:
            col_subsample = float(params["col_subsample"])
            if not (0.0 < col_subsample <= 1.0):
                raise ValueError("col_subsample must be in (0.0, 1.0]")
            self.col_subsample = col_subsample

        if "colsample_bynode" in params:
            colsample_bynode = float(params["colsample_bynode"])
            if not (0.0 < colsample_bynode <= 1.0):
                raise ValueError("colsample_bynode must be in (0.0, 1.0]")
            self.colsample_bynode = colsample_bynode
        if "colsample_bylevel" in params:
            colsample_bylevel = float(params["colsample_bylevel"])
            if not (np.isfinite(colsample_bylevel) and 0.0 < colsample_bylevel <= 1.0):
                raise ValueError("colsample_bylevel must be in (0.0, 1.0]")
            self.colsample_bylevel = colsample_bylevel
        if "extra_trees" in params:
            if not isinstance(params["extra_trees"], (bool, np.bool_)):
                raise ValueError("extra_trees must be a bool")
            self.extra_trees = bool(params["extra_trees"])
        if "cat_l2" in params:
            cat_l2 = float(params["cat_l2"])
            if not (np.isfinite(cat_l2) and cat_l2 >= 0.0):
                raise ValueError("cat_l2 must be finite and >= 0.0")
            self.cat_l2 = cat_l2
        if "cat_smooth" in params:
            cat_smooth = float(params["cat_smooth"])
            if not (np.isfinite(cat_smooth) and cat_smooth >= 0.0):
                raise ValueError("cat_smooth must be finite and >= 0.0")
            self.cat_smooth = cat_smooth
        if "min_data_per_group" in params:
            v = params["min_data_per_group"]
            if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or int(v) < 1:
                raise ValueError("min_data_per_group must be an integer >= 1")
            self.min_data_per_group = int(v)
        if "max_cat_to_onehot" in params:
            v = params["max_cat_to_onehot"]
            if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or int(v) < 0:
                raise ValueError("max_cat_to_onehot must be an integer >= 0")
            self.max_cat_to_onehot = int(v)

        if "early_stopping_rounds" in params:
            if params["early_stopping_rounds"] is None:
                self.early_stopping_rounds = None
            else:
                early_stopping_rounds = int(params["early_stopping_rounds"])
                if early_stopping_rounds <= 0:
                    raise ValueError(
                        "early_stopping_rounds must be greater than 0 when set"
                    )
                self.early_stopping_rounds = early_stopping_rounds

        if "min_validation_improvement" in params:
            min_validation_improvement = float(params["min_validation_improvement"])
            if min_validation_improvement < 0.0:
                raise ValueError("min_validation_improvement must be >= 0")
            self.min_validation_improvement = min_validation_improvement

        if "min_data_in_leaf" in params:
            min_data_in_leaf = int(params["min_data_in_leaf"])
            if min_data_in_leaf <= 0:
                raise ValueError("min_data_in_leaf must be greater than 0")
            self.min_data_in_leaf = min_data_in_leaf

        if "lambda_l1" in params:
            lambda_l1 = float(params["lambda_l1"])
            if lambda_l1 < 0.0:
                raise ValueError("lambda_l1 must be >= 0")
            self.lambda_l1 = lambda_l1

        if "lambda_l2" in params:
            lambda_l2 = float(params["lambda_l2"])
            if lambda_l2 < 0.0:
                raise ValueError("lambda_l2 must be >= 0")
            self.lambda_l2 = lambda_l2

        if "min_child_hessian" in params:
            min_child_hessian = float(params["min_child_hessian"])
            if min_child_hessian < 0.0:
                raise ValueError("min_child_hessian must be >= 0")
            self.min_child_hessian = min_child_hessian

        if "min_split_gain" in params:
            min_split_gain = float(params["min_split_gain"])
            if not math.isfinite(min_split_gain) or min_split_gain < 0.0:
                raise ValueError("min_split_gain must be a finite value >= 0")
            self.min_split_gain = min_split_gain

        if "seed" in params:
            self.seed = int(params["seed"])

        if "deterministic" in params:
            self.deterministic = bool(params["deterministic"])

        if "continuous_binning_strategy" in params:
            strategy = str(params["continuous_binning_strategy"])
            if strategy not in _VALID_CONTINUOUS_BINNING_STRATEGIES:
                raise ValueError(
                    "continuous_binning_strategy must be one of: "
                    + ", ".join(sorted(_VALID_CONTINUOUS_BINNING_STRATEGIES))
                )
            if strategy != self.continuous_binning_strategy and self._is_fitted:
                self._reset_fitted_state()
            self.continuous_binning_strategy = strategy

        if "continuous_binning_max_bins" in params:
            max_bins = int(params["continuous_binning_max_bins"])
            if not (
                _MIN_CONTINUOUS_QUANTIZED_BINS
                <= max_bins
                <= (_MAX_CONTINUOUS_QUANTIZED_BIN + 1)
            ):
                raise ValueError(
                    "continuous_binning_max_bins must be in "
                    f"[{_MIN_CONTINUOUS_QUANTIZED_BINS}, {_MAX_CONTINUOUS_QUANTIZED_BIN + 1}]"
                )
            if max_bins != self.continuous_binning_max_bins and self._is_fitted:
                self._reset_fitted_state()
            self.continuous_binning_max_bins = max_bins

        if "quantile_sketch_max_rows" in params:
            sketch_max_rows = (
                int(params["quantile_sketch_max_rows"])
                if params["quantile_sketch_max_rows"] is not None
                else None
            )
            if sketch_max_rows is not None and sketch_max_rows <= 0:
                raise ValueError(
                    "quantile_sketch_max_rows must be greater than 0 when set"
                )
            if sketch_max_rows != self.quantile_sketch_max_rows and self._is_fitted:
                self._reset_fitted_state()
            self.quantile_sketch_max_rows = sketch_max_rows

        if "tail_bin_fraction" in params:
            tail_bin_fraction = _validate_tail_bin_fraction(params["tail_bin_fraction"])
            if tail_bin_fraction != self.tail_bin_fraction and self._is_fitted:
                self._reset_fitted_state()
            self.tail_bin_fraction = tail_bin_fraction

        if "feature_bundling" in params:
            feature_bundling = str(params["feature_bundling"])
            if feature_bundling not in {"off", "exact"}:
                raise ValueError("feature_bundling must be 'off' or 'exact'")
            if feature_bundling != self.feature_bundling and self._is_fitted:
                self._reset_fitted_state()
            self.feature_bundling = feature_bundling

        if "categorical_feature_index" in params:
            if params["categorical_feature_index"] is None:
                self.categorical_feature_index = None
            else:
                categorical_feature_index = int(params["categorical_feature_index"])
                if categorical_feature_index < 0:
                    raise ValueError("categorical_feature_index must be >= 0 when set")
                self.categorical_feature_index = categorical_feature_index

        if "categorical_feature_indices" in params:
            if params["categorical_feature_indices"] is None:
                self.categorical_feature_indices = None
            else:
                indices = params["categorical_feature_indices"]
                if not isinstance(indices, (list, tuple)):
                    raise TypeError("categorical_feature_indices must be a list of ints")
                int_indices = [int(i) for i in indices]
                for idx in int_indices:
                    if idx < 0:
                        raise ValueError(
                            "all values in categorical_feature_indices must be >= 0"
                        )
                if len(set(int_indices)) != len(int_indices):
                    raise ValueError(
                        "categorical_feature_indices must not contain duplicates"
                    )
                self.categorical_feature_indices = int_indices

        # Mutual exclusion check after both may have been set
        if self.categorical_feature_index is not None and self.categorical_feature_indices is not None:
            raise ValueError(
                "categorical_feature_index and categorical_feature_indices are mutually exclusive; use categorical_feature_indices for multiple columns"
            )

        if "training_policy" in params:
            training_policy = str(params["training_policy"])
            if training_policy not in {"auto", "manual"}:
                raise ValueError("training_policy must be 'auto' or 'manual'")
            self.training_policy = training_policy

        if "store_node_stats" in params:
            self.store_node_stats = bool(params["store_node_stats"])

        if "categorical_smoothing" in params:
            categorical_smoothing = float(params["categorical_smoothing"])
            if categorical_smoothing < 0.0:
                raise ValueError("categorical_smoothing must be >= 0")
            self.categorical_smoothing = categorical_smoothing

        if "categorical_min_samples_leaf" in params:
            categorical_min_samples_leaf = int(params["categorical_min_samples_leaf"])
            if categorical_min_samples_leaf <= 0:
                raise ValueError("categorical_min_samples_leaf must be greater than 0")
            self.categorical_min_samples_leaf = categorical_min_samples_leaf

        if "categorical_time_aware" in params:
            self.categorical_time_aware = bool(params["categorical_time_aware"])

        if "monotone_constraints" in params:
            mc = params["monotone_constraints"]
            if mc is not None:
                vals = mc.values() if isinstance(mc, dict) else mc
                for v in vals:
                    if int(v) not in (-1, 0, 1):
                        raise ValueError(
                            "monotone_constraints values must be -1, 0, or +1"
                        )
            self.monotone_constraints = mc

        if "feature_weights" in params:
            fw = params["feature_weights"]
            if fw is not None:
                vals = fw.values() if isinstance(fw, dict) else fw
                for w in vals:
                    if not math.isfinite(float(w)) or float(w) < 0.0:
                        raise ValueError(
                            "feature_weights values must be finite and >= 0"
                        )
            self.feature_weights = fw

        if "interaction_constraints" in params:
            ic = params["interaction_constraints"]
            if ic is None:
                self.interaction_constraints = None
            else:
                if not isinstance(ic, (list, tuple)):
                    raise TypeError(
                        "interaction_constraints must be a sequence of feature-index groups"
                    )
                if len(ic) > 64:
                    raise ValueError(
                        "interaction_constraints supports at most 64 groups "
                        f"(got {len(ic)})"
                    )
                normalized: list[list[int]] = []
                for gi, group in enumerate(ic):
                    if not isinstance(group, (list, tuple)) or len(group) == 0:
                        raise ValueError(
                            f"interaction_constraints group {gi} must be a non-empty "
                            "sequence of feature indices"
                        )
                    seen: set[int] = set()
                    canonical: list[int] = []
                    for f in group:
                        fi = int(f)
                        if fi < 0:
                            raise ValueError(
                                f"interaction_constraints group {gi} contains negative "
                                f"feature index {fi}"
                            )
                        if fi in seen:
                            raise ValueError(
                                f"interaction_constraints group {gi} contains duplicate "
                                f"feature index {fi}"
                            )
                        seen.add(fi)
                        canonical.append(fi)
                    normalized.append(canonical)
                self.interaction_constraints = normalized

        if "max_leaves" in params:
            if params["max_leaves"] is None:
                self.max_leaves = None
            else:
                ml = int(params["max_leaves"])
                if ml < 2:
                    raise ValueError("max_leaves must be >= 2 when set")
                self.max_leaves = ml

        if "tree_growth" in params:
            tg = str(params["tree_growth"])
            if tg not in {"level", "leaf", "symmetric"}:
                raise ValueError("tree_growth must be 'level', 'leaf', or 'symmetric'")
            self.tree_growth = tg

        if "warm_start" in params:
            self.warm_start = bool(params["warm_start"])

        if "objective" in params:
            obj = params["objective"]
            if obj is not None and not callable(obj) and not isinstance(obj, str):
                raise TypeError("objective must be a string, a callable, or None")
            self.objective = obj

        if "max_cat_threshold" in params:
            mct = int(params["max_cat_threshold"])
            if mct < 0:
                raise ValueError("max_cat_threshold must be >= 0")
            self.max_cat_threshold = mct

        if "training_mode" in params:
            tm = str(params["training_mode"])
            if tm not in ("auto", "manual", "morph"):
                raise ValueError(
                    f"training_mode must be 'auto', 'manual', or 'morph', got {tm!r}"
                )
            self.training_mode = tm

        if "morph_rate" in params:
            mr = float(params["morph_rate"])
            if not (0.0 <= mr <= 1.0):
                raise ValueError("morph_rate must be in [0.0, 1.0]")
            self.morph_rate = mr

        if "evolution_pressure" in params:
            ep = float(params["evolution_pressure"])
            if not (0.0 <= ep <= 1.0):
                raise ValueError("evolution_pressure must be in [0.0, 1.0]")
            self.evolution_pressure = ep

        if "morph_warmup_iters" in params:
            mwi = int(params["morph_warmup_iters"])
            if mwi < 0:
                raise ValueError("morph_warmup_iters must be >= 0")
            self.morph_warmup_iters = mwi

        if "info_score_weight" in params:
            isw = float(params["info_score_weight"])
            if not (0.0 <= isw <= 1.0):
                raise ValueError("info_score_weight must be in [0.0, 1.0]")
            self.info_score_weight = isw

        if "depth_penalty_base" in params:
            dpb = float(params["depth_penalty_base"])
            if not (0.0 < dpb <= 1.0):
                raise ValueError("depth_penalty_base must be in (0.0, 1.0]")
            self.depth_penalty_base = dpb

        if "balance_penalty" in params:
            self.balance_penalty = bool(params["balance_penalty"])

        if "lr_schedule" in params:
            lrs = str(params["lr_schedule"])
            if lrs not in ("constant", "warmup_cosine"):
                raise ValueError(
                    f"lr_schedule must be 'constant' or 'warmup_cosine', got {lrs!r}"
                )
            self.lr_schedule = lrs

        if "lr_warmup_frac" in params:
            lwf = float(params["lr_warmup_frac"])
            if not (0.0 <= lwf <= 1.0):
                raise ValueError("lr_warmup_frac must be in [0.0, 1.0]")
            self.lr_warmup_frac = lwf

        if "leaf_model" in params:
            lm = str(params["leaf_model"])
            if lm not in ("constant", "linear"):
                raise ValueError(
                    f"leaf_model must be 'constant' or 'linear', got {lm!r}"
                )
            self.leaf_model = lm

        if "pl_split_candidates" in params:
            self.pl_split_candidates = _validate_pl_split_candidates(
                params["pl_split_candidates"]
            )

        if "leaf_solver" in params:
            ls = str(params["leaf_solver"])
            if ls not in ("standard", "dro"):
                raise ValueError(
                    f"leaf_solver must be 'standard' or 'dro', got {ls!r}"
                )
            self.leaf_solver = ls

        if "dro_radius" in params:
            dr = float(params["dro_radius"])
            if not math.isfinite(dr) or dr < 0.0:
                raise ValueError("dro_radius must be finite and >= 0")
            self.dro_radius = dr

        if "dro_metric" in params:
            dm = str(params["dro_metric"])
            if dm != "wasserstein":
                raise ValueError(f"dro_metric must be 'wasserstein', got {dm!r}")
            self.dro_metric = dm

        if "neutralization" in params:
            self.neutralization = _validate_neutralization(params["neutralization"])

        if "factor_neutralization_lambda" in params:
            fnl = float(params["factor_neutralization_lambda"])
            if not math.isfinite(fnl) or fnl < 0.0:
                raise ValueError("factor_neutralization_lambda must be finite and >= 0")
            self.factor_neutralization_lambda = fnl

        if "factor_penalty" in params:
            self.factor_penalty = _validate_factor_penalty(params["factor_penalty"])

        if "neutralization_per_era" in params:
            self.neutralization_per_era = _validate_neutralization_per_era(
                params["neutralization_per_era"]
            )

        if "factor_exposure_transform" in params:
            fet = str(params["factor_exposure_transform"])
            if fet not in ("none", "center", "standardize"):
                raise ValueError(
                    "factor_exposure_transform must be 'none', 'center', or 'standardize'"
                )
            self.factor_exposure_transform = fet

        if "boosting_mode" in params:
            bm = str(params["boosting_mode"])
            if bm not in _VALID_BOOSTING_MODES:
                raise ValueError(
                    "boosting_mode must be one of: "
                    + ", ".join(sorted(_VALID_BOOSTING_MODES))
                )
            self.boosting_mode = bm
        if "goss_top_rate" in params:
            r = float(params["goss_top_rate"])
            if not (0.0 < r < 1.0):
                raise ValueError("goss_top_rate must be in (0, 1)")
            self.goss_top_rate = r
        if "goss_other_rate" in params:
            r = float(params["goss_other_rate"])
            if not (0.0 < r < 1.0):
                raise ValueError("goss_other_rate must be in (0, 1)")
            self.goss_other_rate = r
        if "dart_drop_rate" in params:
            r = float(params["dart_drop_rate"])
            if not (0.0 < r < 1.0):
                raise ValueError("dart_drop_rate must be in (0, 1)")
            self.dart_drop_rate = r
        if "dart_max_drop" in params:
            d = int(params["dart_max_drop"])
            if d < 1:
                raise ValueError("dart_max_drop must be >= 1")
            self.dart_max_drop = d
        if "dart_normalize_type" in params:
            n = str(params["dart_normalize_type"])
            if n not in {"tree", "forest"}:
                raise ValueError(
                    "dart_normalize_type must be 'tree' or 'forest', "
                    f"got {n!r}"
                )
            self.dart_normalize_type = n
        if "dart_sample_type" in params:
            s = str(params["dart_sample_type"])
            if s not in {"uniform", "weighted"}:
                raise ValueError(
                    "dart_sample_type must be 'uniform' or 'weighted', "
                    f"got {s!r}"
                )
            self.dart_sample_type = s
        if "dart_skip_drop" in params:
            value = float(params["dart_skip_drop"])
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(
                    "dart_skip_drop must be a finite value in [0.0, 1.0], "
                    f"got {params['dart_skip_drop']!r}"
                )
            self.dart_skip_drop = value
        if "mvs_reg" in params:
            self.mvs_reg = _validate_mvs_reg(params["mvs_reg"])
        if "bagging_temperature" in params:
            self.bagging_temperature = _validate_bagging_temperature(
                params["bagging_temperature"]
            )
        if "tweedie_variance_power" in params:
            v = float(params["tweedie_variance_power"])
            self.tweedie_variance_power = v
        if "poisson_max_delta_step" in params:
            v = float(params["poisson_max_delta_step"])
            if not math.isfinite(v) or v < 0.0:
                raise ValueError("poisson_max_delta_step must be finite and >= 0")
            self.poisson_max_delta_step = v
        if "quantile_alpha" in params:
            qa = float(params["quantile_alpha"])
            _validate_quantile_alpha(qa)
            self.quantile_alpha = qa
        if "huber_delta" in params:
            self.huber_delta = _validate_huber_delta(params["huber_delta"])
        if "path_smooth" in params:
            self.path_smooth = _validate_path_smooth(params["path_smooth"])
        # Cross-field validation for goss top+other rates.
        if self.boosting_mode == "goss" and (
            self.goss_top_rate + self.goss_other_rate > 1.0
        ):
            raise ValueError(
                "boosting_mode='goss' requires goss_top_rate + goss_other_rate <= 1.0"
            )
        # PR #41 review C3: cross-field validation for Tweedie variance
        # power.  The constructor rejects out-of-range powers when
        # `objective='tweedie'`; set_params must do the same regardless of
        # whether the objective, the power, or both change in this call —
        # otherwise sklearn-style updates leave the estimator in a state
        # the constructor would have refused, and the failure only
        # surfaces from the native bridge much later.
        post_objective = self._objective_name()
        if post_objective == "tweedie":
            v = self.tweedie_variance_power
            if not isinstance(v, (int, float)) or not (1.0 < float(v) < 2.0):
                raise ValueError(
                    "tweedie_variance_power must satisfy 1 < p < 2 when "
                    f"objective='tweedie' (got {v!r})"
                )
        if post_objective == "quantile":
            _validate_quantile_alpha(self.quantile_alpha)

        # Cross-field validation: leaf growth requires max_leaves
        if self.tree_growth == "leaf" and self.max_leaves is None:
            raise ValueError("max_leaves must be set when tree_growth='leaf'")
        if self.tree_growth == "symmetric":
            if self.monotone_constraints and any(
                int(c) != 0 for c in self.monotone_constraints
            ):
                raise ValueError(
                    "tree_growth='symmetric' is not supported with active monotone_constraints"
                )
            if self.interaction_constraints:
                raise ValueError(
                    "tree_growth='symmetric' is not supported with interaction_constraints"
                )
            if self.leaf_model == "linear":
                raise ValueError(
                    "tree_growth='symmetric' is not supported with leaf_model='linear'"
                )
            if self.era_split_mode != "none":
                raise ValueError(
                    "tree_growth='symmetric' is not supported with era_split_mode"
                )
            if self.neutralization == "split_penalty":
                raise ValueError(
                    "tree_growth='symmetric' is not supported with neutralization='split_penalty'"
                )

        # Cross-field validation: lr_warmup_frac is only meaningful with
        # lr_schedule="warmup_cosine". Reject any non-default value with a
        # constant schedule (matches __init__ and the Rust-side contract).
        if self.lr_schedule != "warmup_cosine" and self.lr_warmup_frac != 0.1:
            raise ValueError(
                f"lr_warmup_frac={self.lr_warmup_frac} is only valid with "
                f"lr_schedule='warmup_cosine'; got lr_schedule='{self.lr_schedule}'"
            )

        if self.leaf_solver == "dro" and self.leaf_model != "constant":
            raise ValueError(
                "leaf_solver='dro' requires leaf_model='constant'"
            )
        if (
            self.neutralization not in ("split_penalty", "exposure_penalty")
            and self.factor_penalty != 0.0
        ):
            raise ValueError(
                "factor_penalty is only valid with neutralization='split_penalty' or 'exposure_penalty'"
            )
        if self.neutralization_per_era and self.neutralization != "exposure_penalty":
            raise ValueError(
                "neutralization_per_era is only valid with neutralization='exposure_penalty'"
            )
        if self.neutralization == "split_penalty" and self.leaf_model == "linear":
            raise ValueError(
                "neutralization='split_penalty' requires leaf_model='constant'"
            )

        return self

    def set_params(self, **params: object) -> "_GBMEstimatorCore":
        """Assign known estimator parameters without validating their values."""
        if not params:
            return self

        valid_params = self.get_params(deep=True)
        nested_params: dict[str, dict[str, object]] = {}
        invalidate_fitted_state = False
        fitted_sensitive_params = {
            "continuous_binning_strategy",
            "continuous_binning_max_bins",
            "quantile_sketch_max_rows",
            "tail_bin_fraction",
            "feature_bundling",
            "era_split_mode",
            "era_split_buckets",
            "era_split_min_eras",
            "era_split_beta",
            "era_split_directional_power",
            "era_screen_top_q",
            "era_max_depth",
        }
        for full_name, value in params.items():
            name, delimiter, nested_name = full_name.partition("__")
            if name not in valid_params:
                valid_names = ", ".join(sorted(valid_params))
                raise ValueError(
                    f"Invalid parameter {name!r} for estimator {self!r}. "
                    f"Valid parameters are: {valid_names}."
                )
            if delimiter:
                nested_params.setdefault(name, {})[nested_name] = value
            else:
                if (
                    self._is_fitted
                    and name in fitted_sensitive_params
                    and getattr(self, name) != value
                ):
                    invalidate_fitted_state = True
                setattr(self, name, value)

        for name, nested in nested_params.items():
            valid_params[name].set_params(**nested)
        if invalidate_fitted_state:
            self._reset_fitted_state()
        return self

    def _validate_hyperparameters(self) -> None:
        """Apply the established parameter contract without mutating ``self``."""
        probe = _GBMEstimatorCore.__new__(_GBMEstimatorCore)
        probe._initialize_validation_probe()
        probe._validate_parameter_updates(
            **_GBMEstimatorCore.get_params(self, deep=False)
        )

    @contextlib.contextmanager
    def _applied_alias_overrides(self):
        """Temporarily map LightGBM/XGBoost/sklearn migration aliases onto canonical attributes during fit."""
        if getattr(self, "_alias_overrides_active", False):
            yield
            return
        alias_specs = (
            ("num_leaves", "max_leaves", None),
            ("subsample", "row_subsample", 1.0),
            ("colsample_bytree", "col_subsample", 1.0),
            ("reg_alpha", "lambda_l1", 0.0),
            ("reg_lambda", "lambda_l2", 0.0),
            ("random_state", "seed", 0),
            ("max_bins", "continuous_binning_max_bins", 256),
        )
        saved: dict[str, object] = {}
        try:
            for alias_name, canonical_name, default_val in alias_specs:
                alias_val = getattr(self, alias_name, None)
                if alias_val is None:
                    continue
                if alias_name == "random_state":
                    if isinstance(alias_val, np.random.RandomState):
                        resolved: object = int(alias_val.randint(0, 2**31 - 1))
                    elif isinstance(alias_val, np.random.Generator):
                        resolved = int(alias_val.integers(0, 2**31 - 1))
                    elif isinstance(alias_val, (int, np.integer)) and not isinstance(
                        alias_val, (bool, np.bool_)
                    ):
                        resolved = int(alias_val)
                    else:
                        raise ValueError(
                            "random_state must be an integer, RandomState, Generator, or None"
                        )
                else:
                    resolved = alias_val
                current = getattr(self, canonical_name)
                if current != default_val and current != resolved:
                    raise ValueError(
                        f"cannot specify both '{alias_name}' ({alias_val!r}) and "
                        f"'{canonical_name}' ({current!r}) with conflicting values"
                    )
                saved[canonical_name] = current
                setattr(self, canonical_name, resolved)
            self._alias_overrides_active = True
            yield
        finally:
            self.__dict__.pop("_alias_overrides_active", None)
            for canonical_name, original in saved.items():
                setattr(self, canonical_name, original)

    def fit(
        self,
        X: object,
        y: object,
        *,
        sample_weight: object | None = None,
        eval_set: tuple[object, object] | None = None,
        eval_sample_weight: object | None = None,
        group: object | None = None,
        eval_group: object | None = None,
        eval_time_index: object | None = None,
        categorical_feature_values: object | None = None,
        categorical_feature_values_list: object | None = None,
        time_index: object | None = None,
        eras: object | None = None,
        init_model: "GBMRegressor | None" = None,
        eval_metric: object | None = None,
        factor_exposures: object | None = None,
        time_limit: float | None = None,
        callbacks: object | None = None,
        benchmark: object | None = None,
        init_score: object | None = None,
        eval_init_score: object | None = None,
    ) -> "GBMRegressor":
        """Fit with an optional positive wall-clock budget in seconds.

        ``time_limit=None`` leaves training unrestricted. The budget includes
        input preparation and automatic-round phases, and is checked at native
        complete-round boundaries; an individual round can overrun it.
        ``eval_set`` is used directly for automatic rounds when supplied.

        ``callbacks`` is a callable or list of callables called after every
        boosting round with an :class:`alloygbm.callbacks.CallbackEnv`
        (round, training/validation loss, custom metric, phase). A truthy
        return value stops training; an exception aborts ``fit`` and
        propagates unchanged (``optuna.TrialPruned`` included). Callbacks
        never change what a round trains. See :mod:`alloygbm.callbacks`.

        ``benchmark`` is an optional 1-D ``(n_samples,)`` or 2-D
        ``(n_samples, n_benchmarks)`` array of existing predictions used when
        ``benchmark_mode`` is ``"leaf"``, ``"split"``, or ``"both"`` (with
        periods taken from ``eras``, falling back to ``time_index``, or a
        single period if both are omitted). Controlled by ``benchmark_budget``
        and ``benchmark_split_penalty``. Not needed at prediction time.

        ``init_score`` supplies external raw margins, one per row for
        single-output models or shape ``(n_rows, n_classes)`` for multiclass.
        Supply corresponding ``eval_init_score`` margins with ``eval_set``.
        Predictions contain the learned contribution; add the external margin
        before applying the objective's inverse link. Warm starts are unsupported
        with external margins. Automatic rounds without ``eval_set`` use the
        fixed-round fallback when initial margins are supplied.
        """
        if eval_init_score is not None and eval_set is None:
            raise ValueError("eval_init_score requires eval_set to be provided")
        if eval_set is not None and (init_score is None) != (eval_init_score is None):
            raise ValueError("init_score and eval_init_score must both be supplied with eval_set")
        callbacks = validate_callbacks(callbacks)
        X = self._coerce_sparse_matrix(X)
        if eval_set is not None:
            eval_X, eval_y = eval_set
            eval_set = (self._coerce_sparse_matrix(eval_X), eval_y)
        with self._applied_alias_overrides(), fit_budget(time_limit), fit_callbacks(self, callbacks):
            try:
                return self._fit_with_auto_rounds(
                    X, y,
                    sample_weight=sample_weight,
                    eval_set=eval_set,
                    eval_sample_weight=eval_sample_weight,
                    group=group,
                    eval_group=eval_group,
                    eval_time_index=eval_time_index,
                    categorical_feature_values=categorical_feature_values,
                    categorical_feature_values_list=categorical_feature_values_list,
                    time_index=time_index,
                    eras=eras,
                    init_model=init_model,
                    eval_metric=eval_metric,
                    factor_exposures=factor_exposures,
                    benchmark=benchmark,
                    init_score=init_score,
                    eval_init_score=eval_init_score,
                )
            except TimeoutError:
                self._reset_fitted_state()
                raise
            except BaseException:
                if callback_raised():
                    # A callback aborted the fit (e.g. optuna.TrialPruned):
                    # don't leave a half-trained model behind.
                    self._reset_fitted_state()
                raise

    def _fit_with_auto_rounds(
        self,
        X: object,
        y: object,
        *,
        sample_weight: object | None = None,
        eval_set: tuple[object, object] | None = None,
        eval_sample_weight: object | None = None,
        group: object | None = None,
        eval_group: object | None = None,
        eval_time_index: object | None = None,
        categorical_feature_values: object | None = None,
        categorical_feature_values_list: object | None = None,
        time_index: object | None = None,
        eras: object | None = None,
        init_model: "GBMRegressor | None" = None,
        eval_metric: object | None = None,
        factor_exposures: object | None = None,
        benchmark: object | None = None,
        init_score: object | None = None,
        eval_init_score: object | None = None,
    ) -> "GBMRegressor":
        """Fit native-backed regression model artifact state.

        With ``n_estimators="auto"`` (the default) the round count is chosen
        by early stopping: on ``eval_set`` when one is given, otherwise on a
        seeded internal holdout followed by a refit on every row. See
        ``auto_rounds_`` after fitting for what was chosen.

        Parameters
        ----------
        time_index : array-like of int or None, optional
            Period of each row (era, day, week...). With
            ``n_estimators="auto"``, the holdout that picks the round count
            becomes the newest periods instead of random rows. Also feeds
            ``categorical_time_aware`` encoding.
        init_model : GBMRegressor or None, optional
            A previously fitted model to continue training from (warm-start).
            When provided, training resumes from this model's trees and
            ``n_estimators`` additional rounds are trained. If ``warm_start=True``
            is set on the estimator, the model's own previous state is used
            instead. ``init_model`` takes priority over ``warm_start``.
        eval_metric : callable or None, optional
            Custom evaluation metric callable. The function signature must be
            ``(y_true: np.ndarray, y_pred: np.ndarray) -> (name, value, higher_is_better)``
            where *name* is a string, *value* is a float, and *higher_is_better*
            is a bool.  When provided together with ``eval_set``, the metric is
            evaluated after each boosting round and can drive early stopping
            (instead of the built-in loss) when ``early_stopping_rounds`` is set.
        """
        self._validate_hyperparameters()
        fit_kwargs = {
            "sample_weight": sample_weight,
            "eval_set": eval_set,
            "eval_sample_weight": eval_sample_weight,
            "group": group,
            "eval_group": eval_group,
            "eval_time_index": eval_time_index,
            "categorical_feature_values": categorical_feature_values,
            "categorical_feature_values_list": categorical_feature_values_list,
            "time_index": time_index,
            "eras": eras,
            "init_model": init_model,
            "eval_metric": eval_metric,
            "factor_exposures": factor_exposures,
            "benchmark": benchmark,
            "init_score": init_score,
            "eval_init_score": eval_init_score,
        }
        targets = (
            np.asarray(self._validate_targets(y))
            if self.n_estimators == _auto_rounds.AUTO
            else None
        )
        mode = self._auto_rounds_mode(targets, fit_kwargs)
        self._check_benchmark_fit_inputs(X, y, benchmark, mode)
        if mode == _auto_rounds.MODE_HOLDOUT:
            self._check_holdout_inputs(X, targets, fit_kwargs)
            validated_holdout_eras = (
                self._validate_eras(eras, len(targets)) if eras is not None else None
            )
            holdout_time_index = (
                time_index
                if time_index is not None
                else (
                    validated_holdout_eras
                    if self.era_split_mode != "none" or self.benchmark_mode != "none"
                    else None
                )
            )
            split = self._auto_rounds_split(targets, group, holdout_time_index)
            if split is not None and not self._split_has_weight_on_both_sides(
                sample_weight, split
            ):
                split = None
            if split is not None:
                return self._fit_auto_rounds_holdout(X, targets, fit_kwargs, split)
            mode = _auto_rounds.MODE_LEGACY
        learning_rate = self._resolved_learning_rate(mode, init_model)
        if mode == _auto_rounds.MODE_EVAL_SET:
            rounds = self._auto_round_cap()
            patience = self.early_stopping_rounds or _auto_rounds.AUTO_PATIENCE
        elif mode == _auto_rounds.MODE_LEGACY:
            rounds, patience = _auto_rounds.LEGACY_N_ESTIMATORS, self.early_stopping_rounds
            if self.n_estimators == _auto_rounds.AUTO and eval_set is None:
                # Without eval_set, early_stopping_rounds only set the holdout's
                # patience; with no holdout there is nothing to stop on.
                patience = None
                if (
                    self.training_policy == "auto"
                    and targets is not None
                    and len(targets) >= _auto_rounds.AUTO_MIN_ROWS
                ):
                    warnings.warn(
                        "n_estimators='auto' fell back to 100 fixed rounds because "
                        "holdout auto-rounds is not supported for this configuration; "
                        "pass an explicit n_estimators or eval_set to control rounds.",
                        UserWarning,
                        stacklevel=3,
                    )
        else:
            rounds, patience = self.n_estimators, self.early_stopping_rounds
        with self._round_overrides(rounds, learning_rate, patience):
            self._fit_once(X, y, **fit_kwargs)
        self.learning_rate_ = learning_rate
        self.auto_rounds_ = {"mode": mode, "learning_rate": learning_rate}
        if mode == _auto_rounds.MODE_EVAL_SET:
            self.auto_rounds_.update(round_cap=rounds, patience=patience)
        return self

    # ── Automatic rounds (n_estimators="auto") ──────────────────────────

    def _auto_rounds_mode(self, targets: np.ndarray | None, fit_kwargs: dict) -> str:
        """How this fit picks its round count; see ``_auto_rounds``."""
        if self.n_estimators != _auto_rounds.AUTO:
            return _auto_rounds.MODE_EXPLICIT
        continues_training = fit_kwargs["init_model"] is not None or (
            self.warm_start and self._is_fitted
        )
        unsupported = (
            self.training_policy != "auto"
            or continues_training
            or callable(getattr(self, "objective", None))
            or self.boosting_mode == "dart"
            or self.training_mode == "morph"
            or self.lr_schedule != "constant"
        )
        if unsupported:
            return _auto_rounds.MODE_LEGACY
        if fit_kwargs["eval_set"] is not None:
            return _auto_rounds.MODE_EVAL_SET
        holdout_unsupported = (
            self.neutralization != "none"
            or fit_kwargs["factor_exposures"] is not None
            or fit_kwargs.get("init_score") is not None
            or self.categorical_time_aware
            or len(targets) < _auto_rounds.AUTO_MIN_ROWS
        )
        return _auto_rounds.MODE_LEGACY if holdout_unsupported else _auto_rounds.MODE_HOLDOUT

    def _auto_rounds_split(
        self, targets: np.ndarray, group: object | None, time_index: object | None = None
    ) -> tuple[np.ndarray, np.ndarray] | None:
        row_count = len(targets)
        class_labels = None
        group_ids = None
        if group is not None:
            group_ids = np.asarray(self._validate_group(group, row_count))
        if time_index is not None:
            # The fit is a forecast of later periods, so its round count is
            # tuned on the newest ones, not on a random sample of the past.
            return _auto_rounds.time_holdout_split(
                np.asarray(self._validate_time_index(time_index, row_count)),
                _auto_rounds.AUTO_VALIDATION_FRACTION,
                group_ids=group_ids,
            )
        if group_ids is None and self._objective_name() in (
            "binary_crossentropy",
            "multiclass_softmax",
        ):
            class_labels = targets
        return _auto_rounds.holdout_split(
            row_count,
            _auto_rounds.AUTO_VALIDATION_FRACTION,
            int(self.seed),
            class_labels=class_labels,
            group_ids=group_ids,
        )

    def _check_holdout_inputs(self, X: object, targets: np.ndarray, fit_kwargs: dict) -> None:
        """Reject bad inputs before the holdout pass, not after it.

        The holdout fit supplies its own ``eval_set``, so the full-data checks
        in ``_fit_once`` would otherwise only run at the refit.
        """
        for name in ("eval_sample_weight", "eval_group", "eval_time_index", "eval_metric"):
            if fit_kwargs[name] is not None:
                raise ValueError(f"{name} requires eval_set to be provided")
        if hasattr(X, "shape") and len(getattr(X, "shape")) > 0:
            x_rows = int(X.shape[0])
        elif hasattr(X, "__len__"):
            x_rows = len(X)
        else:
            x_rows = int(np.asarray(X).shape[0])
        if x_rows != len(targets):
            raise ValueError("X and y must contain the same number of rows")

    def _split_has_weight_on_both_sides(
        self, sample_weight: object | None, split: tuple[np.ndarray, np.ndarray]
    ) -> bool:
        """Whether both holdout partitions keep some positive sample weight.

        Zero-weight rows are valid, so a dataset with few weighted rows can
        leave one side of the split with no weight at all; the fit then keeps
        the fixed defaults instead.
        """
        if sample_weight is None:
            return True
        train_idx, valid_idx = split
        weights = np.asarray(
            self._validate_sample_weight(sample_weight, len(train_idx) + len(valid_idx)),
            dtype=float,
        )
        return bool(weights[train_idx].sum() > 0.0 and weights[valid_idx].sum() > 0.0)

    def _take_rows(self, values: object, indices: np.ndarray) -> object:
        """Row subset of an array-like, keeping DataFrames as DataFrames."""
        if values is None:
            return None
        if hasattr(values, "iloc") or isinstance(values, np.ndarray):
            return _auto_rounds.take_rows(values, indices)
        if hasattr(values, "__array__"):
            return _auto_rounds.take_rows(np.asarray(values), indices)
        rows = self._coerce_sequence_like(values, "X")
        return _auto_rounds.take_rows(rows, indices)

    def _early_stopping_relative_kwargs(self) -> dict:
        """Native kwargs for the holdout pass's relative early stopping.

        Empty outside that pass, so ordinary fits call the native trainer
        exactly as before.
        """
        tolerance = getattr(self, "_holdout_relative_tolerance", 0.0)
        if not tolerance or self.early_stopping_rounds is None:
            return {}
        return {"early_stopping_relative_tolerance": float(tolerance)}

    def _resolved_max_depth(self) -> int:
        """The depth a fit uses: an explicit ``max_depth``, or the auto choice.

        ``"auto"`` picks 4 for regression-family objectives (squared error,
        GLM, quantile, custom) under ``training_policy="auto"`` with standard
        training and constant leaves, and 6 otherwise: classification,
        ranking, the manual policy, MorphBoost and linear leaves keep the
        depth they always had.
        """
        depth = getattr(self, "max_depth", DEFAULT_MAX_DEPTH)
        if depth is None or depth != AUTO_MAX_DEPTH:
            return depth  # type: ignore[return-value]
        regression = (
            not getattr(self, "_is_classifier_estimator", False)
            and self._objective_name() in _REGRESSION_FAMILY_OBJECTIVES
            and self.training_policy == "auto"
            and self.training_mode != "morph"
            and self.leaf_model == "constant"
        )
        return AUTO_MAX_DEPTH_REGRESSION if regression else DEFAULT_MAX_DEPTH

    def _split_noise_kwargs(self) -> dict:
        """Native kwargs for an explicit ``random_strength``.

        Empty when it is ``None``, so the training policy decides and the
        native trainer is called exactly as before.
        """
        if self.random_strength is None:
            return {}
        return {"split_noise_strength": float(self.random_strength)}

    def _multiclass_strategy_kwargs(self) -> dict:
        """Native kwargs for a non-default ``multiclass_strategy`` or
        ``multiclass_hessian``.

        Empty for the defaults, so the native trainer is called exactly as
        before.
        """
        kwargs = {}
        strategy = getattr(self, "multiclass_strategy_", None) or "per_class_trees"
        if strategy != "per_class_trees":
            kwargs["multiclass_strategy"] = strategy
        if self.multiclass_hessian != "diagonal":
            kwargs["multiclass_hessian"] = self.multiclass_hessian
        if strategy == "vector_leaves" and self.multiclass_sketch != "none":
            kwargs["multiclass_sketch"] = self.multiclass_sketch
            kwargs["multiclass_sketch_dim"] = int(self.multiclass_sketch_dim)
        return kwargs

    def _auto_round_cap(self) -> int:
        """Round cap for ``n_estimators="auto"``.

        A vector-leaf round fits all classes with one shared tree and needs
        about twice as many rounds as per-class trees, so it gets twice the
        cap.
        """
        if getattr(self, "multiclass_strategy_", None) == "vector_leaves":
            return 2 * _auto_rounds.AUTO_ROUND_CAP
        return _auto_rounds.AUTO_ROUND_CAP

    def _resolve_multiclass_strategy(self, rows: int, features: int, classes: int) -> str:
        """The ``multiclass_strategy`` a multiclass fit uses.

        An explicit strategy is used as given. ``"auto"`` picks
        ``"vector_leaves"`` only under ``training_policy="auto"``, when the
        fit uses nothing vector leaves do not support, and when the data is
        large enough for one shared tree per round to beat per-class trees
        (see ``_prefers_vector_leaves``). ``multiclass_hessian=
        "full"`` and a ``multiclass_sketch`` need vector leaves, so they
        select them whenever they are supported.
        """
        if self.multiclass_strategy == "per_class_trees" and self.multiclass_sketch != "none":
            raise ValueError(
                "multiclass_sketch scores the splits of vector-leaf trees; use "
                "multiclass_strategy='vector_leaves' or 'auto', or multiclass_sketch='none'"
            )
        if self.multiclass_strategy != "auto":
            return self.multiclass_strategy
        supported = not (
            self.training_mode == "morph"
            or self.path_smooth > 0.0
            or self.extra_trees
            or self.leaf_model == "linear"
            or self.leaf_solver == "dro"
            or self.neutralization == "split_penalty"
            or self.interaction_constraints
            or (self.max_cat_threshold > 0 and self.categorical_feature_indices)
            or self.era_split_mode != "none"
        )
        if not supported:
            return "per_class_trees"
        if self.multiclass_hessian == "full" or self.multiclass_sketch != "none":
            return "vector_leaves"
        if self.training_policy != "auto":
            return "per_class_trees"
        if _prefers_vector_leaves(rows, features, classes):
            return "vector_leaves"
        return "per_class_trees"

    def _leaf_math_kwargs(self) -> dict:
        """Native kwargs for the opt-in ``glm_hessian``, GRN and
        ``quantized_grad`` parameters.

        Only non-default values are passed, so default fits call the native
        trainer exactly as before.
        """
        kwargs: dict = {}
        if self.glm_hessian != "exact":
            kwargs["glm_hessian"] = self.glm_hessian
        if self.grn_strength > 0.0:
            kwargs["grn_strength"] = float(self.grn_strength)
            kwargs["grn_form"] = self.grn_form
        if self.quantized_grad:
            unsupported = [
                name
                for name, active in (
                    ("leaf_solver='dro'", self.leaf_solver == "dro"),
                    ("leaf_model='linear'", self.leaf_model == "linear"),
                    ("training_mode='morph'", self.training_mode == "morph"),
                )
                if active
            ]
            if unsupported:
                raise ValueError(
                    f"quantized gradients are not supported with {unsupported[0]}"
                )
            kwargs["quantized_grad_bits"] = int(self.quantized_grad_bits)
        return kwargs

    def _era_split_kwargs(
        self,
        validated_eras: list[int] | None,
        validated_time_index: list[int] | None,
    ) -> dict:
        """Native kwargs for opt-in Era Splitting / Directional Era Splitting.

        Returns an empty dict when ``era_split_mode == "none"`` so default fits
        keep calling the native bridge identically.
        """
        if self.era_split_mode == "none":
            return {}
        if self.leaf_model == "linear":
            raise ValueError(
                "era_split_mode is not supported with leaf_model='linear'"
            )
        if self.training_mode == "morph":
            raise ValueError(
                "era_split_mode is not supported with training_mode='morph'"
            )
        if self.neutralization == "split_penalty" and float(self.factor_penalty) > 0.0:
            raise ValueError(
                "era_split_mode is not supported with neutralization='split_penalty' and factor_penalty > 0"
            )
        if self.quantized_grad:
            raise ValueError(
                "era_split_mode is not supported with quantized gradients"
            )
        if self.leaf_solver == "dro" and float(self.dro_radius) > 0.0:
            raise ValueError(
                "era_split_mode is not supported with leaf_solver='dro' and dro_radius > 0"
            )
        effective_eras = (
            validated_eras if validated_eras is not None else validated_time_index
        )
        if effective_eras is None:
            raise ValueError(
                "era_split_mode requires 'eras' or 'time_index' to be provided in fit()"
            )
        return {
            "era_split_mode": self.era_split_mode,
            "era_split_buckets": int(self.era_split_buckets),
            "era_split_min_eras": int(self.era_split_min_eras),
            "era_split_beta": float(self.era_split_beta),
            "era_split_directional_power": float(self.era_split_directional_power),
            "era_screen_top_q": self.era_screen_top_q,
            "era_max_depth": self.era_max_depth,
            "eras": effective_eras,
        }

    def _check_benchmark_fit_inputs(
        self, X: object, y: object, benchmark: object | None, mode: str
    ) -> None:
        """Early checks so row slicing and repeats never see a bad benchmark."""
        if benchmark is None or _validate_benchmark_mode(self.benchmark_mode) == "none":
            return
        rows = len(y) if hasattr(y, "__len__") else None  # type: ignore[arg-type]
        bench_rows = np.asarray(benchmark).shape[0] if np.ndim(benchmark) else 0
        if rows is not None and bench_rows != rows:
            raise ValueError(f"benchmark has {bench_rows} rows but X has {rows}")
        kind = _describe_benchmark_budget(self.benchmark_budget)
        if mode in (_auto_rounds.MODE_HOLDOUT, _auto_rounds.MODE_EVAL_SET) and kind in (
            "linear",
            "schedule",
            "callable",
        ):
            raise ValueError(
                "a benchmark_budget schedule needs an explicit integer n_estimators: "
                "with n_estimators='auto' the round count changes between the "
                "early-stopping pass and the final fit, which would stretch the schedule"
            )

    def _benchmark_kwargs(
        self,
        benchmark: object | None,
        row_count: int,
        validated_eras: list[int] | None,
        validated_time_index: list[int] | None,
    ) -> dict:
        """Native kwargs for opt-in benchmark-orthogonal boosting.

        Returns an empty dict when ``benchmark_mode == "none"`` so default fits
        call the native bridge exactly as before.
        """
        mode = _validate_benchmark_mode(self.benchmark_mode)
        if mode == "none":
            if benchmark is not None:
                raise ValueError(
                    "benchmark was passed to fit() but benchmark_mode='none'; set "
                    "benchmark_mode to 'leaf', 'split' or 'both' to use it"
                )
            return {}
        if benchmark is None:
            raise ValueError(
                f"benchmark_mode='{mode}' requires fit(..., benchmark=...)"
            )
        if self.boosting_mode == "dart":
            raise ValueError("benchmark_mode is not supported with boosting_mode='dart'")
        if self.leaf_model == "linear":
            raise ValueError("benchmark_mode is not supported with leaf_model='linear'")
        if self.monotone_constraints is not None and any(
            int(c) != 0 for c in self.monotone_constraints
        ):
            raise ValueError("benchmark_mode is not supported with monotone_constraints")
        values = np.asarray(benchmark, dtype=np.float64)
        if values.ndim == 1:
            values = values.reshape(-1, 1)
        if values.ndim != 2 or values.shape[1] == 0:
            raise ValueError(
                "benchmark must be a 1-D array or a 2-D array of shape (n_samples, n_columns)"
            )
        if values.shape[0] != row_count:
            raise ValueError(
                f"benchmark has {values.shape[0]} rows but X has {row_count}"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("benchmark must contain only finite values")
        kwargs = {
            "benchmark_mode": mode,
            "benchmark_values": values.astype(np.float32).ravel().tolist(),
            "benchmark_column_count": int(values.shape[1]),
            "benchmark_eras": (
                validated_eras if validated_eras is not None else validated_time_index
            ),
        }
        kwargs.update(
            _resolve_benchmark_budget(self.benchmark_budget, int(self.n_estimators))
        )
        if mode == "leaf" and any(
            value > 0.0
            for value in _resolve_benchmark_split_penalty(self.benchmark_split_penalty, 2)
        ):
            raise ValueError(
                "benchmark_split_penalty only applies with benchmark_mode='split' or "
                "'both'; it would be ignored with 'leaf'"
            )
        if mode in ("split", "both"):
            if self._objective_name() == "quantile":
                raise ValueError(
                    f"benchmark_mode='{mode}' is not supported with the quantile "
                    "objective; use benchmark_mode='leaf'"
                )
            depth_levels = max(1, int(self._resolved_max_depth()))
            penalty = _resolve_benchmark_split_penalty(
                self.benchmark_split_penalty, depth_levels
            )
            if any(value > 0.0 for value in penalty):
                if self.era_split_mode != "none":
                    raise ValueError(
                        "benchmark_split_penalty > 0 is not supported with era_split_mode"
                    )
                if (
                    self.neutralization == "split_penalty"
                    and float(self.factor_penalty) > 0.0
                ):
                    raise ValueError(
                        "benchmark_split_penalty > 0 is not supported with "
                        "neutralization='split_penalty'"
                    )
                if self.quantized_grad:
                    raise ValueError(
                        "benchmark_split_penalty > 0 is not supported with quantized "
                        "gradients"
                    )
                if self.tree_growth == "symmetric":
                    raise ValueError(
                        "benchmark_split_penalty > 0 is not supported with "
                        "tree_growth='symmetric'"
                    )
                kwargs["benchmark_split_penalty"] = penalty
        return kwargs

    def _resolved_learning_rate(self, mode: str, init_model: object | None) -> float:
        if self.learning_rate != _auto_rounds.AUTO:
            return float(self.learning_rate)
        if mode in (_auto_rounds.MODE_EVAL_SET, _auto_rounds.MODE_HOLDOUT):
            return _auto_rounds.AUTO_LEARNING_RATE
        # Continued training keeps the step size the earlier fit used.
        previous = init_model if init_model is not None else self
        previous_rate = getattr(previous, "learning_rate_", None)
        if previous_rate is not None and (init_model is not None or self.warm_start):
            return float(previous_rate)
        return _auto_rounds.LEGACY_LEARNING_RATE

    def _round_overrides(
        self, rounds: int, learning_rate: float, patience: int | None
    ) -> "contextlib.AbstractContextManager[None]":
        """Run a fit with concrete round parameters, then restore ``"auto"``."""
        estimator = self

        @contextlib.contextmanager
        def overrides():
            saved = (
                estimator.n_estimators,
                estimator.learning_rate,
                estimator.early_stopping_rounds,
            )
            estimator.n_estimators = int(rounds)
            estimator.learning_rate = float(learning_rate)
            estimator.early_stopping_rounds = patience
            try:
                yield
            finally:
                (
                    estimator.n_estimators,
                    estimator.learning_rate,
                    estimator.early_stopping_rounds,
                ) = saved

        return overrides()

    def _fit_auto_rounds_holdout(
        self,
        X: object,
        targets: np.ndarray,
        fit_kwargs: dict,
        split: tuple[np.ndarray, np.ndarray],
    ) -> "GBMRegressor":
        """Pick the round count on a holdout, then refit on every row."""
        train_idx, valid_idx = split
        take = self._take_rows
        # Stratified and grouped splits need not hold out exactly the target
        # fraction, so scale the refit by the share actually held out.
        fraction = len(valid_idx) / (len(train_idx) + len(valid_idx))
        learning_rate = self._resolved_learning_rate(_auto_rounds.MODE_HOLDOUT, None)
        patience = self.early_stopping_rounds or _auto_rounds.AUTO_PATIENCE
        y_array = targets

        holdout_kwargs = dict(fit_kwargs)
        holdout_kwargs["sample_weight"] = take(fit_kwargs["sample_weight"], train_idx)
        holdout_kwargs["eval_set"] = (take(X, valid_idx), y_array[valid_idx])
        holdout_kwargs["eval_sample_weight"] = take(fit_kwargs["sample_weight"], valid_idx)
        if fit_kwargs["group"] is not None:
            holdout_kwargs["group"] = take(fit_kwargs["group"], train_idx)
            holdout_kwargs["eval_group"] = take(fit_kwargs["group"], valid_idx)
        if fit_kwargs["time_index"] is not None:
            holdout_kwargs["time_index"] = take(fit_kwargs["time_index"], train_idx)
        if fit_kwargs["eras"] is not None:
            holdout_kwargs["eras"] = take(fit_kwargs["eras"], train_idx)
        if fit_kwargs["benchmark"] is not None:
            holdout_kwargs["benchmark"] = take(fit_kwargs["benchmark"], train_idx)
        if fit_kwargs["categorical_feature_values"] is not None:
            holdout_kwargs["categorical_feature_values"] = take(
                fit_kwargs["categorical_feature_values"], train_idx
            )
            holdout_kwargs["eval_categorical_feature_values_list"] = [
                take(fit_kwargs["categorical_feature_values"], valid_idx)
            ]
        if fit_kwargs["categorical_feature_values_list"] is not None:
            holdout_kwargs["categorical_feature_values_list"] = [
                take(values, train_idx)
                for values in fit_kwargs["categorical_feature_values_list"]
            ]
            # Validation rows keep their explicit category values; the pass
            # maps them with the training subset's statistics only.
            holdout_kwargs["eval_categorical_feature_values_list"] = [
                take(values, valid_idx)
                for values in fit_kwargs["categorical_feature_values_list"]
            ]

        holdout_started = time.perf_counter()
        # The engine stops the holdout pass under the same relative rule that
        # picks the round below, so it does not train out a long flat tail
        # that the rule ignores anyway. The chosen round is unchanged.
        self._holdout_relative_tolerance = _auto_rounds.AUTO_RELATIVE_TOLERANCE
        try:
            with self._round_overrides(
                self._auto_round_cap(), learning_rate, patience
            ), callback_phase(PHASE_AUTO_ROUNDS_HOLDOUT):
                self._fit_once(take(X, train_idx), y_array[train_idx], **holdout_kwargs)
        finally:
            self._holdout_relative_tolerance = 0.0
        holdout_seconds = time.perf_counter() - holdout_started
        validation_curves = self.evals_result_.get("validation", {})
        curve = next(
            (values for name, values in validation_curves.items() if name != "rmse"),
            validation_curves.get("rmse"),
        )
        # Early stopping truncates the model (and its curves) to the best round.
        engine_best = int(self.rounds_completed_)
        best_round = (
            _auto_rounds.best_round_with_relative_tolerance(
                list(curve), patience, _auto_rounds.AUTO_RELATIVE_TOLERANCE
            )
            if curve
            else engine_best
        )
        best_round = max(1, min(best_round, engine_best))
        rounds = _auto_rounds.refit_rounds(best_round, fraction)

        # The refit must start from scratch even under warm_start=True.
        self._reset_fitted_state()
        with self._round_overrides(rounds, learning_rate, None), callback_phase(
            PHASE_AUTO_ROUNDS_REFIT
        ):
            self._fit_once(X, targets, **fit_kwargs)
        self.learning_rate_ = learning_rate
        self.auto_rounds_ = {
            "mode": _auto_rounds.MODE_HOLDOUT,
            "learning_rate": learning_rate,
            "validation_fraction": fraction,
            "validation_rows": int(len(valid_idx)),
            "round_cap": self._auto_round_cap(),
            "patience": patience,
            "relative_tolerance": _auto_rounds.AUTO_RELATIVE_TOLERANCE,
            "holdout_best_round": best_round,
            "refit_rounds": rounds,
            "holdout_fit_seconds": holdout_seconds,
            "holdout_split": (
                "latest_periods"
                if (
                    fit_kwargs["time_index"] is not None
                    or (
                        (self.era_split_mode != "none" or self.benchmark_mode != "none")
                        and fit_kwargs["eras"] is not None
                    )
                )
                else "random"
            ),
        }
        return self

    def _fit_once(
        self,
        X: object,
        y: object,
        *,
        sample_weight: object | None = None,
        eval_set: tuple[object, object] | None = None,
        eval_sample_weight: object | None = None,
        group: object | None = None,
        eval_group: object | None = None,
        eval_time_index: object | None = None,
        categorical_feature_values: object | None = None,
        categorical_feature_values_list: object | None = None,
        time_index: object | None = None,
        eras: object | None = None,
        init_model: "GBMRegressor | None" = None,
        eval_metric: object | None = None,
        factor_exposures: object | None = None,
        eval_categorical_feature_values_list: object | None = None,
        benchmark: object | None = None,
        init_score: object | None = None,
        eval_init_score: object | None = None,
    ) -> "GBMRegressor":
        """One native fit with concrete ``n_estimators`` and ``learning_rate``.

        ``eval_categorical_feature_values_list`` is internal: the automatic
        rounds holdout passes the validation slice of explicit
        ``categorical_feature_values(_list)`` here, so validation rows are
        mapped by the same category values as training rows instead of being
        re-read from the raw ``X`` column.
        """
        self._validate_hyperparameters()
        fit_start = time.perf_counter()
        self._fit_start_time = fit_start
        if not self.warm_start:
            self._reset_fitted_state()
        targets = self._validate_targets(y)
        obj = self._objective_name()
        if obj == "quantile":
            _validate_quantile_alpha(self.quantile_alpha)
        if self.early_stopping_rounds is not None and eval_set is None:
            raise ValueError("early_stopping_rounds requires eval_set to be provided")
        if eval_time_index is not None and eval_set is None:
            raise ValueError("eval_time_index requires eval_set to be provided")
        if eval_metric is not None and not callable(eval_metric):
            raise TypeError("eval_metric must be a callable or None")
        if eval_metric is not None and eval_set is None:
            raise ValueError("eval_metric requires eval_set to be provided")
        if self.neutralization == "pre_target" and eval_set is not None:
            raise ValueError(
                "neutralization='pre_target' does not support eval_set in this "
                "release because validation factor_exposures are not accepted"
            )
        if categorical_feature_values is not None and categorical_feature_values_list is not None:
            raise ValueError(
                "categorical_feature_values and categorical_feature_values_list are "
                "mutually exclusive"
            )

        # ── Resolve warm-start artifact bytes ──────────────────────────
        init_artifact_bytes: bytes | None = None
        init_continuous_feature_quantile_cuts: list[list[float]] | None = None
        if init_model is not None:
            if not hasattr(init_model, "_artifact_bytes") or init_model._artifact_bytes is None:
                raise ValueError("init_model must be a fitted GBMRegressor with artifact bytes")
            init_neutralization, init_lambda, init_penalty = (
                init_model._fitted_neutralization_contract()
            )
            # Settings-mismatch fires first so dropping/changing the
            # neutralization mode produces a clear "does not match" error
            # instead of a misleading "factor_exposures required" one (the
            # latter would otherwise win when the user passes None on a
            # mode-switch to "none").
            self._raise_if_neutralization_settings_mismatch(
                init_neutralization,
                init_lambda,
                init_penalty,
                origin="init_model",
                init_per_era=init_model._fitted_neutralization_per_era(),
            )
            self._raise_if_neutralized_warm_start_contract(
                init_neutralization, factor_exposures
            )
            if hasattr(init_model, "_objective_name"):
                init_objective = init_model._objective_name()
                current_objective = self._objective_name()
                if init_objective != current_objective:
                    raise ValueError(
                        f"init_model objective '{init_objective}' does not match "
                        f"current objective '{current_objective}'"
                    )
            if hasattr(init_model, "continuous_binning_strategy"):
                if init_model.continuous_binning_strategy != self.continuous_binning_strategy:
                    raise ValueError(
                        f"init_model continuous_binning_strategy '{init_model.continuous_binning_strategy}' "
                        f"does not match current continuous_binning_strategy '{self.continuous_binning_strategy}'"
                    )
            init_artifact_bytes = init_model._artifact_bytes
            init_continuous_feature_quantile_cuts = getattr(
                init_model, "_continuous_feature_quantile_cuts", None
            )
        elif self.warm_start and self._is_fitted and self._artifact_bytes is not None:
            fit_neutralization, fit_lambda, fit_penalty = (
                self._fitted_neutralization_contract()
            )
            self._raise_if_neutralization_settings_mismatch(
                fit_neutralization,
                fit_lambda,
                fit_penalty,
                origin="warm_start",
                init_per_era=self._fitted_neutralization_per_era(),
            )
            self._raise_if_neutralized_warm_start_contract(
                fit_neutralization, factor_exposures
            )
            init_artifact_bytes = self._artifact_bytes
            init_continuous_feature_quantile_cuts = getattr(
                self, "_continuous_feature_quantile_cuts", None
            )

        # ── Normalize categorical configuration to plural form ──────────
        # effective_categorical_indices: list of column indices (or None if no categoricals)
        # categorical_values_list: list of per-column string values (or None)
        effective_categorical_indices: list[int] | None = None
        categorical_values_list: list[list[str]] | None = None

        if self.categorical_feature_indices is not None:
            effective_categorical_indices = list(self.categorical_feature_indices)
        elif self.categorical_feature_index is not None:
            effective_categorical_indices = [self.categorical_feature_index]

        if categorical_feature_values_list is not None:
            categorical_values_list = self._validate_categorical_values_list(
                categorical_feature_values_list, len(targets)
            )
        elif categorical_feature_values is not None:
            categorical_values_list = [
                self._validate_categorical_values(
                    categorical_feature_values, len(targets)
                )
            ]
        elif effective_categorical_indices is None:
            # Auto-infer from DataFrame dtypes
            inferred = self._infer_explicit_categorical_features(X)
            if inferred is not None:
                effective_categorical_indices, categorical_values_list = inferred

        has_categorical = (
            effective_categorical_indices is not None
            and len(effective_categorical_indices) > 0
        )

        if not has_categorical:
            X = self._validate_numeric_features(X)

        # Backward-compat aliases used by some downstream code paths
        effective_categorical_feature_index: int | None = (
            effective_categorical_indices[0]
            if has_categorical and len(effective_categorical_indices) == 1
            else None
        )
        categorical_values: list[str] | None = (
            categorical_values_list[0]
            if categorical_values_list is not None and len(categorical_values_list) == 1
            else None
        )

        # Prefer bytes payload (zero-copy numpy→Rust) over list[float] payload
        dense_training_bytes_payload = (
            self._native_matrix_bytes_payload(X)
            if not has_categorical
            else None
        )
        dense_training_payload = (
            self._native_matrix_flat_payload(X)
            if not has_categorical and dense_training_bytes_payload is None
            else None
        )
        training_rows: list[list[float]] | None = None
        if dense_training_bytes_payload is not None:
            _, row_count, feature_count = dense_training_bytes_payload
        elif dense_training_payload is not None:
            _, row_count, feature_count = dense_training_payload
        else:
            training_rows = self._validate_rows(
                X, categorical_feature_indices=effective_categorical_indices
            )
            row_count = len(training_rows)
            feature_count = len(training_rows[0])
        if row_count != len(targets):
            raise ValueError("X and y must contain the same number of rows")
        if init_model is not None and hasattr(init_model, "_n_features_in"):
            if (
                init_model._n_features_in is not None
                and init_model._n_features_in != feature_count
            ):
                raise ValueError(
                    f"init_model was fitted with {init_model._n_features_in} features, "
                    f"but X has {feature_count} features"
                )

        if (
            self.boosting_mode == "mvs"
            and self.training_policy == "manual"
            and self.row_subsample >= 1.0
        ):
            import warnings

            warnings.warn(
                "boosting_mode='mvs' has no effect when training_policy='manual' and "
                "row_subsample=1.0; set row_subsample < 1.0 (or use training_policy='auto') "
                "to enable Minimal Variance Sampling.",
                UserWarning,
                stacklevel=2,
            )

        # Validate sample_weight if provided.
        validated_sample_weights: list[float] | None = None
        if sample_weight is not None:
            validated_sample_weights = self._validate_sample_weight(sample_weight, row_count)
            obj = self._objective_name()
            if obj in (
                "rank_pairwise",
                "rank_ndcg",
                "rank_xendcg",
                "rank_ndcg_smoothed",
                "yetirank",
            ):
                import warnings

                warnings.warn(
                    f"sample_weight is ignored by ranking objective '{obj}'",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                repeats = self._frequency_weight_repeats(validated_sample_weights)
                if repeats is not None:
                    X = self._repeat_arraylike_rows(X, repeats)
                    targets = self._repeat_arraylike_rows(targets, repeats).tolist()
                    y = targets
                    group = self._repeat_arraylike_rows(group, repeats)
                    time_index = self._repeat_arraylike_rows(time_index, repeats)
                    eras = self._repeat_arraylike_rows(eras, repeats)
                    factor_exposures = self._repeat_arraylike_rows(
                        factor_exposures, repeats
                    )
                    benchmark = self._repeat_arraylike_rows(benchmark, repeats)
                    if categorical_values_list is not None:
                        categorical_values_list = [
                            self._repeat_arraylike_rows(values, repeats).tolist()
                            for values in categorical_values_list
                        ]
                        categorical_values = (
                            categorical_values_list[0]
                            if len(categorical_values_list) == 1
                            else None
                        )
                    row_count = len(targets)
                    dense_training_bytes_payload = (
                        self._native_matrix_bytes_payload(X)
                        if not has_categorical
                        else None
                    )
                    dense_training_payload = (
                        self._native_matrix_flat_payload(X)
                        if not has_categorical and dense_training_bytes_payload is None
                        else None
                    )
                    training_rows = (
                        self._validate_rows(
                            X,
                            categorical_feature_indices=effective_categorical_indices,
                        )
                        if dense_training_bytes_payload is None
                        and dense_training_payload is None
                        else None
                    )
                    validated_sample_weights = None

        (
            factor_exposure_values,
            factor_exposure_row_count,
            factor_exposure_factor_count,
            transformed_factor_exposures,
        ) = self._prepare_factor_exposures(factor_exposures, row_count)

        # Target-domain validation for GLM objectives — applied to training
        # targets here, and again to validation targets after `eval_set` is
        # unpacked below (early-stopping and validation-loss reporting also
        # need to respect the GLM domain — see PR #41 review C2).
        self._validate_glm_target_domain(y, role="training")

        # Validate group if provided.
        validated_group_id: list[int] | None = None
        if group is not None:
            validated_group_id = self._validate_group(group, row_count)

        if eval_sample_weight is not None and eval_set is None:
            raise ValueError("eval_sample_weight requires eval_set to be provided")
        if eval_group is not None and eval_set is None:
            raise ValueError("eval_group requires eval_set to be provided")

        if has_categorical:
            assert effective_categorical_indices is not None
            for idx in effective_categorical_indices:
                if idx >= feature_count:
                    raise ValueError(
                        f"categorical feature index {idx} must be within fitted feature bounds (feature_count={feature_count})"
                    )

        if not has_categorical and categorical_values_list is not None:
            raise ValueError(
                "categorical_feature_values requires categorical_feature_index or categorical_feature_indices to be set"
            )
        if has_categorical and categorical_values_list is None:
            raise ValueError(
                "categorical_feature_values must be provided when categorical feature indices are set"
            )
        if (
            has_categorical
            and categorical_values_list is not None
            and len(categorical_values_list) != len(effective_categorical_indices)  # type: ignore[arg-type]
        ):
            raise ValueError(
                f"categorical_feature_values_list length ({len(categorical_values_list)}) "
                f"does not match categorical_feature_indices length ({len(effective_categorical_indices)})"  # type: ignore[arg-type]
            )

        validated_time_index = (
            self._validate_time_index(time_index, row_count) if time_index is not None else None
        )
        validated_eras = (
            self._validate_eras(eras, row_count) if eras is not None else None
        )
        era_split_kwargs = self._era_split_kwargs(validated_eras, validated_time_index)
        era_split_kwargs.update(
            self._benchmark_kwargs(
                benchmark, row_count, validated_eras, validated_time_index
            )
        )
        if float(self.colsample_bylevel) < 1.0:
            era_split_kwargs["colsample_bylevel"] = float(self.colsample_bylevel)
        if bool(self.extra_trees):
            era_split_kwargs["extra_trees"] = True
        if float(self.cat_l2) > 0.0:
            era_split_kwargs["cat_l2"] = float(self.cat_l2)
        if float(self.cat_smooth) > 0.0:
            era_split_kwargs["cat_smooth"] = float(self.cat_smooth)
        if int(self.min_data_per_group) > 1:
            era_split_kwargs["min_data_per_group"] = int(self.min_data_per_group)
        if int(self.max_cat_to_onehot) > 0:
            era_split_kwargs["max_cat_to_onehot"] = int(self.max_cat_to_onehot)
        score_classes = getattr(self, "_num_classes_for_training", None)
        if score_classes is not None and score_classes < 3:
            score_classes = None
        for name, scores, rows in (
            ("init_score", init_score, row_count),
            ("eval_init_score", eval_init_score, len(eval_set[1]) if eval_set else 0),
        ):
            if scores is None:
                continue
            import numpy as offset_np

            score_array = offset_np.asarray(scores, dtype=offset_np.float32)
            expected = (rows,) if score_classes is None else (rows, score_classes)
            if score_array.shape != expected:
                raise ValueError(f"{name} must have shape {expected}")
            if not offset_np.all(offset_np.isfinite(score_array)):
                raise ValueError(f"{name} must contain only finite values")
            era_split_kwargs[name] = score_array.ravel().tolist()

        validation_X: object | None = None
        validation_targets: list[float] | None = None
        validation_dense_payload: tuple[list[float], int, int] | None = None
        validation_dense_bytes_payload: tuple[object, int, int] | None = None
        validation_rows: list[list[float]] | None = None
        validation_categorical_values: list[str] | None = None
        validation_categorical_values_list: list[list[str]] | None = None
        validated_eval_time_index: list[int] | None = None
        validated_eval_sample_weights: list[float] | None = None
        validated_eval_group_id: list[int] | None = None
        if eval_set is not None:
            validation_X, validation_y = eval_set
            validation_targets = self._validate_targets(validation_y)
            # PR #41 review C2: GLM domain check must also gate validation
            # targets — without this, early-stopping reads losses computed
            # on out-of-domain y and reports nonsensical numbers (Gamma loss
            # on y=0 hits `log(0)`, Poisson/Tweedie hit negative-y paths).
            self._validate_glm_target_domain(validation_targets, role="validation")
            validation_dense_bytes_payload = (
                self._native_matrix_bytes_payload(validation_X)
                if not has_categorical
                else None
            )
            validation_dense_payload = (
                self._native_matrix_flat_payload(validation_X)
                if not has_categorical and validation_dense_bytes_payload is None
                else None
            )
            if validation_dense_bytes_payload is not None:
                _, validation_row_count, validation_feature_count = validation_dense_bytes_payload
            elif validation_dense_payload is not None:
                _, validation_row_count, validation_feature_count = validation_dense_payload
            else:
                validation_rows = self._validate_rows(
                    validation_X,
                    categorical_feature_indices=effective_categorical_indices,
                )
                validation_row_count = len(validation_rows)
                validation_feature_count = len(validation_rows[0])
            if validation_row_count != len(validation_targets):
                raise ValueError("eval_set X and y must contain the same number of rows")
            if validation_feature_count != feature_count:
                raise ValueError(
                    "eval_set feature count must match training feature count"
                )
            if eval_time_index is not None:
                validated_eval_time_index = self._validate_time_index(
                    eval_time_index, validation_row_count
                )
            if has_categorical and eval_categorical_feature_values_list is not None:
                validation_categorical_values_list = self._validate_categorical_values_list(
                    eval_categorical_feature_values_list, validation_row_count
                )
                if len(validation_categorical_values_list) != len(
                    effective_categorical_indices  # type: ignore[arg-type]
                ):
                    raise ValueError(
                        "validation categorical values must cover every categorical feature"
                    )
            elif has_categorical:
                validation_categorical_values_list = (
                    self._extract_categorical_values_for_indices(
                        validation_X,
                        effective_categorical_indices,  # type: ignore[arg-type]
                        validation_row_count,
                    )
                )
                # Keep backward-compat alias for singular case
                if len(effective_categorical_indices) == 1:  # type: ignore[arg-type]
                    validation_categorical_values = validation_categorical_values_list[0]
            if eval_sample_weight is not None:
                validated_eval_sample_weights = self._validate_sample_weight(
                    eval_sample_weight, validation_row_count
                )
            if eval_group is not None:
                validated_eval_group_id = self._validate_group(
                    eval_group, validation_row_count
                )

        if (
            has_categorical
            and self.categorical_time_aware
            and validated_time_index is None
        ):
            raise ValueError(
                "time_index must be provided when categorical_time_aware=True and categorical features are set"
            )
        if (
            has_categorical
            and self.categorical_time_aware
            and eval_set is not None
            and validated_eval_time_index is None
        ):
            raise ValueError(
                "eval_time_index must be provided when categorical_time_aware=True and eval_set is used"
            )
        if (
            self.neutralization == "exposure_penalty"
            and self.neutralization_per_era
            and validated_time_index is None
        ):
            raise ValueError(
                "time_index must be provided when neutralization='exposure_penalty' "
                "and neutralization_per_era=True"
            )

        import numpy as np
        targets_bytes = np.asarray(targets, dtype=np.float32).tobytes() if dense_training_bytes_payload is not None else None
        validation_targets_bytes = (
            np.asarray(validation_targets, dtype=np.float32).tobytes()
            if validation_targets is not None and dense_training_bytes_payload is not None
            else None
        )

        input_adaptation_seconds = time.perf_counter() - fit_start
        ranking_sigma_kwargs = (
            {
                "ranking_sigma": self.ranking_sigma,
                "lambdarank_truncation_level": self.lambdarank_truncation_level,
                "lambdarank_normalize": self.lambdarank_normalize,
            }
            if hasattr(self, "ranking_sigma")
            else {}
        )

        # Resolve custom objective / metric callables for the native bridge.
        _custom_objective_fn = self.objective if callable(self.objective) else None
        _custom_loss_fn = None  # reserved for future extension
        _custom_metric_fn = eval_metric if callable(eval_metric) else None

        # Resolve morph-mode training profile.
        _effective_max_depth = self._resolved_max_depth()
        # The engine stops every tree at depth 16 (``MAX_TREE_DEPTH`` in
        # alloygbm-core), so report the depth that is actually used.
        if _effective_max_depth > _MAX_TREE_DEPTH:
            import warnings

            warnings.warn(
                f"max_depth={_effective_max_depth} exceeds the maximum supported depth "
                f"of {_MAX_TREE_DEPTH}; capping max_depth to {_MAX_TREE_DEPTH}.",
                UserWarning,
                stacklevel=3,
            )
        self.max_depth_ = min(_effective_max_depth, _MAX_TREE_DEPTH)
        self._morph_config_: dict | None = None
        if self.training_mode == "morph":
            from alloygbm._morph import build_morph_config_dict, compute_morph_fingerprint
            fp = compute_morph_fingerprint(X, y, fast_mode=True)
            if self.max_depth is None:
                _effective_max_depth = fp["suggested_max_depth"]
            self._morph_config_ = build_morph_config_dict(
                morph_rate=self.morph_rate,
                evolution_pressure=self.evolution_pressure,
                morph_warmup_iters=self.morph_warmup_iters,
                info_score_weight=self.info_score_weight,
                depth_penalty_base=self.depth_penalty_base,
                balance_penalty=self.balance_penalty,
                lr_schedule=self.lr_schedule,
                lr_warmup_frac=self.lr_warmup_frac,
            )
        elif self.training_mode in ("auto", "manual") and self.lr_schedule != "constant":
            # User opted into an LR schedule without enabling morph mode. The
            # public API documents lr_schedule as independent of training_mode,
            # so we build a neutral morph_config that activates only the LR
            # schedule (and the schedule-aware early-stop logic). Setting
            # morph_rate=0.0, info_score_weight=0.0, depth_penalty_base=1.0,
            # balance_penalty=False, and morph_warmup_iters=0 keeps the gain
            # criterion and leaf-value formula bit-identical to the standard
            # path; only the per-iteration LR is overridden by the schedule.
            from alloygbm._morph import build_morph_config_dict
            self._morph_config_ = build_morph_config_dict(
                morph_rate=0.0,
                evolution_pressure=0.0,
                morph_warmup_iters=0,
                info_score_weight=0.0,
                depth_penalty_base=1.0,
                balance_penalty=False,
                lr_schedule=self.lr_schedule,
                lr_warmup_frac=self.lr_warmup_frac,
            )
        elif self.training_mode not in ("auto", "manual"):
            raise ValueError(
                f"training_mode must be 'auto', 'manual', or 'morph', got {self.training_mode!r}"
            )

        # Try bytes path first (avoids Python list→Vec<f32> conversion overhead)
        if dense_training_bytes_payload is not None:
            try:
                from alloygbm._alloygbm import train_regression_artifact_dense_with_summary_bytes
                native_result = train_regression_artifact_dense_with_summary_bytes(
                    values_bytes=dense_training_bytes_payload[0],
                    row_count=dense_training_bytes_payload[1],
                    feature_count=dense_training_bytes_payload[2],
                    targets_bytes=targets_bytes,
                    learning_rate=self.learning_rate,
                    max_depth=_effective_max_depth,
                    row_subsample=self.row_subsample,
                    col_subsample=self.col_subsample,
                    colsample_bynode=self.colsample_bynode,
                    min_validation_improvement=self.min_validation_improvement,
                    seed=self.seed,
                    deterministic=self.deterministic,
                    rounds=self.n_estimators,
                    early_stopping_rounds=self.early_stopping_rounds,
                    min_data_in_leaf=self.min_data_in_leaf,
                    lambda_l1=self.lambda_l1,
                    lambda_l2=self.lambda_l2,
                    min_child_hessian=self.min_child_hessian,
                    sample_weights=validated_sample_weights,
                    group_id=validated_group_id,
                    min_split_gain=self.min_split_gain,
                    validation_values_bytes=(
                        validation_dense_bytes_payload[0]
                        if validation_dense_bytes_payload is not None
                        else None
                    ),
                    validation_row_count=(
                        validation_dense_bytes_payload[1]
                        if validation_dense_bytes_payload is not None
                        else None
                    ),
                    validation_targets_bytes=validation_targets_bytes,
                    validation_sample_weights=validated_eval_sample_weights,
                    validation_group_id=validated_eval_group_id,
                    validation_time_index=validated_eval_time_index,
                    categorical_feature_index=effective_categorical_feature_index,
                    categorical_feature_values=categorical_values,
                    validation_categorical_feature_values=validation_categorical_values,
                    training_policy=self.training_policy,
                    store_node_stats=self.store_node_stats,
                    categorical_smoothing=self.categorical_smoothing,
                    categorical_min_samples_leaf=self.categorical_min_samples_leaf,
                    categorical_time_aware=self.categorical_time_aware,
                    categorical_encoding_folds=int(self.categorical_encoding_folds),
                    time_index=validated_time_index,
                    continuous_binning_strategy=self.continuous_binning_strategy,
                    continuous_binning_max_bins=self.continuous_binning_max_bins,
                    quantile_sketch_max_rows=self.quantile_sketch_max_rows,
                    tail_bin_fraction=self.tail_bin_fraction,
                    feature_bundling=self.feature_bundling,
                    objective=self._objective_name(),
                    monotone_constraints=self._resolve_monotone_constraints(feature_count),
                    feature_weights=self._resolve_feature_weights(feature_count),
                    interaction_constraints=self._resolve_interaction_constraints(feature_count),
                    max_leaves=self.max_leaves,
                    tree_growth=self.tree_growth,
                    categorical_feature_indices=effective_categorical_indices if has_categorical else None,
                    categorical_feature_values_list=categorical_values_list if has_categorical else None,
                    validation_categorical_feature_values_list=validation_categorical_values_list if has_categorical else None,
                    init_artifact_bytes=init_artifact_bytes,
                    init_continuous_feature_quantile_cuts=init_continuous_feature_quantile_cuts,
                    num_classes=getattr(self, '_num_classes_for_training', None),
                    custom_objective_fn=_custom_objective_fn,
                    custom_loss_fn=_custom_loss_fn,
                    custom_metric_fn=_custom_metric_fn,
                    max_cat_threshold=self.max_cat_threshold,
                    morph_config=self._morph_config_,
                    leaf_model=self.leaf_model,
                    pl_split_candidates=self.pl_split_candidates,
                    leaf_solver=self.leaf_solver,
                    dro_radius=self.dro_radius,
                    dro_metric=self.dro_metric,
                    neutralization=self.neutralization,
                    factor_neutralization_lambda=self.factor_neutralization_lambda,
                    factor_penalty=self.factor_penalty,
                    neutralization_per_era=self.neutralization_per_era,
                    factor_exposure_values=factor_exposure_values,
                    factor_exposure_row_count=(
                        factor_exposure_row_count
                        if factor_exposure_values is not None
                        else None
                    ),
                    factor_exposure_factor_count=(
                        factor_exposure_factor_count
                        if factor_exposure_values is not None
                        else None
                    ),
                    boosting_mode=self.boosting_mode,
                    goss_top_rate=(
                        self.goss_top_rate if self.boosting_mode == "goss" else None
                    ),
                    goss_other_rate=(
                        self.goss_other_rate if self.boosting_mode == "goss" else None
                    ),
                    dart_drop_rate=(
                        self.dart_drop_rate if self.boosting_mode == "dart" else None
                    ),
                    dart_max_drop=(
                        self.dart_max_drop if self.boosting_mode == "dart" else None
                    ),
                    dart_normalize_type=(
                        self.dart_normalize_type if self.boosting_mode == "dart" else None
                    ),
                    dart_sample_type=(
                        self.dart_sample_type if self.boosting_mode == "dart" else None
                    ),
                    dart_skip_drop=(
                        self.dart_skip_drop if self.boosting_mode == "dart" else None
                    ),
                    mvs_reg=(
                        self.mvs_reg if self.boosting_mode == "mvs" else None
                    ),
                    bagging_temperature=(
                        _validate_bagging_temperature(self.bagging_temperature)
                        if self.boosting_mode == "bayesian_bootstrap"
                        else None
                    ),
                    tweedie_variance_power=(
                        self.tweedie_variance_power
                        if self._objective_name() == "tweedie"
                        else None
                    ),
                    poisson_max_delta_step=(
                        self.poisson_max_delta_step
                        if self._objective_name() == "poisson"
                        else None
                    ),
                    quantile_alpha=(
                        self.quantile_alpha
                        if self._objective_name() == "quantile"
                        else None
                    ),
                    huber_delta=(
                        _validate_huber_delta(self.huber_delta)
                        if self._objective_name() in ("huber", "pseudo_huber")
                        else None
                    ),
                    path_smooth=_validate_path_smooth(self.path_smooth),
                    n_jobs=self.n_jobs,
                    **self._early_stopping_relative_kwargs(),
                **native_budget_kwargs(),
                **native_callback_kwargs(),
                    **self._split_noise_kwargs(),
                    **self._multiclass_strategy_kwargs(),
                    **self._leaf_math_kwargs(),
                    **era_split_kwargs,
                    **ranking_sigma_kwargs,
                )
                return self._finalize_training_result(
                    native_result,
                    input_adaptation_seconds,
                    feature_count=feature_count,
                    fit_X=X,
                    transformed_factor_exposures=transformed_factor_exposures,
                )
            except (ImportError, AttributeError):
                if callback_raised():
                    raise  # a user callback's own exception, not a missing path
                pass  # Fall through to list-based path
            except Exception:
                if callback_raised():
                    raise  # a user callback aborted the fit; don't retry it
                pass  # Bytes path not available or failed; fall through

        # Compute dense_training_payload lazily if only bytes payload was prepared
        if dense_training_payload is None and dense_training_bytes_payload is not None:
            dense_training_payload = self._native_matrix_flat_payload(X)

        try:
            if dense_training_payload is not None:
                train_with_summary = _base._load_native_train_regression_artifact_dense_with_summary()
            else:
                train_with_summary = _base._load_native_train_regression_artifact_with_summary()
        except RuntimeError:
            if "benchmark_mode" in era_split_kwargs:
                raise
            return self._fit_with_legacy_native_bridge(
                X=X,
                targets=targets,
                dense_training_payload=dense_training_payload,
                training_rows=training_rows if dense_training_payload is None else None,
                feature_count=feature_count,
                categorical_feature_index=effective_categorical_feature_index,
                categorical_values=categorical_values,
                time_index=validated_time_index,
                eval_set=eval_set,
                input_adaptation_seconds=input_adaptation_seconds,
                factor_exposure_values=factor_exposure_values,
                factor_exposure_row_count=factor_exposure_row_count,
                factor_exposure_factor_count=factor_exposure_factor_count,
                transformed_factor_exposures=transformed_factor_exposures,
                init_continuous_feature_quantile_cuts=init_continuous_feature_quantile_cuts,
            )

        if dense_training_payload is not None:
            native_result = train_with_summary(
                values=dense_training_payload[0],
                row_count=dense_training_payload[1],
                feature_count=dense_training_payload[2],
                targets=targets,
                learning_rate=self.learning_rate,
                max_depth=_effective_max_depth,
                row_subsample=self.row_subsample,
                col_subsample=self.col_subsample,
                colsample_bynode=self.colsample_bynode,
                min_validation_improvement=self.min_validation_improvement,
                seed=self.seed,
                deterministic=self.deterministic,
                rounds=self.n_estimators,
                early_stopping_rounds=self.early_stopping_rounds,
                min_data_in_leaf=self.min_data_in_leaf,
                lambda_l1=self.lambda_l1,
                lambda_l2=self.lambda_l2,
                min_child_hessian=self.min_child_hessian,
                sample_weights=validated_sample_weights,
                group_id=validated_group_id,
                min_split_gain=self.min_split_gain,
                validation_values=(
                    validation_dense_payload[0]
                    if validation_dense_payload is not None
                    else None
                ),
                validation_row_count=(
                    validation_dense_payload[1]
                    if validation_dense_payload is not None
                    else None
                ),
                validation_targets=validation_targets,
                validation_sample_weights=validated_eval_sample_weights,
                validation_group_id=validated_eval_group_id,
                validation_time_index=validated_eval_time_index,
                categorical_feature_index=effective_categorical_feature_index,
                categorical_feature_values=categorical_values,
                validation_categorical_feature_values=validation_categorical_values,
                training_policy=self.training_policy,
                store_node_stats=self.store_node_stats,
                categorical_smoothing=self.categorical_smoothing,
                categorical_min_samples_leaf=self.categorical_min_samples_leaf,
                categorical_time_aware=self.categorical_time_aware,
                categorical_encoding_folds=int(self.categorical_encoding_folds),
                time_index=validated_time_index,
                continuous_binning_strategy=self.continuous_binning_strategy,
                continuous_binning_max_bins=self.continuous_binning_max_bins,
                quantile_sketch_max_rows=self.quantile_sketch_max_rows,
                tail_bin_fraction=self.tail_bin_fraction,
                feature_bundling=self.feature_bundling,
                objective=self._objective_name(),
                monotone_constraints=self._resolve_monotone_constraints(feature_count),
                feature_weights=self._resolve_feature_weights(feature_count),
                interaction_constraints=self._resolve_interaction_constraints(feature_count),
                max_leaves=self.max_leaves,
                tree_growth=self.tree_growth,
                categorical_feature_indices=effective_categorical_indices if has_categorical else None,
                categorical_feature_values_list=categorical_values_list if has_categorical else None,
                validation_categorical_feature_values_list=validation_categorical_values_list if has_categorical else None,
                init_artifact_bytes=init_artifact_bytes,
                init_continuous_feature_quantile_cuts=init_continuous_feature_quantile_cuts,
                num_classes=getattr(self, '_num_classes_for_training', None),
                custom_objective_fn=_custom_objective_fn,
                custom_loss_fn=_custom_loss_fn,
                custom_metric_fn=_custom_metric_fn,
                max_cat_threshold=self.max_cat_threshold,
                morph_config=self._morph_config_,
                leaf_model=self.leaf_model,
                pl_split_candidates=self.pl_split_candidates,
                leaf_solver=self.leaf_solver,
                dro_radius=self.dro_radius,
                dro_metric=self.dro_metric,
                neutralization=self.neutralization,
                factor_neutralization_lambda=self.factor_neutralization_lambda,
                factor_penalty=self.factor_penalty,
                neutralization_per_era=self.neutralization_per_era,
                factor_exposure_values=factor_exposure_values,
                factor_exposure_row_count=(
                    factor_exposure_row_count if factor_exposure_values is not None else None
                ),
                factor_exposure_factor_count=(
                    factor_exposure_factor_count
                    if factor_exposure_values is not None
                    else None
                ),
                boosting_mode=self.boosting_mode,
                goss_top_rate=(
                    self.goss_top_rate if self.boosting_mode == "goss" else None
                ),
                goss_other_rate=(
                    self.goss_other_rate if self.boosting_mode == "goss" else None
                ),
                dart_drop_rate=(
                    self.dart_drop_rate if self.boosting_mode == "dart" else None
                ),
                dart_max_drop=(
                    self.dart_max_drop if self.boosting_mode == "dart" else None
                ),
                dart_normalize_type=(
                    self.dart_normalize_type if self.boosting_mode == "dart" else None
                ),
                dart_sample_type=(
                    self.dart_sample_type if self.boosting_mode == "dart" else None
                ),
                dart_skip_drop=(
                    self.dart_skip_drop if self.boosting_mode == "dart" else None
                ),
                mvs_reg=(
                    self.mvs_reg if self.boosting_mode == "mvs" else None
                ),
                bagging_temperature=(
                    _validate_bagging_temperature(self.bagging_temperature)
                    if self.boosting_mode == "bayesian_bootstrap"
                    else None
                ),
                tweedie_variance_power=(
                    self.tweedie_variance_power
                    if self._objective_name() == "tweedie"
                    else None
                ),
                poisson_max_delta_step=(
                    self.poisson_max_delta_step
                    if self._objective_name() == "poisson"
                    else None
                ),
                quantile_alpha=(
                    self.quantile_alpha
                    if self._objective_name() == "quantile"
                    else None
                ),
                huber_delta=(
                    _validate_huber_delta(self.huber_delta)
                    if self._objective_name() in ("huber", "pseudo_huber")
                    else None
                ),
                path_smooth=_validate_path_smooth(self.path_smooth),
                n_jobs=self.n_jobs,
                **self._early_stopping_relative_kwargs(),
                **native_budget_kwargs(),
                **native_callback_kwargs(),
                **self._split_noise_kwargs(),
                **self._multiclass_strategy_kwargs(),
                **self._leaf_math_kwargs(),
                **era_split_kwargs,
                **ranking_sigma_kwargs,
            )
        else:
            assert training_rows is not None
            native_result = train_with_summary(
                rows=training_rows,
                targets=targets,
                learning_rate=self.learning_rate,
                max_depth=_effective_max_depth,
                row_subsample=self.row_subsample,
                col_subsample=self.col_subsample,
                colsample_bynode=self.colsample_bynode,
                min_validation_improvement=self.min_validation_improvement,
                seed=self.seed,
                deterministic=self.deterministic,
                rounds=self.n_estimators,
                early_stopping_rounds=self.early_stopping_rounds,
                min_data_in_leaf=self.min_data_in_leaf,
                lambda_l1=self.lambda_l1,
                lambda_l2=self.lambda_l2,
                min_child_hessian=self.min_child_hessian,
                sample_weights=validated_sample_weights,
                group_id=validated_group_id,
                min_split_gain=self.min_split_gain,
                validation_rows=validation_rows,
                validation_targets=validation_targets,
                validation_sample_weights=validated_eval_sample_weights,
                validation_group_id=validated_eval_group_id,
                validation_time_index=validated_eval_time_index,
                categorical_feature_index=effective_categorical_feature_index,
                categorical_feature_values=categorical_values,
                validation_categorical_feature_values=validation_categorical_values,
                training_policy=self.training_policy,
                store_node_stats=self.store_node_stats,
                categorical_smoothing=self.categorical_smoothing,
                categorical_min_samples_leaf=self.categorical_min_samples_leaf,
                categorical_time_aware=self.categorical_time_aware,
                categorical_encoding_folds=int(self.categorical_encoding_folds),
                time_index=validated_time_index,
                continuous_binning_strategy=self.continuous_binning_strategy,
                continuous_binning_max_bins=self.continuous_binning_max_bins,
                quantile_sketch_max_rows=self.quantile_sketch_max_rows,
                tail_bin_fraction=self.tail_bin_fraction,
                feature_bundling=self.feature_bundling,
                objective=self._objective_name(),
                monotone_constraints=self._resolve_monotone_constraints(feature_count),
                feature_weights=self._resolve_feature_weights(feature_count),
                interaction_constraints=self._resolve_interaction_constraints(feature_count),
                max_leaves=self.max_leaves,
                tree_growth=self.tree_growth,
                categorical_feature_indices=effective_categorical_indices if has_categorical else None,
                categorical_feature_values_list=categorical_values_list if has_categorical else None,
                validation_categorical_feature_values_list=validation_categorical_values_list if has_categorical else None,
                init_artifact_bytes=init_artifact_bytes,
                init_continuous_feature_quantile_cuts=init_continuous_feature_quantile_cuts,
                num_classes=getattr(self, '_num_classes_for_training', None),
                custom_objective_fn=_custom_objective_fn,
                custom_loss_fn=_custom_loss_fn,
                custom_metric_fn=_custom_metric_fn,
                max_cat_threshold=self.max_cat_threshold,
                morph_config=self._morph_config_,
                leaf_model=self.leaf_model,
                pl_split_candidates=self.pl_split_candidates,
                leaf_solver=self.leaf_solver,
                dro_radius=self.dro_radius,
                dro_metric=self.dro_metric,
                neutralization=self.neutralization,
                factor_neutralization_lambda=self.factor_neutralization_lambda,
                factor_penalty=self.factor_penalty,
                neutralization_per_era=self.neutralization_per_era,
                factor_exposure_values=factor_exposure_values,
                factor_exposure_row_count=(
                    factor_exposure_row_count if factor_exposure_values is not None else None
                ),
                factor_exposure_factor_count=(
                    factor_exposure_factor_count
                    if factor_exposure_values is not None
                    else None
                ),
                boosting_mode=self.boosting_mode,
                goss_top_rate=(
                    self.goss_top_rate if self.boosting_mode == "goss" else None
                ),
                goss_other_rate=(
                    self.goss_other_rate if self.boosting_mode == "goss" else None
                ),
                dart_drop_rate=(
                    self.dart_drop_rate if self.boosting_mode == "dart" else None
                ),
                dart_max_drop=(
                    self.dart_max_drop if self.boosting_mode == "dart" else None
                ),
                dart_normalize_type=(
                    self.dart_normalize_type if self.boosting_mode == "dart" else None
                ),
                dart_sample_type=(
                    self.dart_sample_type if self.boosting_mode == "dart" else None
                ),
                dart_skip_drop=(
                    self.dart_skip_drop if self.boosting_mode == "dart" else None
                ),
                mvs_reg=(
                    self.mvs_reg if self.boosting_mode == "mvs" else None
                ),
                bagging_temperature=(
                    _validate_bagging_temperature(self.bagging_temperature)
                    if self.boosting_mode == "bayesian_bootstrap"
                    else None
                ),
                tweedie_variance_power=(
                    self.tweedie_variance_power
                    if self._objective_name() == "tweedie"
                    else None
                ),
                poisson_max_delta_step=(
                    self.poisson_max_delta_step
                    if self._objective_name() == "poisson"
                    else None
                ),
                quantile_alpha=(
                    self.quantile_alpha
                    if self._objective_name() == "quantile"
                    else None
                ),
                huber_delta=(
                    _validate_huber_delta(self.huber_delta)
                    if self._objective_name() in ("huber", "pseudo_huber")
                    else None
                ),
                path_smooth=_validate_path_smooth(self.path_smooth),
                n_jobs=self.n_jobs,
                **self._early_stopping_relative_kwargs(),
                **native_budget_kwargs(),
                **native_callback_kwargs(),
                **self._split_noise_kwargs(),
                **self._multiclass_strategy_kwargs(),
                **self._leaf_math_kwargs(),
                **era_split_kwargs,
                **ranking_sigma_kwargs,
            )

        self._apply_continuous_binning_metadata(native_result.continuous_binning_metadata)
        self._n_features_in = feature_count
        self._apply_feature_bundling_diagnostics(native_result, feature_count)
        self._artifact_bytes = bytes(native_result.artifact_bytes)
        self._native_predictor_handle = self._build_native_predictor_handle(
            self._artifact_bytes
        )
        self._convert_predictor_thresholds_to_float()
        raw_mappings = getattr(native_result, "native_cat_mappings", None)
        if raw_mappings:
            self._native_cat_mappings_ = {
                int(k): {str(ck): int(cv) for ck, cv in v.items()}
                for k, v in raw_mappings.items()
            }
        else:
            self._native_cat_mappings_ = None
        self._target_encoding_bins_ = self._target_encoding_bins_from_native(native_result)
        summary = native_result.summary
        self.best_iteration_ = summary.best_validation_round
        self.best_score_ = (
            float(summary.best_validation_loss)
            if summary.best_validation_loss is not None
            else None
        )
        self.n_estimators_ = int(summary.rounds_completed)
        self.rounds_completed_ = int(summary.rounds_completed)
        self.stop_reason_ = (
            str(summary.stop_reason) if summary.stop_reason is not None else None
        )
        self.diagnostics_per_round_ = _diagnostics_to_dicts(
            getattr(summary, "diagnostics_per_round", None)
        )
        self.resolved_training_policy_ = _resolved_training_policy_to_dict(summary)
        self.evals_result_ = self._build_evals_result(summary)
        self._use_custom_metric_best_score(summary)
        total_fit_seconds = time.perf_counter() - fit_start
        self.fit_timing_ = {
            "input_adaptation_seconds": float(input_adaptation_seconds),
            "native_bridge_prepare_seconds": float(summary.bridge_prepare_seconds),
            "native_train_seconds": float(summary.native_train_seconds),
            "total_fit_seconds": float(total_fit_seconds),
        }
        self._record_fit_neutralization_contract()
        self._publish_fitted_schema(X, feature_count)
        self._is_fitted = True
        self._record_post_fit_factor_exposure_diagnostics(
            X, transformed_factor_exposures
        )
        return self

    def _finalize_training_result(
        self,
        native_result: object,
        input_adaptation_seconds: float,
        feature_count: int | None = None,
        fit_X: object | None = None,
        transformed_factor_exposures: object | None = None,
    ) -> "GBMRegressor":
        self._apply_continuous_binning_metadata(native_result.continuous_binning_metadata)
        if feature_count is not None:
            self._n_features_in = feature_count
        self._apply_feature_bundling_diagnostics(native_result, self._n_features_in)
        self._artifact_bytes = bytes(native_result.artifact_bytes)
        self._native_predictor_handle = self._build_native_predictor_handle(
            self._artifact_bytes
        )
        self._convert_predictor_thresholds_to_float()
        raw_mappings = getattr(native_result, "native_cat_mappings", None)
        if raw_mappings:
            self._native_cat_mappings_ = {
                int(k): {str(ck): int(cv) for ck, cv in v.items()}
                for k, v in raw_mappings.items()
            }
        else:
            self._native_cat_mappings_ = None
        self._target_encoding_bins_ = self._target_encoding_bins_from_native(native_result)
        summary = native_result.summary
        self.best_iteration_ = summary.best_validation_round
        self.best_score_ = (
            float(summary.best_validation_loss)
            if summary.best_validation_loss is not None
            else None
        )
        self.n_estimators_ = int(summary.rounds_completed)
        self.rounds_completed_ = int(summary.rounds_completed)
        self.stop_reason_ = (
            str(summary.stop_reason) if summary.stop_reason is not None else None
        )
        self.diagnostics_per_round_ = _diagnostics_to_dicts(
            getattr(summary, "diagnostics_per_round", None)
        )
        self.resolved_training_policy_ = _resolved_training_policy_to_dict(summary)
        self.evals_result_ = self._build_evals_result(summary)
        self._use_custom_metric_best_score(summary)
        total_fit_seconds = time.perf_counter() - self._fit_start_time
        self.fit_timing_ = {
            "input_adaptation_seconds": float(input_adaptation_seconds),
            "native_bridge_prepare_seconds": float(summary.bridge_prepare_seconds),
            "native_train_seconds": float(summary.native_train_seconds),
            "total_fit_seconds": float(total_fit_seconds),
        }
        self._record_fit_neutralization_contract()
        if fit_X is not None:
            self._publish_fitted_schema(fit_X, self._n_features_in)
        else:
            self.n_features_in_ = int(self._n_features_in)
        self._is_fitted = True
        if fit_X is not None:
            self._record_post_fit_factor_exposure_diagnostics(
                fit_X, transformed_factor_exposures
            )
        return self

    def _apply_feature_bundling_diagnostics(
        self, native_result: object, feature_count: int
    ) -> None:
        diagnostics = getattr(native_result, "feature_bundling_diagnostics", None)
        if diagnostics is None:
            self.feature_bundling_diagnostics_ = {
                "active": False,
                "original_feature_count": int(feature_count),
                "effective_feature_count": int(feature_count),
                "bundle_count": 0,
                "bundled_feature_count": 0,
                "skipped_feature_count": 0,
                "observed_conflict_count": 0,
            }
            return
        self.feature_bundling_diagnostics_ = {
            "active": bool(diagnostics.active),
            "original_feature_count": int(diagnostics.original_feature_count),
            "effective_feature_count": int(diagnostics.effective_feature_count),
            "bundle_count": int(diagnostics.bundle_count),
            "bundled_feature_count": int(diagnostics.bundled_feature_count),
            "skipped_feature_count": int(diagnostics.skipped_feature_count),
            "observed_conflict_count": int(diagnostics.observed_conflict_count),
        }
        self._warn_if_feature_bundling_inert()

    def _warn_if_feature_bundling_inert(self) -> None:
        """Warn when bundling was asked for but nothing could be bundled.

        Bundle discovery treats *bin 0* as a feature's "empty" value and
        skips any column that is more than a quarter non-zero. Linear
        binning and the default greedy ``"quantile"`` borders map a
        nonnegative column's 0.0 to bin 0; under ``"rank"`` (or a column with
        negative values) the zeros can land in a higher bin, so every
        candidate is skipped and the request silently does nothing.
        """
        diagnostics = getattr(self, "feature_bundling_diagnostics_", None)
        if not diagnostics or diagnostics.get("active"):
            return
        if getattr(self, "feature_bundling", "off") == "off":
            return
        message = (
            "feature_bundling='exact' produced no bundles, so training ran "
            f"unbundled ({diagnostics.get('skipped_feature_count', 0)} of "
            f"{diagnostics.get('original_feature_count', 0)} features were "
            "skipped as bundle candidates)."
        )
        if diagnostics.get("observed_conflict_count"):
            message += (
                " Some candidate features were not mutually exclusive on "
                "every row."
            )
        elif self.continuous_binning_strategy == "quantile":
            message += (
                " Bundle discovery requires each sparse feature's dominant "
                "value to occupy bin 0. continuous_binning_strategy='quantile' "
                "guarantees this only for columns without negative values; "
                "for columns with negative values, try "
                "continuous_binning_strategy='linear'."
            )
        elif self.continuous_binning_strategy != "linear":
            message += (
                " Bundle discovery requires each sparse feature's dominant "
                "value to occupy bin 0, which "
                f"continuous_binning_strategy='{self.continuous_binning_strategy}' "
                "does not guarantee; try continuous_binning_strategy='linear'."
            )
        warnings.warn(message, UserWarning, stacklevel=3)

    def _publish_fitted_schema(self, X: object, feature_count: int) -> None:
        self.n_features_in_ = int(feature_count)
        columns = getattr(X, "columns", None)
        if columns is not None:
            names = list(columns)
            if len(names) == feature_count and all(
                isinstance(name, str) for name in names
            ):
                self.feature_names_in_ = np.asarray(names, dtype=object)
                return
        if hasattr(self, "feature_names_in_"):
            del self.feature_names_in_

    def _fit_with_legacy_native_bridge(
        self,
        *,
        X: object,
        targets: list[float],
        dense_training_payload: tuple[list[float], int, int] | None,
        training_rows: list[list[float]] | None,
        feature_count: int,
        categorical_feature_index: int | None,
        categorical_values: list[str] | None,
        time_index: list[int] | None,
        eval_set: tuple[object, object] | None,
        input_adaptation_seconds: float,
        factor_exposure_values: list[float] | None,
        factor_exposure_row_count: int,
        factor_exposure_factor_count: int,
        transformed_factor_exposures: object | None,
        init_continuous_feature_quantile_cuts: list[list[float]] | None = None,
    ) -> "GBMRegressor":
        if native_callback_kwargs():
            raise RuntimeError(
                "callbacks require a native alloygbm build "
                "with training summary support"
            )
        if self.feature_bundling != "off":
            raise RuntimeError(
                "feature_bundling='exact' requires a native alloygbm build "
                "with training summary support"
            )
        if self.random_strength is not None:
            raise RuntimeError(
                "random_strength requires a native alloygbm build "
                "with training summary support"
            )
        if self._multiclass_strategy_kwargs():
            raise RuntimeError(
                "multiclass_strategy and multiclass_hessian require a native alloygbm build "
                "with training summary support"
            )
        if self._leaf_math_kwargs():
            raise RuntimeError(
                "glm_hessian, grn_strength and quantized_grad require a native alloygbm build "
                "with training summary support"
            )
        if self.era_split_mode != "none":
            raise RuntimeError(
                "era_split_mode requires a native alloygbm build "
                "with training summary support"
            )
        if eval_set is not None:
            raise RuntimeError(
                "eval_set requires a native alloygbm build with training summary support"
            )
        if self.training_mode == "morph":
            raise RuntimeError(
                "training_mode='morph' requires a native alloygbm build with training summary support"
            )
        if (
            self.min_data_in_leaf != 1
            or self.lambda_l1 != 0.0
            or self.lambda_l2 != 0.0
            or self.min_child_hessian != 0.0
        ):
            raise RuntimeError(
                "explicit regularization and min_data_in_leaf require a native alloygbm build with training summary support"
            )

        fit_start = time.perf_counter()
        ranking_sigma_kwargs = (
            {
                "ranking_sigma": self.ranking_sigma,
                "lambdarank_truncation_level": self.lambdarank_truncation_level,
                "lambdarank_normalize": self.lambdarank_normalize,
            }
            if hasattr(self, "ranking_sigma")
            else {}
        )
        native_training_rows: object | None = None
        active_dense_training_payload = dense_training_payload
        rows = training_rows
        if active_dense_training_payload is None:
            assert rows is not None
            self._uses_continuous_binning = not self._rows_are_pre_binned(
                rows, self.continuous_binning_max_bins
            )
            if self._uses_continuous_binning:
                if self.continuous_binning_strategy == "linear":
                    mins, maxs = self._derive_continuous_feature_bounds(rows)
                    self._continuous_feature_mins = mins
                    self._continuous_feature_maxs = maxs
                    if _linear_tail_rank_enabled_from_env():
                        core_span_ratio_threshold = (
                            _linear_tail_core_span_ratio_threshold_from_env()
                        )
                        rank_flags, sorted_values = (
                            self._derive_continuous_feature_tail_rank_plan(
                                rows, core_span_ratio_threshold
                            )
                        )
                        self._continuous_feature_linear_rank_flags = rank_flags
                        if any(rank_flags):
                            self._continuous_feature_sorted_values = sorted_values
                            native_training_rows = (
                                self._quantize_rows_linear_with_selective_rank(
                                    rows, mins, maxs, rank_flags, sorted_values,
                                    max_bins=self.continuous_binning_max_bins,
                                )
                            )
                        else:
                            self._continuous_feature_sorted_values = None
                            native_training_rows = self._quantize_rows_linear(
                                rows, mins, maxs,
                                max_bins=self.continuous_binning_max_bins,
                            )
                    else:
                        self._continuous_feature_sorted_values = None
                        self._continuous_feature_linear_rank_flags = None
                        native_training_rows = self._quantize_rows_linear(
                            rows, mins, maxs,
                            max_bins=self.continuous_binning_max_bins,
                        )
                    self._continuous_feature_quantile_cuts = None
                elif self.continuous_binning_strategy == "rank":
                    sorted_values = self._derive_continuous_feature_sorted_values(rows)
                    self._continuous_feature_sorted_values = sorted_values
                    self._continuous_feature_mins = None
                    self._continuous_feature_maxs = None
                    self._continuous_feature_quantile_cuts = None
                    self._continuous_feature_linear_rank_flags = None
                    native_training_rows = self._quantize_rows_rank(
                        rows, sorted_values,
                        max_bins=self.continuous_binning_max_bins,
                    )
                else:
                    if init_continuous_feature_quantile_cuts is not None:
                        quantile_cuts = init_continuous_feature_quantile_cuts
                    else:
                        quantile_cuts = self._derive_continuous_feature_quantile_cuts(
                            rows,
                            self.continuous_binning_max_bins,
                            tail_bin_fraction=self.tail_bin_fraction,
                        )
                    self._continuous_feature_quantile_cuts = quantile_cuts
                    self._continuous_feature_sorted_values = None
                    self._continuous_feature_mins = None
                    self._continuous_feature_maxs = None
                    self._continuous_feature_linear_rank_flags = None
                    native_training_rows = self._quantize_rows_quantile(
                        rows, quantile_cuts,
                        max_bins=self.continuous_binning_max_bins,
                    )
            else:
                self._continuous_feature_mins = None
                self._continuous_feature_maxs = None
                self._continuous_feature_sorted_values = None
                self._continuous_feature_quantile_cuts = None
                self._continuous_feature_linear_rank_flags = None
                native_training_rows = rows
        else:
            flat_values, row_count, dense_feature_count = active_dense_training_payload
            if self._check_pre_binned_integers(
                flat_values, self.continuous_binning_max_bins
            ):
                self._uses_continuous_binning = False
                self._continuous_feature_mins = None
                self._continuous_feature_maxs = None
                self._continuous_feature_sorted_values = None
                self._continuous_feature_quantile_cuts = None
                self._continuous_feature_linear_rank_flags = None
            else:
                self._uses_continuous_binning = True
                rows = self._validate_rows(X)
                if self.continuous_binning_strategy == "linear":
                    mins, maxs = self._derive_dense_feature_bounds(
                        flat_values, row_count, dense_feature_count
                    )
                    self._continuous_feature_mins = mins
                    self._continuous_feature_maxs = maxs
                    if _linear_tail_rank_enabled_from_env():
                        core_span_ratio_threshold = (
                            _linear_tail_core_span_ratio_threshold_from_env()
                        )
                        rank_flags, sorted_values = (
                            self._derive_continuous_feature_tail_rank_plan(
                                rows, core_span_ratio_threshold
                            )
                        )
                        self._continuous_feature_linear_rank_flags = rank_flags
                        if any(rank_flags):
                            self._continuous_feature_sorted_values = sorted_values
                            active_dense_training_payload = (
                                self._quantize_dense_values_linear_with_selective_rank(
                                    flat_values,
                                    row_count,
                                    dense_feature_count,
                                    mins,
                                    maxs,
                                    rank_flags,
                                    sorted_values,
                                    max_bins=self.continuous_binning_max_bins,
                                ),
                                row_count,
                                dense_feature_count,
                            )
                        else:
                            self._continuous_feature_sorted_values = None
                            active_dense_training_payload = (
                                self._quantize_dense_values_linear(
                                    flat_values, row_count, dense_feature_count, mins, maxs,
                                    max_bins=self.continuous_binning_max_bins,
                                ),
                                row_count,
                                dense_feature_count,
                            )
                    else:
                        self._continuous_feature_sorted_values = None
                        self._continuous_feature_linear_rank_flags = None
                        active_dense_training_payload = (
                            self._quantize_dense_values_linear(
                                flat_values, row_count, dense_feature_count, mins, maxs,
                                max_bins=self.continuous_binning_max_bins,
                            ),
                            row_count,
                            dense_feature_count,
                        )
                    self._continuous_feature_quantile_cuts = None
                elif self.continuous_binning_strategy == "rank":
                    sorted_values = self._derive_dense_sorted_feature_values(
                        flat_values, row_count, dense_feature_count
                    )
                    self._continuous_feature_sorted_values = sorted_values
                    self._continuous_feature_mins = None
                    self._continuous_feature_maxs = None
                    self._continuous_feature_quantile_cuts = None
                    self._continuous_feature_linear_rank_flags = None
                    active_dense_training_payload = (
                        self._quantize_dense_values_rank(
                            flat_values, row_count, dense_feature_count, sorted_values,
                            max_bins=self.continuous_binning_max_bins,
                        ),
                        row_count,
                        dense_feature_count,
                    )
                else:
                    if init_continuous_feature_quantile_cuts is not None:
                        quantile_cuts = init_continuous_feature_quantile_cuts
                    else:
                        quantile_cuts = self._derive_dense_feature_quantile_cuts(
                            flat_values,
                            row_count,
                            dense_feature_count,
                            self.continuous_binning_max_bins,
                            tail_bin_fraction=self.tail_bin_fraction,
                        )
                    self._continuous_feature_quantile_cuts = quantile_cuts
                    self._continuous_feature_sorted_values = None
                    self._continuous_feature_mins = None
                    self._continuous_feature_maxs = None
                    self._continuous_feature_linear_rank_flags = None
                    active_dense_training_payload = (
                        self._quantize_dense_values_quantile(
                            flat_values, row_count, dense_feature_count, quantile_cuts,
                            max_bins=self.continuous_binning_max_bins,
                        ),
                        row_count,
                        dense_feature_count,
                    )

        if active_dense_training_payload is not None:
            train_regression_artifact_dense = _base._load_native_train_regression_artifact_dense()
            artifact_bytes = train_regression_artifact_dense(
                values=active_dense_training_payload[0],
                row_count=active_dense_training_payload[1],
                feature_count=active_dense_training_payload[2],
                targets=targets,
                learning_rate=self.learning_rate,
                max_depth=self._resolved_max_depth(),
                row_subsample=self.row_subsample,
                col_subsample=self.col_subsample,
                colsample_bynode=self.colsample_bynode,
                min_validation_improvement=self.min_validation_improvement,
                seed=self.seed,
                deterministic=self.deterministic,
                rounds=self.n_estimators,
                early_stopping_rounds=self.early_stopping_rounds,
                categorical_feature_index=categorical_feature_index,
                categorical_feature_values=categorical_values,
                training_policy=self.training_policy,
                store_node_stats=self.store_node_stats,
                categorical_smoothing=self.categorical_smoothing,
                categorical_min_samples_leaf=self.categorical_min_samples_leaf,
                categorical_time_aware=self.categorical_time_aware,
                categorical_encoding_folds=int(self.categorical_encoding_folds),
                time_index=time_index,
                continuous_binning_strategy=self.continuous_binning_strategy,
                continuous_binning_max_bins=self.continuous_binning_max_bins,
                quantile_sketch_max_rows=self.quantile_sketch_max_rows,
                tail_bin_fraction=self.tail_bin_fraction,
                objective=self._objective_name(),
                leaf_model=self.leaf_model,
                pl_split_candidates=self.pl_split_candidates,
                leaf_solver=self.leaf_solver,
                dro_radius=self.dro_radius,
                dro_metric=self.dro_metric,
                neutralization=self.neutralization,
                factor_neutralization_lambda=self.factor_neutralization_lambda,
                factor_penalty=self.factor_penalty,
                neutralization_per_era=self.neutralization_per_era,
                factor_exposure_values=factor_exposure_values,
                factor_exposure_row_count=(
                    factor_exposure_row_count if factor_exposure_values is not None else None
                ),
                factor_exposure_factor_count=(
                    factor_exposure_factor_count
                    if factor_exposure_values is not None
                    else None
                ),
                boosting_mode=self.boosting_mode,
                goss_top_rate=(
                    self.goss_top_rate if self.boosting_mode == "goss" else None
                ),
                goss_other_rate=(
                    self.goss_other_rate if self.boosting_mode == "goss" else None
                ),
                dart_drop_rate=(
                    self.dart_drop_rate if self.boosting_mode == "dart" else None
                ),
                dart_max_drop=(
                    self.dart_max_drop if self.boosting_mode == "dart" else None
                ),
                dart_normalize_type=(
                    self.dart_normalize_type if self.boosting_mode == "dart" else None
                ),
                dart_sample_type=(
                    self.dart_sample_type if self.boosting_mode == "dart" else None
                ),
                dart_skip_drop=(
                    self.dart_skip_drop if self.boosting_mode == "dart" else None
                ),
                mvs_reg=(
                    self.mvs_reg if self.boosting_mode == "mvs" else None
                ),
                tweedie_variance_power=(
                    self.tweedie_variance_power
                    if self._objective_name() == "tweedie"
                    else None
                ),
                poisson_max_delta_step=(
                    self.poisson_max_delta_step
                    if self._objective_name() == "poisson"
                    else None
                ),
                quantile_alpha=(
                    self.quantile_alpha
                    if self._objective_name() == "quantile"
                    else None
                ),
                n_jobs=self.n_jobs,
                **ranking_sigma_kwargs,
            )
        else:
            train_regression_artifact = _base._load_native_train_regression_artifact()
            artifact_bytes = train_regression_artifact(
                rows=native_training_rows,
                targets=targets,
                learning_rate=self.learning_rate,
                max_depth=self._resolved_max_depth(),
                row_subsample=self.row_subsample,
                col_subsample=self.col_subsample,
                colsample_bynode=self.colsample_bynode,
                min_validation_improvement=self.min_validation_improvement,
                seed=self.seed,
                deterministic=self.deterministic,
                rounds=self.n_estimators,
                early_stopping_rounds=self.early_stopping_rounds,
                categorical_feature_index=categorical_feature_index,
                categorical_feature_values=categorical_values,
                training_policy=self.training_policy,
                store_node_stats=self.store_node_stats,
                categorical_smoothing=self.categorical_smoothing,
                categorical_min_samples_leaf=self.categorical_min_samples_leaf,
                categorical_time_aware=self.categorical_time_aware,
                categorical_encoding_folds=int(self.categorical_encoding_folds),
                time_index=time_index,
                continuous_binning_strategy=self.continuous_binning_strategy,
                continuous_binning_max_bins=self.continuous_binning_max_bins,
                quantile_sketch_max_rows=self.quantile_sketch_max_rows,
                tail_bin_fraction=self.tail_bin_fraction,
                objective=self._objective_name(),
                leaf_model=self.leaf_model,
                pl_split_candidates=self.pl_split_candidates,
                leaf_solver=self.leaf_solver,
                dro_radius=self.dro_radius,
                dro_metric=self.dro_metric,
                neutralization=self.neutralization,
                factor_neutralization_lambda=self.factor_neutralization_lambda,
                factor_penalty=self.factor_penalty,
                neutralization_per_era=self.neutralization_per_era,
                factor_exposure_values=factor_exposure_values,
                factor_exposure_row_count=(
                    factor_exposure_row_count if factor_exposure_values is not None else None
                ),
                factor_exposure_factor_count=(
                    factor_exposure_factor_count
                    if factor_exposure_values is not None
                    else None
                ),
                boosting_mode=self.boosting_mode,
                goss_top_rate=(
                    self.goss_top_rate if self.boosting_mode == "goss" else None
                ),
                goss_other_rate=(
                    self.goss_other_rate if self.boosting_mode == "goss" else None
                ),
                dart_drop_rate=(
                    self.dart_drop_rate if self.boosting_mode == "dart" else None
                ),
                dart_max_drop=(
                    self.dart_max_drop if self.boosting_mode == "dart" else None
                ),
                dart_normalize_type=(
                    self.dart_normalize_type if self.boosting_mode == "dart" else None
                ),
                dart_sample_type=(
                    self.dart_sample_type if self.boosting_mode == "dart" else None
                ),
                dart_skip_drop=(
                    self.dart_skip_drop if self.boosting_mode == "dart" else None
                ),
                mvs_reg=(
                    self.mvs_reg if self.boosting_mode == "mvs" else None
                ),
                tweedie_variance_power=(
                    self.tweedie_variance_power
                    if self._objective_name() == "tweedie"
                    else None
                ),
                poisson_max_delta_step=(
                    self.poisson_max_delta_step
                    if self._objective_name() == "poisson"
                    else None
                ),
                quantile_alpha=(
                    self.quantile_alpha
                    if self._objective_name() == "quantile"
                    else None
                ),
                n_jobs=self.n_jobs,
                **ranking_sigma_kwargs,
            )

        self._n_features_in = feature_count
        self._artifact_bytes = bytes(artifact_bytes)
        self._native_predictor_handle = self._build_native_predictor_handle(
            self._artifact_bytes
        )
        self._convert_predictor_thresholds_to_float()
        self.best_iteration_ = None
        self.best_score_ = None
        self.n_estimators_ = self.n_estimators
        loss_metric = self._loss_metric_name()
        self.evals_result_ = {"train": {"rmse": [], loss_metric: []}}
        total_fit_seconds = time.perf_counter() - fit_start
        self.fit_timing_ = {
            "input_adaptation_seconds": float(input_adaptation_seconds),
            "native_bridge_prepare_seconds": 0.0,
            "native_train_seconds": float(total_fit_seconds),
            "total_fit_seconds": float(total_fit_seconds),
        }
        self._record_fit_neutralization_contract()
        self._publish_fitted_schema(X, feature_count)
        self._is_fitted = True
        self._record_post_fit_factor_exposure_diagnostics(
            X, transformed_factor_exposures
        )
        return self

    @staticmethod
    def _prediction_array(values: object) -> np.ndarray:
        if isinstance(values, np.ndarray):
            return values.reshape(-1)
        return np.asarray(values, dtype=np.float32).reshape(-1)

    def _check_prediction_feature_count(self, feature_count: int) -> None:
        if feature_count != self.n_features_in_:
            raise ValueError(
                f"X has {feature_count} features, but {type(self).__name__} is expecting "
                f"{self.n_features_in_} features as input"
            )

    def _use_custom_metric_best_score(self, summary: object) -> None:
        """With a custom ``eval_metric``, report its value as ``best_score_``.

        The engine already picks ``best_iteration_`` by the custom metric;
        its summary carries the built-in loss at that round, so swap in the
        metric's own value there, as XGBoost and LightGBM do.
        """
        values = getattr(summary, "custom_metric_values", None)
        if not values or not getattr(summary, "custom_metric_name", None):
            return
        best = self.best_iteration_
        if best is not None and 0 <= int(best) < len(values):
            self.best_score_ = float(values[int(best)])

    @property
    def feature_importances_(self) -> np.ndarray:
        """Normalized split-gain feature importances of shape ``(n_features_in_,)``."""
        self._require_fitted()
        if self._artifact_bytes is None:
            raise RuntimeError("GBMRegressor native artifact is not available")
        if self._native_predictor_handle is None:
            self._predictor_needs_rebuild = False
            self._native_predictor_handle = self._build_native_predictor_handle(
                self._artifact_bytes
            )
            self._convert_predictor_thresholds_to_float()
        raw_gains = np.asarray(
            self._native_predictor_handle.gain_feature_importances(),
            dtype=np.float64,
        )
        total = float(raw_gains.sum())
        if total > 0.0:
            return raw_gains / total
        return np.zeros_like(raw_gains, dtype=np.float64)

    def _predict_with_options(
        self,
        X: object,
        *,
        num_iteration: int | None = None,
        raw: bool = False,
    ) -> np.ndarray:
        self._require_fitted()
        if self._artifact_bytes is None:
            raise RuntimeError("GBMRegressor native artifact is not available")
        if num_iteration is not None:
            if isinstance(num_iteration, (bool, np.bool_)) or not isinstance(
                num_iteration, (int, np.integer)
            ):
                raise ValueError("num_iteration must be a non-negative integer or None")
            num_iteration = int(num_iteration)
            if num_iteration < 0:
                raise ValueError("num_iteration must be >= 0")
        # Lazily reconstruct the native predictor after pickle roundtrip.
        if self._native_predictor_handle is None and getattr(
            self, "_predictor_needs_rebuild", False
        ):
            self._predictor_needs_rebuild = False
            self._native_predictor_handle = self._build_native_predictor_handle(
                self._artifact_bytes
            )
            self._convert_predictor_thresholds_to_float()
        # Convert native categorical columns to integer IDs before prediction.
        X = self._apply_native_cat_mappings_for_predict(X)
        X = self._validate_numeric_features(X)
        if self._float_thresholds_converted:
            candidate = self._native_matrix_fast_path_candidate(X)
            if candidate is not None:
                arr = np.ascontiguousarray(candidate, dtype=np.float32)
                self._check_prediction_feature_count(arr.shape[1])
                fn = getattr(
                    self._native_predictor_handle, "predict_numpy_with_options", None
                )
                if callable(fn):
                    return self._prediction_array(fn(arr, num_iteration, raw))
            dense_payload = self._native_matrix_flat_payload(X)
            if dense_payload is not None:
                flat_values, row_count, feature_count = dense_payload
                self._check_prediction_feature_count(feature_count)
                fn = getattr(
                    self._native_predictor_handle, "predict_dense_with_options", None
                )
                if callable(fn):
                    return self._prediction_array(
                        fn(flat_values, row_count, feature_count, num_iteration, raw)
                    )
        # Fallback: convert validated rows to contiguous float32 (quantized if needed)
        rows = self._validate_rows(X)
        if self._uses_continuous_binning and not self._float_thresholds_converted:
            rows = self._quantize_rows_for_prediction(rows)
        arr = np.ascontiguousarray(rows, dtype=np.float32)
        self._check_prediction_feature_count(arr.shape[1])
        fn = getattr(self._native_predictor_handle, "predict_numpy_with_options", None)
        if callable(fn):
            return self._prediction_array(fn(arr, num_iteration, raw))
        raise RuntimeError("Native predictor does not support prediction with options")

    def _predict_raw(self, X: object, *, num_iteration: int | None = None) -> np.ndarray:
        """Predict raw margins (before post-transform such as sigmoid or exp)."""
        return self._predict_with_options(X, num_iteration=num_iteration, raw=True)

    def predict(self, X: object, *, num_iteration: int | None = None) -> np.ndarray:
        """Predict using the fitted native artifact."""
        if num_iteration is not None:
            return self._predict_with_options(X, num_iteration=num_iteration, raw=False)
        self._require_fitted()
        if self._artifact_bytes is None:
            raise RuntimeError("GBMRegressor native artifact is not available")
        # Lazily reconstruct the native predictor after pickle roundtrip.
        if self._native_predictor_handle is None and getattr(
            self, "_predictor_needs_rebuild", False
        ):
            self._predictor_needs_rebuild = False
            self._native_predictor_handle = self._build_native_predictor_handle(
                self._artifact_bytes
            )
            self._convert_predictor_thresholds_to_float()
        # Convert native categorical columns to integer IDs before prediction.
        X = self._apply_native_cat_mappings_for_predict(X)
        X = self._validate_numeric_features(X)
        rows: object
        # Fast path: float thresholds + zero-copy numpy — no data copying
        if self._float_thresholds_converted:
            try:
                import numpy as _np

                candidate = self._native_matrix_fast_path_candidate(X)
                if candidate is not None:
                    arr = _np.ascontiguousarray(candidate, dtype=_np.float32)
                    self._check_prediction_feature_count(arr.shape[1])
                    predict_numpy_array = getattr(
                        self._native_predictor_handle, "predict_numpy_array", None
                    )
                    if callable(predict_numpy_array):
                        return self._prediction_array(predict_numpy_array(arr))
                    predict_numpy = getattr(
                        self._native_predictor_handle, "predict_numpy", None
                    )
                    if callable(predict_numpy):
                        return self._prediction_array(predict_numpy(arr))
            except ImportError:
                pass

        if self._uses_continuous_binning:
            dense_payload = self._native_matrix_flat_payload(X)
            if dense_payload is not None:
                flat_values, row_count, feature_count = dense_payload
                self._check_prediction_feature_count(feature_count)
                # Float threshold fallback (when bytes path unavailable)
                if self._float_thresholds_converted:
                    predict_dense = getattr(
                        self._native_predictor_handle, "predict_dense", None
                    )
                    if callable(predict_dense):
                        return self._prediction_array(
                            predict_dense(flat_values, row_count, feature_count)
                        )

                # Use Rust-side fused quantize+predict when native handle is available
                if self.continuous_binning_strategy == "linear":
                    mins, maxs = self._require_continuous_feature_bounds()
                    rank_flags = self._continuous_feature_linear_rank_flags
                    if rank_flags is not None and any(rank_flags):
                        sorted_values = self._require_continuous_feature_sorted_values()
                        predict_fn = getattr(
                            self._native_predictor_handle,
                            "predict_dense_quantized_linear_rank",
                            None,
                        )
                        if callable(predict_fn):
                            return self._prediction_array(
                                predict_fn(
                                    flat_values,
                                    row_count,
                                    feature_count,
                                    list(mins),
                                    list(maxs),
                                    list(rank_flags),
                                    [list(sv) for sv in sorted_values],
                                    _max_data_bin_for_max_bins(
                                        self.continuous_binning_max_bins
                                    ),
                                )
                            )
                        # Fallback to Python quantization
                        dense_payload = (
                            self._quantize_dense_values_linear_with_selective_rank(
                                flat_values,
                                row_count,
                                feature_count,
                                mins,
                                maxs,
                                rank_flags,
                                sorted_values,
                                max_bins=self.continuous_binning_max_bins,
                            ),
                            row_count,
                            feature_count,
                        )
                    else:
                        predict_fn = getattr(
                            self._native_predictor_handle,
                            "predict_dense_quantized_linear",
                            None,
                        )
                        if callable(predict_fn):
                            return self._prediction_array(
                                predict_fn(
                                    flat_values,
                                    row_count,
                                    feature_count,
                                    list(mins),
                                    list(maxs),
                                    _max_data_bin_for_max_bins(
                                        self.continuous_binning_max_bins
                                    ),
                                )
                            )
                        # Fallback to Python quantization
                        dense_payload = (
                            self._quantize_dense_values_linear(
                                flat_values,
                                row_count,
                                feature_count,
                                mins,
                                maxs,
                                max_bins=self.continuous_binning_max_bins,
                            ),
                            row_count,
                            feature_count,
                        )
                elif self.continuous_binning_strategy == "rank":
                    sorted_values = self._require_continuous_feature_sorted_values()
                    dense_payload = (
                        self._quantize_dense_values_rank(
                            flat_values,
                            row_count,
                            feature_count,
                            sorted_values,
                            max_bins=self.continuous_binning_max_bins,
                        ),
                        row_count,
                        feature_count,
                    )
                else:
                    quantile_cuts = self._require_continuous_feature_quantile_cuts()
                    dense_payload = (
                        self._quantize_dense_values_quantile(
                            flat_values,
                            row_count,
                            feature_count,
                            quantile_cuts,
                            max_bins=self.continuous_binning_max_bins,
                        ),
                        row_count,
                        feature_count,
                    )
                flat_values, row_count, feature_count = dense_payload
                predict_dense = getattr(self._native_predictor_handle, "predict_dense", None)
                if callable(predict_dense):
                    return self._prediction_array(
                        predict_dense(flat_values, row_count, feature_count)
                    )
                predictor_predict_batch_dense = _base._load_native_predictor_predict_batch_dense()
                return self._prediction_array(
                    predictor_predict_batch_dense(
                        self._artifact_bytes, flat_values, row_count, feature_count
                    )
                )
            if self._float_thresholds_converted:
                # Float thresholds: send raw (unquantized) rows directly
                validated_rows = self._validate_rows(X)
                self._check_prediction_feature_count(len(validated_rows[0]))
                rows = validated_rows
            else:
                quantized_rows = self._quantize_rows_for_prediction(self._validate_rows(X))
                self._check_prediction_feature_count(len(quantized_rows[0]))
                rows = quantized_rows
        else:
            dense_payload = self._native_matrix_flat_payload(X)
            if dense_payload is not None:
                _, _, feature_count = dense_payload
                self._check_prediction_feature_count(feature_count)
                rows = dense_payload
            else:
                validated_rows = self._validate_rows(X)
                self._check_prediction_feature_count(len(validated_rows[0]))
                rows = validated_rows
        if self._native_predictor_handle is not None:
            if isinstance(rows, tuple):
                predict_dense = getattr(self._native_predictor_handle, "predict_dense", None)
                if callable(predict_dense):
                    try:
                        flat_values, row_count, feature_count = rows
                        return self._prediction_array(
                            predict_dense(flat_values, row_count, feature_count)
                        )
                    except RuntimeError:
                        self._native_predictor_handle = None
            predict_batch = getattr(self._native_predictor_handle, "predict_batch", None)
            if callable(predict_batch) and not isinstance(rows, tuple):
                try:
                    return self._prediction_array(predict_batch(rows))
                except RuntimeError:
                    self._native_predictor_handle = None
        if isinstance(rows, tuple):
            flat_values, row_count, feature_count = rows
            predictor_predict_batch_canonical_dense = (
                _base._load_native_predictor_predict_batch_canonical_dense()
            )
            return self._prediction_array(
                predictor_predict_batch_canonical_dense(
                    self._artifact_bytes,
                    flat_values,
                    row_count=row_count,
                    feature_count=feature_count,
                )
            )
        predictor_predict_batch_canonical = _base._load_native_predictor_predict_batch_canonical()
        return self._prediction_array(
            predictor_predict_batch_canonical(self._artifact_bytes, rows)
        )

    def apply(self, X: object) -> np.ndarray:
        """Return the leaf each row lands in, for every tree.

        The result is an ``(n_samples, n_trees)`` int32 array. Leaf indices
        are numbered ``0..n_leaves - 1`` within each tree, like LightGBM's
        ``pred_leaf`` and scikit-learn's ``apply``. Single-output models only
        (regression, binary classification and ranking).
        """
        leaf_indices, _ = self._leaf_assignments(X)
        return leaf_indices.astype(np.int32, copy=False)

    def _leaf_assignments(self, X: object) -> tuple[np.ndarray, np.ndarray]:
        """Leaf indices and per-tree raw-score contributions, both ``(n, n_trees)``."""
        if getattr(self, "n_classes_", 2) > 2:
            raise NotImplementedError(
                "apply() is not supported for multi-class models yet"
            )
        matrix = self._predictor_input_matrix(X)
        predict_leaf = getattr(self._native_predictor_handle, "predict_leaf_numpy", None)
        if not callable(predict_leaf):
            raise RuntimeError("leaf indices require the native AlloyGBM predictor")
        leaf_indices, leaf_outputs = predict_leaf(matrix)
        return np.asarray(leaf_indices), np.asarray(leaf_outputs)

    def _ensure_native_predictor_handle(self) -> object:
        """Build (once) the native predictor handle used for leaf-level access."""
        self._require_fitted()
        if self._artifact_bytes is None:
            raise RuntimeError(f"{type(self).__name__} native artifact is not available")
        if self._native_predictor_handle is None:
            self._predictor_needs_rebuild = False
            self._native_predictor_handle = self._build_native_predictor_handle(
                self._artifact_bytes, required=True
            )
            self._convert_predictor_thresholds_to_float()
        return self._native_predictor_handle

    def _tree_arrays(self) -> dict:
        """Every tree's nodes as flat arrays (see ``alloygbm.refit``)."""
        handle = self._ensure_native_predictor_handle()
        tree_arrays = getattr(handle, "tree_arrays", None)
        if not callable(tree_arrays):
            raise RuntimeError("tree structure requires the native AlloyGBM predictor")
        return tree_arrays()

    def _predictor_input_matrix(self, X: object) -> np.ndarray:
        """Rows of ``X`` in the space the native predictor's thresholds use.

        Mirrors ``predict()``: categorical mappings are applied, then rows are
        passed raw when thresholds are floats, or quantized into the trained
        bin space otherwise. Returns a C-contiguous float32 matrix.
        """
        self._ensure_native_predictor_handle()
        X = self._apply_native_cat_mappings_for_predict(X)
        X = self._validate_numeric_features(X)
        # Mirror predict(): float thresholds take raw values; otherwise rows
        # are quantized into the bin space the trees were trained in.
        if self._float_thresholds_converted:
            candidate = self._native_matrix_fast_path_candidate(X)
            rows = candidate if candidate is not None else self._validate_rows(X)
        elif self._uses_continuous_binning:
            payload = self._native_matrix_flat_payload(X)
            if payload is not None:
                flat_values, row_count, feature_count = payload
                self._check_prediction_feature_count(feature_count)
                rows = np.asarray(
                    self._quantize_dense_values_for_prediction(
                        flat_values, row_count, feature_count
                    ),
                    dtype=np.float32,
                ).reshape(row_count, feature_count)
            else:
                rows = self._quantize_rows_for_prediction(self._validate_rows(X))
        else:
            candidate = self._native_matrix_fast_path_candidate(X)
            rows = candidate if candidate is not None else self._validate_rows(X)
        matrix = np.ascontiguousarray(rows, dtype=np.float32)
        if matrix.ndim != 2:
            raise ValueError("X must be a 2D matrix of feature rows")
        self._check_prediction_feature_count(matrix.shape[1])
        return matrix

    def score(self, X: object, y: object, sample_weight: object = None) -> float:
        """Return R² score for the given test data and labels."""
        from alloygbm.evaluation import r2_score

        predictions = self.predict(X)
        targets = self._validate_targets(y)
        return float(r2_score(targets, predictions))

    def __sklearn_is_fitted__(self) -> bool:
        return bool(self._is_fitted and self._artifact_bytes is not None)

    def _require_fitted(self) -> None:
        _check_is_fitted(self)

    def __sklearn_tags__(self):
        if not hasattr(super(), "__sklearn_tags__"):
            return {
                "non_deterministic": not self.deterministic,
                "requires_y": True,
                "allow_nan": True,
                "X_types": ["2darray"],
            }
        tags = super().__sklearn_tags__()
        # sklearn >= 1.6 returns a Tags dataclass
        if hasattr(tags, "non_deterministic"):
            tags.non_deterministic = not self.deterministic
        if hasattr(tags, "input_tags") and hasattr(tags.input_tags, "allow_nan"):
            tags.input_tags.allow_nan = True
        if hasattr(tags, "input_tags") and hasattr(tags.input_tags, "sparse"):
            tags.input_tags.sparse = True
        return tags

    def _more_tags(self):
        return {"allow_nan": True, "requires_y": True}


class GBMRegressor(_RegressorMixin, _GBMEstimatorCore):
    """Gradient Boosted Decision Tree regressor with sklearn-compatible API.

    All constructor parameters are keyword-only and validated when ``fit``
    starts. The defaults choose the round count by early stopping
    (``n_estimators="auto"``), the depth (``max_depth="auto"``: 4 for
    regression-family objectives under the auto policy, otherwise 6) and leaf
    and sampling regularization from the data (``training_policy="auto"``).

    Objectives: ``"squared_error"`` (default), ``"poisson"``, ``"gamma"``,
    ``"tweedie"``, ``"quantile"`` or a callable
    ``objective(y_true, y_pred) -> (gradient, hessian)``.

    See the user guide's *Parameter reference* for every parameter and
    *Automatic defaults* for what the ``"auto"`` settings do.
    """


# Inject GBMRegressor into _validation's namespace so its static-method bodies
# (which reference GBMRegressor by name) can resolve the class.  This must run
# after the class statement above completes; by this point _validation is already
# imported (it was imported at the top of this file), so updating its globals is
# safe and avoids any circular-import.
import alloygbm._regressor._validation as _validation_module
_validation_module.GBMRegressor = GBMRegressor
del _validation_module

# Inject GBMRegressor into _quantization's namespace so its static-method bodies
# (which reference GBMRegressor by name) can resolve the class.
import alloygbm._regressor._quantization as _quantization_module
_quantization_module.GBMRegressor = GBMRegressor
del _quantization_module

# Advertise the public import path. `alloygbm.regressor` is the stable
# compatibility surface (the back-compat shim that re-exports this class);
# `alloygbm._regressor._core` is the private implementation module. Without
# this assignment, `GBMRegressor.__module__` would expose the private path,
# repr would print `<class 'alloygbm._regressor._core.GBMRegressor'>`, and
# newly-created pickles would store the private path — tying the pickle
# format to the internal package layout. The shim re-export means
# `alloygbm.regressor.GBMRegressor` always resolves to this class object, so
# pickles using the public path load correctly.
GBMRegressor.__module__ = "alloygbm.regressor"
