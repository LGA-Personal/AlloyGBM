"""Validation and resolution mixin for GBMRegressor."""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence

from .._sklearn_compat import _check_array, _column_or_1d


_MAX_SUPPORTED_TRAIN_ROUNDS = 4_096
_MAX_NATIVE_MIN_ROWS_PER_LEAF = (1 << 32) - 1
_MAX_FREQUENCY_WEIGHT_EXPANSION_ROWS = 1_000_000


def _resolved_training_policy_to_dict(summary: object) -> dict[str, object] | None:
    native = getattr(summary, "resolved_training_policy", None)
    if native is None:
        return None
    return {
        "requested_mode": str(native.requested_mode),
        "requested_rounds": int(native.requested_rounds),
        "effective_round_cap": int(native.effective_round_cap),
        "min_rows_per_leaf": int(native.min_rows_per_leaf),
        "min_split_gain": float(native.min_split_gain),
        "row_subsample": float(native.row_subsample),
        "col_subsample": float(native.col_subsample),
        "auto_split_l2_applied": bool(native.auto_split_l2_applied),
        "effective_split_l2": float(native.effective_split_l2),
        "split_noise_strength": float(native.split_noise_strength),
    }


_RESOLVED_TRAINING_POLICY_METADATA_KEYS = frozenset(
    {
        "requested_mode",
        "requested_rounds",
        "effective_round_cap",
        "min_rows_per_leaf",
        "min_split_gain",
        "row_subsample",
        "col_subsample",
        "auto_split_l2_applied",
        "effective_split_l2",
    }
)
# Added after the contract above shipped; metadata written before it lacks the
# key and loads with ``split_noise_strength=None`` (not recorded).
_OPTIONAL_RESOLVED_TRAINING_POLICY_METADATA_KEYS = frozenset({"split_noise_strength"})


def _resolved_training_policy_from_metadata(
    value: object,
) -> dict[str, object] | None:
    """Return a normalized policy only for the exact JSON metadata contract."""
    if type(value) is not dict:
        return None
    keys = set(value)
    if not (
        _RESOLVED_TRAINING_POLICY_METADATA_KEYS
        <= keys
        <= _RESOLVED_TRAINING_POLICY_METADATA_KEYS
        | _OPTIONAL_RESOLVED_TRAINING_POLICY_METADATA_KEYS
    ):
        return None
    split_noise_strength = value.get("split_noise_strength")
    if split_noise_strength is not None:
        if type(split_noise_strength) not in {int, float}:
            return None
        try:
            split_noise_strength = float(split_noise_strength)
        except OverflowError:
            return None
        if not math.isfinite(split_noise_strength) or split_noise_strength < 0.0:
            return None
    requested_mode = value["requested_mode"]
    requested_rounds = value["requested_rounds"]
    effective_round_cap = value["effective_round_cap"]
    min_rows_per_leaf = value["min_rows_per_leaf"]
    min_split_gain = value["min_split_gain"]
    row_subsample = value["row_subsample"]
    col_subsample = value["col_subsample"]
    auto_split_l2_applied = value["auto_split_l2_applied"]
    effective_split_l2 = value["effective_split_l2"]
    if type(requested_mode) is not str or requested_mode not in {"auto", "manual"}:
        return None
    integer_values = (requested_rounds, effective_round_cap, min_rows_per_leaf)
    if any(
        type(item) is not int or item <= 0 or item > sys.maxsize
        for item in integer_values
    ):
        return None
    if (
        requested_rounds > _MAX_SUPPORTED_TRAIN_ROUNDS
        or effective_round_cap > _MAX_SUPPORTED_TRAIN_ROUNDS
        or effective_round_cap > requested_rounds
        or min_rows_per_leaf > _MAX_NATIVE_MIN_ROWS_PER_LEAF
    ):
        return None
    float_values = (
        min_split_gain,
        row_subsample,
        col_subsample,
        effective_split_l2,
    )
    if any(type(item) not in {int, float} for item in float_values):
        return None
    if type(auto_split_l2_applied) is not bool:
        return None
    try:
        min_split_gain = float(min_split_gain)
        row_subsample = float(row_subsample)
        col_subsample = float(col_subsample)
        effective_split_l2 = float(effective_split_l2)
    except OverflowError:
        return None
    if (
        not all(
            math.isfinite(item)
            for item in (
                min_split_gain,
                row_subsample,
                col_subsample,
                effective_split_l2,
            )
        )
        or min_split_gain < 0.0
        or not 0.0 < row_subsample <= 1.0
        or not 0.0 < col_subsample <= 1.0
        or effective_split_l2 < 0.0
    ):
        return None
    return {
        "requested_mode": requested_mode,
        "requested_rounds": requested_rounds,
        "effective_round_cap": effective_round_cap,
        "min_rows_per_leaf": min_rows_per_leaf,
        "min_split_gain": min_split_gain,
        "row_subsample": row_subsample,
        "col_subsample": col_subsample,
        "auto_split_l2_applied": auto_split_l2_applied,
        "effective_split_l2": effective_split_l2,
        "split_noise_strength": split_noise_strength,
    }


class _ValidationMixin:
    """Mixin carrying validation/resolution methods for GBMRegressor.

    All 27 methods are moved verbatim from GBMRegressor in _core.py.
    ``GBMRegressor`` references inside static method bodies resolve at
    call-time from this module's globals: after defining the class, _core.py
    injects ``_validation.GBMRegressor = GBMRegressor`` (a top-level
    ``from ._core import GBMRegressor`` would create a circular import).
    """

    @staticmethod
    def _coerce_sparse_matrix(X: object) -> object:
        if hasattr(X, "toarray") and hasattr(X, "nnz"):
            try:
                from scipy import sparse as _sp

                if _sp.issparse(X):
                    if X.dtype.kind not in "buif":
                        raise ValueError("sparse features must contain real numeric values")
                    return X.astype("float32", copy=False).toarray()
            except ImportError:
                pass
        return X

    @staticmethod
    def _validate_numeric_features(X: object) -> object:
        X = _ValidationMixin._coerce_sparse_matrix(X)
        preserves_input = isinstance(X, Sequence) or any(
            hasattr(X, adapter) for adapter in ("to_numpy", "to_list", "tolist")
        )
        validation_input = X
        if (
            preserves_input
            and not isinstance(X, Sequence)
            and not hasattr(X, "shape")
            and not hasattr(X, "__array__")
            and not hasattr(X, "__array_namespace__")
        ):
            validation_input = GBMRegressor._coerce_sequence_like(X, "X")
        elif (
            not preserves_input
            and X is not None
            and not hasattr(X, "shape")
            and not hasattr(X, "__array__")
            and not hasattr(X, "__array_namespace__")
        ):
            validation_input = GBMRegressor._coerce_sequence_like(X, "X")
        validated = _check_array(
            validation_input,
            accept_sparse=False,
            dtype="numeric",
            ensure_all_finite="allow-nan",
            ensure_2d=True,
            ensure_min_samples=1,
            ensure_min_features=1,
        )
        return X if preserves_input else validated

    def _prepare_factor_exposures(self, factor_exposures, n_rows: int):
        if self.neutralization == "none":
            self.factor_exposure_diagnostics_ = None
            if factor_exposures is not None:
                raise ValueError("factor_exposures were provided but neutralization='none'")
            return None, 0, 0, None
        if factor_exposures is None:
            if self.neutralization == "exposure_penalty":
                self.factor_exposure_diagnostics_ = None
                return None, 0, 0, None
            raise ValueError("factor_exposures are required when neutralization is active")
        import numpy as np

        arr = np.asarray(factor_exposures, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError("factor_exposures must be a 2D array")
        if arr.shape[0] != n_rows:
            raise ValueError(
                f"factor_exposures row count {arr.shape[0]} does not match X row count {n_rows}"
            )
        if arr.shape[1] == 0:
            raise ValueError("factor_exposures must contain at least one factor")
        if not np.all(np.isfinite(arr)):
            raise ValueError("factor_exposures must contain only finite values")
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        transform = getattr(self, "factor_exposure_transform", "none")
        if (
            transform == "none"
            and getattr(self, "neutralization", "none") == "split_penalty"
            and float(getattr(self, "factor_penalty", 0.0)) > 0.0
        ):
            transform = "standardize"
        means = arr.mean(axis=0).astype(np.float32)
        stds = arr.std(axis=0).astype(np.float32)
        if transform == "center":
            arr = np.ascontiguousarray(arr - means, dtype=np.float32)
        elif transform == "standardize":
            safe_stds = np.where(stds <= 1e-6, 1.0, stds).astype(np.float32)
            arr = np.ascontiguousarray((arr - means) / safe_stds, dtype=np.float32)
        elif transform != "none":
            raise ValueError(
                "factor_exposure_transform must be 'none', 'center', or 'standardize'"
            )
        self.factor_exposure_diagnostics_ = {
            "transform": transform,
            "means": [float(v) for v in means],
            "stds": [float(v) for v in stds],
        }
        return arr.ravel().tolist(), int(arr.shape[0]), int(arr.shape[1]), arr

    def _record_post_fit_factor_exposure_diagnostics(
        self,
        X,
        transformed_factor_exposures,
    ) -> None:
        diagnostics = getattr(self, "factor_exposure_diagnostics_", None)
        if diagnostics is None or transformed_factor_exposures is None:
            return
        # Multiclass models have no single 1-D raw prediction vector: the base
        # regressor predictor raises for them, and per-factor scalar exposure is
        # not well-defined for a K-way softmax model. Post-fit prediction
        # exposure diagnostics are scoped to scalar estimators (regressor,
        # binary classifier, ranker) plus joint MultiLabelGBMRanker, so skip
        # multiclass here rather than letting the predict call break fit().
        if getattr(self, "_is_multiclass", False):
            return
        import numpy as np

        # Use the base regressor predictor so classifier/ranker overrides do
        # not change the fitted raw prediction vector used for exposure math.
        predictions = np.asarray(GBMRegressor.predict(self, X), dtype=np.float64)
        if predictions.ndim != 1 or predictions.shape[0] != transformed_factor_exposures.shape[0]:
            return
        exposures = np.asarray(transformed_factor_exposures, dtype=np.float64)
        exposure_dot = exposures.T @ predictions
        diagnostics["prediction_exposure_dot"] = [float(v) for v in exposure_dot]
        diagnostics["prediction_exposure_abs"] = [float(abs(v)) for v in exposure_dot]
        diagnostics["prediction_exposure_l2"] = float(np.linalg.norm(exposure_dot))

    def _resolve_monotone_constraints(self, feature_count: int) -> list[int]:
        """Resolve monotone_constraints to a dense list[int] for the bridge."""
        if self.monotone_constraints is None:
            return []
        if isinstance(self.monotone_constraints, dict):
            dense = [0] * feature_count
            for idx, val in self.monotone_constraints.items():
                if 0 <= int(idx) < feature_count:
                    dense[int(idx)] = int(val)
            return dense
        return [int(v) for v in self.monotone_constraints]

    def _resolve_feature_weights(self, feature_count: int) -> list[float]:
        """Resolve feature_weights to a dense list[float] for the bridge."""
        if self.feature_weights is None:
            return []
        if isinstance(self.feature_weights, dict):
            dense = [1.0] * feature_count
            for idx, val in self.feature_weights.items():
                if 0 <= int(idx) < feature_count:
                    dense[int(idx)] = float(val)
            return dense
        return [float(w) for w in self.feature_weights]

    def _resolve_interaction_constraints(self, feature_count: int) -> list[list[int]]:
        """Resolve ``interaction_constraints`` to a ``list[list[int]]`` for the
        native bridge.  Any feature index that exceeds ``feature_count`` is
        skipped (defensive — input is already validated).  Empty list when
        unset.
        """
        del feature_count  # bridge validates against the dataset shape itself
        if self.interaction_constraints is None:
            return []
        return [[int(f) for f in group] for group in self.interaction_constraints]

    def _objective_name(self) -> str:
        """Return the objective function name passed to the native training bridge."""
        if self.objective is not None:
            if callable(self.objective):
                return "custom"
            return str(self.objective)
        return "squared_error"

    def _validate_glm_target_domain(self, y: object, *, role: str) -> None:
        """Reject targets that violate the active GLM objective's domain.

        Called on both training y and validation y from `eval_set` so that
        early-stopping / validation-loss reporting don't operate on values
        that the loss function can't evaluate (e.g. `log(y/μ)` for y=0 in
        Gamma).  No-op for non-GLM objectives.

        `role` is a free-form label ("training" / "validation") used only
        to make the error message specific.
        """
        obj_name = self._objective_name()
        if obj_name not in ("poisson", "tweedie", "gamma"):
            return
        import numpy as _np

        y_arr = _np.asarray(y, dtype=_np.float64)
        if obj_name == "gamma":
            if _np.any(y_arr <= 0):
                raise ValueError(
                    f"objective='gamma' requires strictly positive {role} targets, "
                    f"got min(y)={float(y_arr.min())}"
                )
        else:
            if _np.any(y_arr < 0):
                raise ValueError(
                    f"objective={obj_name!r} requires non-negative {role} targets, "
                    f"got min(y)={float(y_arr.min())}"
                )

    @staticmethod
    def _loss_metric_name_for(objective: str) -> str:
        """Map an objective name to its natural loss metric name."""
        if objective == "binary_crossentropy":
            return "logloss"
        if objective in (
            "rank_pairwise",
            "rank_ndcg",
            "rank_xendcg",
            "rank_ndcg_smoothed",
            "yetirank",
        ):
            return "ndcg"
        if objective == "queryrmse":
            return "queryrmse"
        if objective == "poisson":
            return "poisson_deviance"
        if objective == "gamma":
            return "gamma_deviance"
        if objective == "tweedie":
            return "tweedie_deviance"
        if objective == "quantile":
            return "quantile"
        if objective == "huber":
            return "huber"
        if objective == "pseudo_huber":
            return "pseudo_huber"
        if objective in ("absolute_error", "l1", "mae"):
            return "mae"
        if objective == "custom":
            return "loss"
        return "mse"

    def _loss_metric_name(self) -> str:
        """Return the natural loss metric name for this estimator's objective."""
        return self._loss_metric_name_for(self._objective_name())

    def _record_fit_neutralization_contract(self) -> None:
        self._fit_neutralization = self.neutralization
        self._fit_factor_neutralization_lambda = self.factor_neutralization_lambda
        self._fit_factor_penalty = self.factor_penalty
        self._fit_neutralization_per_era = self.neutralization_per_era

    def _fitted_neutralization_contract(self) -> tuple[str, float, float]:
        fit_neutralization = getattr(self, "_fit_neutralization", None)
        fit_lambda = getattr(self, "_fit_factor_neutralization_lambda", None)
        fit_penalty = getattr(self, "_fit_factor_penalty", None)
        if fit_neutralization is None:
            fit_neutralization = getattr(self, "neutralization", "none")
        if fit_lambda is None:
            fit_lambda = getattr(self, "factor_neutralization_lambda", 1e-6)
        if fit_penalty is None:
            fit_penalty = getattr(self, "factor_penalty", 0.0)
        return str(fit_neutralization), float(fit_lambda), float(fit_penalty)

    def _fitted_neutralization_per_era(self) -> bool:
        fit_per_era = getattr(self, "_fit_neutralization_per_era", None)
        if fit_per_era is None:
            return bool(getattr(self, "neutralization_per_era", False))
        return bool(fit_per_era)

    @staticmethod
    def _raise_if_neutralized_warm_start_contract(
        fit_neutralization: str,
        factor_exposures: object,
    ) -> None:
        """Validate the warm-start contract for neutralized models.

        As of v0.7.1, warm-starting a neutralized model is supported, but the
        caller must supply the same ``factor_exposures`` matrix used for the
        initial fit so the projection has a consistent column space.  We
        cannot persist the exposures matrix on the artifact (would balloon
        the model size and surface a sensitive dataset), so the contract is
        positional — passing a different matrix changes which directions are
        projected away and breaks numerical equivalence to fresh training.
        ``exposure_penalty`` permits ``factor_exposures=None`` because it can
        neutralize directly against the training numerical features.
        """
        if fit_neutralization in ("none", "exposure_penalty"):
            return
        if factor_exposures is None:
            raise ValueError(
                "warm-start training of a neutralized model requires "
                "factor_exposures to be supplied; pass the same matrix used "
                "for the initial fit"
            )

    def _raise_if_neutralization_settings_mismatch(
        self,
        init_neutralization: str,
        init_lambda: float | None,
        init_penalty: float | None,
        *,
        origin: str,
        init_per_era: bool | None = None,
    ) -> None:
        """Reject warm-start when the init model's neutralization mode (or
        its ``factor_neutralization_lambda`` / ``factor_penalty`` /
        ``neutralization_per_era``) does not match the current estimator.

        Resuming training under a different mode silently changes the
        boosting path (e.g. ``per_round_gradient`` projects gradients each
        round while ``pre_target`` residualizes the targets once), so the
        resumed model is not equivalent to a fresh ``N+M``-round fit under
        either configuration.  We therefore require an exact match for
        ``neutralization`` and the hyperparameters consumed by that mode.

        ``origin`` is ``"init_model"`` or ``"warm_start"`` and is used to
        produce a user-facing error message that names the offending
        source.
        """
        if init_neutralization != self.neutralization:
            raise ValueError(
                f"{origin} neutralization '{init_neutralization}' does not "
                f"match current estimator neutralization '{self.neutralization}'; "
                "warm-start requires the same mode so resumed training stays "
                "equivalent to a fresh fit"
            )
        if init_neutralization == "none":
            return
        # Lambda comparison — exposure_penalty does not consume ridge lambda.
        if (
            init_neutralization != "exposure_penalty"
            and init_lambda != self.factor_neutralization_lambda
        ):
            raise ValueError(
                f"{origin} factor_neutralization_lambda={init_lambda!r} does not "
                f"match current estimator factor_neutralization_lambda="
                f"{self.factor_neutralization_lambda!r}"
            )
        # split_penalty and exposure_penalty consume factor_penalty; other modes ignore it.
        if (
            init_neutralization in ("split_penalty", "exposure_penalty")
            and init_penalty != self.factor_penalty
        ):
            raise ValueError(
                f"{origin} factor_penalty={init_penalty!r} does not match "
                f"current estimator factor_penalty={self.factor_penalty!r}"
            )
        if init_neutralization == "exposure_penalty" and init_per_era is not None:
            curr_per_era = bool(getattr(self, "neutralization_per_era", False))
            if bool(init_per_era) != curr_per_era:
                raise ValueError(
                    f"{origin} neutralization_per_era={bool(init_per_era)!r} does not match "
                    f"current estimator neutralization_per_era={curr_per_era!r}"
                )

    @staticmethod
    def _build_evals_result(summary: object) -> dict:
        """Build ``evals_result_`` from a ``NativeTrainingSummary``.

        The result always contains a backward-compatible ``"rmse"`` key plus
        the objective-native loss metric (``"mse"`` for squared_error,
        ``"logloss"`` for binary_crossentropy).  When a custom eval metric
        was used during training, its per-round values are included under
        the ``"validation"`` key with the metric's own name.
        """
        loss_metric = GBMRegressor._loss_metric_name_for(summary.objective)
        result: dict[str, dict[str, list[float]]] = {
            "train": {
                "rmse": [float(v) for v in summary.train_rmse],
                loss_metric: [float(v) for v in summary.train_loss],
            }
        }
        if summary.validation_rmse:
            result["validation"] = {
                "rmse": [float(v) for v in summary.validation_rmse],
                loss_metric: [float(v) for v in summary.validation_loss],
            }
        # Include custom metric values when present.
        custom_metric_values = getattr(summary, "custom_metric_values", None)
        custom_metric_name = getattr(summary, "custom_metric_name", None)
        if custom_metric_values and custom_metric_name:
            if "validation" not in result:
                result["validation"] = {}
            result["validation"][custom_metric_name] = [
                float(v) for v in custom_metric_values
            ]
        return result

    @staticmethod
    def _dtype_is_explicit_categorical(dtype: object) -> bool:
        dtype_name = getattr(dtype, "name", None)
        normalized = str(dtype_name if dtype_name is not None else dtype).strip().lower()
        return normalized in {"category", "categorical", "enum"} or "categor" in normalized

    @staticmethod
    def _extract_column_values(
        X: object, column_label: object, column_index: int
    ) -> list[str]:
        candidate = None
        try:
            candidate = X[column_label]  # type: ignore[index]
        except Exception:
            if hasattr(X, "__getitem__"):
                candidate = X[column_index]  # type: ignore[index]
        if candidate is None:
            raise TypeError(
                "X exposes categorical dtypes but column values could not be retrieved"
            )
        values_like = GBMRegressor._coerce_sequence_like(candidate, "categorical_feature_values")
        if not isinstance(values_like, Sequence) or isinstance(values_like, (str, bytes)):
            raise TypeError("categorical_feature_values must be a sequence of strings")
        return [str(value) for value in values_like]

    @staticmethod
    def _target_encoding_bins_from_native(native_result: object) -> dict[int, dict] | None:
        """Category→bin mappings for target-encoded categorical features."""
        raw_bins = getattr(native_result, "target_encoding_bins", None)
        if not raw_bins:
            return None
        unknown = getattr(native_result, "target_encoding_unknown_bins", None) or {}
        return {
            int(feature): {
                "bins": {str(category): int(bin_) for category, bin_ in bins.items()},
                "unknown": int(unknown.get(feature, 0)),
            }
            for feature, bins in raw_bins.items()
        }

    def _apply_target_encoding_bins_for_predict(self, X: object) -> object:
        """Replace target-encoded categorical columns with their training bins.

        Training stores a target-encoded column as bin indices ordered by
        encoded value, so prediction must feed the same index. DataFrame
        columns of category, object or string dtype are looked up by their
        string form (as at fit time). Numeric columns are looked up by value
        when the training categories are numbers (``2.0`` matches the
        category ``"2"`` or ``"2.0"``); otherwise value ``k`` is the ``k``-th
        training category in sorted order, the native categorical convention.
        NaN gets the missing-category bin when training saw one. Unseen
        categories get the bin of the global target mean.
        """
        encodings = getattr(self, "_target_encoding_bins_", None)
        if not encodings:
            return X
        import math

        import numpy as np

        def numeric_keys(info: dict) -> dict[float, int] | None:
            keyed: dict[float, int] = {}
            for category, bin_ in info["bins"].items():
                try:
                    value = float(category)
                except (ValueError, OverflowError):
                    return None
                if math.isfinite(value):
                    keyed[value] = bin_
            return keyed or None

        def map_numeric(values: np.ndarray, info: dict) -> np.ndarray:
            unknown = float(info["unknown"])
            out = np.full(values.shape, unknown, dtype=np.float32)
            out[np.isnan(values)] = float(info["bins"].get("nan", unknown))
            finite = np.isfinite(values)
            keyed = numeric_keys(info)
            if keyed is not None:
                uniques, inverse = np.unique(values[finite], return_inverse=True)
                table = np.asarray([keyed.get(float(v), unknown) for v in uniques], dtype=np.float32)
                out[finite] = table[inverse]
                return out
            ordered = sorted(info["bins"])
            table = np.asarray([info["bins"][c] for c in ordered], dtype=np.float32)
            codes = np.where(finite, values, -1.0)
            valid = finite & (codes >= 0) & (codes < len(table)) & (codes == np.floor(codes))
            out[valid] = table[codes[valid].astype(np.int64)]
            return out

        def map_strings(values: Sequence[object], info: dict) -> np.ndarray:
            bins, unknown = info["bins"], info["unknown"]
            keyed = numeric_keys(info)

            def lookup(value: object) -> int:
                label = str(value)
                if label in bins:
                    return bins[label]
                if keyed is not None:
                    # A float-valued category column ("2.0") against labels "2".
                    try:
                        return keyed.get(float(label), unknown)
                    except (ValueError, OverflowError):
                        return unknown
                return unknown

            return np.asarray([lookup(v) for v in values], dtype=np.float32)

        if hasattr(X, "columns") and hasattr(X, "iloc"):
            X = X.copy()
            for feature, info in encodings.items():
                if feature >= len(X.columns):
                    continue
                col = X.iloc[:, feature]
                dtype = getattr(col, "dtype", None)
                # Anything but a plain numeric column is looked up by label
                # (category, object, and pandas string dtypes such as "str").
                is_numeric = str(dtype) != "category" and getattr(dtype, "kind", None) in (
                    "i",
                    "u",
                    "f",
                )
                if not is_numeric:
                    # The extraction fit used, so the string forms match.
                    mapped = map_strings(
                        GBMRegressor._extract_column_values(X, X.columns[feature], feature), info
                    )
                else:
                    # to_numpy turns pandas nullable NA into NaN.
                    mapped = map_numeric(col.to_numpy(dtype=np.float64, na_value=np.nan), info)
                X[X.columns[feature]] = mapped
            return X
        if hasattr(X, "dtype") and hasattr(X, "shape"):
            arr = np.array(X, dtype=np.float64, copy=True)
            if arr.ndim == 2:
                for feature, info in encodings.items():
                    if feature < arr.shape[1]:
                        arr[:, feature] = map_numeric(arr[:, feature], info)
            return arr
        if isinstance(X, (list, tuple)) and len(X) > 0 and isinstance(X[0], (list, tuple)):
            result = [list(row) for row in X]
            for feature, info in encodings.items():
                column = [row[feature] for row in result if feature < len(row)]
                if len(column) != len(result):
                    continue
                if all(isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)
                       for v in column):
                    mapped = map_numeric(np.asarray(column, dtype=np.float64), info)
                else:
                    mapped = map_strings(column, info)
                for row, value in zip(result, mapped):
                    row[feature] = float(value)
            return result
        return X

    def _apply_native_cat_mappings_for_predict(self, X: object) -> object:
        """Replace native-categorical columns with integer IDs for prediction.

        Category labels are looked up in the mapping saved at fit time.
        String-like values (DataFrame category, object or string columns, and
        strings in lists) are matched by their string form. Numeric values are
        matched by value when the training categories are numbers, so ``7.0``
        finds the category ``"7"``; otherwise a numeric value ``k`` is taken
        as the category ID itself, the positional convention. Unknown
        categories and NaN become NaN, which follows the split's default
        direction.
        """
        X = self._apply_target_encoding_bins_for_predict(self._coerce_sparse_matrix(X))
        mappings = getattr(self, "_native_cat_mappings_", None)
        if not mappings:
            return X
        import math

        import numpy as np

        def numeric_keys(cat_map: dict[str, int]) -> dict[float, int] | None:
            keyed: dict[float, int] = {}
            for category, category_id in cat_map.items():
                try:
                    value = float(category)
                except (ValueError, OverflowError):
                    return None
                if math.isfinite(value):
                    keyed[value] = int(category_id)
            return keyed or None

        def missing_id(cat_map: dict[str, int], value: object = None) -> float:
            # Fit reads categories through str(), so a missing value seen in
            # training is the category "nan" (or "None" for an object None).
            if value is None and "None" in cat_map:
                return float(cat_map["None"])
            if "nan" in cat_map:
                return float(cat_map["nan"])
            return float("nan")

        def map_numeric(values: np.ndarray, cat_map: dict[str, int]) -> np.ndarray:
            keyed = numeric_keys(cat_map)
            if keyed is None:
                # Non-numeric labels: numeric input is already the category ID.
                out = np.array(values, dtype=np.float64, copy=True)
                out[np.isnan(out)] = missing_id(cat_map, float("nan"))
                return out
            out = np.full(values.shape, np.nan, dtype=np.float64)
            out[np.isnan(values)] = missing_id(cat_map, float("nan"))
            finite = np.isfinite(values)
            if finite.any():
                uniques, inverse = np.unique(values[finite], return_inverse=True)
                table = np.asarray(
                    [keyed.get(float(v), np.nan) for v in uniques], dtype=np.float64
                )
                out[finite] = table[inverse]
            return out

        def map_value(value: object, cat_map: dict[str, int], keyed) -> float:
            if value is None:
                return missing_id(cat_map, None)
            label = str(value)
            if label in cat_map:
                # Includes labels seen at fit, such as "nan" or "<NA>".
                return float(cat_map[label])
            if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
                value, bool
            ):
                try:
                    numeric = float(value)
                except OverflowError:
                    return float("nan")
                if math.isnan(numeric):
                    return missing_id(cat_map, numeric)
                if keyed is None:
                    return numeric
                return float(keyed.get(numeric, float("nan")))
            if keyed is not None:
                try:
                    numeric = float(label)
                except (ValueError, OverflowError):
                    return float("nan")
                return float(keyed.get(numeric, float("nan")))
            return float("nan")

        # DataFrame path
        if hasattr(X, "columns") and hasattr(X, "iloc"):
            X = X.copy()
            for feat_idx, cat_map in mappings.items():
                if feat_idx >= len(X.columns):
                    continue
                col = X.iloc[:, feat_idx]
                dtype = getattr(col, "dtype", None)
                is_numeric = str(dtype) != "category" and getattr(dtype, "kind", None) in (
                    "i",
                    "u",
                    "f",
                )
                if not is_numeric:
                    keyed = numeric_keys(cat_map)
                    mapped = np.asarray(
                        [map_value(v, cat_map, keyed) for v in col.tolist()],
                        dtype=np.float32,
                    )
                else:
                    mapped = map_numeric(
                        col.to_numpy(dtype=np.float64, na_value=np.nan), cat_map
                    ).astype(np.float32)
                X[X.columns[feat_idx]] = mapped
            return X
        # numpy array path
        if hasattr(X, "dtype") and hasattr(X, "shape"):
            arr = np.array(X, dtype=np.float64, copy=True)
            if arr.ndim == 2:
                for feat_idx, cat_map in mappings.items():
                    if feat_idx < arr.shape[1]:
                        arr[:, feat_idx] = map_numeric(arr[:, feat_idx], cat_map)
            return arr
        # List-of-lists path
        if isinstance(X, (list, tuple)) and len(X) > 0:
            first = X[0]
            if isinstance(first, (list, tuple)):
                keyed_maps = {idx: numeric_keys(cat_map) for idx, cat_map in mappings.items()}
                result = []
                for row in X:
                    new_row = list(row)
                    for feat_idx, cat_map in mappings.items():
                        if feat_idx < len(new_row):
                            new_row[feat_idx] = map_value(
                                new_row[feat_idx], cat_map, keyed_maps[feat_idx]
                            )
                    result.append(new_row)
                return result
        return X

    @staticmethod
    def _extract_categorical_values_for_index(
        X: object, categorical_feature_index: int, row_count: int
    ) -> list[str]:
        if hasattr(X, "columns") and hasattr(X, "dtypes"):
            columns = GBMRegressor._coerce_sequence_like(getattr(X, "columns"), "X.columns")
            if isinstance(columns, Sequence) and categorical_feature_index < len(columns):
                return GBMRegressor._extract_column_values(
                    X, columns[categorical_feature_index], categorical_feature_index
                )

        rows_like = GBMRegressor._coerce_sequence_like(X, "X")
        if not isinstance(rows_like, Sequence) or isinstance(rows_like, (str, bytes)):
            raise TypeError(
                "categorical eval_set values could not be extracted from X"
            )
        if len(rows_like) != row_count:
            raise ValueError(
                "categorical eval_set values must match the number of validation rows"
            )

        values: list[str] = []
        for row in rows_like:
            if not isinstance(row, Sequence) or isinstance(row, (str, bytes)):
                raise TypeError("each X row must be a sequence when extracting categories")
            if categorical_feature_index >= len(row):
                raise ValueError(
                    "categorical_feature_index must be within validation feature bounds"
                )
            values.append(str(row[categorical_feature_index]))
        return values

    @staticmethod
    def _infer_explicit_categorical_feature(
        X: object,
    ) -> tuple[int, list[str]] | None:
        """Infer a single categorical column from X (backward-compat).

        Raises ValueError if multiple categorical columns are found.
        """
        result = GBMRegressor._infer_explicit_categorical_features(X)
        if result is None:
            return None
        indices, values_list = result
        if len(indices) > 1:
            raise ValueError(
                "X contains multiple explicit categorical columns; set categorical_feature_index explicitly"
            )
        return indices[0], values_list[0]

    @staticmethod
    def _infer_explicit_categorical_features(
        X: object,
    ) -> tuple[list[int], list[list[str]]] | None:
        """Infer all categorical columns from a DataFrame-like X.

        Returns (indices, values_lists) where each element in values_lists
        is the string values for the corresponding categorical column.
        Returns None if no categorical columns are detected.
        """
        if not hasattr(X, "dtypes") or not hasattr(X, "columns"):
            return None
        dtypes = GBMRegressor._coerce_sequence_like(getattr(X, "dtypes"), "X.dtypes")
        columns = GBMRegressor._coerce_sequence_like(getattr(X, "columns"), "X.columns")
        if not isinstance(dtypes, Sequence) or not isinstance(columns, Sequence):
            return None
        if len(dtypes) != len(columns) or len(columns) == 0:
            return None
        categorical_indices = [
            index
            for index, dtype in enumerate(dtypes)
            if GBMRegressor._dtype_is_explicit_categorical(dtype)
        ]
        if not categorical_indices:
            return None
        values_list: list[list[str]] = []
        for idx in categorical_indices:
            column_values = GBMRegressor._extract_column_values(
                X, columns[idx], idx
            )
            values_list.append(column_values)
        return categorical_indices, values_list

    @staticmethod
    def _validate_targets(y: object) -> list[float]:
        import numpy as np

        target_input = y
        if (
            y is not None
            and not isinstance(y, Sequence)
            and not hasattr(y, "shape")
            and not hasattr(y, "__array__")
            and not hasattr(y, "__array_namespace__")
        ):
            target_input = GBMRegressor._coerce_sequence_like(y, "y")
        targets_like = _column_or_1d(target_input, warn=True)
        if len(targets_like) == 0:
            raise ValueError("Found array with 0 sample(s) in y; a minimum of 1 is required")
        if np.iscomplexobj(targets_like):
            raise ValueError("Complex targets are not supported")
        try:
            targets = np.asarray(targets_like, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise TypeError("y must contain numeric values") from exc
        if not np.isfinite(targets).all():
            raise ValueError("y must contain only finite values; infinity and NaN are invalid")
        return targets.tolist()

    @staticmethod
    def _validate_categorical_values(
        categorical_feature_values: object, row_count: int
    ) -> list[str]:
        values_like = GBMRegressor._coerce_sequence_like(
            categorical_feature_values, "categorical_feature_values"
        )
        if not isinstance(values_like, Sequence) or isinstance(values_like, (str, bytes)):
            raise TypeError("categorical_feature_values must be a sequence of strings")
        if len(values_like) != row_count:
            raise ValueError(
                "categorical_feature_values must have the same number of rows as X"
            )
        return [str(value) for value in values_like]

    @staticmethod
    def _validate_categorical_values_list(
        categorical_feature_values_list: object, row_count: int
    ) -> list[list[str]]:
        """Validate a list of per-column categorical value sequences."""
        outer = GBMRegressor._coerce_sequence_like(
            categorical_feature_values_list, "categorical_feature_values_list"
        )
        if not isinstance(outer, Sequence) or isinstance(outer, (str, bytes)):
            raise TypeError(
                "categorical_feature_values_list must be a sequence of value sequences"
            )
        result: list[list[str]] = []
        for i, inner in enumerate(outer):
            validated = GBMRegressor._validate_categorical_values(inner, row_count)
            result.append(validated)
        return result

    @staticmethod
    def _extract_categorical_values_for_indices(
        X: object, categorical_feature_indices: list[int], row_count: int
    ) -> list[list[str]]:
        """Extract categorical string values for multiple feature indices."""
        return [
            GBMRegressor._extract_categorical_values_for_index(
                X, idx, row_count
            )
            for idx in categorical_feature_indices
        ]

    @staticmethod
    def _validate_time_index(time_index: object, row_count: int) -> list[int]:
        values_like = GBMRegressor._coerce_sequence_like(time_index, "time_index")
        if not isinstance(values_like, Sequence) or isinstance(values_like, (str, bytes)):
            raise TypeError("time_index must be a sequence of integer-like values")
        if len(values_like) != row_count:
            raise ValueError("time_index must have the same number of rows as X")
        return [int(value) for value in values_like]

    @staticmethod
    def _validate_eras(eras: object, row_count: int) -> list[int]:
        """Validate and convert 1D integer era IDs (signed 64-bit range)."""
        import numpy as np

        if isinstance(eras, (str, bytes)):
            raise ValueError("eras must be a 1D integer array-like")
        if not isinstance(eras, np.ndarray) and isinstance(eras, Sequence):
            for i, value in enumerate(eras):
                if isinstance(value, (bool, np.bool_)):
                    raise ValueError(
                        f"eras[{i}] must be an integer, not boolean {value!r}"
                    )
        try:
            arr = np.asarray(eras)
        except (TypeError, ValueError) as exc:
            raise ValueError("eras must be a 1D integer array-like") from exc
        if arr.ndim != 1:
            raise ValueError("eras must be one-dimensional")
        if len(arr) != row_count:
            raise ValueError("eras must have the same number of rows as X")
        if np.issubdtype(arr.dtype, np.bool_):
            raise ValueError("eras must contain integers, not booleans")
        if arr.dtype.kind == "i":
            return arr.astype(np.int64, copy=False).tolist()
        if arr.dtype.kind == "u":
            if len(arr) > 0 and int(arr.max()) > (1 << 63) - 1:
                raise ValueError("eras values must fit in signed 64-bit integers")
            return arr.astype(np.int64, copy=False).tolist()
        if arr.dtype.kind == "O":
            out: list[int] = []
            for i, value in enumerate(arr):
                if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
                    raise ValueError(f"eras[{i}] must be an integer, got {value!r}")
                ival = int(value)
                if ival < -(1 << 63) or ival > (1 << 63) - 1:
                    raise ValueError(f"eras[{i}] must fit in a signed 64-bit integer")
                out.append(ival)
            return out
        raise ValueError(f"eras must contain integers, got dtype {arr.dtype}")

    @staticmethod
    def _validate_sample_weight(
        sample_weight: object, row_count: int
    ) -> list[float]:
        """Validate and convert sample weights.

        Weights must be finite and non-negative. Zero weights are allowed
        and produce zero-gradient pairs (effectively excluding the row from
        that training round).
        """
        import numpy as np

        try:
            values = np.asarray(sample_weight)
        except (TypeError, ValueError) as exc:
            raise TypeError("sample_weight must be array-like and numeric") from exc
        if values.ndim != 1:
            raise ValueError("sample_weight must be one-dimensional")
        if len(values) != row_count:
            raise ValueError(
                "sample_weight must have the same number of elements as rows in X"
            )
        weights: list[float] = []
        for i, w in enumerate(values):
            try:
                fw = float(w)
            except (TypeError, ValueError, OverflowError) as exc:
                raise TypeError(f"sample_weight[{i}] must be numeric") from exc
            if not math.isfinite(fw):
                raise ValueError(f"sample_weight[{i}] must be finite")
            if fw < 0.0:
                raise ValueError(f"sample_weight[{i}] must be non-negative")
            weights.append(fw)
        if not any(weight > 0.0 for weight in weights):
            raise ValueError("sample weights must contain at least one non-zero weight")
        return weights

    @staticmethod
    def _frequency_weight_repeats(sample_weights: list[float]):
        import numpy as np

        weights = np.asarray(sample_weights, dtype=np.float64)
        if not np.equal(weights, np.floor(weights)).all():
            return None
        expanded_rows = int(weights.sum())
        if expanded_rows > _MAX_FREQUENCY_WEIGHT_EXPANSION_ROWS:
            return None
        return weights.astype(np.int64)

    @staticmethod
    def _repeat_arraylike_rows(value: object | None, repeats) -> object | None:
        if value is None:
            return None
        import numpy as np

        indices = np.repeat(np.arange(len(repeats)), repeats)
        if hasattr(value, "iloc"):
            repeated = value.iloc[indices]  # type: ignore[attr-defined]
            reset_index = getattr(repeated, "reset_index", None)
            return reset_index(drop=True) if callable(reset_index) else repeated
        return np.asarray(value)[indices]

    @staticmethod
    def _validate_group(group: object, row_count: int) -> list[int]:
        values_like = GBMRegressor._coerce_sequence_like(group, "group")
        if not isinstance(values_like, Sequence) or isinstance(values_like, (str, bytes)):
            raise TypeError("group must be a sequence of integer-like values")
        if len(values_like) != row_count:
            raise ValueError(
                "group must have the same number of elements as rows in X"
            )
        group_ids: list[int] = []
        for i, g in enumerate(values_like):
            gi = int(g)
            if gi < 0:
                raise ValueError(f"group[{i}] must be non-negative")
            group_ids.append(gi)
        return group_ids

    @staticmethod
    def _coerce_sequence_like(value: object, argument_name: str) -> object:
        current = value
        for _ in range(4):
            if isinstance(current, Sequence) and not isinstance(current, (str, bytes)):
                return current

            next_value: object | None = None
            if hasattr(current, "to_numpy"):
                next_value = current.to_numpy()  # type: ignore[call-arg]
            elif hasattr(current, "to_list"):
                next_value = current.to_list()  # type: ignore[call-arg]
            elif hasattr(current, "tolist"):
                next_value = current.tolist()  # type: ignore[call-arg]

            if next_value is None or next_value is current:
                break
            current = next_value

        raise TypeError(
            f"{argument_name} must be a sequence or provide to_numpy/to_list/tolist conversion"
        )


# GBMRegressor is injected into this module's namespace by _core.py after the
# class is defined (see the bottom of _core.py).  Static methods in
# _ValidationMixin reference GBMRegressor by name; those names are resolved at
# call-time against this module's globals, which by then contain the real class.
