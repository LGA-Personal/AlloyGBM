"""Persistence / pickle methods mixin for GBMRegressor."""

from __future__ import annotations

import math

from . import _base
from ._base import _max_data_bin_for_max_bins
from ._validation import _resolved_training_policy_from_metadata


class _PersistenceMixin:
    """Mixin carrying serialization and native-predictor construction methods for GBMRegressor.

    All 9 methods are moved verbatim from GBMRegressor in _core.py.
    No ``GBMRegressor`` class-name references exist in these method bodies,
    so no post-definition injection is required.
    """

    def _reset_fitted_state(self) -> None:
        self._is_fitted = False
        self._artifact_bytes = None
        self._native_predictor_handle = None
        self._float_thresholds_converted = False
        self._n_features_in = 0
        self._uses_continuous_binning = False
        self._continuous_feature_mins = None
        self._continuous_feature_maxs = None
        self._continuous_feature_sorted_values = None
        self._continuous_feature_quantile_cuts = None
        self._continuous_feature_linear_rank_flags = None
        self._native_cat_mappings_ = None
        self._target_encoding_bins_ = None
        self._ovr_target_encoding_ = None
        for attribute in (
            "n_features_in_",
            "feature_names_in_",
            "feature_quantile_cut_methods_",
            "best_iteration_",
            "best_score_",
            "n_estimators_",
            "rounds_completed_",
            "stop_reason_",
            "diagnostics_per_round_",
            "resolved_training_policy_",
            "factor_exposure_diagnostics_",
            "feature_bundling_diagnostics_",
            "evals_result_",
            "fit_timing_",
            "learning_rate_",
            "auto_rounds_",
            "classes_",
            "n_classes_",
        ):
            if hasattr(self, attribute):
                delattr(self, attribute)
        self._fit_neutralization = None
        self._fit_factor_neutralization_lambda = None
        self._fit_factor_penalty = None
        self._fit_neutralization_per_era = None

    # ── Serialization / persistence ──────────────────────────────────────

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        # _native_predictor_handle is a PyO3 object and cannot be pickled.
        # It will be lazily reconstructed from _artifact_bytes on first predict().
        state.pop("_native_predictor_handle", None)
        # Custom objective callables are not serializable.  Store None and let
        # the user re-provide the callable if they need to re-train.
        if callable(state.get("objective")):
            import warnings
            warnings.warn(
                "Custom objective callable cannot be pickled. "
                "The model artifact is preserved for prediction, but "
                "re-training will require re-providing the objective callable.",
                UserWarning,
                stacklevel=2,
            )
            state["objective"] = None
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        if not hasattr(self, "n_jobs"):
            self.n_jobs = None
        if not hasattr(self, "random_strength"):
            self.random_strength = None
        if not hasattr(self, "multiclass_strategy"):
            self.multiclass_strategy = "per_class_trees"
        if not hasattr(self, "multiclass_hessian"):
            self.multiclass_hessian = "diagonal"
        if not hasattr(self, "glm_hessian"):
            self.glm_hessian = "exact"
        if not hasattr(self, "grn_strength"):
            self.grn_strength = 0.0
        if not hasattr(self, "grn_form"):
            self.grn_form = "per_leaf"
        if not hasattr(self, "quantized_grad"):
            self.quantized_grad = False
        if not hasattr(self, "quantized_grad_bits"):
            self.quantized_grad_bits = 4
        if not hasattr(self, "multiclass_sketch"):
            self.multiclass_sketch = "none"
        if not hasattr(self, "multiclass_sketch_dim"):
            self.multiclass_sketch_dim = 5
        if not hasattr(self, "era_split_mode"):
            self.era_split_mode = "none"
        if not hasattr(self, "era_split_buckets"):
            self.era_split_buckets = 64
        if not hasattr(self, "era_split_min_eras"):
            self.era_split_min_eras = 2
        if not hasattr(self, "era_split_beta"):
            self.era_split_beta = 0.0
        if not hasattr(self, "era_split_directional_power"):
            self.era_split_directional_power = 1.0
        if not hasattr(self, "era_screen_top_q"):
            self.era_screen_top_q = None
        if not hasattr(self, "era_max_depth"):
            self.era_max_depth = None
        if not hasattr(self, "benchmark_mode"):
            self.benchmark_mode = "none"
        if not hasattr(self, "benchmark_budget"):
            self.benchmark_budget = 0.0
        if not hasattr(self, "benchmark_split_penalty"):
            self.benchmark_split_penalty = 0.0
        if not hasattr(self, "colsample_bylevel"):
            self.colsample_bylevel = 1.0
        if not hasattr(self, "extra_trees"):
            self.extra_trees = False
        if not hasattr(self, "cat_l2"):
            self.cat_l2 = 0.0
        if not hasattr(self, "cat_smooth"):
            self.cat_smooth = 0.0
        if not hasattr(self, "min_data_per_group"):
            self.min_data_per_group = 1
        if not hasattr(self, "max_cat_to_onehot"):
            self.max_cat_to_onehot = 0
        if not hasattr(self, "categorical_encoding_folds"):
            # Models saved before out-of-fold encoding refit as they trained.
            self.categorical_encoding_folds = 0
        if not hasattr(self, "_ovr_target_encoding_"):
            self._ovr_target_encoding_ = None
        if not hasattr(self, "neutralization_per_era"):
            self.neutralization_per_era = False
        if not hasattr(self, "_fit_neutralization_per_era"):
            self._fit_neutralization_per_era = None
        if not hasattr(self, "mvs_reg"):
            self.mvs_reg = None
        for _alias_attr in (
            "num_leaves",
            "subsample",
            "colsample_bytree",
            "reg_alpha",
            "reg_lambda",
            "random_state",
            "max_bins",
        ):
            if not hasattr(self, _alias_attr):
                setattr(self, _alias_attr, None)
        if not hasattr(self, "bagging_temperature"):
            self.bagging_temperature = 1.0
        if not hasattr(self, "huber_delta"):
            self.huber_delta = 1.0
        if not hasattr(self, "path_smooth"):
            self.path_smooth = 0.0
        if not hasattr(self, "feature_bundling"):
            self.feature_bundling = "off"
        if not hasattr(self, "tail_bin_fraction"):
            self.tail_bin_fraction = 0.0
        if self._is_fitted and not hasattr(self, "feature_bundling_diagnostics_"):
            self.feature_bundling_diagnostics_ = {
                "active": False,
                "original_feature_count": 0,
                "effective_feature_count": 0,
                "bundle_count": 0,
                "bundled_feature_count": 0,
                "skipped_feature_count": 0,
                "observed_conflict_count": 0,
            }
        if self._is_fitted and not hasattr(self, "resolved_training_policy_"):
            self.resolved_training_policy_ = None
        if self._is_fitted:
            self.n_features_in_ = int(self._n_features_in)
            names = getattr(self, "feature_names_in_", None)
            if names is not None:
                import numpy as np

                self.feature_names_in_ = np.asarray(names, dtype=object)
            elif hasattr(self, "feature_names_in_"):
                del self.feature_names_in_
        else:
            self._reset_fitted_state()
        self._native_predictor_handle = None
        self._float_thresholds_converted = False
        self._predictor_needs_rebuild = True

    def save_model(self, path: str) -> None:
        """Save the fitted model to a file.

        The file contains a JSON metadata header (constructor params, binning
        metadata, training history) followed by the raw binary artifact.  Use
        :meth:`load_model` to restore.
        """
        self._require_fitted()
        import json

        saved_params = self.get_params()
        # Callable objectives are not JSON-serializable; store "custom" string.
        if callable(saved_params.get("objective")):
            saved_params["objective"] = None
        metadata = {
            "params": saved_params,
            "n_features_in": self._n_features_in,
            "uses_continuous_binning": self._uses_continuous_binning,
            "continuous_feature_mins": self._continuous_feature_mins,
            "continuous_feature_maxs": self._continuous_feature_maxs,
            "continuous_feature_sorted_values": self._continuous_feature_sorted_values,
            "continuous_feature_quantile_cuts": self._continuous_feature_quantile_cuts,
            "feature_quantile_cut_methods": getattr(
                self, "feature_quantile_cut_methods_", None
            ),
            "feature_bundling_diagnostics": getattr(
                self, "feature_bundling_diagnostics_", None
            ),
            "continuous_feature_linear_rank_flags": self._continuous_feature_linear_rank_flags,
            "best_iteration": self.best_iteration_,
            "best_score": self.best_score_,
            "n_estimators_actual": self.n_estimators_,
            "learning_rate_actual": getattr(self, "learning_rate_", None),
            "auto_rounds": getattr(self, "auto_rounds_", None),
            "evals_result": self.evals_result_,
            "feature_names_in": (
                self.feature_names_in_.tolist()
                if hasattr(self, "feature_names_in_")
                else None
            ),
            "resolved_training_policy": _resolved_training_policy_from_metadata(
                self.resolved_training_policy_
            ),
            "fit_neutralization": self._fit_neutralization,
            "fit_factor_neutralization_lambda": self._fit_factor_neutralization_lambda,
            "fit_factor_penalty": self._fit_factor_penalty,
            "fit_neutralization_per_era": getattr(
                self, "_fit_neutralization_per_era", None
            ),
            "native_cat_mappings": (
                {str(k): v for k, v in self._native_cat_mappings_.items()}
                if self._native_cat_mappings_
                else None
            ),
            "target_encoding_bins": (
                {str(k): v for k, v in self._target_encoding_bins_.items()}
                if getattr(self, "_target_encoding_bins_", None)
                else None
            ),
            "ovr_target_encoding": getattr(self, "_ovr_target_encoding_", None),
        }
        # Classifier-specific metadata
        from alloygbm.classifier import GBMClassifier
        if isinstance(self, GBMClassifier):
            classes = getattr(self, "classes_", None)
            metadata["classifier_classes"] = (
                classes.tolist() if hasattr(classes, "tolist") else classes
            )
            metadata["classifier_n_classes"] = getattr(self, "n_classes_", None)
            encoder = getattr(self, "_label_encoder", None)
            metadata["classifier_label_encoder"] = (
                {str(k): v for k, v in encoder.items()} if encoder is not None else None
            )
            metadata["classifier_label_encoder_items"] = (
                list(encoder.items()) if encoder is not None else None
            )
            metadata["classifier_num_classes_for_training"] = getattr(
                self, "_num_classes_for_training", None
            )
        metadata_json = json.dumps(metadata).encode("utf-8")
        metadata_len = len(metadata_json)

        with open(path, "wb") as f:
            f.write(b"AGBP")  # magic: AlloyGBM Python model
            f.write(metadata_len.to_bytes(4, "little"))
            f.write(metadata_json)
            f.write(self._artifact_bytes)

    @classmethod
    def load_model(cls, path: str) -> "GBMRegressor":
        """Load a model previously saved with :meth:`save_model`.

        Returns a fitted ``GBMRegressor`` ready for prediction.
        """
        import json

        with open(path, "rb") as f:
            magic = f.read(4)
            if magic != b"AGBP":
                raise ValueError(
                    f"Not a valid AlloyGBM model file (expected magic b'AGBP', got {magic!r})"
                )
            metadata_len = int.from_bytes(f.read(4), "little")
            metadata_json = f.read(metadata_len)
            artifact_bytes = f.read()

        metadata = json.loads(metadata_json)
        params = metadata["params"]
        # Filter to known params for forward compatibility.
        # Use get_params() keys from a default instance to correctly handle
        # subclasses that use **kwargs (e.g. GBMRanker, GBMClassifier).
        try:
            # Build a temporary default instance to discover valid param names.
            # This works even for subclasses with **kwargs forwarding.
            _probe = cls.__new__(cls)
            cls.__init__(_probe)
            known = set(_probe.get_params().keys())
        except Exception:
            # Fallback: accept all saved params.
            known = set(params.keys())
        model = cls(**{k: v for k, v in params.items() if k in known})
        if "categorical_encoding_folds" not in params and "categorical_encoding_folds" in known:
            # Saved before out-of-fold encoding: refit as the model trained.
            model.categorical_encoding_folds = 0
        model._artifact_bytes = artifact_bytes
        model._n_features_in = metadata["n_features_in"]
        model.n_features_in_ = int(model._n_features_in)
        model._uses_continuous_binning = metadata["uses_continuous_binning"]
        model._continuous_feature_mins = metadata.get("continuous_feature_mins")
        model._continuous_feature_maxs = metadata.get("continuous_feature_maxs")
        model._continuous_feature_sorted_values = metadata.get(
            "continuous_feature_sorted_values"
        )
        model._continuous_feature_quantile_cuts = metadata.get(
            "continuous_feature_quantile_cuts"
        )
        model.feature_quantile_cut_methods_ = metadata.get(
            "feature_quantile_cut_methods"
        )
        model.feature_bundling_diagnostics_ = metadata.get(
            "feature_bundling_diagnostics",
            {
                "active": False,
                "original_feature_count": model._n_features_in,
                "effective_feature_count": model._n_features_in,
                "bundle_count": 0,
                "bundled_feature_count": 0,
                "skipped_feature_count": 0,
                "observed_conflict_count": 0,
            },
        )
        model._continuous_feature_linear_rank_flags = metadata.get(
            "continuous_feature_linear_rank_flags"
        )
        model.best_iteration_ = metadata.get("best_iteration")
        model.best_score_ = metadata.get("best_score")
        model.n_estimators_ = metadata.get("n_estimators_actual")
        if metadata.get("learning_rate_actual") is not None:
            model.learning_rate_ = metadata["learning_rate_actual"]
        if metadata.get("auto_rounds") is not None:
            model.auto_rounds_ = metadata["auto_rounds"]
        model.evals_result_ = metadata.get("evals_result")
        saved_feature_names = metadata.get("feature_names_in")
        if saved_feature_names is not None:
            import numpy as np

            model.feature_names_in_ = np.asarray(saved_feature_names, dtype=object)
        model.resolved_training_policy_ = _resolved_training_policy_from_metadata(
            metadata.get("resolved_training_policy")
        )
        saved_cat_mappings = metadata.get("native_cat_mappings")
        if saved_cat_mappings:
            model._native_cat_mappings_ = {
                int(k): v for k, v in saved_cat_mappings.items()
            }
        else:
            model._native_cat_mappings_ = None
        saved_te_bins = metadata.get("target_encoding_bins")
        model._target_encoding_bins_ = (
            {int(k): v for k, v in saved_te_bins.items()} if saved_te_bins else None
        )
        model._ovr_target_encoding_ = metadata.get("ovr_target_encoding")
        if model._ovr_target_encoding_:
            model.n_features_in_ = int(model._ovr_target_encoding_["n_input_features"])
        model._fit_neutralization = metadata.get("fit_neutralization", model.neutralization)
        model._fit_factor_neutralization_lambda = metadata.get(
            "fit_factor_neutralization_lambda",
            model.factor_neutralization_lambda,
        )
        model._fit_factor_penalty = metadata.get(
            "fit_factor_penalty",
            model.factor_penalty,
        )
        model._fit_neutralization_per_era = metadata.get(
            "fit_neutralization_per_era",
            model.neutralization_per_era,
        )
        model._is_fitted = True
        model._native_predictor_handle = None
        model._float_thresholds_converted = False
        # Eagerly reconstruct the native predictor so predict() uses the fast path.
        model._native_predictor_handle = cls._build_native_predictor_handle(
            artifact_bytes,
            required=True,
        )
        model._convert_predictor_thresholds_to_float()

        # Restore subclass-specific fitted attributes.
        from alloygbm.classifier import GBMClassifier

        if isinstance(model, GBMClassifier):
            import numpy as np

            saved_classes = metadata.get("classifier_classes")
            if saved_classes is not None:
                model.classes_ = np.asarray(saved_classes)
                model.n_classes_ = metadata.get("classifier_n_classes", len(saved_classes))
            else:
                model.classes_ = np.asarray([0, 1])
                model.n_classes_ = 2
            saved_encoder_items = metadata.get("classifier_label_encoder_items")
            saved_encoder = metadata.get("classifier_label_encoder")
            if saved_encoder_items is not None:
                model._label_encoder = {
                    key: int(value) for key, value in saved_encoder_items
                }
                model._label_decoder = {
                    value: key for key, value in model._label_encoder.items()
                }
            elif saved_encoder is not None:
                model._label_encoder = {int(k): v for k, v in saved_encoder.items()}
                model._label_decoder = {v: int(k) for k, v in saved_encoder.items()}
            else:
                model._label_encoder = None
                model._label_decoder = None
            model._num_classes_for_training = metadata.get(
                "classifier_num_classes_for_training"
            )

        return model

    def save_artifact(self, path: str) -> None:
        """Save only the raw model artifact bytes to a file.

        The file holds the same bytes as :attr:`artifact_bytes`, so it can be
        read back and passed to :meth:`predict_from_artifact` for lightweight
        serving where retraining is not needed.
        """
        payload = self.artifact_bytes
        with open(path, "wb") as f:
            f.write(payload)

    @property
    def artifact_bytes(self) -> bytes:
        """The raw binary model artifact.

        Can be stored externally (database, object store) and used with
        :meth:`predict_from_artifact` for serving without the full model.
        From 1.1.0 the bytes include a ``FeatureBinning`` section recording
        how raw feature values map to the trees' bins, so
        :meth:`predict_from_artifact` gives the same predictions as
        :meth:`predict` on raw input.
        """
        self._require_fitted()
        try:
            attach = _base._load_native_artifact_with_feature_binning()
        except RuntimeError:
            return self._artifact_bytes
        strategy, kwargs = self._feature_binning_export_spec()
        return bytes(attach(bytes(self._artifact_bytes), strategy, **kwargs))

    def _categorical_feature_columns(self) -> list[int]:
        """Columns whose encoding lives in Python estimator state."""
        columns: set[int] = set()
        for mapping in (
            getattr(self, "_target_encoding_bins_", None),
            getattr(self, "_native_cat_mappings_", None),
        ):
            if mapping:
                columns.update(int(index) for index in mapping)
        indices = getattr(self, "categorical_feature_indices", None)
        if indices:
            columns.update(int(index) for index in indices)
        index = getattr(self, "categorical_feature_index", None)
        if index is not None:
            columns.add(int(index))
        return sorted(columns)

    def _feature_binning_export_spec(self) -> tuple[str, dict]:
        """Describe how raw feature values map to bins, for the artifact."""
        categorical = self._categorical_feature_columns()
        kwargs: dict = {"categorical_features": categorical}
        if getattr(self, "_ovr_target_encoding_", None):
            kwargs["unsupported_reason"] = (
                "multiclass one-vs-rest target encoding adds columns at prediction time"
            )
            return "unsupported", kwargs
        if getattr(self, "_is_multiclass", False):
            kwargs["unsupported_reason"] = "multiclass models predict one score per class"
            return "unsupported", kwargs
        if not self._uses_continuous_binning:
            return "prebinned", kwargs
        strategy = self.continuous_binning_strategy
        if strategy == "quantile":
            cuts = self._continuous_feature_quantile_cuts
            if cuts is None:
                kwargs["unsupported_reason"] = "quantile cuts are missing"
                return "unsupported", kwargs
            # Cuts come from observed values, so they are finite; filter any
            # stray infinity anyway, since the stored record must be JSON.
            kwargs["cuts"] = [
                [float(v) for v in feature_cuts if math.isfinite(float(v))]
                for feature_cuts in cuts
            ]
            return "quantile", kwargs
        if strategy == "linear":
            rank_flags = self._continuous_feature_linear_rank_flags
            if rank_flags is not None and any(rank_flags):
                kwargs["unsupported_reason"] = (
                    "linear binning with rank-binned features needs the training values"
                )
                return "unsupported", kwargs
            mins, maxs = self._require_continuous_feature_bounds()
            # An all-missing column has bounds (inf, -inf). No tree splits on
            # its values, so any finite stand-in works; use (0, 0), which the
            # stored record (JSON) can hold.
            finite_mins: list[float] = []
            finite_maxs: list[float] = []
            for low, high in zip(mins, maxs):
                low, high = float(low), float(high)
                if not (math.isfinite(low) and math.isfinite(high)) or low > high:
                    low, high = 0.0, 0.0
                finite_mins.append(low)
                finite_maxs.append(high)
            kwargs["mins"] = finite_mins
            kwargs["maxs"] = finite_maxs
            kwargs["max_data_bin"] = int(
                _max_data_bin_for_max_bins(self.continuous_binning_max_bins)
            )
            return "linear", kwargs
        kwargs["unsupported_reason"] = (
            f"continuous_binning_strategy={strategy!r} needs the training values"
        )
        return "unsupported", kwargs

    @staticmethod
    def _build_native_predictor_handle(
        artifact_bytes: bytes,
        *,
        required: bool = False,
    ) -> object | None:
        try:
            native_predictor_handle_class = _base._load_native_predictor_handle_class()
        except RuntimeError:
            return None
        try:
            return native_predictor_handle_class(artifact_bytes, strict=True)
        except Exception as strict_error:
            # Compatibility mode accepts legacy Trees-only and multiclass
            # artifacts that do not satisfy the single-output strict contract.
            strict_error_message = str(strict_error)
        try:
            return native_predictor_handle_class(artifact_bytes, strict=False)
        except Exception as compatibility_error:
            if required:
                raise RuntimeError(
                    "native predictor rejected the model artifact in both strict "
                    f"and compatibility modes (strict: {strict_error_message}; "
                    f"compatibility: {compatibility_error})"
                ) from compatibility_error
            return None

    def _convert_predictor_thresholds_to_float(self) -> None:
        """Convert bin-index thresholds to float thresholds on the native predictor.

        After conversion, predict_dense works directly on raw floats — no quantization needed.
        Supports linear binning, quantile binning, and pre-binned integer data.
        """
        if self._native_predictor_handle is None:
            return
        try:
            if not self._uses_continuous_binning:
                # Pre-binned integer data: threshold_float = bin + 0.5
                convert_fn = getattr(
                    self._native_predictor_handle,
                    "convert_thresholds_to_float_prebinned",
                    None,
                )
                if callable(convert_fn):
                    result = convert_fn()
                    if result is None:
                        self._float_thresholds_converted = True
                return

            strategy = self.continuous_binning_strategy
            if strategy == "linear":
                rank_flags = self._continuous_feature_linear_rank_flags
                if rank_flags is not None and any(rank_flags):
                    return  # rank features need bin-based prediction
                convert_fn = getattr(
                    self._native_predictor_handle, "convert_thresholds_to_float", None
                )
                if not callable(convert_fn):
                    return
                mins, maxs = self._require_continuous_feature_bounds()
                max_data_bin = _max_data_bin_for_max_bins(
                    self.continuous_binning_max_bins
                )
                result = convert_fn(list(mins), list(maxs), max_data_bin)
                # Rust PyO3 method returns None on success; mock objects return Mock.
                if result is None:
                    self._float_thresholds_converted = True
            elif strategy == "quantile":
                convert_fn = getattr(
                    self._native_predictor_handle,
                    "convert_thresholds_to_float_quantile",
                    None,
                )
                if not callable(convert_fn):
                    return
                cuts = self._continuous_feature_quantile_cuts
                if cuts is None:
                    return
                # Convert list[list[float]] → list[list[f32]] for Rust
                result = convert_fn(
                    [[float(v) for v in c] for c in cuts]
                )
                if result is None:
                    self._float_thresholds_converted = True
        except Exception:
            self._float_thresholds_converted = False
