"""Binary and multi-class classification estimator for AlloyGBM."""

from __future__ import annotations

import time
from ._fit_budget import remaining_seconds, validate_time_limit

import contextlib
import inspect as _inspect
from typing import TYPE_CHECKING

import numpy as np

from . import _multiclass_encoding
from ._regressor._core import _GBMEstimatorCore
from ._sklearn_compat import _ClassifierMixin, _column_or_1d, _type_of_target
from .regressor import GBMRegressor

if TYPE_CHECKING:
    pass

class GBMClassifier(_ClassifierMixin, _GBMEstimatorCore):
    """Gradient Boosted Decision Tree classifier with sklearn-compatible API.

    Supports binary classification (log-loss) and multi-class classification
    (softmax cross-entropy). The number of classes is auto-detected from the
    training labels:

    - **2 classes** (any labels): binary cross-entropy, one tree per round
    - **K > 2 classes**: softmax cross-entropy, with K trees per round or one
      vector-leaf tree per round (see ``multiclass_strategy``)

    Predictions are probabilities obtained by applying sigmoid (binary) or
    softmax (multi-class) transforms to the raw model outputs.

    Parameters are identical to :class:`GBMRegressor`. The objective is
    auto-detected and is not configurable.
    """

    # ``max_depth="auto"`` keeps depth 6 for classifiers, custom objectives included.
    _is_classifier_estimator = True

    # -- Fitted attributes ---------------------------------------------------
    classes_: np.ndarray
    """Unique class labels (sorted) after fit."""

    n_classes_: int
    """Number of classes after fit."""

    # -- Private multi-class state -------------------------------------------
    _label_encoder: dict[object, int] | None
    """Maps original label -> 0..K-1 index. None for native {0,1} binary."""

    _label_decoder: dict[int, object] | None
    """Maps 0..K-1 index -> original label. None for native {0,1} binary."""

    _num_classes_for_training: int | None
    """Passed to Rust bridge for multiclass_softmax. None for binary."""

    def __init__(
        self,
        *args: object,
        class_weight: str | dict | None = None,
        **kwargs: object,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.class_weight = class_weight

    _base_sig = _inspect.signature(GBMRegressor.__init__)
    _base_params = list(_base_sig.parameters.values())
    _clf_params = [_base_params[0]]  # self
    _clf_params.append(
        _inspect.Parameter(
            "class_weight",
            _inspect.Parameter.KEYWORD_ONLY,
            default=None,
            annotation="str | dict | None",
        )
    )
    _clf_params.extend(
        p for p in _base_params[1:] if p.kind != _inspect.Parameter.VAR_KEYWORD
    )
    __init__.__signature__ = _inspect.Signature(_clf_params)  # type: ignore[attr-defined]
    del _base_sig, _base_params, _clf_params

    @staticmethod
    def _validate_classifier_objective(objective: object) -> None:
        if objective is None or callable(objective):
            return
        raise ValueError(
            "GBMClassifier objective is auto-detected and does not accept explicit "
            f"objective={objective!r}. Binary labels use 'binary_crossentropy' and "
            "multiclass labels use 'multiclass_softmax'. Use "
            f"GBMRegressor(objective={objective!r}) for regression targets or "
            f"GBMRanker(ranking_objective={objective!r}) for grouped ranking."
        )

    def _validate_hyperparameters(self) -> None:
        super()._validate_hyperparameters()
        if self.neutralization == "pre_target":
            raise ValueError(
                "neutralization='pre_target' is only supported for GBMRegressor "
                "squared-error training"
            )
        self._validate_classifier_objective(self.objective)

    def _objective_name(self) -> str:
        # Custom callable objective takes priority over auto-detection.
        if getattr(self, 'objective', None) is not None:
            if callable(self.objective):
                return "custom"
            return str(self.objective)
        num_classes = getattr(self, '_num_classes_for_training', None)
        if num_classes is not None and num_classes > 2:
            return "multiclass_softmax"
        return "binary_crossentropy"

    @property
    def _is_multiclass(self) -> bool:
        return getattr(self, '_num_classes_for_training', None) is not None and self._num_classes_for_training > 2

    # -- fit ------------------------------------------------------------------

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
    ) -> "GBMClassifier":
        """Fit the classifier.

        Parameters are identical to :meth:`GBMRegressor.fit`. ``y`` must contain
        integer class labels. For binary classification, labels must be in {0, 1}.
        For multi-class, labels can be any set of integers with K >= 3 unique values.

        Parameters
        ----------
        eval_metric : callable or None, optional
            Custom evaluation metric. See :meth:`GBMRegressor.fit` for details.
        callbacks : callable, list of callables or None, optional
            Per-round callbacks. See :meth:`GBMRegressor.fit` and
            :mod:`alloygbm.callbacks`. Multiclass fits report no
            ``custom_metric``.
        benchmark : array-like of shape (n_samples,) or (n_samples, n_benchmarks) or None, optional
            Existing prediction set for benchmark-orthogonal boosting
            (``benchmark_mode`` in ``{"leaf", "split", "both"}``). Supported
            for binary classification (applied to the raw log-odds margin);
            multiclass fits raise ``ValueError``.

        Returns
        -------
        self
        """
        fit_started = time.monotonic()
        time_limit = validate_time_limit(time_limit)
        X = self._coerce_sparse_matrix(X)
        if eval_set is not None:
            _ex, _ey = eval_set
            eval_set = (self._coerce_sparse_matrix(_ex), _ey)
        with self._applied_alias_overrides():
            self._validate_hyperparameters()
            if self.neutralization == "pre_target":
                raise ValueError(
                    "neutralization='pre_target' is only supported for GBMRegressor "
                    "squared-error training"
                )

            # Encode targets
            float_targets, sorted_classes, n_classes, label_map = (
                self._encode_classification_targets(y)
            )
            sample_weight = self._apply_class_weight(
                float_targets, sorted_classes, label_map, sample_weight
            )

            # Store label encoding state
            if n_classes == 2 and sorted_classes == [0, 1]:
                # Native binary path — no encoding needed
                self._label_encoder = None
                self._label_decoder = None
                self._num_classes_for_training = None
            else:
                self._label_encoder = label_map
                self._label_decoder = {v: k for k, v in label_map.items()}
                self._num_classes_for_training = n_classes
            self.multiclass_strategy_ = None
            if self._is_multiclass:
                shape = np.shape(X)
                features = int(shape[1]) if len(shape) > 1 else 1
                self.multiclass_strategy_ = self._resolve_multiclass_strategy(
                    len(float_targets), features, n_classes
                )

            # Reject custom callable objectives with multiclass labels — training produces
            # a single-output model that is incompatible with multiclass prediction routing.
            if self._is_multiclass and callable(getattr(self, 'objective', None)):
                raise ValueError(
                    "GBMClassifier does not support custom callable objectives with "
                    f"multiclass labels (detected {self._num_classes_for_training} classes). "
                    "Custom objectives produce single-output models incompatible with "
                    "multiclass prediction. Use binary classification or a built-in objective."
                )

            # `colsample_bynode` is enforced only on the single-output tree
            # builders; the multiclass round loop passes no colsample context, so
            # accepting the parameter here would silently train an unsampled
            # model. Reject it instead, matching how joint MultiLabelGBMRanker
            # rejects kwargs it cannot honour.
            if self._is_multiclass and getattr(self, "benchmark_mode", "none") != "none":
                raise ValueError(
                    "benchmark_mode is not supported for multiclass classification; it "
                    "supports binary targets"
                )
            if self._is_multiclass and float(getattr(self, "colsample_bynode", 1.0)) < 1.0:
                raise ValueError(
                    "colsample_bynode is not supported for multiclass classification "
                    f"(detected {self._num_classes_for_training} classes); it would be "
                    "silently ignored. Use col_subsample for per-tree feature sampling, "
                    "or set colsample_bynode=1.0."
                )

            if self._is_multiclass and self.colsample_bylevel < 1.0:
                raise ValueError(
                    "colsample_bylevel is not supported for multiclass classification"
                )

            # v0.10.1: multiclass GOSS (per-row score `s_i = sum_k |g_{i,k}|`,
            # LightGBM convention) and multiclass DART (per-class dropout
            # bookkeeping across the K-stumps-per-round pool) are now both
            # supported. No Python-layer rejection here; the engine handles
            # the dispatch.

            # Validate eval_set targets if provided
            if eval_set is not None:
                _eval_X, eval_y = eval_set
                eval_float_targets, _, eval_n, _ = self._encode_classification_targets(
                    eval_y, label_map=label_map
                )
                eval_set = (_eval_X, eval_float_targets)

            # Label preprocessing has already changed prediction routing. An expired
            # budget here must invalidate a prior model, just as the base fit does.
            try:
                remaining = remaining_seconds(time_limit, fit_started)
            except TimeoutError:
                self._reset_fitted_state()
                raise

            # Delegate to GBMRegressor.fit which calls self._objective_name().
            # Multiclass target encoding happens per native fit pass in
            # ``_fit_once``, so an automatic-rounds holdout is encoded from its
            # training rows only, and the time budget covers the encoding.
            super().fit(
                X,
                float_targets,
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
                time_limit=remaining,
                callbacks=callbacks,
                benchmark=benchmark,
                init_score=init_score,
                eval_init_score=eval_init_score,
            )
            self.classes_ = np.asarray(sorted_classes)
            self.n_classes_ = n_classes
            return self

    def _apply_class_weight(
        self,
        float_targets: list[float],
        sorted_classes: list[object],
        label_map: dict[object, int],
        sample_weight: object | None,
    ) -> object | None:
        cw = getattr(self, "class_weight", None)
        if cw is None:
            return sample_weight
        encoded = np.asarray(float_targets, dtype=np.int64)
        n_samples = len(encoded)
        n_classes = len(sorted_classes)
        if isinstance(cw, str):
            if cw != "balanced":
                raise ValueError(
                    f"class_weight must be None, 'balanced', or a dict, got {cw!r}"
                )
            counts = np.bincount(encoded, minlength=n_classes).astype(np.float64)
            class_weights = np.where(
                counts > 0.0, n_samples / (n_classes * np.maximum(counts, 1.0)), 0.0
            )
            row_cw = class_weights[encoded]
        elif isinstance(cw, dict):
            class_weights = np.ones(n_classes, dtype=np.float64)
            for label, weight in cw.items():
                if isinstance(weight, (bool, np.bool_)) or not isinstance(
                    weight, (int, float, np.integer, np.floating)
                ):
                    raise ValueError(f"class_weight for {label!r} must be a finite float >= 0")
                w = float(weight)
                if not np.isfinite(w) or w < 0.0:
                    raise ValueError(f"class_weight for {label!r} must be a finite float >= 0")
                if label in label_map:
                    class_weights[label_map[label]] = w
            row_cw = class_weights[encoded]
        else:
            raise ValueError(
                f"class_weight must be None, 'balanced', or a dict, got {cw!r}"
            )
        if sample_weight is None:
            return row_cw.astype(np.float32)
        base_sw = np.asarray(self._validate_sample_weight(sample_weight, n_samples), dtype=np.float64)
        return (base_sw * row_cw).astype(np.float32)

    # -- multiclass target encoding --------------------------------------------

    def _fit_once(self, X: object, y: object, **fit_kwargs: object) -> GBMClassifier:
        """One native fit pass, with multiclass one-vs-rest target encoding.

        The encoding is fitted here, on the rows of this pass only: an
        automatic-rounds holdout pass encodes its training subset out of fold
        and maps its validation rows with that subset's statistics, and the
        refit encodes every row. Held-out labels never reach training features.
        """
        plan = None
        if self._is_multiclass:
            plan = self._plan_multiclass_target_encoding(
                X,
                np.asarray(y, dtype=np.float64).astype(np.int64),
                int(self._num_classes_for_training),
                fit_kwargs.get("categorical_feature_values"),
                fit_kwargs.get("categorical_feature_values_list"),
            )
        if plan is None:
            super()._fit_once(X, y, **fit_kwargs)
            self._ovr_target_encoding_ = None
            return self
        state, train_encodings, overrides, values_kwargs, (encoded, kept) = plan
        fit_kwargs = dict(fit_kwargs)
        fit_kwargs.update(values_kwargs)
        eval_values = fit_kwargs.pop("eval_categorical_feature_values_list", None)
        eval_set = fit_kwargs.get("eval_set")
        if eval_set is not None:
            eval_encodings = None
            if eval_values is not None:
                # Explicit validation category values (the automatic-rounds
                # holdout): map them by value with this pass's statistics.
                eval_values = list(eval_values)
                eval_encodings = [
                    _multiclass_encoding.encode_values(eval_values[pos], feature)
                    for pos, feature in zip(encoded, state["features"])
                ]
                if kept and values_kwargs["categorical_feature_values_list"] is not None:
                    fit_kwargs["eval_categorical_feature_values_list"] = [
                        eval_values[pos] for pos in kept
                    ]
            fit_kwargs["eval_set"] = (
                _multiclass_encoding.expand(eval_set[0], state, eval_encodings),
                eval_set[1],
            )
        fit_X = _multiclass_encoding.expand(X, state, train_encodings)
        with self._temporary_params(overrides):
            super()._fit_once(fit_X, y, **fit_kwargs)
        self._ovr_target_encoding_ = state
        self._publish_fitted_schema(X, int(state["n_input_features"]))
        return self

    @contextlib.contextmanager
    def _temporary_params(self, overrides: dict):
        """Set constructor params for one native fit, then restore them."""
        saved = {name: getattr(self, name) for name in overrides}
        try:
            for name, value in overrides.items():
                setattr(self, name, value)
            yield
        finally:
            for name, value in saved.items():
                setattr(self, name, value)

    def _plan_multiclass_target_encoding(
        self,
        X: object,
        labels: np.ndarray,
        n_classes: int,
        categorical_feature_values: object | None,
        categorical_feature_values_list: object | None,
    ):
        """Decide which categorical columns get one-vs-rest encoding.

        Returns ``None`` (fit as before) or ``(state, train_encodings,
        param_overrides, values_kwargs, (encoded_positions, kept_positions))``. A column is encoded here exactly
        when the native bridge would target-encode it: it is categorical and
        does not qualify for native splits (``2 <= categories <=
        max_cat_threshold``). Time-aware encoding and
        ``categorical_encoding_folds=0`` keep the previous behaviour.
        """
        folds = int(getattr(self, "categorical_encoding_folds", 0))
        if folds < 2 or self.categorical_time_aware:
            return None

        explicit_indices: list[int] | None = None
        if self.categorical_feature_indices is not None:
            explicit_indices = [int(i) for i in self.categorical_feature_indices]
        elif self.categorical_feature_index is not None:
            explicit_indices = [int(self.categorical_feature_index)]

        values_list: list[list[str]] | None = None
        if categorical_feature_values_list is not None:
            values_list = [[str(v) for v in values] for values in categorical_feature_values_list]
        elif categorical_feature_values is not None:
            values_list = [[str(v) for v in categorical_feature_values]]

        if explicit_indices is None:
            if values_list is not None:
                return None  # the base fit reports the missing indices
            inferred = self._infer_explicit_categorical_features(X)
            if inferred is None:
                return None
            indices, values_list = inferred
        else:
            indices = explicit_indices
            if values_list is None or len(values_list) != len(indices):
                return None  # the base fit reports the mismatch

        threshold = int(self.max_cat_threshold)
        encoded = [
            pos
            for pos, values in enumerate(values_list)
            if not (threshold > 0 and 2 <= len(set(values)) <= threshold)
        ]
        if not encoded:
            return None

        shape = np.shape(X)
        n_input = int(shape[1]) if len(shape) > 1 else len(list(X)[0])  # type: ignore[arg-type]
        features = []
        train_encodings = []
        for pos in encoded:
            column_values = values_list[pos]
            if len(column_values) != len(labels):
                return None  # the base fit reports the length mismatch
            train, feature_state = _multiclass_encoding.fit_feature(
                column_values,
                labels,
                n_classes,
                folds=folds,
                seed=int(self.seed) + 7919 * int(indices[pos]),
                smoothing=float(self.categorical_smoothing),
                min_samples_leaf=int(self.categorical_min_samples_leaf),
            )
            feature_state["index"] = int(indices[pos])
            features.append(feature_state)
            train_encodings.append(train)
        state = {
            "format_version": 1,
            "n_classes": int(n_classes),
            "n_input_features": n_input,
            "features": features,
        }

        kept = [pos for pos in range(len(indices)) if pos not in set(encoded)]
        overrides: dict = {}
        values_kwargs = {
            "categorical_feature_values": categorical_feature_values,
            "categorical_feature_values_list": categorical_feature_values_list,
        }
        if explicit_indices is not None:
            kept_indices = [indices[pos] for pos in kept]
            overrides["categorical_feature_indices"] = kept_indices or None
            overrides["categorical_feature_index"] = None
            values_kwargs["categorical_feature_values"] = None
            values_kwargs["categorical_feature_values_list"] = (
                [values_list[pos] for pos in kept] if kept else None
            )

        sources = _multiclass_encoding.extra_column_sources(state)
        if self.monotone_constraints is not None:
            constraints = self.monotone_constraints
            if isinstance(constraints, dict):
                constraints = [int(constraints.get(i, 0)) for i in range(n_input)]
            if any(int(constraints[f["index"]]) != 0 for f in features):
                raise ValueError(
                    "monotone_constraints cannot be set on a target-encoded categorical feature"
                )
            overrides["monotone_constraints"] = list(constraints) + [0] * len(sources)
        if self.feature_weights is not None:
            weights = self.feature_weights
            if isinstance(weights, dict):
                weights = [float(weights.get(i, 1.0)) for i in range(n_input)]
            weights = list(weights)
            overrides["feature_weights"] = weights + [weights[s] for s in sources]
        if self.interaction_constraints is not None:
            groups = []
            for group in self.interaction_constraints:
                group = list(group)
                extra = [n_input + j for j, s in enumerate(sources) if s in group]
                groups.append(group + extra)
            overrides["interaction_constraints"] = groups
        return state, train_encodings, overrides, values_kwargs, (encoded, kept)

    def _apply_native_cat_mappings_for_predict(self, X: object) -> object:
        state = getattr(self, "_ovr_target_encoding_", None)
        if state:
            X = _multiclass_encoding.expand(self._coerce_sparse_matrix(X), state)
        return super()._apply_native_cat_mappings_for_predict(X)

    def _check_prediction_feature_count(self, feature_count: int) -> None:
        if getattr(self, "_ovr_target_encoding_", None):
            if feature_count != self._n_features_in:
                raise ValueError(
                    f"X has {feature_count} encoded features, but {type(self).__name__} is "
                    f"expecting {self._n_features_in}"
                )
            return
        super()._check_prediction_feature_count(feature_count)

    def shap_values(self, X: object, *, include_expected_value: bool = False):
        result = super().shap_values(X, include_expected_value=include_expected_value)
        state = getattr(self, "_ovr_target_encoding_", None)
        if not state:
            return result
        expected, values = result if include_expected_value else (None, result)
        folded = [
            _multiclass_encoding.fold_attributions(np.asarray(v), state, (1,)).tolist()
            for v in values
        ]
        return (expected, folded) if include_expected_value else folded

    _IMPORTANCE_BATCH_ROWS = 4096

    def shap_interaction_values(self, X: object, *, include_expected_value: bool = False):
        result = super().shap_interaction_values(
            X, include_expected_value=include_expected_value
        )
        state = getattr(self, "_ovr_target_encoding_", None)
        if not state:
            return result
        expected, values = result if include_expected_value else (None, result)
        folded = [
            _multiclass_encoding.fold_attributions(np.asarray(v), state, (1, 2)).tolist()
            for v in values
        ]
        return (expected, folded) if include_expected_value else folded

    @property
    def feature_importances_(self) -> np.ndarray:
        """Normalized split-gain importances for the original input columns."""
        gains = super().feature_importances_
        state = getattr(self, "_ovr_target_encoding_", None)
        if state:
            return _multiclass_encoding.fold_attributions(gains, state, (0,))
        return gains

    def feature_importances(self, X: object, *, method: str = "shap"):
        state = getattr(self, "_ovr_target_encoding_", None)
        if not state:
            return super().feature_importances(X, method=method)
        if method != "shap":
            raise ValueError("unsupported feature importance method; expected 'shap'")
        # Fold signed per-row, per-class attributions first, then take mean
        # absolute values (averaged over classes, as the native importance
        # does for multi-output models), and sort by score like it. Rows go
        # through in batches so the per-row attributions never all sit in
        # memory at once.
        if not (hasattr(X, "iloc") or hasattr(X, "shape")):
            X = list(X)  # type: ignore[call-overload]  # row iterators, read once
        n_rows = len(X)  # type: ignore[arg-type]
        totals = None
        for start in range(0, n_rows, self._IMPORTANCE_BATCH_ROWS):
            stop = start + self._IMPORTANCE_BATCH_ROWS
            batch = X.iloc[start:stop] if hasattr(X, "iloc") else X[start:stop]  # type: ignore[index]
            raw = super().shap_values(batch)
            sums = np.stack(
                [
                    np.abs(
                        _multiclass_encoding.fold_attributions(np.asarray(v), state, (1,))
                    ).sum(axis=0)
                    for v in raw
                ]
            )
            totals = sums if totals is None else totals + sums
        if totals is None:
            raise ValueError("feature_importances requires at least one row")
        scores = (totals / n_rows).mean(axis=0)
        names = getattr(self, "feature_names_in_", None)
        if names is None or len(names) != len(scores):
            names = [f"f{i}" for i in range(len(scores))]
        ranked = sorted(
            ((str(names[i]), float(score)) for i, score in enumerate(scores)),
            key=lambda item: (-item[1], item[0]),
        )
        return ranked

    # -- predict (class labels) -----------------------------------------------

    def predict(self, X: object, *, num_iteration: int | None = None) -> np.ndarray:
        """Predict class labels for samples in X.

        For binary: thresholds predicted probabilities at 0.5.
        For multi-class: returns argmax of predicted probabilities.
        """
        if self._is_multiclass:
            proba = self.predict_proba(X, num_iteration=num_iteration)
            indices = np.argmax(proba, axis=1)
            decoder = self._label_decoder
            if decoder is not None:
                return np.asarray([decoder[int(i)] for i in indices])
            return np.asarray(indices, dtype=np.int64)
        else:
            p1 = super().predict(X, num_iteration=num_iteration)
            raw = [1 if p >= 0.5 else 0 for p in p1]
            if self._label_decoder is not None:
                return np.asarray([self._label_decoder[v] for v in raw])
            return np.asarray(raw, dtype=np.int64)

    # -- decision_function ----------------------------------------------------

    def decision_function(
        self, X: object, *, num_iteration: int | None = None
    ) -> np.ndarray:
        """Return raw log-odds margins before sigmoid/softmax.

        For binary classification returns shape ``(n_samples,)``; for
        multi-class classification returns shape ``(n_samples, n_classes)``.
        """
        if self._is_multiclass:
            return self._predict_proba_multiclass(
                X, num_iteration=num_iteration, raw=True
            )
        return np.asarray(
            self._predict_raw(X, num_iteration=num_iteration), dtype=np.float64
        )

    # -- predict_proba --------------------------------------------------------

    def predict_proba(
        self, X: object, *, num_iteration: int | None = None
    ) -> np.ndarray:
        """Predict class probabilities for samples in X.

        Returns an ndarray of shape ``(n_samples, n_classes)`` with columns
        ordered by ``self.classes_``.
        """
        if self._is_multiclass:
            proba = self._predict_proba_multiclass(X, num_iteration=num_iteration)
            # The native softmax runs in f32; renormalize in f64 so rows sum
            # to exactly 1.0 without perturbing the class ranking.
            return proba / proba.sum(axis=1, keepdims=True)
        # Binary path
        p1 = np.asarray(super().predict(X, num_iteration=num_iteration), dtype=np.float64)
        return np.column_stack([1.0 - p1, p1])

    def _predict_proba_multiclass(
        self,
        X: object,
        *,
        num_iteration: int | None = None,
        raw: bool = False,
    ) -> np.ndarray:
        """Multi-class prediction using native multi-class predictor."""
        self._require_fitted()
        if self._artifact_bytes is None:
            raise RuntimeError("GBMClassifier native artifact is not available")
        if num_iteration is not None:
            if isinstance(num_iteration, (bool, np.bool_)) or not isinstance(
                num_iteration, (int, np.integer)
            ):
                raise ValueError("num_iteration must be a non-negative integer or None")
            num_iteration = int(num_iteration)
            if num_iteration < 0:
                raise ValueError("num_iteration must be >= 0")

        # Apply native categorical mappings (string -> float ID) before prediction
        X = self._apply_native_cat_mappings_for_predict(X)
        X = self._validate_numeric_features(X)

        # Lazily reconstruct the native predictor after pickle roundtrip
        if self._native_predictor_handle is None and getattr(
            self, "_predictor_needs_rebuild", False
        ):
            self._predictor_needs_rebuild = False
            self._native_predictor_handle = self._build_native_predictor_handle(
                self._artifact_bytes
            )
            self._convert_predictor_thresholds_to_float()

        k = self.n_classes_
        handle = self._native_predictor_handle

        if num_iteration is not None or raw:
            candidate = self._native_matrix_fast_path_candidate(X)
            if candidate is not None:
                arr = np.ascontiguousarray(candidate, dtype=np.float32)
                self._check_prediction_feature_count(arr.shape[1])
                predict_fn = getattr(handle, "predict_numpy_multiclass_with_options", None)
                if callable(predict_fn):
                    flat = predict_fn(arr, num_iteration, raw)
                    return np.asarray(flat, dtype=np.float64).reshape(-1, k)
            dense_payload = self._native_matrix_flat_payload(X)
            if dense_payload is not None:
                flat_values, row_count, feature_count = dense_payload
                self._check_prediction_feature_count(feature_count)
                predict_fn = getattr(handle, "predict_dense_multiclass_with_options", None)
                if callable(predict_fn):
                    flat = predict_fn(
                        flat_values, row_count, feature_count, num_iteration, raw
                    )
                    return np.asarray(flat, dtype=np.float64).reshape(-1, k)
            rows = self._validate_rows(X)
            arr = np.ascontiguousarray(rows, dtype=np.float32)
            self._check_prediction_feature_count(arr.shape[1])
            predict_fn = getattr(handle, "predict_numpy_multiclass_with_options", None)
            if callable(predict_fn):
                flat = predict_fn(arr, num_iteration, raw)
                return np.asarray(flat, dtype=np.float64).reshape(-1, k)
            raise RuntimeError(
                "Native predictor does not support multi-class prediction with options"
            )

        # Try numpy fast path first
        try:
            candidate = self._native_matrix_fast_path_candidate(X)
            if candidate is not None:
                arr = np.ascontiguousarray(candidate, dtype=np.float32)
                self._check_prediction_feature_count(arr.shape[1])
                predict_array_fn = getattr(
                    handle, "predict_multiclass_numpy_array", None
                )
                if callable(predict_array_fn):
                    return predict_array_fn(arr).astype(np.float64, copy=False)
                predict_fn = getattr(handle, "predict_numpy_multiclass", None)
                if callable(predict_fn):
                    flat = predict_fn(arr)
                    return np.asarray(flat, dtype=np.float64).reshape(-1, k)
        except (ImportError, AttributeError):
            pass

        # Dense path
        dense_payload = self._native_matrix_flat_payload(X)
        if dense_payload is not None:
            flat_values, row_count, feature_count = dense_payload
            self._check_prediction_feature_count(feature_count)
            predict_fn = getattr(handle, "predict_dense_multiclass", None)
            if callable(predict_fn):
                flat = predict_fn(flat_values, row_count, feature_count)
                return np.asarray(flat, dtype=np.float64).reshape(-1, k)

        # Rows path (fallback)
        rows = self._validate_rows(X)
        predict_fn = getattr(handle, "predict_multiclass", None)
        if callable(predict_fn):
            flat = predict_fn(rows)
            return np.asarray(flat, dtype=np.float64).reshape(-1, k)

        raise RuntimeError(
            "Native predictor does not support multi-class prediction"
        )

    # -- predict_log_proba ----------------------------------------------------

    def predict_log_proba(
        self, X: object, *, num_iteration: int | None = None
    ) -> np.ndarray:
        """Predict log-probabilities for samples in X.

        Returns an ndarray of shape ``(n_samples, n_classes)`` with columns
        ``[log(P(y=class_0)), ..., log(P(y=class_K-1))]``.
        """
        proba = self.predict_proba(X, num_iteration=num_iteration)
        # Deliberately consistent with ``np.log(self.predict_proba(X))`` —
        # including ``-inf`` where a probability underflows to exactly 0 —
        # per the sklearn contract checked by ``check_classifiers_train``.
        with np.errstate(divide="ignore"):
            return np.log(proba)

    # -- score (accuracy, not R^2) ---------------------------------------------

    def score(self, X: object, y: object, sample_weight: object = None) -> float:
        """Return accuracy score for the given test data and labels.

        Overrides ``GBMRegressor.score()`` to use accuracy (the standard
        sklearn classifier convention) instead of R-squared.
        """
        from .evaluation import accuracy

        predictions = self.predict(X)
        self._encode_classification_targets(y, label_map=self._label_encoder)
        # Convert y to encoded labels for comparison
        if self._label_encoder is not None:
            y_encoded = [self._label_encoder[v] for v in self._to_list(y)]
            pred_encoded = [self._label_encoder.get(p, p) for p in predictions]
        else:
            y_encoded = [int(v) for v in self._to_list(y)]
            pred_encoded = predictions
        return float(accuracy(y_encoded, pred_encoded))

    # -- sklearn overrides ----------------------------------------------------

    def __repr__(self) -> str:
        return (
            "GBMClassifier("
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
            f"max_cat_threshold={self.max_cat_threshold}, "
            f"training_mode='{self.training_mode}', "
            f"morph_rate={self.morph_rate}, "
            f"evolution_pressure={self.evolution_pressure}, "
            f"morph_warmup_iters={self.morph_warmup_iters}, "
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
            f"mvs_reg={self.mvs_reg}, "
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
            f"benchmark_split_penalty={self.benchmark_split_penalty!r}"
            ")"
        )

    def get_params(self, deep: bool = True) -> dict[str, object]:
        params = super().get_params(deep=deep)
        params["class_weight"] = self.class_weight
        return params

    def set_params(self, **params: object) -> "GBMClassifier":
        if "class_weight" in params:
            self.class_weight = params.pop("class_weight")
        if params:
            super().set_params(**params)
        return self

    def __sklearn_tags__(self):
        try:
            tags = super().__sklearn_tags__()
        except AttributeError:
            return {
                "non_deterministic": not self.deterministic,
                "requires_y": True,
                "allow_nan": True,
                "X_types": ["2darray"],
            }
        if hasattr(tags, "non_deterministic"):
            tags.non_deterministic = not self.deterministic
        if hasattr(tags, "input_tags") and hasattr(tags.input_tags, "allow_nan"):
            tags.input_tags.allow_nan = True
        if hasattr(tags, "input_tags") and hasattr(tags.input_tags, "sparse"):
            tags.input_tags.sparse = True
        return tags

    def _more_tags(self):
        return {"allow_nan": True, "requires_y": True}

    # -- serialization --------------------------------------------------------

    def __getstate__(self):
        state = super().__getstate__()
        state["_classifier_classes"] = getattr(self, "classes_", None)
        state["_classifier_n_classes"] = getattr(self, "n_classes_", None)
        state["_classifier_label_encoder"] = getattr(self, "_label_encoder", None)
        state["_classifier_label_decoder"] = getattr(self, "_label_decoder", None)
        state["_classifier_num_classes_for_training"] = getattr(
            self, "_num_classes_for_training", None
        )
        return state

    def __setstate__(self, state):
        classes = state.pop("_classifier_classes", None)
        n_classes = state.pop("_classifier_n_classes", None)
        label_encoder = state.pop("_classifier_label_encoder", None)
        label_decoder = state.pop("_classifier_label_decoder", None)
        num_classes_for_training = state.pop("_classifier_num_classes_for_training", None)
        super().__setstate__(state)
        if not hasattr(self, "class_weight"):
            self.class_weight = None
        if classes is not None:
            self.classes_ = np.asarray(classes)
        if n_classes is not None:
            self.n_classes_ = n_classes
        self._label_encoder = label_encoder
        self._label_decoder = label_decoder
        self._num_classes_for_training = num_classes_for_training
        ovr_state = getattr(self, "_ovr_target_encoding_", None)
        if self._is_fitted and ovr_state:
            # The base restore publishes the encoded width; users see the input width.
            self.n_features_in_ = int(ovr_state["n_input_features"])

    # -- internal helpers ------------------------------------------------------

    @staticmethod
    def _to_list(y: object) -> list:
        """Convert array-like to a flat Python list."""
        return _column_or_1d(y).tolist()

    @staticmethod
    def _encode_classification_targets(
        y: object,
        *,
        label_map: dict[object, int] | None = None,
    ) -> tuple[list[float], list[object], int, dict[object, int]]:
        """Encode classification targets to contiguous 0..K-1 float values.

        Parameters
        ----------
        y : array-like
            Target class labels.
        label_map : dict or None
            If provided, use this existing mapping. Otherwise, build one from y.

        Returns
        -------
        float_targets : list[float]
            Encoded targets as floats in 0..K-1.
        sorted_classes : list[int]
            Sorted unique class labels from the original data.
        n_classes : int
            Number of unique classes.
        label_map : dict[int, int]
            Mapping from original label to 0..K-1 index.
        """
        targets_array = _column_or_1d(y, warn=True)
        target_type = _type_of_target(targets_array, input_name="y", raise_unknown=True)
        if target_type not in {"binary", "multiclass"}:
            raise ValueError(f"Unknown label type: {target_type}")
        targets = targets_array.tolist()

        if len(targets) == 0:
            raise ValueError("y must not be empty")

        if label_map is None:
            # Build encoding from data
            try:
                sorted_classes = np.unique(targets_array).tolist()
            except TypeError as exc:
                raise ValueError("Classifier labels must have a consistent type") from exc
            n_classes = len(sorted_classes)
            if n_classes < 2:
                raise ValueError(
                    f"GBMClassifier requires at least 2 classes in y, "
                    f"but found only {n_classes} class(es)"
                )
            label_map = {cls: idx for idx, cls in enumerate(sorted_classes)}
        else:
            sorted_classes = sorted(label_map.keys())
            n_classes = len(sorted_classes)

        # Encode targets
        float_targets: list[float] = []
        for i, val in enumerate(targets):
            if val not in label_map:
                raise ValueError(
                    f"Label {val} at index {i} not in known classes {sorted_classes}"
                )
            float_targets.append(float(label_map[val]))

        return float_targets, sorted_classes, n_classes, label_map
