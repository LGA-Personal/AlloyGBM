"""Learning-to-rank estimator for AlloyGBM."""

from __future__ import annotations

import inspect as _inspect
from typing import TYPE_CHECKING

import numpy as np

from ._regressor._core import _GBMEstimatorCore
from .regressor import GBMRegressor

if TYPE_CHECKING:
    pass

_RANKING_OBJECTIVES = frozenset({
    "rank:pairwise",
    "rank:ndcg",
    "rank:xendcg",
    "queryrmse",
    "rank:ndcg_smoothed",
    "yetirank",
    "poisson",
    "gamma",
    "tweedie",
    "quantile",
})

_OBJECTIVE_NAME_MAP = {
    "rank:pairwise": "rank_pairwise",
    "rank:ndcg": "rank_ndcg",
    "rank:xendcg": "rank_xendcg",
    "queryrmse": "queryrmse",
    "rank:ndcg_smoothed": "rank_ndcg_smoothed",
    "yetirank": "yetirank",
    "poisson": "poisson",
    "gamma": "gamma",
    "tweedie": "tweedie",
    "quantile": "quantile",
}


# LightGBM's lambdarank_truncation_level default. NDCG is top-heavy, so
# pairs deep in the ranking contribute little while all-pairs scoring is
# O(n^2) per query group.
DEFAULT_LAMBDARANK_TRUNCATION_LEVEL = 30

# LightGBM's `lambdarank_norm` default. Per-query lambda normalization keeps
# queries with very different document counts contributing comparably.
DEFAULT_LAMBDARANK_NORMALIZE = True


class GBMRanker(_GBMEstimatorCore):
    """Gradient Boosted Decision Tree learning-to-rank estimator.

    Trains a ranking model using one of several learning-to-rank objectives.
    All ranking objectives require ``group`` to be provided in :meth:`fit`.
    Parameters not listed below are identical to :class:`GBMRegressor`.

    Parameters
    ----------
    ranking_objective : str, default ``"rank:ndcg"``
        The ranking objective function. Supported values:

        * ``"rank:pairwise"`` -- Pairwise logistic (RankNet)
        * ``"rank:ndcg"`` -- LambdaMART with NDCG weighting
        * ``"rank:xendcg"`` -- Cross-entropy approximation to NDCG
        * ``"queryrmse"`` -- Query-grouped RMSE
        * ``"yetirank"`` -- YetiRank (Gulin et al., as in CatBoost): pairwise
          logistic loss on neighbouring documents of Logistic-noise-perturbed
          rankings, weighted by label gap and a 0.85 position decay
        * ``"rank:ndcg_smoothed"`` -- LambdaMART NDCG on uniform-noise-smoothed
          scores; this was ``"yetirank"`` before 1.0
        * ``"poisson"`` -- Poisson deviance (count regression)
        * ``"gamma"`` -- Gamma deviance (strictly positive regression)
        * ``"tweedie"`` -- Tweedie deviance (compound Poisson-Gamma regression)
        * ``"quantile"`` -- Quantile regression

    ranking_sigma : float, default ``1.0``
        Sigmoid sharpness for pairwise ranking-family objectives
        (``"rank:pairwise"``, ``"rank:ndcg"``, ``"rank:ndcg_smoothed"``, and
        ``"yetirank"``).
        Higher values make pairwise score margins steeper.
    lambdarank_truncation_level : int | None, default ``30``
        For ``"rank:ndcg"``, restrict pairwise LambdaMART gradients to pairs
        where at least one document is currently ranked in the top-k
        positions. The default matches LightGBM's
        ``lambdarank_truncation_level``.

        This is a speed/quality trade-off, and which side wins depends on
        your group sizes. Scoring all pairs (``None``) is ``O(n^2)`` per
        query group, so it dominates fit time once groups get large, but it
        also uses more of the ranking signal. On a synthetic benchmark with
        50 groups of 2,000 documents, ``30`` fit in 2.05 s for NDCG 0.9735
        while ``None`` took 3.65 s for NDCG 0.9901 (LightGBM's default:
        0.47 s, NDCG 0.9727).

        Rule of thumb: with small groups (tens of documents, typical of
        search relevance data) a truncation level at or above the group size
        is effectively all-pairs and costs nothing, so the default is
        harmless. With large groups (thousands of documents, typical of
        financial cross-sections) the default discards most pairs — raise it
        or pass ``None`` if ranking quality matters more than fit time.
    lambdarank_normalize : bool, default ``True``
        For ``"rank:ndcg"``, apply per-query LambdaMART lambda normalization,
        which keeps queries with very different document counts contributing
        comparably. Matches LightGBM's ``lambdarank_norm`` default. Measured
        NDCG@10 improvement on the benchmark suite: 0.6524 to 0.6907 on
        ``california_ranking`` (uneven groups, median 120 / max 3307 docs) and
        0.9649 to 0.9697 on uniform 50-document groups. Pass ``False`` for the
        unnormalized objective.
    """

    def __init__(
        self,
        *,
        ranking_objective: str = "rank:ndcg",
        ranking_sigma: float = 1.0,
        lambdarank_truncation_level: int | None = DEFAULT_LAMBDARANK_TRUNCATION_LEVEL,
        lambdarank_normalize: bool = DEFAULT_LAMBDARANK_NORMALIZE,
        **kwargs: object,
    ) -> None:
        super().__init__(**kwargs)
        self.ranking_objective = ranking_objective
        self.ranking_sigma = ranking_sigma
        self.lambdarank_truncation_level = lambdarank_truncation_level
        self.lambdarank_normalize = lambdarank_normalize

    # Expose the combined GBMRegressor + ranking_objective signature so tools
    # that introspect via ``inspect.signature`` (sklearn clone, benchmarks,
    # IDEs) see every keyword argument. Without this override only
    # ``ranking_objective`` and ``**kwargs`` are visible because the real
    # GBMRegressor params are forwarded through **kwargs — that silently
    # drops params like ``n_estimators`` and ``learning_rate`` for callers
    # that build kwargs from signature introspection.
    _base_sig = _inspect.signature(GBMRegressor.__init__)
    _base_params = list(_base_sig.parameters.values())
    _ranker_params = [_base_params[0]]  # self
    _ranker_params.append(
        _inspect.Parameter(
            "ranking_objective",
            _inspect.Parameter.KEYWORD_ONLY,
            default="rank:ndcg",
            annotation=str,
        )
    )
    _ranker_params.append(
        _inspect.Parameter(
            "ranking_sigma",
            _inspect.Parameter.KEYWORD_ONLY,
            default=1.0,
            annotation=float,
        )
    )
    _ranker_params.append(
        _inspect.Parameter(
            "lambdarank_truncation_level",
            _inspect.Parameter.KEYWORD_ONLY,
            default=DEFAULT_LAMBDARANK_TRUNCATION_LEVEL,
            annotation=int | None,
        )
    )
    _ranker_params.append(
        _inspect.Parameter(
            "lambdarank_normalize",
            _inspect.Parameter.KEYWORD_ONLY,
            default=DEFAULT_LAMBDARANK_NORMALIZE,
            annotation=bool,
        )
    )
    _ranker_params.extend(
        p for p in _base_params[1:] if p.kind != _inspect.Parameter.VAR_KEYWORD
    )
    __init__.__signature__ = _inspect.Signature(_ranker_params)  # type: ignore[attr-defined]
    del _base_sig, _base_params, _ranker_params

    def _objective_name(self) -> str:
        # Custom callable objective takes priority.
        if getattr(self, 'objective', None) is not None:
            if callable(self.objective):
                return "custom"
            return str(self.objective)
        return _OBJECTIVE_NAME_MAP[self.ranking_objective]

    # -- fit ------------------------------------------------------------------

    def fit(
        self,
        X: object,
        y: object,
        *,
        group: object,
        sample_weight: object | None = None,
        eval_set: tuple[object, object] | None = None,
        eval_sample_weight: object | None = None,
        eval_group: object | None = None,
        eval_time_index: object | None = None,
        categorical_feature_values: object | None = None,
        categorical_feature_values_list: object | None = None,
        time_index: object | None = None,
        eras: object | None = None,
        init_model: "GBMRegressor | None" = None,
        eval_metric: object | None = None,
        factor_exposures: object | None = None,
        callbacks: object | None = None,
        init_score: object | None = None,
        eval_init_score: object | None = None,
    ) -> "GBMRanker":
        """Fit the ranker.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training feature matrix.
        y : array-like of shape (n_samples,)
            Relevance labels (higher = more relevant). Can be graded
            (e.g. 0, 1, 2, 3, 4) or binary.
        group : array-like of shape (n_samples,)
            Query group identifier for each row. All rows with the same
            group ID belong to the same query. Data is sorted by group
            internally.
        eval_set : tuple of (X_val, y_val) or None
            Validation data for early stopping.
        eval_group : array-like or None
            Query group IDs for the validation set. Required when
            ``eval_set`` is provided.
        eval_metric : callable or None, optional
            Custom evaluation metric. See :meth:`GBMRegressor.fit` for details.
        callbacks : callable, list of callables or None, optional
            Per-round callbacks. See :meth:`GBMRegressor.fit` and
            :mod:`alloygbm.callbacks`.
        """
        X = self._coerce_sparse_matrix(X)
        if eval_set is not None:
            _ex, _ey = eval_set
            eval_set = (self._coerce_sparse_matrix(_ex), _ey)
        with self._applied_alias_overrides():
            self._validate_hyperparameters()
        if group is None:
            raise ValueError("GBMRanker requires 'group' to be provided in fit()")
        if getattr(self, "benchmark_mode", "none") != "none":
            raise ValueError(
                "benchmark_mode is not supported for GBMRanker; use GBMRegressor or "
                "binary GBMClassifier"
            )
        if self.neutralization == "pre_target":
            raise ValueError(
                "neutralization='pre_target' is only supported for GBMRegressor "
                "squared-error training"
            )

        y = self._validate_targets(y)
        has_categorical = (
            self.categorical_feature_index is not None
            or self.categorical_feature_indices is not None
            or categorical_feature_values is not None
            or categorical_feature_values_list is not None
            or self._infer_explicit_categorical_features(X) is not None
        )
        if not has_categorical:
            X = self._validate_numeric_features(X)
        if len(X) != len(y):
            raise ValueError("X and y must contain the same number of rows")
        group = self._normalize_group_input(group, len(y))
        if sample_weight is not None:
            sample_weight = self._validate_sample_weight(sample_weight, len(y))

        # Sort training data by group, preserving DataFrame metadata.
        X_sorted, y_sorted, group_sorted, sort_idx = self._sort_by_group(X, y, group)

        sorted_factor_exposures = factor_exposures
        if factor_exposures is not None:
            fe_arr = np.asarray(factor_exposures, dtype=np.float32)
            if fe_arr.ndim == 2 and fe_arr.shape[0] == len(sort_idx):
                sorted_factor_exposures = fe_arr[sort_idx]

        # Sort sample_weight to match if present.
        sorted_sample_weight = None
        if sample_weight is not None:
            sw_arr = np.asarray(sample_weight, dtype=np.float32).ravel()
            sorted_sample_weight = sw_arr[sort_idx]

        # Sort init_score to match if present.
        sorted_init_score = None
        if init_score is not None:
            is_arr = np.asarray(init_score, dtype=np.float32).ravel()
            if len(is_arr) != len(sort_idx):
                raise ValueError(
                    f"init_score length {len(is_arr)} must match X row count {len(sort_idx)}"
                )
            sorted_init_score = is_arr[sort_idx]

        # Sort time_index to match if present.
        sorted_time_index = None
        if time_index is not None:
            ti_arr = np.asarray(time_index).ravel()
            sorted_time_index = ti_arr[sort_idx]

        # Validate and sort eras to match if present.
        sorted_eras = None
        if eras is not None:
            validated_eras = self._validate_eras(eras, len(y))
            sorted_eras = np.asarray(validated_eras, dtype=np.int64)[sort_idx]

        # Sort categorical_feature_values to match if present.
        sorted_categorical_feature_values = categorical_feature_values
        if categorical_feature_values is not None:
            cfv_arr = np.asarray(categorical_feature_values)
            sorted_categorical_feature_values = cfv_arr[sort_idx].tolist()

        # Sort categorical_feature_values_list to match if present.
        sorted_categorical_feature_values_list = categorical_feature_values_list
        if categorical_feature_values_list is not None:
            sorted_cfv_list = []
            for cfv in categorical_feature_values_list:
                cfv_arr = np.asarray(cfv)
                sorted_cfv_list.append(cfv_arr[sort_idx].tolist())
            sorted_categorical_feature_values_list = sorted_cfv_list

        # Sort eval data by group if provided.
        sorted_eval_set = eval_set
        sorted_eval_group = eval_group
        sorted_eval_sample_weight = eval_sample_weight
        sorted_eval_time_index = eval_time_index
        sorted_eval_init_score = eval_init_score

        if eval_set is not None:
            if eval_group is None:
                raise ValueError(
                    "eval_group must be provided when eval_set is used with GBMRanker"
                )
            eval_X, eval_y = eval_set
            validated_eval_y = self._validate_targets(eval_y)
            if len(eval_X) != len(validated_eval_y):
                raise ValueError("eval X and y must contain the same number of rows")
            eval_group = self._normalize_group_input(
                eval_group, len(validated_eval_y)
            )
            eval_X_sorted, eval_y_sorted, eval_group_sorted, eval_sort_idx = (
                self._sort_by_group(eval_X, validated_eval_y, eval_group)
            )
            sorted_eval_set = (eval_X_sorted, eval_y_sorted)
            sorted_eval_group = eval_group_sorted

            if eval_sample_weight is not None:
                esw_arr = np.asarray(eval_sample_weight, dtype=np.float32).ravel()
                sorted_eval_sample_weight = esw_arr[eval_sort_idx]

            if eval_time_index is not None:
                eti_arr = np.asarray(eval_time_index).ravel()
                sorted_eval_time_index = eti_arr[eval_sort_idx]

            if eval_init_score is not None:
                eis_arr = np.asarray(eval_init_score, dtype=np.float32).ravel()
                if len(eis_arr) != len(eval_sort_idx):
                    raise ValueError(
                        f"eval_init_score length {len(eis_arr)} must match eval X row count {len(eval_sort_idx)}"
                    )
                sorted_eval_init_score = eis_arr[eval_sort_idx]

        # Delegate to GBMRegressor.fit which uses self._objective_name().
        super().fit(
            X_sorted,
            y_sorted,
            sample_weight=sorted_sample_weight,
            eval_set=sorted_eval_set,
            eval_sample_weight=sorted_eval_sample_weight,
            group=group_sorted,
            eval_group=sorted_eval_group,
            eval_time_index=sorted_eval_time_index,
            categorical_feature_values=sorted_categorical_feature_values,
            categorical_feature_values_list=sorted_categorical_feature_values_list,
            time_index=sorted_time_index,
            eras=sorted_eras,
            init_model=init_model,
            eval_metric=eval_metric,
            factor_exposures=sorted_factor_exposures,
            callbacks=callbacks,
            init_score=sorted_init_score,
            eval_init_score=sorted_eval_init_score,
        )
        return self

    # -- predict (relevance scores) -------------------------------------------

    def predict(
        self, X: object, *, num_iteration: int | None = None
    ) -> np.ndarray:
        """Predict relevance scores for samples in X.

        Returns raw model scores (higher = more relevant); only their order
        within a query matters. For the ``"poisson"``, ``"gamma"`` and
        ``"tweedie"`` objectives the scores are ``exp(raw)``, the expected
        value.
        """
        return np.asarray(
            super().predict(X, num_iteration=num_iteration), dtype=np.float32
        ).reshape(-1)

    def score(
        self,
        X: object,
        y: object,
        group: object | None = None,
        sample_weight: object | None = None,
        k: int | None = None,
    ) -> float:
        """Return mean NDCG score for the given test data and relevance labels."""
        from .evaluation import ndcg

        preds = self.predict(X)
        y_arr = np.asarray(self._validate_targets(y), dtype=np.float64)
        if group is None:
            return float(ndcg(y_arr, preds, group=np.zeros(len(y_arr), dtype=np.int64), k=k))
        group_ids = np.asarray(self._normalize_group_input(group, len(y_arr)))
        unique_groups = np.unique(group_ids)
        scores = []
        weights = []
        sw = (
            None
            if sample_weight is None
            else np.asarray(
                self._validate_sample_weight(sample_weight, len(y_arr)), dtype=np.float64
            )
        )
        for gid in unique_groups:
            mask = group_ids == gid
            n_g = int(np.sum(mask))
            scores.append(
                float(
                    ndcg(
                        y_arr[mask],
                        preds[mask],
                        group=np.zeros(n_g, dtype=np.int64),
                        k=k,
                    )
                )
            )
            weights.append(1.0 if sw is None else float(np.mean(sw[mask])))
        weight_sum = sum(weights)
        if weight_sum <= 0.0:
            return float(np.mean(scores)) if scores else 0.0
        return float(sum(s * w for s, w in zip(scores, weights)) / weight_sum)

    # -- sklearn overrides ----------------------------------------------------

    def __repr__(self) -> str:
        return (
            "GBMRanker("
            f"ranking_objective='{self.ranking_objective}', "
            f"ranking_sigma={self.ranking_sigma}, "
            f"lambdarank_truncation_level={self.lambdarank_truncation_level}, "
            f"lambdarank_normalize={self.lambdarank_normalize}, "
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

    def get_params(self, deep: bool = True) -> dict:
        params = super().get_params(deep=deep)
        params["ranking_objective"] = self.ranking_objective
        params["ranking_sigma"] = self.ranking_sigma
        params["lambdarank_truncation_level"] = self.lambdarank_truncation_level
        params["lambdarank_normalize"] = self.lambdarank_normalize
        return params

    def set_params(self, **params: object) -> "GBMRanker":
        super().set_params(**params)
        return self

    def _validate_hyperparameters(self) -> None:
        super()._validate_hyperparameters()
        if self.ranking_objective not in _RANKING_OBJECTIVES:
            raise ValueError(
                f"ranking_objective must be one of {sorted(_RANKING_OBJECTIVES)}, "
                f"got {self.ranking_objective!r}"
            )
        try:
            ranking_sigma = float(self.ranking_sigma)
        except (TypeError, ValueError) as exc:
            raise ValueError("ranking_sigma must be finite and > 0") from exc
        if not np.isfinite(ranking_sigma) or ranking_sigma <= 0.0:
            raise ValueError("ranking_sigma must be finite and > 0")
        self._validate_lambdarank_truncation_level(
            self.lambdarank_truncation_level
        )
        self._validate_lambdarank_normalize(self.lambdarank_normalize)
        if self.neutralization == "pre_target":
            raise ValueError(
                "neutralization='pre_target' is only supported for GBMRegressor "
                "squared-error training"
            )

    # -- internal helpers ------------------------------------------------------

    @staticmethod
    def _normalize_group_input(group: object, row_count: int) -> list[int]:
        values = GBMRanker._coerce_sequence_like(group, "group")
        if len(values) == row_count:
            return GBMRanker._validate_group(values, row_count)
        if len(values) >= row_count:
            raise ValueError(
                "group must contain one ID per row or positive query sizes "
                "summing to the number of rows in X"
            )

        sizes: list[int] = []
        for index, value in enumerate(values):
            try:
                numeric = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(
                    f"group size at index {index} must be an integer"
                ) from exc
            if not np.isfinite(numeric) or not numeric.is_integer() or numeric <= 0:
                raise ValueError(
                    f"group size at index {index} must be a positive integer"
                )
            sizes.append(int(numeric))
        if sum(sizes) != row_count:
            raise ValueError(
                "group must contain one ID per row or positive query sizes "
                "summing to the number of rows in X"
            )
        return np.repeat(np.arange(len(sizes), dtype=np.uint32), sizes).tolist()

    @staticmethod
    def _validate_lambdarank_truncation_level(value: object) -> int | None:
        if value is None:
            return None
        try:
            numeric = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise ValueError("lambdarank_truncation_level must be None or an integer >= 1") from exc
        if not np.isfinite(numeric) or not numeric.is_integer() or numeric < 1:
            raise ValueError("lambdarank_truncation_level must be None or an integer >= 1")
        return int(numeric)

    @staticmethod
    def _validate_lambdarank_normalize(value: object) -> bool:
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        raise ValueError("lambdarank_normalize must be a bool")

    @staticmethod
    def _sort_by_group(
        X: object, y: object, group: object
    ) -> tuple:
        """Sort X, y, and group by group ID. Returns (X, y, group, sort_indices).

        Preserves DataFrame type for X when possible so that downstream code
        (e.g. feature name capture, categorical auto-inference) works correctly.
        """
        group_arr = np.asarray(group, dtype=np.uint32).ravel()
        sort_idx = np.argsort(group_arr, kind="stable")

        # Preserve DataFrame metadata if X is a DataFrame.
        try:
            import pandas as pd

            if isinstance(X, pd.DataFrame):
                y_arr = np.asarray(y, dtype=np.float32).ravel()
                return X.iloc[sort_idx], y_arr[sort_idx], group_arr[sort_idx], sort_idx
        except ImportError:
            pass

        X_arr = np.asarray(X, dtype=np.float32)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        y_arr = np.asarray(y, dtype=np.float32).ravel()

        return X_arr[sort_idx], y_arr[sort_idx], group_arr[sort_idx], sort_idx
