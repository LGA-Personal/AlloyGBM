use alloygbm_core::{
    BinnedMatrix, FeatureTile, GradientPair, HistogramBundle, LinearFeatureScaler,
    LinearHistogramBundle, LinearLeaf, NodeSlice, NodeStats, PartitionResult, SplitCandidate,
};

use crate::error::{EngineError, EngineResult};
use crate::quantized_grad::QuantizedGradients;
use crate::split_options::{
    CategoricalFeatureInfo, EraSplitContext, FactorSplitContext, LinearContext, MorphContext,
    PreparedLinearSplit, SplitNoise, SplitSelectionOptions, SplitShortlist,
};
use crate::types::ObjectiveFamily;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HistogramExecution {
    Sequential,
    Parallel,
}

pub trait BackendOps: Sync {
    fn build_histograms(
        &self,
        binned_matrix: &BinnedMatrix,
        gradients: &[GradientPair],
        node: &NodeSlice,
        feature_tiles: &[FeatureTile],
    ) -> EngineResult<HistogramBundle>;
    fn build_histograms_with_grad_sq(
        &self,
        binned_matrix: &BinnedMatrix,
        gradients: &[GradientPair],
        node: &NodeSlice,
        feature_tiles: &[FeatureTile],
        _include_grad_sq: bool,
    ) -> EngineResult<HistogramBundle> {
        self.build_histograms(binned_matrix, gradients, node, feature_tiles)
    }
    fn build_histograms_with_execution(
        &self,
        binned_matrix: &BinnedMatrix,
        gradients: &[GradientPair],
        node: &NodeSlice,
        feature_tiles: &[FeatureTile],
        include_grad_sq: bool,
        _execution: HistogramExecution,
    ) -> EngineResult<HistogramBundle> {
        self.build_histograms_with_grad_sq(
            binned_matrix,
            gradients,
            node,
            feature_tiles,
            include_grad_sq,
        )
    }
    /// Histograms over a round's quantized gradients. Bins hold the integer
    /// sums scaled back to floats, so the split scanners read them like any
    /// other bundle. The default dequantizes every row and builds float
    /// histograms; backends with integer kernels override it.
    fn build_histograms_quantized(
        &self,
        binned_matrix: &BinnedMatrix,
        quantized: &QuantizedGradients,
        node: &NodeSlice,
        feature_tiles: &[FeatureTile],
        execution: HistogramExecution,
    ) -> EngineResult<HistogramBundle> {
        let gradients = quantized.dequantize_all();
        self.build_histograms_with_execution(
            binned_matrix,
            &gradients,
            node,
            feature_tiles,
            false,
            execution,
        )
    }
    fn best_split(&self, histograms: &HistogramBundle) -> EngineResult<Option<SplitCandidate>>;
    fn best_split_with_options(
        &self,
        histograms: &HistogramBundle,
        _options: SplitSelectionOptions,
        _feature_weights: &[f32],
        _categorical_features: &[CategoricalFeatureInfo],
    ) -> EngineResult<Option<SplitCandidate>> {
        self.best_split(histograms)
    }
    fn shortlist_standard_splits(
        &self,
        histograms: &HistogramBundle,
        options: SplitSelectionOptions,
        feature_weights: &[f32],
        categorical_features: &[CategoricalFeatureInfo],
        _max_numeric_features: usize,
    ) -> EngineResult<SplitShortlist> {
        Ok(SplitShortlist {
            best_overall: self.best_split_with_options(
                histograms,
                options,
                feature_weights,
                categorical_features,
            )?,
            numeric_candidates: Vec::new(),
        })
    }
    fn shortlist_standard_splits_with_mask(
        &self,
        histograms: &HistogramBundle,
        options: SplitSelectionOptions,
        feature_weights: &[f32],
        categorical_features: &[CategoricalFeatureInfo],
        max_numeric_features: usize,
        allowed_features: Option<&[bool]>,
    ) -> EngineResult<SplitShortlist> {
        if let Some(mask) = allowed_features {
            let filtered = crate::trainer::filter_histogram_bundle_by_features(histograms, |f| {
                mask.get(f as usize).copied().unwrap_or(false)
            });
            return self.shortlist_standard_splits(
                &filtered,
                options,
                feature_weights,
                categorical_features,
                max_numeric_features,
            );
        }
        self.shortlist_standard_splits(
            histograms,
            options,
            feature_weights,
            categorical_features,
            max_numeric_features,
        )
    }
    fn best_split_with_factor_context(
        &self,
        histograms: &HistogramBundle,
        options: SplitSelectionOptions,
        feature_weights: &[f32],
        categorical_features: &[CategoricalFeatureInfo],
        factor_context: Option<&FactorSplitContext<'_>>,
    ) -> EngineResult<Option<SplitCandidate>> {
        if factor_context.is_some() {
            return Err(EngineError::ContractViolation(
                "factor split context is not supported by this backend".to_string(),
            ));
        }
        self.best_split_with_options(histograms, options, feature_weights, categorical_features)
    }
    /// [`Self::best_split_with_factor_context`] with random split-score
    /// noise across features (see [`SplitNoise`]). The default
    /// implementation ignores the noise.
    fn best_split_with_noise(
        &self,
        histograms: &HistogramBundle,
        options: SplitSelectionOptions,
        feature_weights: &[f32],
        categorical_features: &[CategoricalFeatureInfo],
        factor_context: Option<&FactorSplitContext<'_>>,
        _noise: Option<SplitNoise>,
    ) -> EngineResult<Option<SplitCandidate>> {
        self.best_split_with_factor_context(
            histograms,
            options,
            feature_weights,
            categorical_features,
            factor_context,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn best_split_with_noise_and_mask(
        &self,
        histograms: &HistogramBundle,
        options: SplitSelectionOptions,
        feature_weights: &[f32],
        categorical_features: &[CategoricalFeatureInfo],
        factor_context: Option<&FactorSplitContext<'_>>,
        noise: Option<SplitNoise>,
        allowed_features: Option<&[bool]>,
    ) -> EngineResult<Option<SplitCandidate>> {
        if let Some(mask) = allowed_features {
            let filtered = crate::trainer::filter_histogram_bundle_by_features(histograms, |f| {
                mask.get(f as usize).copied().unwrap_or(false)
            });
            return self.best_split_with_noise(
                &filtered,
                options,
                feature_weights,
                categorical_features,
                factor_context,
                noise,
            );
        }
        self.best_split_with_noise(
            histograms,
            options,
            feature_weights,
            categorical_features,
            factor_context,
            noise,
        )
    }
    /// Morph-mode split selection. Default implementation delegates to
    /// `best_split_with_options` (i.e. ignores morph context), so backends that
    /// don't implement morph fall back gracefully.
    fn best_split_morph(
        &self,
        histograms: &HistogramBundle,
        options: SplitSelectionOptions,
        feature_weights: &[f32],
        categorical_features: &[CategoricalFeatureInfo],
        _morph: &MorphContext,
    ) -> EngineResult<Option<SplitCandidate>> {
        self.best_split_with_options(histograms, options, feature_weights, categorical_features)
    }
    fn best_split_morph_with_factor_context(
        &self,
        histograms: &HistogramBundle,
        options: SplitSelectionOptions,
        feature_weights: &[f32],
        categorical_features: &[CategoricalFeatureInfo],
        morph: &MorphContext,
        factor_context: Option<&FactorSplitContext<'_>>,
    ) -> EngineResult<Option<SplitCandidate>> {
        if factor_context.is_some() {
            return Err(EngineError::ContractViolation(
                "factor split context is not supported by this backend".to_string(),
            ));
        }
        self.best_split_morph(
            histograms,
            options,
            feature_weights,
            categorical_features,
            morph,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn best_split_morph_with_factor_context_and_mask(
        &self,
        histograms: &HistogramBundle,
        options: SplitSelectionOptions,
        feature_weights: &[f32],
        categorical_features: &[CategoricalFeatureInfo],
        morph: &MorphContext,
        factor_context: Option<&FactorSplitContext<'_>>,
        allowed_features: Option<&[bool]>,
    ) -> EngineResult<Option<SplitCandidate>> {
        if let Some(mask) = allowed_features {
            let filtered = crate::trainer::filter_histogram_bundle_by_features(histograms, |f| {
                mask.get(f as usize).copied().unwrap_or(false)
            });
            return self.best_split_morph_with_factor_context(
                &filtered,
                options,
                feature_weights,
                categorical_features,
                morph,
                factor_context,
            );
        }
        self.best_split_morph_with_factor_context(
            histograms,
            options,
            feature_weights,
            categorical_features,
            morph,
            factor_context,
        )
    }
    /// Era-aware split selection (DeLise, arXiv:2309.14496).
    #[allow(clippy::too_many_arguments)]
    fn best_split_era(
        &self,
        _histograms: &HistogramBundle,
        _options: SplitSelectionOptions,
        _feature_weights: &[f32],
        _categorical_features: &[CategoricalFeatureInfo],
        _era_context: &EraSplitContext<'_>,
        _noise: Option<SplitNoise>,
    ) -> EngineResult<Option<SplitCandidate>> {
        Err(EngineError::NotImplemented(
            "best_split_era not implemented for this backend".to_string(),
        ))
    }
    #[allow(clippy::too_many_arguments)]
    fn best_split_era_with_mask(
        &self,
        histograms: &HistogramBundle,
        options: SplitSelectionOptions,
        feature_weights: &[f32],
        categorical_features: &[CategoricalFeatureInfo],
        era_context: &EraSplitContext<'_>,
        noise: Option<SplitNoise>,
        allowed_features: Option<&[bool]>,
    ) -> EngineResult<Option<SplitCandidate>> {
        if let Some(mask) = allowed_features {
            let filtered = crate::trainer::filter_histogram_bundle_by_features(histograms, |f| {
                mask.get(f as usize).copied().unwrap_or(false)
            });
            return self.best_split_era(
                &filtered,
                options,
                feature_weights,
                categorical_features,
                era_context,
                noise,
            );
        }
        self.best_split_era(
            histograms,
            options,
            feature_weights,
            categorical_features,
            era_context,
            noise,
        )
    }
    fn apply_split(
        &self,
        binned_matrix: &BinnedMatrix,
        node: &NodeSlice,
        split: &SplitCandidate,
    ) -> EngineResult<PartitionResult>;
    fn apply_split_with_stats(
        &self,
        binned_matrix: &BinnedMatrix,
        gradients: &[GradientPair],
        node: &NodeSlice,
        split: &SplitCandidate,
    ) -> EngineResult<(PartitionResult, NodeStats, NodeStats)> {
        let partition = self.apply_split(binned_matrix, node, split)?;
        let left_stats = self.reduce_sums(gradients, &partition.left_row_indices)?;
        let right_stats = self.reduce_sums(gradients, &partition.right_row_indices)?;
        Ok((partition, left_stats, right_stats))
    }
    fn apply_split_owned_with_stats(
        &self,
        binned_matrix: &BinnedMatrix,
        gradients: &[GradientPair],
        node: NodeSlice,
        split: &SplitCandidate,
    ) -> EngineResult<(PartitionResult, NodeStats, NodeStats)> {
        self.apply_split_with_stats(binned_matrix, gradients, &node, split)
    }
    fn reduce_sums(
        &self,
        gradients: &[GradientPair],
        row_indices: &[u32],
    ) -> EngineResult<NodeStats>;

    /// Build piecewise-linear histogram statistics for a node.
    ///
    /// `regressor_features` lists the feature indices whose raw float values
    /// are used as regressors.  The returned bundle contains `(Xᵀg, XᵀHX)`
    /// statistics per bin, per split feature, needed for the PL gain criterion
    /// and leaf-weight solve.
    ///
    /// Default implementation returns `EngineError::NotImplemented`; backends
    /// that support PL Trees override this.
    #[allow(clippy::too_many_arguments)]
    fn build_linear_histograms(
        &self,
        _binned_matrix: &BinnedMatrix,
        _gradients: &[GradientPair],
        _node: &NodeSlice,
        _feature_tiles: &[FeatureTile],
        _regressor_features: &[u32],
        _feature_scaler: &LinearFeatureScaler,
        _raw_feature_values: &[f32],
        _row_count: usize,
        _feature_count: usize,
    ) -> EngineResult<LinearHistogramBundle> {
        Err(EngineError::NotImplemented(
            "build_linear_histograms not implemented for this backend".to_string(),
        ))
    }

    /// Find the best split point using the PL ridge-regression gain criterion.
    ///
    /// Scans the `LinearHistogramBundle` (one `LinearFeatureHistogram` per split
    /// feature) and returns the `SplitCandidate` with the highest PL gain:
    /// `gain = 0.5·(Xᵀg_L)ᵀ(XᵀHX_L + λI)⁻¹(Xᵀg_L)
    ///       + 0.5·(Xᵀg_R)ᵀ(XᵀHX_R + λI)⁻¹(Xᵀg_R)
    ///       − 0.5·(Xᵀg_P)ᵀ(XᵀHX_P + λI)⁻¹(Xᵀg_P)`
    ///
    /// Default implementation returns `EngineError::NotImplemented`.
    fn best_split_linear(
        &self,
        _linear_histograms: &LinearHistogramBundle,
        _options: SplitSelectionOptions,
        _feature_weights: &[f32],
        _categorical_features: &[CategoricalFeatureInfo],
        _ctx: &LinearContext,
    ) -> EngineResult<Option<SplitCandidate>> {
        Err(EngineError::NotImplemented(
            "best_split_linear not implemented for this backend".to_string(),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_shortlisted_linear_feature(
        &self,
        _binned_matrix: &BinnedMatrix,
        _gradients: &[GradientPair],
        _node: &NodeSlice,
        _split_feature_index: u32,
        _linear_context: &LinearContext,
        _feature_scaler: &LinearFeatureScaler,
        _raw_feature_values: &[f32],
        _row_count: usize,
        _feature_count: usize,
        _options: SplitSelectionOptions,
        _learning_rate: f32,
        _parent_leaf_value: f32,
        _parent_linear_leaf: Option<&LinearLeaf>,
    ) -> EngineResult<Option<PreparedLinearSplit>> {
        Err(EngineError::NotImplemented(
            "shortlisted linear feature evaluation not implemented for this backend".to_string(),
        ))
    }

    /// Given a `LinearHistogramBundle` for a node and the winning split parameters,
    /// solve for the optimal `LinearLeaf` for each child.
    ///
    /// This histogram-only API has no raw row values with which to verify a
    /// finite output ceiling. Implementations must therefore return `None`
    /// when `_max_abs_leaf_value` is finite; the row-aware partition and
    /// shortlisted APIs perform the supported capped solve. `INFINITY` is
    /// reserved for uncapped histogram-oracle use.
    ///
    /// Returns `Some((left_leaf, right_leaf))` on success, or `None` if the feature
    /// is not found in the bundle or the matrix is singular (causing a fallback to
    /// scalar leaves).
    ///
    /// Default implementation returns `None`; backends override this.
    #[allow(clippy::too_many_arguments)]
    fn compute_linear_leaf_pair(
        &self,
        _linear_histograms: &LinearHistogramBundle,
        _feature_index: u32,
        _threshold_bin: usize,
        _default_left: bool,
        _missing_bin_index: usize,
        _learning_rate: f32,
        _l2_lambda: f32,
        _feature_scaler: &LinearFeatureScaler,
        _max_abs_leaf_value: f32,
    ) -> Option<(LinearLeaf, LinearLeaf)> {
        None
    }

    /// Solve linear leaves directly from the already-materialized child
    /// partitions for a chosen split. This avoids rebuilding a full
    /// `LinearHistogramBundle` when the standard scalar split criterion has
    /// already selected the split.
    #[allow(clippy::too_many_arguments)]
    fn compute_linear_leaf_pair_from_partitions(
        &self,
        _binned_matrix: &BinnedMatrix,
        _gradients: &[GradientPair],
        _raw_feature_values: &[f32],
        _feature_count: usize,
        _split_feature_index: u32,
        _threshold_bin: u16,
        _default_left: bool,
        _regressor_features: &[u32],
        _feature_scaler: &LinearFeatureScaler,
        _left_rows: &[u32],
        _right_rows: &[u32],
        _learning_rate: f32,
        _l2_lambda: f32,
        _max_abs_leaf_value: f32,
    ) -> Option<(LinearLeaf, LinearLeaf)> {
        None
    }
}

/// Callback invoked after each boosting round to evaluate a custom metric.
///
/// When provided alongside `early_stopping_rounds`, the custom metric value
/// drives early stopping *instead of* the built-in objective loss.
pub trait PerRoundMetricCallback {
    /// Evaluate the metric on `predictions` vs `targets`.
    ///
    /// For single-output models, `predictions` contains the raw model outputs
    /// (pre-sigmoid for binary, raw scores for regression/ranking).
    fn evaluate(
        &self,
        predictions: &[f32],
        targets: &[f32],
        sample_weights: Option<&[f32]>,
    ) -> EngineResult<f32>;

    /// Whether higher metric values are better (`true`) or lower is better (`false`).
    fn higher_is_better(&self) -> bool;

    /// The name of this metric (e.g. `"custom_rmse"`).
    fn metric_name(&self) -> &str;
}

/// Observer invoked after every accepted boosting round.
///
/// It sees the round's training loss, validation loss and custom metric, and
/// can stop training (`RoundControl::Stop`) or abort the fit by returning an
/// error, which the trainer propagates unchanged. It never changes what a
/// round computes, so a fit whose observer always continues is identical to a
/// fit without one.
pub trait RoundObserver: Send + Sync {
    fn on_round(&self, event: &crate::RoundEvent) -> EngineResult<crate::RoundControl>;
}

pub trait ObjectiveOps {
    /// Canonical name for this objective (e.g. "squared_error", "binary_crossentropy").
    fn objective_name(&self) -> &str;

    fn initial_prediction(
        &self,
        targets: &[f32],
        sample_weights: Option<&[f32]>,
    ) -> EngineResult<f32>;

    fn compute_gradients(
        &self,
        predictions: &[f32],
        targets: &[f32],
        sample_weights: Option<&[f32]>,
    ) -> EngineResult<Vec<GradientPair>>;

    /// Compute the objective loss for a set of predictions.
    /// This is used for monitoring convergence and early stopping.
    fn loss(
        &self,
        predictions: &[f32],
        targets: &[f32],
        sample_weights: Option<&[f32]>,
    ) -> EngineResult<f32>;

    /// Compute the objective loss on a validation dataset.
    ///
    /// Objectives with separate validation structure (such as ranking query
    /// group boundaries) override this so validation rows never reuse training
    /// boundaries even when both datasets have the same row count.
    fn validation_loss(
        &self,
        predictions: &[f32],
        targets: &[f32],
        sample_weights: Option<&[f32]>,
    ) -> EngineResult<f32> {
        self.loss(predictions, targets, sample_weights)
    }

    fn compute_gradients_into(
        &self,
        predictions: &[f32],
        targets: &[f32],
        sample_weights: Option<&[f32]>,
        buffer: &mut Vec<GradientPair>,
    ) -> EngineResult<()> {
        let gradients = self.compute_gradients(predictions, targets, sample_weights)?;
        buffer.clear();
        buffer.extend(gradients);
        Ok(())
    }

    /// Whether this objective requires `group_id` on the training dataset.
    fn requires_group_id(&self) -> bool {
        false
    }

    /// Which auto-policy family this objective belongs to.
    fn objective_family(&self) -> ObjectiveFamily {
        if self.requires_group_id() {
            ObjectiveFamily::Ranking
        } else {
            ObjectiveFamily::Regression
        }
    }

    /// Return the quantile alpha if this is a quantile objective.
    fn quantile_alpha(&self) -> Option<f32> {
        None
    }

    /// Whether MSE-based leaf refinement is supported for this objective.
    fn supports_leaf_refinement(&self) -> bool {
        self.quantile_alpha().is_none()
    }

    /// Whether pre-target factor neutralization is valid for this objective.
    fn supports_pre_target_neutralization(&self) -> bool {
        false
    }
}
