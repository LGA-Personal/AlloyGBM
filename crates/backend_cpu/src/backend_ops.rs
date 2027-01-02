use alloygbm_core::{
    BinnedMatrix, FeatureTile, GradientPair, HistogramBundle, HistogramFeatureView,
    LinearFeatureHistogram, LinearFeatureScaler, LinearHistogramBundle, LinearLeaf, NodeSlice,
    NodeStats, PartitionResult, SplitCandidate,
};
use alloygbm_engine::{
    BackendOps, CategoricalFeatureInfo, EngineError, EngineResult, EraSplitContext,
    FactorSplitContext, HistogramExecution, LinearContext, MorphContext, PreparedLinearSplit,
    QuantizedGradients, SplitNoise, SplitSelectionOptions, SplitShortlist,
};

use crate::factor_split::validate_factor_split_context;
use crate::split_helpers::{
    apply_feature_weight, feature_weight_allows_split, gain_materially_exceeds,
};
use crate::{CpuBackend, GainStrategy};
use crate::{NodeStatsAccumulator, SplitDirection, pl, pl_histogram};

pub(crate) fn morph_uses_standard_gain_only(morph: &MorphContext) -> bool {
    morph.precomputed.in_warmup
        || (morph.precomputed.info_score_negligible && !morph.precomputed.balance_penalty)
}

pub(crate) fn morph_can_use_standard_scanner(
    morph: &MorphContext,
    options: &SplitSelectionOptions,
    has_factor_context: bool,
) -> bool {
    !has_factor_context && options.dro_config.is_none() && morph_uses_standard_gain_only(morph)
}

impl BackendOps for CpuBackend {
    fn build_histograms(
        &self,
        binned_matrix: &BinnedMatrix,
        gradients: &[GradientPair],
        node: &NodeSlice,
        feature_tiles: &[FeatureTile],
    ) -> EngineResult<HistogramBundle> {
        self.build_histograms_with_execution(
            binned_matrix,
            gradients,
            node,
            feature_tiles,
            false,
            HistogramExecution::Parallel,
        )
    }

    fn build_histograms_with_grad_sq(
        &self,
        binned_matrix: &BinnedMatrix,
        gradients: &[GradientPair],
        node: &NodeSlice,
        feature_tiles: &[FeatureTile],
        include_grad_sq: bool,
    ) -> EngineResult<HistogramBundle> {
        self.build_histograms_with_execution(
            binned_matrix,
            gradients,
            node,
            feature_tiles,
            include_grad_sq,
            HistogramExecution::Parallel,
        )
    }

    fn build_histograms_with_execution(
        &self,
        binned_matrix: &BinnedMatrix,
        gradients: &[GradientPair],
        node: &NodeSlice,
        feature_tiles: &[FeatureTile],
        include_grad_sq: bool,
        execution: HistogramExecution,
    ) -> EngineResult<HistogramBundle> {
        let selected_feature_count = feature_tiles
            .iter()
            .map(|tile| (tile.end_feature - tile.start_feature) as usize)
            .sum();
        let parallel_tiles = execution == HistogramExecution::Parallel
            && Self::should_parallelize_tiles(
                feature_tiles.len(),
                node.row_indices.len(),
                selected_feature_count,
            );
        alloygbm_engine::time_tree_stage(alloygbm_engine::TreeStage::Histogram, || {
            Self::build_histograms_internal(
                binned_matrix,
                gradients,
                node,
                feature_tiles,
                parallel_tiles,
                execution == HistogramExecution::Parallel,
                include_grad_sq,
            )
        })
    }

    fn build_histograms_quantized(
        &self,
        binned_matrix: &BinnedMatrix,
        quantized: &QuantizedGradients,
        node: &NodeSlice,
        feature_tiles: &[FeatureTile],
        execution: HistogramExecution,
    ) -> EngineResult<HistogramBundle> {
        let selected_feature_count = feature_tiles
            .iter()
            .map(|tile| (tile.end_feature - tile.start_feature) as usize)
            .sum();
        let parallel_tiles = execution == HistogramExecution::Parallel
            && Self::should_parallelize_tiles(
                feature_tiles.len(),
                node.row_indices.len(),
                selected_feature_count,
            );
        alloygbm_engine::time_tree_stage(alloygbm_engine::TreeStage::Histogram, || {
            Self::build_histograms_quantized_internal(
                binned_matrix,
                quantized,
                node,
                feature_tiles,
                parallel_tiles,
            )
        })
    }

    fn best_split(&self, histograms: &HistogramBundle) -> EngineResult<Option<SplitCandidate>> {
        Ok(Self::best_split_with_options_internal(
            histograms,
            SplitSelectionOptions::default(),
            &[],
            &[],
            None,
            None,
        ))
    }

    fn best_split_with_options(
        &self,
        histograms: &HistogramBundle,
        options: SplitSelectionOptions,
        feature_weights: &[f32],
        categorical_features: &[CategoricalFeatureInfo],
    ) -> EngineResult<Option<SplitCandidate>> {
        Ok(Self::best_split_with_options_internal(
            histograms,
            options,
            feature_weights,
            categorical_features,
            None,
            None,
        ))
    }

    fn shortlist_standard_splits(
        &self,
        histograms: &HistogramBundle,
        options: SplitSelectionOptions,
        feature_weights: &[f32],
        categorical_features: &[CategoricalFeatureInfo],
        max_numeric_features: usize,
    ) -> EngineResult<SplitShortlist> {
        self.shortlist_standard_splits_with_mask(
            histograms,
            options,
            feature_weights,
            categorical_features,
            max_numeric_features,
            None,
        )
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
        let find_best = |fh: HistogramFeatureView<'_>| -> Option<SplitCandidate> {
            let feature_index = fh.feature_index() as usize;
            if let Some(mask) = allowed_features
                && !mask.get(feature_index).copied().unwrap_or(false)
            {
                return None;
            }
            if let Some(info) = categorical_features
                .iter()
                .find(|info| info.feature_index == feature_index)
            {
                Self::best_split_for_categorical_feature(
                    fh,
                    histograms.node_id,
                    options,
                    info.num_categories,
                    None,
                )
            } else {
                Self::best_split_for_feature(fh, histograms.node_id, options, None)
            }
        };

        // Sequential across features: see the note in
        // `best_split_with_options_internal`. Nesting a Rayon fork/join inside
        // node-level parallelism costs far more than this bin scan saves.
        let per_feature: Vec<Option<SplitCandidate>> =
            histograms.features().map(find_best).collect();

        let best_overall = per_feature
            .iter()
            .flatten()
            .filter(|candidate| feature_weight_allows_split(candidate, feature_weights))
            .cloned()
            .reduce(|current, candidate| {
                if gain_materially_exceeds(
                    apply_feature_weight(&candidate, feature_weights),
                    apply_feature_weight(&current, feature_weights),
                ) {
                    candidate
                } else {
                    current
                }
            });

        let mut remaining: Vec<SplitCandidate> = per_feature
            .into_iter()
            .flatten()
            .filter(|candidate| {
                !candidate.is_categorical && feature_weight_allows_split(candidate, feature_weights)
            })
            .collect();
        let target = max_numeric_features.min(remaining.len());
        let mut numeric_candidates = Vec::with_capacity(target);
        for _ in 0..target {
            let mut best_index = 0;
            for index in 1..remaining.len() {
                if gain_materially_exceeds(
                    apply_feature_weight(&remaining[index], feature_weights),
                    apply_feature_weight(&remaining[best_index], feature_weights),
                ) {
                    best_index = index;
                }
            }
            numeric_candidates.push(remaining.remove(best_index));
        }

        Ok(SplitShortlist {
            best_overall,
            numeric_candidates,
        })
    }

    fn best_split_with_factor_context(
        &self,
        histograms: &HistogramBundle,
        options: SplitSelectionOptions,
        feature_weights: &[f32],
        categorical_features: &[CategoricalFeatureInfo],
        factor_context: Option<&FactorSplitContext<'_>>,
    ) -> EngineResult<Option<SplitCandidate>> {
        if let Some(ctx) = factor_context {
            validate_factor_split_context(ctx)?;
        }
        Ok(alloygbm_engine::time_tree_stage(
            alloygbm_engine::TreeStage::SplitFind,
            || {
                Self::best_split_with_options_internal(
                    histograms,
                    options,
                    feature_weights,
                    categorical_features,
                    factor_context,
                    None,
                )
            },
        ))
    }

    fn best_split_with_noise(
        &self,
        histograms: &HistogramBundle,
        options: SplitSelectionOptions,
        feature_weights: &[f32],
        categorical_features: &[CategoricalFeatureInfo],
        factor_context: Option<&FactorSplitContext<'_>>,
        noise: Option<SplitNoise>,
    ) -> EngineResult<Option<SplitCandidate>> {
        self.best_split_with_noise_and_mask(
            histograms,
            options,
            feature_weights,
            categorical_features,
            factor_context,
            noise,
            None,
        )
    }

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
        if let Some(ctx) = factor_context {
            validate_factor_split_context(ctx)?;
        }
        Ok(alloygbm_engine::time_tree_stage(
            alloygbm_engine::TreeStage::SplitFind,
            || {
                Self::best_split_with_options_internal_masked(
                    histograms,
                    options,
                    feature_weights,
                    categorical_features,
                    factor_context,
                    noise,
                    allowed_features,
                )
            },
        ))
    }

    fn best_split_era(
        &self,
        histograms: &HistogramBundle,
        options: SplitSelectionOptions,
        feature_weights: &[f32],
        categorical_features: &[CategoricalFeatureInfo],
        era_context: &EraSplitContext<'_>,
        noise: Option<SplitNoise>,
    ) -> EngineResult<Option<SplitCandidate>> {
        self.best_split_era_with_mask(
            histograms,
            options,
            feature_weights,
            categorical_features,
            era_context,
            noise,
            None,
        )
    }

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
        alloygbm_engine::time_tree_stage(alloygbm_engine::TreeStage::SplitFind, || {
            crate::era_split::best_split_era_cpu(
                histograms,
                options,
                feature_weights,
                categorical_features,
                era_context,
                noise,
                allowed_features,
            )
        })
    }

    fn best_split_morph(
        &self,
        histograms: &HistogramBundle,
        options: SplitSelectionOptions,
        feature_weights: &[f32],
        categorical_features: &[CategoricalFeatureInfo],
        morph: &MorphContext,
    ) -> EngineResult<Option<SplitCandidate>> {
        self.best_split_morph_with_factor_context_and_mask(
            histograms,
            options,
            feature_weights,
            categorical_features,
            morph,
            None,
            None,
        )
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
        self.best_split_morph_with_factor_context_and_mask(
            histograms,
            options,
            feature_weights,
            categorical_features,
            morph,
            factor_context,
            None,
        )
    }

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
        if let Some(ctx) = factor_context {
            validate_factor_split_context(ctx)?;
        }
        if morph_can_use_standard_scanner(morph, &options, factor_context.is_some()) {
            return Ok(Self::best_split_with_options_internal_masked(
                histograms,
                options,
                feature_weights,
                categorical_features,
                None,
                None,
                allowed_features,
            ));
        }
        let find_best_for = |fh: HistogramFeatureView<'_>,
                             ctx: Option<&FactorSplitContext<'_>>,
                             floor: f32|
         -> Option<SplitCandidate> {
            let fi = fh.feature_index() as usize;
            if let Some(mask) = allowed_features
                && !mask.get(fi).copied().unwrap_or(false)
            {
                return None;
            }
            if let Some(cat_info) = categorical_features.iter().find(|c| c.feature_index == fi) {
                Self::best_split_morph_categorical_feature_with_floor(
                    fh,
                    histograms.node_id,
                    &options,
                    cat_info.num_categories,
                    morph,
                    ctx,
                    floor,
                )
            } else {
                Self::best_split_morph_numeric_feature_with_floor(
                    fh,
                    histograms.node_id,
                    &options,
                    morph,
                    ctx,
                    floor,
                )
            }
        };

        if factor_context.is_some() {
            // Bounds come from the scalar Morph scan the penalized search runs
            // (not the SIMD Morph scanner), so they are never below a feature's
            // penalized gain.
            let bound_for = |fh: HistogramFeatureView<'_>| -> Option<SplitCandidate> {
                let fi = fh.feature_index() as usize;
                if categorical_features.iter().any(|c| c.feature_index == fi) {
                    find_best_for(fh, None, 0.0)
                } else {
                    Self::best_split_for_feature_inner_with_floor(
                        fh,
                        histograms.node_id,
                        options,
                        GainStrategy::Morph(morph),
                        None,
                        0.0,
                    )
                }
            };
            return Ok(Self::select_best_with_factor_pruning(
                histograms,
                feature_weights,
                None,
                allowed_features,
                bound_for,
                |fh, floor| find_best_for(fh, factor_context, floor),
            ));
        }

        let find_best = |fh: HistogramFeatureView<'_>| find_best_for(fh, None, 0.0);

        // Sequential across features: see the note in
        // `best_split_with_options_internal`.
        let result = histograms
            .features()
            .filter_map(find_best)
            .filter(|candidate| feature_weight_allows_split(candidate, feature_weights))
            .reduce(|a, b| {
                if gain_materially_exceeds(
                    apply_feature_weight(&b, feature_weights),
                    apply_feature_weight(&a, feature_weights),
                ) {
                    b
                } else {
                    a
                }
            });

        Ok(result)
    }

    fn apply_split(
        &self,
        binned_matrix: &BinnedMatrix,
        node: &NodeSlice,
        split: &SplitCandidate,
    ) -> EngineResult<PartitionResult> {
        let lookup = Self::split_row_lookup(binned_matrix, None, node, split)?;

        let mut left_row_indices = Vec::new();
        let mut right_row_indices = Vec::new();
        for &row_index in &node.row_indices {
            if lookup.goes_left(binned_matrix, row_index, split) {
                left_row_indices.push(row_index);
            } else {
                right_row_indices.push(row_index);
            }
        }

        Ok(PartitionResult {
            left_row_indices,
            right_row_indices,
        })
    }

    fn apply_split_with_stats(
        &self,
        binned_matrix: &BinnedMatrix,
        gradients: &[GradientPair],
        node: &NodeSlice,
        split: &SplitCandidate,
    ) -> EngineResult<(PartitionResult, NodeStats, NodeStats)> {
        let lookup = Self::split_row_lookup(binned_matrix, Some(gradients), node, split)?;

        const PARALLEL_PARTITION_THRESHOLD: usize = 50_000;

        if node.row_indices.len() >= PARALLEL_PARTITION_THRESHOLD {
            return Self::apply_split_with_stats_parallel_with_lookup(
                binned_matrix,
                gradients,
                node,
                split,
                lookup,
            );
        }

        let mut left_row_indices = Vec::with_capacity(node.row_indices.len() / 2);
        let mut right_row_indices = Vec::with_capacity(node.row_indices.len() / 2);
        let mut left_stats = NodeStatsAccumulator::default();
        let mut right_stats = NodeStatsAccumulator::default();

        for &row_index_u32 in &node.row_indices {
            let gradient = gradients[row_index_u32 as usize];
            if lookup.goes_left(binned_matrix, row_index_u32, split) {
                left_row_indices.push(row_index_u32);
                left_stats.add(gradient);
            } else {
                right_row_indices.push(row_index_u32);
                right_stats.add(gradient);
            }
        }

        let partition = PartitionResult {
            left_row_indices,
            right_row_indices,
        };
        let left_count = partition.left_row_indices.len();
        let right_count = partition.right_row_indices.len();
        Ok((
            partition,
            left_stats.into_node_stats(left_count),
            right_stats.into_node_stats(right_count),
        ))
    }

    fn apply_split_owned_with_stats(
        &self,
        binned_matrix: &BinnedMatrix,
        gradients: &[GradientPair],
        node: NodeSlice,
        split: &SplitCandidate,
    ) -> EngineResult<(PartitionResult, NodeStats, NodeStats)> {
        let lookup = Self::split_row_lookup(binned_matrix, Some(gradients), &node, split)?;

        const PARALLEL_PARTITION_THRESHOLD: usize = 50_000;

        if node.row_indices.len() >= PARALLEL_PARTITION_THRESHOLD {
            return alloygbm_engine::time_tree_stage(alloygbm_engine::TreeStage::Partition, || {
                Self::apply_split_owned_with_stats_parallel(
                    binned_matrix,
                    gradients,
                    node,
                    split,
                    lookup,
                )
            });
        }

        // Index 0 accumulates the left child, index 1 the right. Each side
        // still sums its rows in row order, so the stats are bit-identical to
        // separate accumulators.
        let mut side_stats = [NodeStatsAccumulator::default(); 2];
        let left_capacity = node.row_indices.len() / 2;
        let direction = SplitDirection::new(binned_matrix, split, lookup);
        let (left_row_indices, right_row_indices) =
            Self::stable_partition_owned_rows(node.row_indices, left_capacity, |row| {
                let left = direction.goes_left(row);
                side_stats[usize::from(!left)].add(gradients[row as usize]);
                left
            });
        let [left_stats, right_stats] = side_stats;

        let partition = PartitionResult {
            left_row_indices,
            right_row_indices,
        };
        let left_count = partition.left_row_indices.len();
        let right_count = partition.right_row_indices.len();
        Ok((
            partition,
            left_stats.into_node_stats(left_count),
            right_stats.into_node_stats(right_count),
        ))
    }

    fn reduce_sums(
        &self,
        gradients: &[GradientPair],
        row_indices: &[u32],
    ) -> EngineResult<NodeStats> {
        if row_indices.is_empty() {
            return Err(EngineError::ContractViolation(
                "row_indices cannot be empty".to_string(),
            ));
        }

        let mut grad_sum = 0.0_f32;
        let mut hess_sum = 0.0_f32;
        let mut grad_sq_sum = 0.0_f32;
        for &row_index in row_indices {
            let gradient = gradients.get(row_index as usize).ok_or_else(|| {
                EngineError::ContractViolation(format!(
                    "row index {row_index} is out of bounds for gradients length {}",
                    gradients.len()
                ))
            })?;
            grad_sum += gradient.grad;
            hess_sum += gradient.hess;
            grad_sq_sum += gradient.grad * gradient.grad;
        }

        Ok(NodeStats {
            grad_sum,
            hess_sum,
            grad_sq_sum,
            row_count: row_indices.len() as u32,
        })
    }

    fn build_linear_histograms(
        &self,
        binned_matrix: &BinnedMatrix,
        gradients: &[GradientPair],
        node: &NodeSlice,
        feature_tiles: &[FeatureTile],
        regressor_features: &[u32],
        feature_scaler: &LinearFeatureScaler,
        raw_feature_values: &[f32],
        row_count: usize,
        feature_count: usize,
    ) -> EngineResult<LinearHistogramBundle> {
        pl_histogram::build_linear_histograms_cpu(
            binned_matrix,
            gradients,
            node,
            feature_tiles,
            regressor_features,
            feature_scaler,
            raw_feature_values,
            row_count,
            feature_count,
        )
    }

    fn best_split_linear(
        &self,
        linear_histograms: &LinearHistogramBundle,
        options: SplitSelectionOptions,
        feature_weights: &[f32],
        _categorical_features: &[CategoricalFeatureInfo],
        ctx: &LinearContext,
    ) -> EngineResult<Option<SplitCandidate>> {
        let node_id = linear_histograms.node_id;
        let find_best = |linear_fh: &LinearFeatureHistogram| -> Option<SplitCandidate> {
            pl::best_split_linear_for_feature(linear_fh, node_id, options, ctx)
        };

        // Sequential across features: see the note in
        // `best_split_with_options_internal`.
        let result = linear_histograms
            .feature_histograms
            .iter()
            .filter_map(find_best)
            .reduce(|a, b| {
                if gain_materially_exceeds(
                    apply_feature_weight(&b, feature_weights),
                    apply_feature_weight(&a, feature_weights),
                ) {
                    b
                } else {
                    a
                }
            });

        Ok(result)
    }

    fn evaluate_shortlisted_linear_feature(
        &self,
        binned_matrix: &BinnedMatrix,
        gradients: &[GradientPair],
        node: &NodeSlice,
        split_feature_index: u32,
        linear_context: &LinearContext,
        feature_scaler: &LinearFeatureScaler,
        raw_feature_values: &[f32],
        row_count: usize,
        feature_count: usize,
        options: SplitSelectionOptions,
        learning_rate: f32,
        parent_leaf_value: f32,
        parent_linear_leaf: Option<&LinearLeaf>,
    ) -> EngineResult<Option<PreparedLinearSplit>> {
        pl_histogram::with_shortlisted_linear_histogram(
            binned_matrix,
            gradients,
            node,
            split_feature_index,
            &linear_context.regressor_features,
            feature_scaler,
            raw_feature_values,
            row_count,
            feature_count,
            |bins| {
                let mut split = pl::best_split_linear_for_bins(
                    split_feature_index,
                    bins,
                    node.node_id,
                    options,
                    linear_context,
                )?;
                let (l_xtg, l_xthx, l_grad, l_hess, r_xtg, r_xthx, r_grad, r_hess) =
                    pl::leaf_linear_stats_for_bins(
                        bins,
                        split.threshold_bin as usize,
                        options.missing_bin_index,
                        split.default_left,
                    );
                // A rejected (unbounded) leaf on either side disqualifies this
                // candidate; the caller then keeps the scalar-gain split.
                let left_leaf = pl::solve_pl_leaf(
                    &l_xtg,
                    &l_xthx,
                    pl::LinearLeafSolveParams {
                        grad_sum: l_grad,
                        hess_sum: l_hess,
                        learning_rate,
                        l2_lambda: linear_context.l2_lambda,
                        max_abs_leaf_value: linear_context.max_abs_leaf_value,
                    },
                    &linear_context.regressor_features,
                    feature_scaler,
                )?;
                let right_leaf = pl::solve_pl_leaf(
                    &r_xtg,
                    &r_xthx,
                    pl::LinearLeafSolveParams {
                        grad_sum: r_grad,
                        hess_sum: r_hess,
                        learning_rate,
                        l2_lambda: linear_context.l2_lambda,
                        max_abs_leaf_value: linear_context.max_abs_leaf_value,
                    },
                    &linear_context.regressor_features,
                    feature_scaler,
                )?;
                split.gain = pl::realized_pl_split_gain(
                    binned_matrix,
                    gradients,
                    node,
                    raw_feature_values,
                    feature_count,
                    &split,
                    parent_leaf_value,
                    parent_linear_leaf,
                    &left_leaf,
                    &right_leaf,
                    learning_rate,
                    linear_context.l2_lambda,
                    linear_context.max_abs_leaf_value,
                )?;
                Some(PreparedLinearSplit {
                    split,
                    left_leaf,
                    right_leaf,
                })
            },
        )
    }

    fn compute_linear_leaf_pair(
        &self,
        linear_histograms: &LinearHistogramBundle,
        feature_index: u32,
        threshold_bin: usize,
        default_left: bool,
        missing_bin_index: usize,
        learning_rate: f32,
        l2_lambda: f32,
        feature_scaler: &LinearFeatureScaler,
        max_abs_leaf_value: f32,
    ) -> Option<(LinearLeaf, LinearLeaf)> {
        // This legacy histogram-only API has no raw rows for an exact output
        // ceiling check. Let the row-aware partition/shortlisted paths handle
        // every finite cap; retain infinity for histogram-oracle callers.
        if max_abs_leaf_value.is_finite() {
            return None;
        }
        let d = linear_histograms.num_regressors;
        if d == 0 {
            return None;
        }
        let lin_fh = linear_histograms
            .feature_histograms
            .iter()
            .find(|fh| fh.feature_index == feature_index)?;

        let (l_xtg, l_xthx, l_gs, l_hs, r_xtg, r_xthx, r_gs, r_hs) =
            pl::leaf_linear_stats_for_split(lin_fh, threshold_bin, missing_bin_index, default_left);

        let regressor_features = &linear_histograms.regressor_features;
        let left_leaf = pl::solve_pl_leaf(
            &l_xtg,
            &l_xthx,
            pl::LinearLeafSolveParams {
                grad_sum: l_gs,
                hess_sum: l_hs,
                learning_rate,
                l2_lambda,
                max_abs_leaf_value,
            },
            regressor_features,
            feature_scaler,
        )?;
        let right_leaf = pl::solve_pl_leaf(
            &r_xtg,
            &r_xthx,
            pl::LinearLeafSolveParams {
                grad_sum: r_gs,
                hess_sum: r_hs,
                learning_rate,
                l2_lambda,
                max_abs_leaf_value,
            },
            regressor_features,
            feature_scaler,
        )?;

        Some((left_leaf, right_leaf))
    }

    fn compute_linear_leaf_pair_from_partitions(
        &self,
        binned_matrix: &BinnedMatrix,
        gradients: &[GradientPair],
        raw_feature_values: &[f32],
        feature_count: usize,
        split_feature_index: u32,
        threshold_bin: u16,
        default_left: bool,
        regressor_features: &[u32],
        feature_scaler: &LinearFeatureScaler,
        left_rows: &[u32],
        right_rows: &[u32],
        learning_rate: f32,
        l2_lambda: f32,
        max_abs_leaf_value: f32,
    ) -> Option<(LinearLeaf, LinearLeaf)> {
        pl::solve_pl_leaf_pair_from_partitions(
            binned_matrix,
            gradients,
            raw_feature_values,
            feature_count,
            split_feature_index,
            threshold_bin,
            default_left,
            regressor_features,
            feature_scaler,
            left_rows,
            right_rows,
            learning_rate,
            l2_lambda,
            max_abs_leaf_value,
        )
    }
}
