//! Symmetric (oblivious) tree construction for single-output and multiclass boosting.
//!
//! At each depth `d`, every active node that can still be split shares a single
//! `(feature_index, threshold_bin, default_left)` decision (or a shared bitset
//! for native categorical features). Nodes for which the shared split violates
//! `min_rows_per_leaf`, `min_child_hessian`, or `min_abs_leaf_value` remain
//! terminal leaves while the remaining valid nodes split together.
//!
//! Because this builder emits standard [`TrainedStump`] records, the binary
//! artifact format, QuickScorer predictor, and TreeSHAP work without changes.

use alloygbm_core::{
    BinnedMatrix, FeatureTile, GradientPair, HistogramBundle, HistogramFeatureView, LeafValue,
    NodeSlice, NodeStats, PartitionResult, SplitCandidate, TrainParams, leaf_effective_gradient,
    leaf_gain_term,
};
use std::collections::HashMap;

use crate::colsample::{ColsampleBynode, colsample_bynode_keeps_feature};
use crate::error::{EngineError, EngineResult};
use crate::morph_state::MorphTreeContext;
use crate::round::apply_partition_leaf_updates;
use crate::split_options::{CategoricalFeatureInfo, MorphContext, SplitSelectionOptions};
use crate::trainer::tree_build::{LEAF_EPSILON, quantized_split_keeps_float_gain, split_noise};
use crate::traits::{BackendOps, HistogramExecution};
use crate::tree_node::{encode_tree_node_id, left_child_node_id, right_child_node_id};
use crate::types::{IterationControls, IterationStopReason, TrainedStump};

const MORPH_EPS: f32 = 1e-10;

#[derive(Debug, Clone, Copy, Default)]
struct AccumStats {
    grad: f32,
    hess: f32,
    grad_sq: f32,
    count: u32,
}

impl AccumStats {
    #[inline]
    fn add_bin(&mut self, view: HistogramFeatureView<'_>, idx: usize) {
        self.grad += view.grad_sums()[idx];
        self.hess += view.hess_sums()[idx];
        if let Some(gsq) = view.grad_sq_sums() {
            self.grad_sq += gsq[idx];
        }
        self.count += view.counts()[idx];
    }

    #[inline]
    fn add_stats(&mut self, other: Self) {
        self.grad += other.grad;
        self.hess += other.hess;
        self.grad_sq += other.grad_sq;
        self.count += other.count;
    }

    #[inline]
    fn sub_stats(self, other: Self) -> Self {
        Self {
            grad: self.grad - other.grad,
            hess: self.hess - other.hess,
            grad_sq: self.grad_sq - other.grad_sq,
            count: self.count.saturating_sub(other.count),
        }
    }

    #[inline]
    fn to_node_stats(self) -> NodeStats {
        NodeStats {
            grad_sum: self.grad,
            hess_sum: self.hess,
            grad_sq_sum: self.grad_sq,
            row_count: self.count,
        }
    }
}

struct SymmetricNode {
    local_node_id: u32,
    row_indices: Vec<u32>,
    histograms: HistogramBundle,
    parent_leaf_value: f32,
}

struct NodeFeatureSummary<'a> {
    view: HistogramFeatureView<'a>,
    data_bin_len: usize,
    edge_limit: usize,
    missing: AccumStats,
    non_missing_total: AccumStats,
    total: AccumStats,
    parent_gain_term: f32,
    parent_eff_grad: f32,
}

#[derive(Clone)]
struct LevelSplitWinner {
    feature_index: u32,
    threshold_bin: u16,
    default_left: bool,
    is_categorical: bool,
    categorical_bitset: Option<Vec<u8>>,
    raw_level_gain: f32,
    weighted_score: f32,
    any_missing: bool,
    total_left_rows: u64,
    total_right_rows: u64,
}

struct SurvivingNodeSplit {
    local_node_id: u32,
    histograms: HistogramBundle,
    split: SplitCandidate,
    partition: PartitionResult,
    left_leaf_value: f32,
    right_leaf_value: f32,
    left_leaf_absolute: f32,
    right_leaf_absolute: f32,
}

#[inline]
fn split_gain_term(stats: AccumStats, options: &SplitSelectionOptions) -> f32 {
    2.0 * leaf_gain_term(
        stats.grad,
        stats.hess,
        stats.grad_sq,
        stats.count,
        options.l1_alpha,
        options.l2_lambda,
        options.dro_config.as_ref(),
    )
}

#[inline]
fn morph_info_side(grad_sum: f32, count: u32, mean: f32, std: f32, smoothing: f32) -> f32 {
    if count == 0 {
        return 0.0;
    }
    let g_mean = grad_sum / count as f32;
    let g_norm = (g_mean - mean) / (std + MORPH_EPS);
    g_norm.abs() * (1.0 + g_norm.abs()).ln() / smoothing
}

/// Computes the exact MorphBoost split gain matching `crates/backend_cpu/src/morph.rs`.
fn compute_morph_split_gain(
    summary: &NodeFeatureSummary<'_>,
    left: AccumStats,
    left_eff_grad: f32,
    right: AccumStats,
    right_eff_grad: f32,
    morph: &MorphContext,
    l2_lambda: f32,
) -> f32 {
    let parent_eff_grad = summary.parent_eff_grad;
    let parent_hess = summary.total.hess;
    let parent_count = summary.total.count;
    let gradient_score = (left_eff_grad * left_eff_grad) / (left.hess + l2_lambda + LEAF_EPSILON)
        + (right_eff_grad * right_eff_grad) / (right.hess + l2_lambda + LEAF_EPSILON)
        - (parent_eff_grad * parent_eff_grad) / (parent_hess + l2_lambda + LEAF_EPSILON);
    let pre = &morph.precomputed;
    let mut gain = if pre.in_warmup || pre.info_score_negligible {
        gradient_score
    } else {
        let total_iters = morph.total_iterations.max(1) as f32;
        let smoothing =
            1.0 + morph.config.evolution_pressure * (morph.iteration as f32 / total_iters);
        let info_score = morph_info_side(
            left_eff_grad,
            left.count,
            morph.grad_mean,
            morph.grad_std,
            smoothing,
        ) + morph_info_side(
            right_eff_grad,
            right.count,
            morph.grad_mean,
            morph.grad_std,
            smoothing,
        ) - morph_info_side(
            parent_eff_grad,
            parent_count,
            morph.grad_mean,
            morph.grad_std,
            smoothing,
        );
        let curvature = (parent_hess + l2_lambda).max(LEAF_EPSILON);
        let gradient_scale = morph.grad_std.abs().max(MORPH_EPS);
        let norm_grad =
            gradient_score / (curvature * gradient_scale * gradient_scale).max(MORPH_EPS);
        pre.gradient_score_coeff * norm_grad + pre.info_score_coeff * info_score
    };
    if !pre.in_warmup && pre.balance_penalty {
        let total = left.count + right.count;
        if total > 0 {
            let min_side = left.count.min(right.count);
            let balance_ratio = min_side as f32 / total as f32;
            if balance_ratio < 0.1 {
                gain += -0.5 * (1.0 - (-10.0 * balance_ratio).exp());
            }
        }
    }
    gain
}

#[inline]
fn node_split_stats_and_gain(
    summary: &NodeFeatureSummary<'_>,
    left_non_missing: AccumStats,
    default_left: bool,
    options: &SplitSelectionOptions,
    morph: Option<&MorphContext>,
) -> Option<(AccumStats, AccumStats, f32)> {
    let right_non_missing = summary.non_missing_total.sub_stats(left_non_missing);
    let (left, right) = if default_left {
        let mut l = left_non_missing;
        l.add_stats(summary.missing);
        (l, right_non_missing)
    } else {
        let mut r = right_non_missing;
        r.add_stats(summary.missing);
        (left_non_missing, r)
    };
    let min_rows = options.min_rows_per_leaf as u32;
    if left.count < min_rows || right.count < min_rows {
        return None;
    }
    if left.hess <= 0.0
        || right.hess <= 0.0
        || left.hess < options.min_child_hessian
        || right.hess < options.min_child_hessian
    {
        return None;
    }
    let left_eff = leaf_effective_gradient(
        left.grad,
        left.grad_sq,
        left.count,
        options.l1_alpha,
        options.dro_config.as_ref(),
    );
    let right_eff = leaf_effective_gradient(
        right.grad,
        right.grad_sq,
        right.count,
        options.l1_alpha,
        options.dro_config.as_ref(),
    );
    if options.min_leaf_magnitude > 0.0 {
        let left_mag = left_eff.abs() / (left.hess + options.l2_lambda + LEAF_EPSILON);
        let right_mag = right_eff.abs() / (right.hess + options.l2_lambda + LEAF_EPSILON);
        if left_mag < options.min_leaf_magnitude && right_mag < options.min_leaf_magnitude {
            return None;
        }
    }
    let gain = if let Some(m) = morph {
        compute_morph_split_gain(
            summary,
            left,
            left_eff,
            right,
            right_eff,
            m,
            options.l2_lambda,
        )
    } else {
        split_gain_term(left, options) + split_gain_term(right, options) - summary.parent_gain_term
    };
    if !gain.is_finite() {
        return None;
    }
    Some((left, right, gain))
}

fn summarize_feature_for_nodes<'a>(
    nodes: &'a [SymmetricNode],
    eligible_indices: &[usize],
    hist_slot: usize,
    options: &SplitSelectionOptions,
) -> Vec<NodeFeatureSummary<'a>> {
    let mut summaries = Vec::with_capacity(eligible_indices.len());
    for &node_idx in eligible_indices {
        let view = nodes[node_idx]
            .histograms
            .feature(hist_slot)
            .expect("histogram slot matches feature layout");
        let missing_idx = view.missing_index(options.missing_bin_index);
        let data_bin_len = if view.is_compact() {
            view.len().saturating_sub(1)
        } else {
            view.len().min(options.missing_bin_index)
        };
        let edge_limit = view.edge_scan_limit(data_bin_len);
        let mut missing = AccumStats::default();
        if missing_idx < view.len() {
            missing.add_bin(view, missing_idx);
        }
        let mut non_missing_total = AccumStats::default();
        for b in 0..data_bin_len {
            if view.counts()[b] > 0 {
                non_missing_total.add_bin(view, b);
            }
        }
        let mut total = non_missing_total;
        total.add_stats(missing);
        let parent_gain_term = split_gain_term(total, options);
        let parent_eff_grad = leaf_effective_gradient(
            total.grad,
            total.grad_sq,
            total.count,
            options.l1_alpha,
            options.dro_config.as_ref(),
        );
        summaries.push(NodeFeatureSummary {
            view,
            data_bin_len,
            edge_limit,
            missing,
            non_missing_total,
            total,
            parent_gain_term,
            parent_eff_grad,
        });
    }
    summaries
}

#[inline]
fn gain_materially_exceeds(candidate: f32, current: f32) -> bool {
    let tolerance = 1e-6_f32 * candidate.abs().max(current.abs()).max(1.0);
    candidate > current + tolerance
}

fn best_symmetric_numeric_split(
    feature_index: u32,
    summaries: &[NodeFeatureSummary<'_>],
    options: &SplitSelectionOptions,
    morph: Option<&MorphContext>,
    score_multiplier: f32,
) -> Option<LevelSplitWinner> {
    let max_data_bin_len = summaries.iter().map(|s| s.data_bin_len).max().unwrap_or(0);
    let max_edge_limit = summaries.iter().map(|s| s.edge_limit).max().unwrap_or(0);
    if max_data_bin_len == 0 {
        return None;
    }
    let any_missing = summaries.iter().any(|s| s.missing.count > 0);
    let directions: &[bool] = if any_missing { &[false, true] } else { &[true] };

    let mut prefixes = vec![AccumStats::default(); summaries.len()];
    let mut best: Option<LevelSplitWinner> = None;

    for threshold_bin in 0..max_data_bin_len {
        let mut any_non_empty = false;
        for (i, summary) in summaries.iter().enumerate() {
            if threshold_bin < summary.data_bin_len && summary.view.counts()[threshold_bin] > 0 {
                prefixes[i].add_bin(summary.view, threshold_bin);
                any_non_empty = true;
            }
        }
        if !any_non_empty || threshold_bin + 1 >= max_edge_limit {
            continue;
        }
        for &default_left in directions {
            let mut raw_level_gain = 0.0_f32;
            let mut valid_count = 0usize;
            let mut total_left_rows = 0_u64;
            let mut total_right_rows = 0_u64;

            for (i, summary) in summaries.iter().enumerate() {
                if summary.total.hess <= 0.0 {
                    continue;
                }
                if let Some((left, right, gain)) =
                    node_split_stats_and_gain(summary, prefixes[i], default_left, options, morph)
                {
                    raw_level_gain += gain;
                    valid_count += 1;
                    total_left_rows += u64::from(left.count);
                    total_right_rows += u64::from(right.count);
                }
            }
            if valid_count == 0 || !raw_level_gain.is_finite() {
                continue;
            }
            let weighted_score = raw_level_gain * score_multiplier;
            if !weighted_score.is_finite() {
                continue;
            }
            let replace = best
                .as_ref()
                .is_none_or(|cur| gain_materially_exceeds(weighted_score, cur.weighted_score));
            if replace {
                best = Some(LevelSplitWinner {
                    feature_index,
                    threshold_bin: threshold_bin as u16,
                    default_left,
                    is_categorical: false,
                    categorical_bitset: None,
                    raw_level_gain,
                    weighted_score,
                    any_missing,
                    total_left_rows,
                    total_right_rows,
                });
            }
        }
    }
    best
}

fn best_symmetric_categorical_split(
    feature_index: u32,
    num_categories: usize,
    summaries: &[NodeFeatureSummary<'_>],
    options: &SplitSelectionOptions,
    morph: Option<&MorphContext>,
    score_multiplier: f32,
) -> Option<LevelSplitWinner> {
    if num_categories < 2 {
        return None;
    }
    let mut pooled = vec![(0.0_f32, 0.0_f32, 0_u32); num_categories];
    for summary in summaries {
        let limit = num_categories.min(summary.data_bin_len);
        for (cat, entry) in pooled.iter_mut().enumerate().take(limit) {
            let count = summary.view.counts()[cat];
            if count > 0 {
                entry.0 += summary.view.grad_sums()[cat];
                entry.1 += summary.view.hess_sums()[cat];
                entry.2 += count;
            }
        }
    }
    let mut active_cats: Vec<(u16, f32)> = pooled
        .iter()
        .enumerate()
        .filter(|&(_, &(_, _, count))| count > 0)
        .map(|(cat, &(grad, hess, _))| {
            (cat as u16, grad / (hess + options.l2_lambda + LEAF_EPSILON))
        })
        .collect();
    if active_cats.len() < 2 {
        return None;
    }
    active_cats.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

    let any_missing = summaries.iter().any(|s| s.missing.count > 0);
    let directions: &[bool] = if any_missing { &[false, true] } else { &[true] };

    let mut prefixes = vec![AccumStats::default(); summaries.len()];
    let mut best_meta: Option<(usize, bool, f32, f32, u64, u64)> = None;

    for (prefix_end, &(cat_bin, _)) in active_cats[..active_cats.len() - 1].iter().enumerate() {
        let cat_idx = usize::from(cat_bin);
        for (i, summary) in summaries.iter().enumerate() {
            if cat_idx < summary.data_bin_len && summary.view.counts()[cat_idx] > 0 {
                prefixes[i].add_bin(summary.view, cat_idx);
            }
        }
        for &default_left in directions {
            let mut raw_level_gain = 0.0_f32;
            let mut valid_count = 0usize;
            let mut total_left_rows = 0_u64;
            let mut total_right_rows = 0_u64;

            for (i, summary) in summaries.iter().enumerate() {
                if summary.total.hess <= 0.0 {
                    continue;
                }
                if let Some((left, right, gain)) =
                    node_split_stats_and_gain(summary, prefixes[i], default_left, options, morph)
                {
                    raw_level_gain += gain;
                    valid_count += 1;
                    total_left_rows += u64::from(left.count);
                    total_right_rows += u64::from(right.count);
                }
            }
            if valid_count == 0 || !raw_level_gain.is_finite() {
                continue;
            }
            let weighted_score = raw_level_gain * score_multiplier;
            if !weighted_score.is_finite() {
                continue;
            }
            let replace =
                best_meta.is_none_or(|cur| gain_materially_exceeds(weighted_score, cur.3));
            if replace {
                best_meta = Some((
                    prefix_end,
                    default_left,
                    raw_level_gain,
                    weighted_score,
                    total_left_rows,
                    total_right_rows,
                ));
            }
        }
    }

    let (
        prefix_end,
        default_left,
        raw_level_gain,
        weighted_score,
        total_left_rows,
        total_right_rows,
    ) = best_meta?;
    let mut bitset = vec![0_u8; num_categories.div_ceil(8)];
    for &(cat_bin, _) in &active_cats[..=prefix_end] {
        let byte_idx = usize::from(cat_bin / 8);
        let bit_idx = cat_bin % 8;
        if byte_idx < bitset.len() {
            bitset[byte_idx] |= 1 << bit_idx;
        }
    }
    Some(LevelSplitWinner {
        feature_index,
        threshold_bin: 0,
        default_left,
        is_categorical: true,
        categorical_bitset: Some(bitset),
        raw_level_gain,
        weighted_score,
        any_missing,
        total_left_rows,
        total_right_rows,
    })
}

#[inline]
fn bitset_contains(bitset: &[u8], bin_id: usize) -> bool {
    let byte_idx = bin_id / 8;
    let bit_idx = bin_id % 8;
    byte_idx < bitset.len() && (bitset[byte_idx] & (1 << bit_idx)) != 0
}

fn eval_winner_on_node(
    node_id: u32,
    summary: &NodeFeatureSummary<'_>,
    winner: &LevelSplitWinner,
    options: &SplitSelectionOptions,
    morph: Option<&MorphContext>,
) -> Option<SplitCandidate> {
    if summary.total.hess <= 0.0 {
        return None;
    }
    let mut left_non_missing = AccumStats::default();
    if winner.is_categorical {
        let bitset = winner.categorical_bitset.as_deref()?;
        for b in 0..summary.data_bin_len {
            if summary.view.counts()[b] > 0 && bitset_contains(bitset, b) {
                left_non_missing.add_bin(summary.view, b);
            }
        }
    } else {
        let limit = (usize::from(winner.threshold_bin) + 1).min(summary.data_bin_len);
        for b in 0..limit {
            if summary.view.counts()[b] > 0 {
                left_non_missing.add_bin(summary.view, b);
            }
        }
    }
    let (left, right, gain) = node_split_stats_and_gain(
        summary,
        left_non_missing,
        winner.default_left,
        options,
        morph,
    )?;
    Some(SplitCandidate {
        node_id,
        feature_index: winner.feature_index,
        threshold_bin: winner.threshold_bin,
        gain,
        default_left: winner.default_left,
        is_categorical: winner.is_categorical,
        categorical_bitset: winner.categorical_bitset.clone(),
        left_stats: left.to_node_stats(),
        right_stats: right.to_node_stats(),
    })
}

/// Build a single symmetric (oblivious) tree.
///
/// At every depth `d`, all active nodes that survive split constraints share a
/// single `(feature_index, threshold_bin, default_left)` decision (or shared
/// categorical bitset).
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_tree_symmetric<B: BackendOps>(
    backend: &B,
    binned_matrix: &BinnedMatrix,
    gradients: &[GradientPair],
    root_row_indices: Vec<u32>,
    round_index: usize,
    feature_tiles: &[FeatureTile],
    split_options: SplitSelectionOptions,
    params: &TrainParams,
    controls: &IterationControls,
    candidate_predictions: &mut [f32],
    feature_weights: &[f32],
    categorical_features: &[CategoricalFeatureInfo],
    morph: Option<MorphTreeContext<'_>>,
    colsample_bynode: Option<ColsampleBynode>,
) -> EngineResult<(Vec<TrainedStump>, IterationStopReason)> {
    let mut candidate_round_stumps = Vec::new();
    let mut round_rejection_reason = IterationStopReason::NoSplitCandidate;

    let root_node_id = encode_tree_node_id(round_index, 0)?;
    let root_node = NodeSlice::new(root_node_id, root_row_indices)?;
    let root_histograms = backend.build_histograms_with_execution(
        binned_matrix,
        gradients,
        &root_node,
        feature_tiles,
        split_options.requires_grad_sq(),
        HistogramExecution::Parallel,
    )?;

    let categorical_map: HashMap<u32, usize> = categorical_features
        .iter()
        .map(|info| (info.feature_index as u32, info.num_categories))
        .collect();

    let mut active_nodes = vec![SymmetricNode {
        local_node_id: 0,
        row_indices: root_node.row_indices,
        histograms: root_histograms,
        parent_leaf_value: 0.0,
    }];

    let noise = split_noise(controls);
    let min_parent_rows = controls.min_rows_per_leaf.saturating_mul(2);

    for depth in 0..params.tree_depth_limit() {
        if active_nodes.is_empty() {
            break;
        }
        let eligible_indices: Vec<usize> = active_nodes
            .iter()
            .enumerate()
            .filter_map(|(idx, node)| (node.row_indices.len() >= min_parent_rows).then_some(idx))
            .collect();
        if eligible_indices.is_empty() {
            if candidate_round_stumps.is_empty() {
                round_rejection_reason = IterationStopReason::LeafRowsBelowThreshold;
            }
            break;
        }

        let level_local_id = (1_u32 << depth) - 1;
        let level_node_id = encode_tree_node_id(round_index, level_local_id)?;
        let all_features = active_nodes[0].histograms.feature_indices();
        let allowed_slots: Vec<usize> = if let Some(cs) = colsample_bynode {
            let filtered: Vec<usize> = all_features
                .iter()
                .enumerate()
                .filter_map(|(slot, &fi)| {
                    colsample_bynode_keeps_feature(cs.seed, level_node_id as u64, fi, cs.rate)
                        .then_some(slot)
                })
                .collect();
            if filtered.is_empty() {
                (0..all_features.len()).collect()
            } else {
                filtered
            }
        } else {
            (0..all_features.len()).collect()
        };

        let morph_ctx = morph.as_ref().map(|m| {
            m.state
                .morph_context(m.iteration, m.total_iterations, m.class_idx)
        });

        let mut best_winner: Option<(usize, LevelSplitWinner)> = None;
        for slot in allowed_slots {
            let feature_index = all_features[slot];
            let weight = feature_weights
                .get(feature_index as usize)
                .copied()
                .unwrap_or(1.0);
            if weight <= 0.0 {
                continue;
            }
            let noise_mult = noise.map_or(1.0, |n| n.gain_multiplier(level_node_id, feature_index));
            let score_multiplier = weight * noise_mult;
            if score_multiplier <= 0.0 {
                continue;
            }

            let summaries =
                summarize_feature_for_nodes(&active_nodes, &eligible_indices, slot, &split_options);
            let candidate = if let Some(&num_categories) = categorical_map.get(&feature_index) {
                best_symmetric_categorical_split(
                    feature_index,
                    num_categories,
                    &summaries,
                    &split_options,
                    morph_ctx.as_ref(),
                    score_multiplier,
                )
            } else {
                best_symmetric_numeric_split(
                    feature_index,
                    &summaries,
                    &split_options,
                    morph_ctx.as_ref(),
                    score_multiplier,
                )
            };
            if let Some(winner) = candidate {
                let replace = best_winner.as_ref().is_none_or(|(_, cur)| {
                    gain_materially_exceeds(winner.weighted_score, cur.weighted_score)
                });
                if replace {
                    best_winner = Some((slot, winner));
                }
            }
        }

        let Some((winner_slot, mut winner)) = best_winner else {
            if candidate_round_stumps.is_empty() {
                round_rejection_reason = IterationStopReason::NoSplitCandidate;
            }
            break;
        };
        if !winner.raw_level_gain.is_finite() || winner.raw_level_gain <= controls.min_split_gain {
            if candidate_round_stumps.is_empty() {
                round_rejection_reason = IterationStopReason::GainBelowThreshold;
            }
            break;
        }
        if !winner.is_categorical && !winner.any_missing {
            winner.default_left = winner.total_left_rows >= winner.total_right_rows;
        }

        // Evaluate the shared split on each eligible node and collect valid survivors
        // before mutating predictions or emitting stumps (so `max_leaves` is atomic per level).
        let child_depth = (depth + 1) as u32;
        let leaf_scale = morph.map_or(params.learning_rate, |m| {
            m.leaf_scale_for_depth(child_depth).total
        });

        let mut per_node_splits: Vec<Option<SplitCandidate>> = vec![None; active_nodes.len()];
        {
            let summaries = summarize_feature_for_nodes(
                &active_nodes,
                &eligible_indices,
                winner_slot,
                &split_options,
            );
            for (pos, &node_idx) in eligible_indices.iter().enumerate() {
                let node_id =
                    encode_tree_node_id(round_index, active_nodes[node_idx].local_node_id)?;
                per_node_splits[node_idx] = eval_winner_on_node(
                    node_id,
                    &summaries[pos],
                    &winner,
                    &split_options,
                    morph_ctx.as_ref(),
                );
            }
        }

        let mut survivors = Vec::new();
        for (node, maybe_split) in active_nodes.into_iter().zip(per_node_splits) {
            let Some(mut split) = maybe_split else {
                continue;
            };
            let parent_row_count = node.row_indices.len();
            let node_id = encode_tree_node_id(round_index, node.local_node_id)?;
            let node_slice = NodeSlice::new(node_id, node.row_indices)?;
            let (partition, left_stats, right_stats) = backend.apply_split_owned_with_stats(
                binned_matrix,
                gradients,
                node_slice,
                &split,
            )?;
            if partition.left_row_indices.len() + partition.right_row_indices.len()
                != parent_row_count
            {
                return Err(EngineError::ContractViolation(
                    "split partition does not cover all node rows".to_string(),
                ));
            }
            if partition.left_row_indices.is_empty()
                || partition.right_row_indices.is_empty()
                || partition.left_row_indices.len() < controls.min_rows_per_leaf
                || partition.right_row_indices.len() < controls.min_rows_per_leaf
            {
                if candidate_round_stumps.is_empty() {
                    round_rejection_reason = IterationStopReason::LeafRowsBelowThreshold;
                }
                continue;
            }
            if !quantized_split_keeps_float_gain(
                params,
                &split_options,
                controls,
                &left_stats,
                &right_stats,
            ) {
                if candidate_round_stumps.is_empty() {
                    round_rejection_reason = IterationStopReason::GainBelowThreshold;
                }
                continue;
            }
            if left_stats.hess_sum <= 0.0 || right_stats.hess_sum <= 0.0 {
                return Err(EngineError::ContractViolation(
                    "backend produced non-positive hessian sums".to_string(),
                ));
            }
            let left_grad = leaf_effective_gradient(
                left_stats.grad_sum,
                left_stats.grad_sq_sum,
                left_stats.row_count,
                split_options.l1_alpha,
                split_options.dro_config.as_ref(),
            );
            let right_grad = leaf_effective_gradient(
                right_stats.grad_sum,
                right_stats.grad_sq_sum,
                right_stats.row_count,
                split_options.l1_alpha,
                split_options.dro_config.as_ref(),
            );
            let left_leaf_absolute = (-leaf_scale * left_grad
                / (left_stats.hess_sum + split_options.l2_lambda + LEAF_EPSILON))
                .clamp(-controls.max_abs_leaf_value, controls.max_abs_leaf_value);
            let right_leaf_absolute = (-leaf_scale * right_grad
                / (right_stats.hess_sum + split_options.l2_lambda + LEAF_EPSILON))
                .clamp(-controls.max_abs_leaf_value, controls.max_abs_leaf_value);
            let left_leaf_value = left_leaf_absolute - node.parent_leaf_value;
            let right_leaf_value = right_leaf_absolute - node.parent_leaf_value;
            if left_leaf_value.abs() < controls.min_abs_leaf_value
                && right_leaf_value.abs() < controls.min_abs_leaf_value
            {
                if candidate_round_stumps.is_empty() {
                    round_rejection_reason = IterationStopReason::LeafMagnitudeBelowThreshold;
                }
                continue;
            }
            split.left_stats = left_stats;
            split.right_stats = right_stats;
            survivors.push(SurvivingNodeSplit {
                local_node_id: node.local_node_id,
                histograms: node.histograms,
                split,
                partition,
                left_leaf_value,
                right_leaf_value,
                left_leaf_absolute,
                right_leaf_absolute,
            });
        }

        if survivors.is_empty() {
            break;
        }
        if let Some(max_leaves) = controls.max_leaves {
            let current_leaves = 1 + candidate_round_stumps.len();
            if current_leaves + survivors.len() > max_leaves {
                round_rejection_reason = IterationStopReason::MaxLeavesReached;
                break;
            }
        }

        let build_children = depth + 1 < params.tree_depth_limit();
        let mut next_nodes = Vec::new();
        for mut survivor in survivors {
            apply_partition_leaf_updates(
                candidate_predictions,
                &survivor.partition,
                survivor.left_leaf_value,
                survivor.right_leaf_value,
            )?;
            if build_children {
                let left_local_node_id = left_child_node_id(survivor.local_node_id)?;
                let right_local_node_id = right_child_node_id(survivor.local_node_id)?;
                let left_node_id = encode_tree_node_id(round_index, left_local_node_id)?;
                let right_node_id = encode_tree_node_id(round_index, right_local_node_id)?;
                let PartitionResult {
                    left_row_indices,
                    right_row_indices,
                } = survivor.partition;
                let (left_rows, right_rows, left_hist, right_hist) =
                    if left_row_indices.len() <= right_row_indices.len() {
                        let left_node = NodeSlice::new(left_node_id, left_row_indices)?;
                        let left_hist = backend.build_histograms_with_execution(
                            binned_matrix,
                            gradients,
                            &left_node,
                            feature_tiles,
                            split_options.requires_grad_sq(),
                            HistogramExecution::Parallel,
                        )?;
                        survivor
                            .histograms
                            .subtract_child_in_place(&left_hist, right_node_id)?;
                        (
                            left_node.row_indices,
                            right_row_indices,
                            left_hist,
                            survivor.histograms,
                        )
                    } else {
                        let right_node = NodeSlice::new(right_node_id, right_row_indices)?;
                        let right_hist = backend.build_histograms_with_execution(
                            binned_matrix,
                            gradients,
                            &right_node,
                            feature_tiles,
                            split_options.requires_grad_sq(),
                            HistogramExecution::Parallel,
                        )?;
                        survivor
                            .histograms
                            .subtract_child_in_place(&right_hist, left_node_id)?;
                        (
                            left_row_indices,
                            right_node.row_indices,
                            survivor.histograms,
                            right_hist,
                        )
                    };
                next_nodes.push(SymmetricNode {
                    local_node_id: left_local_node_id,
                    row_indices: left_rows,
                    histograms: left_hist,
                    parent_leaf_value: survivor.left_leaf_absolute,
                });
                next_nodes.push(SymmetricNode {
                    local_node_id: right_local_node_id,
                    row_indices: right_rows,
                    histograms: right_hist,
                    parent_leaf_value: survivor.right_leaf_absolute,
                });
            }
            candidate_round_stumps.push(TrainedStump {
                split: survivor.split,
                left_leaf_value: LeafValue::Scalar(survivor.left_leaf_value),
                right_leaf_value: LeafValue::Scalar(survivor.right_leaf_value),
                tree_weight: 1.0,
                multi_output_leaf_values: None,
            });
        }
        active_nodes = next_nodes;
    }

    if candidate_round_stumps.is_empty() {
        return Ok((Vec::new(), round_rejection_reason));
    }
    Ok((
        candidate_round_stumps,
        IterationStopReason::CompletedRequestedRounds,
    ))
}
