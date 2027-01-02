//! Per-node feature subsampling (`colsample_bynode`). Stateless: the kept set
//! at a node is a pure, deterministic function of `(seed, node_id, feature)`,
//! so it needs no per-node bookkeeping. Composes with interaction constraints
//! at the same per-node histogram filter used by the split search.

use alloygbm_core::HistogramBundle;

use crate::sampling::mixed_hash;
use crate::trainer::InteractionConstraintIndex;

const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

/// Active per-level / per-node colsample configuration. Absent (`None` at call
/// sites) when both `rate >= 1.0` and `bylevel_rate >= 1.0`, in which case no
/// filtering happens.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ColsampleBynode {
    pub rate: f32,
    pub bylevel_rate: f32,
    pub seed: u64,
    pub round_index: u64,
}

/// Deterministic per-level keep decision for one feature. `true` (always kept)
/// when `rate >= 1.0`.
pub(crate) fn colsample_bylevel_keeps_feature(
    seed: u64,
    round_index: u64,
    depth: usize,
    feature: u32,
    rate: f32,
) -> bool {
    if rate >= 1.0 {
        return true;
    }
    let level_key = round_index
        .wrapping_mul(0xBF58_476D_1CE4_E5B9)
        .wrapping_add((depth as u64).wrapping_mul(0x94D0_49BB_1331_11EB))
        ^ 0x243F_6A88_85A3_08D3;
    let hashed =
        mixed_hash(seed ^ level_key.wrapping_mul(GOLDEN) ^ (feature as u64).wrapping_add(1));
    let unit = (hashed >> 11) as f64 / ((1u64 << 53) as f64);
    unit < rate as f64
}

/// Deterministic per-node keep decision for one feature. `true` (always kept)
/// when `rate >= 1.0`.
pub(crate) fn colsample_bynode_keeps_feature(
    seed: u64,
    node_id: u64,
    feature: u32,
    rate: f32,
) -> bool {
    if rate >= 1.0 {
        return true;
    }
    let hashed = mixed_hash(seed ^ node_id.wrapping_mul(GOLDEN) ^ (feature as u64).wrapping_add(1));
    // Uniform in [0, 1): take the top 53 bits as an f64 mantissa.
    let unit = (hashed >> 11) as f64 / ((1u64 << 53) as f64);
    unit < rate as f64
}

/// Compute the per-node allowed-feature mask (indexed by global feature index),
/// composing interaction constraints, per-level sampling, and per-node sampling.
/// If the node draw is empty, keep the level's sampled features. If the level
/// draw itself is empty, use the tree's features. Interaction constraints still apply.
pub(crate) fn allowed_features_for_node(
    histograms: &HistogramBundle,
    total_feature_count: usize,
    constraint_index: Option<&InteractionConstraintIndex>,
    active_groups: Option<u64>,
    colsample: Option<ColsampleBynode>,
    node_id: u64,
    depth: usize,
) -> Option<Vec<bool>> {
    let interaction_active = matches!((constraint_index, active_groups), (Some(_), Some(_)));
    let colsample_active = colsample.is_some();
    if !interaction_active && !colsample_active {
        return None;
    }
    let interaction_allows = |feature: u32| match (constraint_index, active_groups) {
        (Some(index), Some(groups)) => index.feature_allowed(groups, feature),
        _ => true,
    };
    let level_keeps = |feature| {
        colsample.is_none_or(|cs| {
            colsample_bylevel_keeps_feature(
                cs.seed,
                cs.round_index,
                depth,
                feature,
                cs.bylevel_rate,
            )
        })
    };
    let node_keeps = |feature| {
        colsample
            .is_none_or(|cs| colsample_bynode_keeps_feature(cs.seed, node_id, feature, cs.rate))
    };

    let mut mask = vec![false; total_feature_count];
    let mut kept = 0_usize;
    for fh in histograms.features() {
        let f = fh.feature_index();
        let fi = f as usize;
        if fi < mask.len() && interaction_allows(f) && level_keeps(f) && node_keeps(f) {
            mask[fi] = true;
            kept += 1;
        }
    }
    if kept > 0 {
        return Some(mask);
    }
    // Relax only node sampling when the current depth selected features.
    let level_active = colsample.is_some_and(|cs| cs.bylevel_rate < 1.0)
        && histograms
            .features()
            .any(|fh| level_keeps(fh.feature_index()));
    if interaction_active || level_active {
        for fh in histograms.features() {
            let f = fh.feature_index();
            let fi = f as usize;
            if fi < mask.len() && interaction_allows(f) && (!level_active || level_keeps(f)) {
                mask[fi] = true;
            }
        }
        return Some(mask);
    }
    // Colsample-only and it emptied everything: keep all features for this node.
    None
}
