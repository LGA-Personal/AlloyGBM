//! CPU implementation of Era Splitting & Directional Era Splitting
//! (DeLise, arXiv:2309.14496).
//!
//! Per-feature scanning runs sequentially inside `best_split_era` so that
//! node-level parallelism in `build_tree_level_wise` never spawns nested Rayon
//! work, and accumulation order is strictly deterministic across `n_jobs`.

use alloygbm_core::{BinColumn, EraSplitMode, HistogramBundle, NodeStats, SplitCandidate};
use alloygbm_engine::{
    CategoricalFeatureInfo, EngineError, EngineResult, EraSplitContext, SplitNoise,
    SplitSelectionOptions,
};

const EPS: f64 = 1e-12;
const FISHER_EPS: f64 = 1e-6;

#[inline]
fn soft_threshold(g: f64, l1: f64) -> f64 {
    if l1 <= 0.0 {
        g
    } else if g > l1 {
        g - l1
    } else if g < -l1 {
        g + l1
    } else {
        0.0
    }
}

#[inline]
fn leaf_output(g: f64, h: f64, l1: f64, l2: f64) -> f64 {
    let denom = h + l2;
    if denom > EPS {
        -soft_threshold(g, l1) / denom
    } else {
        0.0
    }
}

#[inline]
fn leaf_gain(g: f64, h: f64, l1: f64, l2: f64) -> f64 {
    let denom = h + l2;
    if denom > EPS {
        let sg = soft_threshold(g, l1);
        sg * sg / denom
    } else {
        0.0
    }
}

struct BestEraCandidate {
    primary: f64,
    secondary: f64,
    pooled_gain: f64,
    feature_index: u32,
    rank_key: u32,
    default_left: bool,
    candidate: SplitCandidate,
}

#[inline]
fn is_better_era_candidate(
    primary: f64,
    secondary: f64,
    pooled_gain: f64,
    feature_index: u32,
    rank_key: u32,
    default_left: bool,
    current: Option<&BestEraCandidate>,
) -> bool {
    let Some(best) = current else {
        return true;
    };
    if primary != best.primary {
        return primary > best.primary;
    }
    if secondary != best.secondary {
        return secondary > best.secondary;
    }
    if pooled_gain != best.pooled_gain {
        return pooled_gain > best.pooled_gain;
    }
    if feature_index != best.feature_index {
        return feature_index < best.feature_index;
    }
    if rank_key != best.rank_key {
        return rank_key < best.rank_key;
    }
    default_left && !best.default_left
}

struct EraScratch {
    era_g: Vec<f64>,
    era_h: Vec<f64>,
    era_c: Vec<u32>,
    pool_bin_g: Vec<f64>,
    pool_bin_h: Vec<f64>,
    pool_bin_c: Vec<u32>,
    left_g: Vec<f64>,
    left_h: Vec<f64>,
    left_c: Vec<u32>,
    active_gn: Vec<f64>,
    boltzmann_u: Vec<f64>,
}

impl EraScratch {
    fn new(num_buckets: usize) -> Self {
        Self {
            era_g: Vec::new(),
            era_h: Vec::new(),
            era_c: Vec::new(),
            pool_bin_g: Vec::new(),
            pool_bin_h: Vec::new(),
            pool_bin_c: Vec::new(),
            left_g: vec![0.0; num_buckets],
            left_h: vec![0.0; num_buckets],
            left_c: vec![0; num_buckets],
            active_gn: Vec::with_capacity(num_buckets),
            boltzmann_u: Vec::with_capacity(num_buckets),
        }
    }

    fn reset_feature(&mut self, hist_len: usize, num_buckets: usize) {
        let total = hist_len * num_buckets;
        self.era_g.clear();
        self.era_g.resize(total, 0.0);
        self.era_h.clear();
        self.era_h.resize(total, 0.0);
        self.era_c.clear();
        self.era_c.resize(total, 0);
        self.pool_bin_g.clear();
        self.pool_bin_g.resize(hist_len, 0.0);
        self.pool_bin_h.clear();
        self.pool_bin_h.resize(hist_len, 0.0);
        self.pool_bin_c.clear();
        self.pool_bin_c.resize(hist_len, 0);
        self.left_g.fill(0.0);
        self.left_h.fill(0.0);
        self.left_c.fill(0);
    }

    #[inline]
    fn add_sample(&mut self, slot: usize, bucket: usize, num_buckets: usize, grad: f64, hess: f64) {
        let idx = slot * num_buckets + bucket;
        self.era_g[idx] += grad;
        self.era_h[idx] += hess;
        self.era_c[idx] += 1;
        self.pool_bin_g[slot] += grad;
        self.pool_bin_h[slot] += hess;
        self.pool_bin_c[slot] += 1;
    }
}

struct EraNodeTotals<'a> {
    tot_g: &'a [f64],
    tot_h: &'a [f64],
    tot_c: &'a [u32],
    era_parent_gain: &'a [f64],
    node_g: f64,
    node_h: f64,
    node_c: u32,
    node_parent_gain: f64,
    num_buckets: usize,
    req_min_eras: usize,
}

#[allow(clippy::too_many_arguments)]
fn score_split_candidate(
    default_left: bool,
    miss_slot: usize,
    pool_nm_left_g: f64,
    pool_nm_left_h: f64,
    pool_nm_left_c: u32,
    totals: &EraNodeTotals<'_>,
    scratch: &mut EraScratch,
    options: &SplitSelectionOptions,
    era_context: &EraSplitContext<'_>,
    mono: i8,
) -> Option<(f64, f64, f64, NodeStats, NodeStats)> {
    let l1 = f64::from(options.l1_alpha);
    let l2 = f64::from(options.l2_lambda);
    let num_buckets = totals.num_buckets;
    let miss_base = miss_slot * num_buckets;
    let pool_miss_g = scratch.pool_bin_g[miss_slot];
    let pool_miss_h = scratch.pool_bin_h[miss_slot];
    let pool_miss_c = scratch.pool_bin_c[miss_slot];

    let (pool_lg, pool_lh, pool_lc) = if default_left {
        (
            pool_nm_left_g + pool_miss_g,
            pool_nm_left_h + pool_miss_h,
            pool_nm_left_c + pool_miss_c,
        )
    } else {
        (pool_nm_left_g, pool_nm_left_h, pool_nm_left_c)
    };
    let pool_rg = totals.node_g - pool_lg;
    let pool_rh = totals.node_h - pool_lh;
    let pool_rc = totals.node_c.saturating_sub(pool_lc);

    let min_rows = options.min_rows_per_leaf as u32;
    let min_child_hess = f64::from(options.min_child_hessian);
    if pool_lc < min_rows
        || pool_rc < min_rows
        || pool_lh <= 0.0
        || pool_rh <= 0.0
        || pool_lh <= min_child_hess
        || pool_rh <= min_child_hess
    {
        return None;
    }

    let pool_gain = leaf_gain(pool_lg, pool_lh, l1, l2) + leaf_gain(pool_rg, pool_rh, l1, l2)
        - totals.node_parent_gain;
    if !pool_gain.is_finite()
        || pool_gain <= 0.0
        || pool_gain <= f64::from(era_context.min_split_gain)
    {
        return None;
    }

    let lout = leaf_output(pool_lg, pool_lh, l1, l2);
    let rout = leaf_output(pool_rg, pool_rh, l1, l2);
    if options.min_leaf_magnitude > 0.0 {
        let min_mag = f64::from(options.min_leaf_magnitude);
        if lout.abs() < min_mag && rout.abs() < min_mag {
            return None;
        }
    }
    if (mono > 0 && lout > rout) || (mono < 0 && lout < rout) {
        return None;
    }

    let mut act_cnt = 0_usize;
    let mut sum_gnorm = 0.0_f64;
    let mut sum_dir = 0.0_f64;
    scratch.active_gn.clear();

    for e in 0..num_buckets {
        let (elg, elh, elc) = if default_left {
            (
                scratch.left_g[e] + scratch.era_g[miss_base + e],
                scratch.left_h[e] + scratch.era_h[miss_base + e],
                scratch.left_c[e] + scratch.era_c[miss_base + e],
            )
        } else {
            (scratch.left_g[e], scratch.left_h[e], scratch.left_c[e])
        };
        let erg = totals.tot_g[e] - elg;
        let erh = totals.tot_h[e] - elh;
        let erc = totals.tot_c[e].saturating_sub(elc);
        if elc > 0 && erc > 0 && elh > EPS && erh > EPS {
            let elout = leaf_output(elg, elh, l1, l2);
            let erout = leaf_output(erg, erh, l1, l2);
            let egain = (leaf_gain(elg, elh, l1, l2) + leaf_gain(erg, erh, l1, l2)
                - totals.era_parent_gain[e])
                .max(0.0);
            let gn = egain / totals.tot_h[e].max(EPS);
            scratch.active_gn.push(gn);
            sum_gnorm += gn;
            if elout > erout + EPS {
                sum_dir += 1.0;
            } else if elout < erout - EPS {
                sum_dir -= 1.0;
            }
            act_cnt += 1;
        }
    }

    if act_cnt < totals.req_min_eras {
        return None;
    }

    let mean_gnorm = sum_gnorm / act_cnt as f64;
    let mean_era_gain = mean_gnorm * totals.node_h;
    let (primary, secondary) = match era_context.config.mode {
        EraSplitMode::None => return None,
        EraSplitMode::Mean => (mean_era_gain, pool_gain),
        EraSplitMode::Boltzmann => {
            let primary = if mean_gnorm > 0.0 {
                let beta = f64::from(era_context.config.boltzmann_beta);
                scratch.boltzmann_u.clear();
                let mut max_u = f64::NEG_INFINITY;
                for &gn in &scratch.active_gn {
                    let u = beta * (gn / mean_gnorm);
                    if u > max_u {
                        max_u = u;
                    }
                    scratch.boltzmann_u.push(u);
                }
                let mut sum_w = 0.0_f64;
                let mut sum_wg = 0.0_f64;
                for (&gn, &u) in scratch.active_gn.iter().zip(&scratch.boltzmann_u) {
                    let w = (u - max_u).exp();
                    sum_w += w;
                    sum_wg += w * gn;
                }
                if sum_w > 0.0 {
                    (sum_wg / sum_w) * totals.node_h
                } else {
                    0.0
                }
            } else {
                0.0
            };
            (primary, pool_gain)
        }
        EraSplitMode::Directional | EraSplitMode::DirectionalGain => {
            let pool_dir = if lout > rout + EPS {
                1.0
            } else if lout < rout - EPS {
                -1.0
            } else {
                0.0
            };
            if pool_dir == 0.0 || pool_dir * sum_dir <= 0.0 {
                return None;
            }
            let agreement = sum_dir.abs() / act_cnt as f64;
            if era_context.config.mode == EraSplitMode::Directional {
                (agreement, mean_era_gain)
            } else {
                let power = f64::from(era_context.config.directional_power);
                (mean_era_gain * agreement.powf(power), agreement)
            }
        }
    };

    if !primary.is_finite() || !secondary.is_finite() {
        return None;
    }

    let left_stats = NodeStats {
        grad_sum: pool_lg as f32,
        hess_sum: pool_lh as f32,
        grad_sq_sum: 0.0,
        row_count: pool_lc,
    };
    let right_stats = NodeStats {
        grad_sum: pool_rg as f32,
        hess_sum: pool_rh as f32,
        grad_sq_sum: 0.0,
        row_count: pool_rc,
    };
    Some((primary, secondary, pool_gain, left_stats, right_stats))
}

fn fill_era_feature_histogram(
    feature_index: usize,
    data_bins: usize,
    missing_bin: usize,
    missing_slot: usize,
    era_context: &EraSplitContext<'_>,
    scratch: &mut EraScratch,
) -> EngineResult<()> {
    let num_buckets = era_context.num_buckets;
    let map_bin = |raw_bin: u16| -> EngineResult<usize> {
        let bin = usize::from(raw_bin);
        if bin == missing_bin {
            Ok(missing_slot)
        } else if bin < data_bins {
            Ok(bin)
        } else {
            Err(EngineError::ContractViolation(format!(
                "era split encountered bin {bin} >= data_bins {data_bins} (missing_bin={missing_bin}) on feature {feature_index}"
            )))
        }
    };
    let bm = era_context.binned_matrix;
    match bm.col_bins(feature_index) {
        Some(BinColumn::U8(col)) => {
            for &row_u32 in era_context.row_indices {
                let row = row_u32 as usize;
                let slot = map_bin(u16::from(col[row]))?;
                let bucket = era_context.era_buckets[row] as usize;
                let gp = era_context.gradients[row];
                scratch.add_sample(
                    slot,
                    bucket,
                    num_buckets,
                    f64::from(gp.grad),
                    f64::from(gp.hess),
                );
            }
        }
        Some(BinColumn::U16(col)) => {
            for &row_u32 in era_context.row_indices {
                let row = row_u32 as usize;
                let slot = map_bin(col[row])?;
                let bucket = era_context.era_buckets[row] as usize;
                let gp = era_context.gradients[row];
                scratch.add_sample(
                    slot,
                    bucket,
                    num_buckets,
                    f64::from(gp.grad),
                    f64::from(gp.hess),
                );
            }
        }
        None => {
            for &row_u32 in era_context.row_indices {
                let row = row_u32 as usize;
                let slot = map_bin(bm.bin_at(row, feature_index))?;
                let bucket = era_context.era_buckets[row] as usize;
                let gp = era_context.gradients[row];
                scratch.add_sample(
                    slot,
                    bucket,
                    num_buckets,
                    f64::from(gp.grad),
                    f64::from(gp.hess),
                );
            }
        }
    }
    Ok(())
}

fn build_cat_bitset(
    num_categories: usize,
    categories: &[(u16, f64, f64, u32)],
    prefix_end: usize,
) -> Vec<u8> {
    let mut bitset = vec![0_u8; num_categories.div_ceil(8)];
    for &(bin_id, _, _, _) in &categories[..=prefix_end] {
        let byte_idx = (bin_id / 8) as usize;
        let bit_idx = (bin_id % 8) as usize;
        if byte_idx < bitset.len() {
            bitset[byte_idx] |= 1 << bit_idx;
        }
    }
    bitset
}

pub(crate) fn best_split_era_cpu(
    histograms: &HistogramBundle,
    options: SplitSelectionOptions,
    feature_weights: &[f32],
    categorical_features: &[CategoricalFeatureInfo],
    era_context: &EraSplitContext<'_>,
    noise: Option<SplitNoise>,
    allowed_features: Option<&[bool]>,
) -> EngineResult<Option<SplitCandidate>> {
    let num_buckets = era_context.num_buckets;
    if num_buckets == 0 || era_context.row_indices.is_empty() {
        return Ok(None);
    }
    if era_context.config.mode == EraSplitMode::None {
        return Err(EngineError::InvalidConfig(
            "best_split_era called with EraSplitMode::None".to_string(),
        ));
    }

    let bm = era_context.binned_matrix;
    if era_context.era_buckets.len() < bm.row_count {
        return Err(EngineError::ContractViolation(format!(
            "era_buckets length {} is smaller than row_count {}",
            era_context.era_buckets.len(),
            bm.row_count
        )));
    }
    if era_context.gradients.len() < bm.row_count {
        return Err(EngineError::ContractViolation(format!(
            "gradients length {} is smaller than row_count {}",
            era_context.gradients.len(),
            bm.row_count
        )));
    }

    let l1 = f64::from(options.l1_alpha);
    let l2 = f64::from(options.l2_lambda);
    let mut tot_g = vec![0.0_f64; num_buckets];
    let mut tot_h = vec![0.0_f64; num_buckets];
    let mut tot_c = vec![0_u32; num_buckets];

    for &row_u32 in era_context.row_indices {
        let row = row_u32 as usize;
        if row >= bm.row_count {
            return Err(EngineError::ContractViolation(format!(
                "node row index {row} out of bounds for row_count {}",
                bm.row_count
            )));
        }
        let bucket = era_context.era_buckets[row] as usize;
        if bucket >= num_buckets {
            return Err(EngineError::ContractViolation(format!(
                "era bucket {bucket} out of bounds for num_buckets {num_buckets}"
            )));
        }
        let gp = era_context.gradients[row];
        tot_g[bucket] += f64::from(gp.grad);
        tot_h[bucket] += f64::from(gp.hess);
        tot_c[bucket] += 1;
    }

    let mut era_parent_gain = Vec::with_capacity(num_buckets);
    let mut node_g = 0.0_f64;
    let mut node_h = 0.0_f64;
    let mut node_c = 0_u32;
    for e in 0..num_buckets {
        era_parent_gain.push(leaf_gain(tot_g[e], tot_h[e], l1, l2));
        node_g += tot_g[e];
        node_h += tot_h[e];
        node_c += tot_c[e];
    }

    if node_h <= f64::from(options.min_child_hessian)
        || (node_c as usize) < options.min_rows_per_leaf.saturating_mul(2)
    {
        return Ok(None);
    }

    let node_parent_gain = leaf_gain(node_g, node_h, l1, l2);
    let req_min_eras = era_context.config.min_active_eras.min(num_buckets).max(1);
    let totals = EraNodeTotals {
        tot_g: &tot_g,
        tot_h: &tot_h,
        tot_c: &tot_c,
        era_parent_gain: &era_parent_gain,
        node_g,
        node_h,
        node_c,
        node_parent_gain,
        num_buckets,
        req_min_eras,
    };

    let missing_bin = bm.missing_bin() as usize;
    let compact_layout = bm.compact_histogram_layout();

    // Helper closure: count non-empty bins (data + missing) and resolve pooled slot layout.
    let resolve_feature_layout = |feature_index: usize,
                                  fh: alloygbm_core::HistogramFeatureView<'_>,
                                  cat_info: Option<&CategoricalFeatureInfo>|
     -> (usize, usize, usize) {
        let mut data_bins = if bm.feature_bundle_map().is_some() {
            missing_bin
        } else if let Some(layout) = compact_layout {
            usize::from(layout.data_bins[feature_index])
        } else {
            (usize::from(bm.max_bin) + 1).min(missing_bin)
        };
        if let Some(info) = cat_info {
            data_bins = data_bins.max(info.num_categories.min(missing_bin));
        }
        let miss_slot = data_bins;
        let pool_miss_slot = fh.missing_index(missing_bin);
        (data_bins, miss_slot, pool_miss_slot)
    };

    // Fast pooled gain estimate using only the already-built HistogramBundle.
    let pooled_feature_best_gain = |feature_index: usize,
                                    fh: alloygbm_core::HistogramFeatureView<'_>,
                                    cat_info: Option<&CategoricalFeatureInfo>,
                                    score_scale: f64|
     -> Option<f64> {
        let grad_sums = fh.grad_sums();
        let hess_sums = fh.hess_sums();
        let counts = fh.counts();
        let (data_bins, _miss_slot, pool_miss_slot) =
            resolve_feature_layout(feature_index, fh, cat_info);
        let pool_miss_g = f64::from(grad_sums.get(pool_miss_slot).copied().unwrap_or(0.0));
        let pool_miss_h = f64::from(hess_sums.get(pool_miss_slot).copied().unwrap_or(0.0));
        let pool_miss_c = counts.get(pool_miss_slot).copied().unwrap_or(0);
        let pool_nm_total_c = node_c.saturating_sub(pool_miss_c);
        let directions: &[bool] = if pool_miss_c > 0 {
            &[true, false]
        } else {
            &[true]
        };
        let min_rows = options.min_rows_per_leaf as u32;
        let min_child_hess = f64::from(options.min_child_hessian);
        let min_gain = f64::from(era_context.min_split_gain);

        let eval_gain = |default_left: bool, nm_lg: f64, nm_lh: f64, nm_lc: u32, mono: i8| {
            let (lg, lh, lc) = if default_left {
                (
                    nm_lg + pool_miss_g,
                    nm_lh + pool_miss_h,
                    nm_lc + pool_miss_c,
                )
            } else {
                (nm_lg, nm_lh, nm_lc)
            };
            let rg = node_g - lg;
            let rh = node_h - lh;
            let rc = node_c.saturating_sub(lc);
            if lc < min_rows
                || rc < min_rows
                || lh <= 0.0
                || rh <= 0.0
                || lh <= min_child_hess
                || rh <= min_child_hess
            {
                return None;
            }
            let gain = leaf_gain(lg, lh, l1, l2) + leaf_gain(rg, rh, l1, l2) - node_parent_gain;
            if !gain.is_finite() || gain <= 0.0 || gain <= min_gain {
                return None;
            }
            let lout = leaf_output(lg, lh, l1, l2);
            let rout = leaf_output(rg, rh, l1, l2);
            if options.min_leaf_magnitude > 0.0 {
                let min_mag = f64::from(options.min_leaf_magnitude);
                if lout.abs() < min_mag && rout.abs() < min_mag {
                    return None;
                }
            }
            if (mono > 0 && lout > rout) || (mono < 0 && lout < rout) {
                return None;
            }
            let scaled = gain * score_scale;
            scaled.is_finite().then_some(scaled)
        };

        let mut best_gain: Option<f64> = None;
        if let Some(info) = cat_info {
            if info.num_categories < 2 {
                return None;
            }
            let cat_limit = info.num_categories.min(data_bins).min(pool_miss_slot);
            let mut categories = Vec::new();
            for bin_id in 0..cat_limit {
                let c = counts[bin_id];
                if c > 0 {
                    categories.push((
                        bin_id as u16,
                        f64::from(grad_sums[bin_id]),
                        f64::from(hess_sums[bin_id]),
                        c,
                    ));
                }
            }
            if categories.len() < 2 {
                return None;
            }
            categories.sort_by(|a, b| {
                let sa = a.1 / (a.2 + l2 + FISHER_EPS);
                let sb = b.1 / (b.2 + l2 + FISHER_EPS);
                sa.total_cmp(&sb).then_with(|| a.0.cmp(&b.0))
            });
            let (mut nm_lg, mut nm_lh, mut nm_lc) = (0.0_f64, 0.0_f64, 0_u32);
            for &(_, g, h, c) in &categories[..categories.len() - 1] {
                nm_lg += g;
                nm_lh += h;
                nm_lc += c;
                for &default_left in directions {
                    if let Some(g) = eval_gain(default_left, nm_lg, nm_lh, nm_lc, 0) {
                        best_gain = Some(best_gain.map_or(g, |cur| cur.max(g)));
                    }
                }
            }
        } else {
            let mono = era_context
                .monotone_constraints
                .get(feature_index)
                .copied()
                .unwrap_or(0);
            let scan_limit = data_bins.min(pool_miss_slot);
            let (mut nm_lg, mut nm_lh, mut nm_lc) = (0.0_f64, 0.0_f64, 0_u32);
            for threshold_bin in 0..scan_limit {
                let bin_c = counts[threshold_bin];
                if bin_c == 0 {
                    continue;
                }
                nm_lg += f64::from(grad_sums[threshold_bin]);
                nm_lh += f64::from(hess_sums[threshold_bin]);
                nm_lc += bin_c;
                if threshold_bin + 1 >= data_bins && nm_lc == pool_nm_total_c {
                    continue;
                }
                for &default_left in directions {
                    if let Some(g) = eval_gain(default_left, nm_lg, nm_lh, nm_lc, mono) {
                        best_gain = Some(best_gain.map_or(g, |cur| cur.max(g)));
                    }
                }
            }
        }
        best_gain
    };

    // Collect candidate features (filtering zero-weight and <2 non-empty bins).
    struct CandidateFeature<'a> {
        fh: alloygbm_core::HistogramFeatureView<'a>,
        feature_index: usize,
        score_scale: f64,
        cat_info: Option<&'a CategoricalFeatureInfo>,
        data_bins: usize,
        miss_slot: usize,
    }

    let mut candidates = Vec::new();
    for fh in histograms.features() {
        let feature_index = fh.feature_index() as usize;
        if let Some(mask) = allowed_features
            && !mask.get(feature_index).copied().unwrap_or(false)
        {
            continue;
        }
        let fw = match feature_weights.get(feature_index).copied() {
            Some(weight) if weight <= 0.0 => continue,
            Some(weight) => f64::from(weight),
            None => 1.0,
        };
        let noise_mult = noise.map_or(1.0, |n| {
            f64::from(n.gain_multiplier(histograms.node_id, feature_index as u32))
        });
        let score_scale = fw * noise_mult;
        let cat_info = categorical_features
            .iter()
            .find(|info| info.feature_index == feature_index);
        let (data_bins, miss_slot, _) = resolve_feature_layout(feature_index, fh, cat_info);
        let counts = fh.counts();
        let non_empty_bins = counts.iter().filter(|&&c| c > 0).count();
        if non_empty_bins < 2 {
            continue;
        }
        candidates.push(CandidateFeature {
            fh,
            feature_index,
            score_scale,
            cat_info,
            data_bins,
            miss_slot,
        });
    }

    if let Some(top_q) = era_context.config.screen_top_q
        && candidates.len() > top_q
    {
        let mut ranked: Vec<(f64, usize)> = candidates
            .iter()
            .enumerate()
            .filter_map(|(pos, cand)| {
                let gain = pooled_feature_best_gain(
                    cand.feature_index,
                    cand.fh,
                    cand.cat_info,
                    cand.score_scale,
                )?;
                Some((gain, pos))
            })
            .collect();
        ranked.sort_by(|a, b| {
            b.0.total_cmp(&a.0).then_with(|| {
                candidates[a.1]
                    .feature_index
                    .cmp(&candidates[b.1].feature_index)
            })
        });
        ranked.truncate(top_q);
        let mut keep = vec![false; candidates.len()];
        for &(_, pos) in &ranked {
            keep[pos] = true;
        }
        let mut idx = 0usize;
        candidates.retain(|_| {
            let k = keep[idx];
            idx += 1;
            k
        });
    }

    let mut scratch = EraScratch::new(num_buckets);
    let mut best: Option<BestEraCandidate> = None;

    for cand in candidates {
        let CandidateFeature {
            feature_index,
            score_scale,
            cat_info,
            data_bins,
            miss_slot,
            ..
        } = cand;
        let hist_len = data_bins + 1;

        scratch.reset_feature(hist_len, num_buckets);
        fill_era_feature_histogram(
            feature_index,
            data_bins,
            missing_bin,
            miss_slot,
            era_context,
            &mut scratch,
        )?;

        let pool_miss_c = scratch.pool_bin_c[miss_slot];
        let pool_nm_total_c = node_c.saturating_sub(pool_miss_c);
        let directions: &[bool] = if pool_miss_c > 0 {
            &[true, false]
        } else {
            &[true]
        };

        if let Some(info) = cat_info {
            if info.num_categories < 2 {
                continue;
            }
            let cat_limit = info.num_categories.min(data_bins);
            let mut categories: Vec<(u16, f64, f64, u32)> = Vec::new();
            for bin_id in 0..cat_limit {
                let c = scratch.pool_bin_c[bin_id];
                if c > 0 {
                    categories.push((
                        bin_id as u16,
                        scratch.pool_bin_g[bin_id],
                        scratch.pool_bin_h[bin_id],
                        c,
                    ));
                }
            }
            if categories.len() < 2 {
                continue;
            }
            categories.sort_by(|a, b| {
                let sa = a.1 / (a.2 + l2 + FISHER_EPS);
                let sb = b.1 / (b.2 + l2 + FISHER_EPS);
                sa.total_cmp(&sb).then_with(|| a.0.cmp(&b.0))
            });

            let mut pool_nm_left_g = 0.0_f64;
            let mut pool_nm_left_h = 0.0_f64;
            let mut pool_nm_left_c = 0_u32;

            for k in 0..categories.len() - 1 {
                let (bin_id, g, h, c) = categories[k];
                let base = usize::from(bin_id) * num_buckets;
                for e in 0..num_buckets {
                    scratch.left_g[e] += scratch.era_g[base + e];
                    scratch.left_h[e] += scratch.era_h[base + e];
                    scratch.left_c[e] += scratch.era_c[base + e];
                }
                pool_nm_left_g += g;
                pool_nm_left_h += h;
                pool_nm_left_c += c;

                for &default_left in directions {
                    let Some((raw_primary, secondary, pool_gain, left_stats, right_stats)) =
                        score_split_candidate(
                            default_left,
                            miss_slot,
                            pool_nm_left_g,
                            pool_nm_left_h,
                            pool_nm_left_c,
                            &totals,
                            &mut scratch,
                            &options,
                            era_context,
                            0,
                        )
                    else {
                        continue;
                    };
                    let primary = raw_primary * score_scale;
                    if !primary.is_finite() {
                        continue;
                    }
                    if is_better_era_candidate(
                        primary,
                        secondary,
                        pool_gain,
                        feature_index as u32,
                        k as u32,
                        default_left,
                        best.as_ref(),
                    ) {
                        let bitset = build_cat_bitset(info.num_categories, &categories, k);
                        best = Some(BestEraCandidate {
                            primary,
                            secondary,
                            pooled_gain: pool_gain,
                            feature_index: feature_index as u32,
                            rank_key: k as u32,
                            default_left,
                            candidate: SplitCandidate {
                                node_id: histograms.node_id,
                                feature_index: feature_index as u32,
                                threshold_bin: 0,
                                gain: pool_gain as f32,
                                default_left,
                                is_categorical: true,
                                categorical_bitset: Some(bitset),
                                left_stats,
                                right_stats,
                            },
                        });
                    }
                }
            }
        } else {
            let mono = era_context
                .monotone_constraints
                .get(feature_index)
                .copied()
                .unwrap_or(0);
            let mut pool_nm_left_g = 0.0_f64;
            let mut pool_nm_left_h = 0.0_f64;
            let mut pool_nm_left_c = 0_u32;
            let scan_limit = data_bins;

            for threshold_bin in 0..scan_limit {
                let bin_c = scratch.pool_bin_c[threshold_bin];
                if bin_c == 0 {
                    continue;
                }
                let base = threshold_bin * num_buckets;
                for e in 0..num_buckets {
                    scratch.left_g[e] += scratch.era_g[base + e];
                    scratch.left_h[e] += scratch.era_h[base + e];
                    scratch.left_c[e] += scratch.era_c[base + e];
                }
                pool_nm_left_g += scratch.pool_bin_g[threshold_bin];
                pool_nm_left_h += scratch.pool_bin_h[threshold_bin];
                pool_nm_left_c += bin_c;
                if threshold_bin + 1 >= data_bins && pool_nm_left_c == pool_nm_total_c {
                    continue;
                }

                for &default_left in directions {
                    let Some((raw_primary, secondary, pool_gain, left_stats, right_stats)) =
                        score_split_candidate(
                            default_left,
                            miss_slot,
                            pool_nm_left_g,
                            pool_nm_left_h,
                            pool_nm_left_c,
                            &totals,
                            &mut scratch,
                            &options,
                            era_context,
                            mono,
                        )
                    else {
                        continue;
                    };
                    let primary = raw_primary * score_scale;
                    if !primary.is_finite() {
                        continue;
                    }
                    if is_better_era_candidate(
                        primary,
                        secondary,
                        pool_gain,
                        feature_index as u32,
                        threshold_bin as u32,
                        default_left,
                        best.as_ref(),
                    ) {
                        best = Some(BestEraCandidate {
                            primary,
                            secondary,
                            pooled_gain: pool_gain,
                            feature_index: feature_index as u32,
                            rank_key: threshold_bin as u32,
                            default_left,
                            candidate: SplitCandidate {
                                node_id: histograms.node_id,
                                feature_index: feature_index as u32,
                                threshold_bin: threshold_bin as u16,
                                gain: pool_gain as f32,
                                default_left,
                                is_categorical: false,
                                categorical_bitset: None,
                                left_stats,
                                right_stats,
                            },
                        });
                    }
                }
            }
        }
    }

    Ok(best.map(|entry| entry.candidate))
}
