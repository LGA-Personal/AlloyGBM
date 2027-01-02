//! K-output shared histogram used by joint multi-label and multiclass DART/GOSS.

#[derive(Debug, Clone, Copy)]
pub enum HistComponent {
    Grad = 0,
    Hess = 1,
}

#[derive(Debug, Clone)]
pub struct MultiOutputHistogram {
    pub n_features: usize,
    pub n_bins: usize,
    pub n_outputs: usize,
    /// Flat storage. Layout: feature-major → bin-major → output-major →
    /// (grad, hess) interleaved. Index helper: `idx(f, b, k, comp)`.
    data: Vec<f32>,
}

impl MultiOutputHistogram {
    pub fn new(n_features: usize, n_bins: usize, n_outputs: usize) -> Self {
        let n = n_features * n_bins * n_outputs * 2;
        Self {
            n_features,
            n_bins,
            n_outputs,
            data: vec![0.0_f32; n],
        }
    }

    #[inline]
    pub fn idx(&self, feature: usize, bin: usize, output: usize, comp: HistComponent) -> usize {
        debug_assert!(feature < self.n_features);
        debug_assert!(bin < self.n_bins);
        debug_assert!(output < self.n_outputs);
        ((feature * self.n_bins + bin) * self.n_outputs + output) * 2 + comp as usize
    }

    pub fn len_flat(&self) -> usize {
        self.data.len()
    }

    pub fn data(&self) -> &[f32] {
        &self.data
    }

    pub fn data_mut(&mut self) -> &mut [f32] {
        &mut self.data
    }

    pub fn clear(&mut self) {
        self.data.fill(0.0);
    }
}

/// Build a multi-output histogram for a single feature column in one sweep.
///
/// `grads` and `hess` are row-major with output as the inner axis:
/// `grads[row * n_outputs + k]` is the gradient for row `row`, output `k`.
/// Length must equal `bins.len() * n_outputs`.
pub fn build_multi_output_histogram_inplace(
    histogram: &mut MultiOutputHistogram,
    feature: usize,
    bins: &[u8],
    grads: &[f32],
    hess: &[f32],
    n_outputs: usize,
) {
    debug_assert_eq!(n_outputs, histogram.n_outputs);
    debug_assert_eq!(grads.len(), bins.len() * n_outputs);
    debug_assert_eq!(hess.len(), bins.len() * n_outputs);

    let n_bins = histogram.n_bins;
    let stride = histogram.n_outputs * 2;
    // Slab for this feature; outputs are the inner-most dimension.
    let feature_offset = feature * n_bins * stride;

    for (row, &bin) in bins.iter().enumerate() {
        let bin = bin as usize;
        debug_assert!(bin < n_bins);
        let bin_offset = feature_offset + bin * stride;
        for k in 0..n_outputs {
            let g = grads[row * n_outputs + k];
            let h = hess[row * n_outputs + k];
            let pair_offset = bin_offset + k * 2;
            histogram.data[pair_offset] += g;
            histogram.data[pair_offset + 1] += h;
        }
    }
}

/// Compute the right-child histogram as `parent - left`, element-wise across
/// all (feature, bin, output, component) slots. Used to skip a full sweep when
/// only the smaller child has been built.
pub fn subtract_multi_output_histogram(
    parent: &MultiOutputHistogram,
    left: &MultiOutputHistogram,
) -> MultiOutputHistogram {
    debug_assert_eq!(parent.n_features, left.n_features);
    debug_assert_eq!(parent.n_bins, left.n_bins);
    debug_assert_eq!(parent.n_outputs, left.n_outputs);
    let mut right = MultiOutputHistogram::new(parent.n_features, parent.n_bins, parent.n_outputs);
    for i in 0..parent.data.len() {
        right.data[i] = parent.data[i] - left.data[i];
    }
    right
}

/// Compute the total split gain summed across all K outputs for a single
/// (feature, threshold_bin) candidate. The left child = bins `[0, threshold_bin]`,
/// the right child = bins `(threshold_bin, n_bins)`.
///
/// Per-output gain follows the standard Newton/XGBoost formulation:
///   gain_k = G_L_k² / (H_L_k + λ) + G_R_k² / (H_R_k + λ) − G_k² / (H_k + λ)
///
/// Total split gain is `Σₖ gain_k`. NaN bin handling is the caller's
/// responsibility (route via the missing-bin direction before calling).
pub fn compute_multi_output_split_gain(
    histogram: &MultiOutputHistogram,
    feature: usize,
    threshold_bin: usize,
    lambda_l2: f32,
    eps: f32,
) -> f32 {
    let n_outputs = histogram.n_outputs;
    let mut total = 0.0_f32;
    for k in 0..n_outputs {
        let (mut g_l, mut h_l) = (0.0_f32, 0.0_f32);
        let (mut g_r, mut h_r) = (0.0_f32, 0.0_f32);
        for b in 0..histogram.n_bins {
            let g = histogram.data[histogram.idx(feature, b, k, HistComponent::Grad)];
            let h = histogram.data[histogram.idx(feature, b, k, HistComponent::Hess)];
            if b <= threshold_bin {
                g_l += g;
                h_l += h;
            } else {
                g_r += g;
                h_r += h;
            }
        }
        let g_total = g_l + g_r;
        let h_total = h_l + h_r;
        let term = |g: f32, h: f32| (g * g) / (h + lambda_l2 + eps);
        total += term(g_l, h_l) + term(g_r, h_r) - term(g_total, h_total);
    }
    total
}

/// Accumulate per-(feature, bin, output) `grad * grad` into a flat buffer
/// parallel to [`MultiOutputHistogram`], for one feature column in one sweep.
///
/// `joint_dro_robust_split_gain` (opt-in, default off) needs `grad_sq` sums
/// alongside the existing `grad`/`hess` sums so numeric split *selection* can
/// route through the same DRO effective-gradient formula the leaf step
/// already uses (`alloygbm_core::leaf_gain_term`). This mirrors
/// [`build_multi_output_histogram_inplace`]'s sweep (same bin iteration, same
/// feature/bin/output ordering) but writes into a buffer with NO `*2`
/// component axis — one `f32` per (feature, bin, output) slot, indexed as
/// `(feature * n_bins + bin) * n_outputs + output`.
///
/// `grads` is row-major with output as the inner axis (same layout as
/// `build_multi_output_histogram_inplace`'s `grads` parameter): length must
/// equal `bins.len() * n_outputs`.
pub fn accumulate_multi_output_grad_sq_inplace(
    buf: &mut [f32],
    n_bins: usize,
    n_outputs: usize,
    feature: usize,
    bins: &[u8],
    grads: &[f32],
) {
    debug_assert_eq!(grads.len(), bins.len() * n_outputs);
    let stride = n_outputs;
    let feature_offset = feature * n_bins * stride;

    for (row, &bin) in bins.iter().enumerate() {
        let bin = bin as usize;
        debug_assert!(bin < n_bins);
        let bin_offset = feature_offset + bin * stride;
        for k in 0..n_outputs {
            let g = grads[row * n_outputs + k];
            buf[bin_offset + k] += g * g;
        }
    }
}

/// Compute the right-child `grad_sq` buffer as `parent - left`, element-wise.
/// Mirrors [`subtract_multi_output_histogram`]'s parent-minus-left
/// subtraction trick, but for the flat `grad_sq` buffer produced by
/// [`accumulate_multi_output_grad_sq_inplace`] (no component axis, so this is
/// a plain element-wise subtraction rather than a strided one).
///
/// **Not currently wired into a call site**: as of this writing, both joint
/// round builders (`build_joint_round_inner` / `build_joint_round_leafwise`
/// in `crate::joint::build_round`) rebuild every node's histogram from
/// scratch via `node.row_indices` rather than using the parent-minus-child
/// subtraction trick — so `subtract_multi_output_histogram` itself has no
/// runtime call site either (only its own unit test exercises it). This
/// helper is provided for API parity with the grad/hess pair and to support
/// hooking up the subtraction trick later without extending the contract.
pub fn subtract_multi_output_grad_sq(parent: &mut [f32], child: &[f32]) {
    debug_assert_eq!(parent.len(), child.len());
    for (p, &c) in parent.iter_mut().zip(child.iter()) {
        *p -= c;
    }
}

/// DRO-robust multi-output split gain for a numeric threshold candidate.
///
/// Identical structure to [`compute_multi_output_split_gain`] (same
/// left/right bin partition, same per-output summation) but routes each
/// side's — and the parent's — gain term through
/// `alloygbm_core::leaf_gain_term`, which applies the DRO effective-gradient
/// shrinkage (`leaf_effective_gradient`) using the side's `grad_sq` sum and an
/// approximate row count (`morph_count_proxy(hess_sum)`, the same per-bin
/// count proxy the joint MorphBoost gain already uses — see its doc-comment
/// for why an exact count isn't available on this histogram).
///
/// The **parent term is computed from the node's own totals** (`g_total`,
/// `h_total`, `gsq_total` summed over all bins), never as the sum of the two
/// child terms — this is the "parent-baseline invariant" that makes DRO
/// shrinkage change split *selection* (a sum-of-children parent would cancel
/// out and collapse back to the additive gain decomposition).
///
/// `grad_sq` must have length `histogram.n_features * histogram.n_bins *
/// histogram.n_outputs`, indexed identically to
/// [`accumulate_multi_output_grad_sq_inplace`]'s output buffer.
///
/// Numeric threshold splits only — the caller is responsible for not using
/// this for native-categorical or MorphBoost split gain (both keep their
/// existing gain even when `joint_dro_robust_split_gain` is on; see
/// `crates/engine/src/joint/build_round.rs`).
pub fn compute_multi_output_split_gain_dro(
    histogram: &MultiOutputHistogram,
    grad_sq: &[f32],
    feature: usize,
    threshold_bin: usize,
    lambda_l1: f32,
    lambda_l2: f32,
    dro_config: Option<&alloygbm_core::DroConfig>,
) -> f32 {
    let n_outputs = histogram.n_outputs;
    let n_bins = histogram.n_bins;
    let gsq_stride = n_outputs;
    let mut total = 0.0_f32;
    for k in 0..n_outputs {
        let (mut g_l, mut h_l, mut gsq_l) = (0.0_f32, 0.0_f32, 0.0_f32);
        let (mut g_r, mut h_r, mut gsq_r) = (0.0_f32, 0.0_f32, 0.0_f32);
        for b in 0..n_bins {
            let g = histogram.data[histogram.idx(feature, b, k, HistComponent::Grad)];
            let h = histogram.data[histogram.idx(feature, b, k, HistComponent::Hess)];
            let gsq = grad_sq[(feature * n_bins + b) * gsq_stride + k];
            if b <= threshold_bin {
                g_l += g;
                h_l += h;
                gsq_l += gsq;
            } else {
                g_r += g;
                h_r += h;
                gsq_r += gsq;
            }
        }
        let g_total = g_l + g_r;
        let h_total = h_l + h_r;
        let gsq_total = gsq_l + gsq_r;
        let cnt_l = morph_count_proxy(h_l);
        let cnt_r = morph_count_proxy(h_r);
        let cnt_total = cnt_l.saturating_add(cnt_r);
        let lgt = |g: f32, h: f32, gsq: f32, cnt: u32| {
            alloygbm_core::leaf_gain_term(g, h, gsq, cnt, lambda_l1, lambda_l2, dro_config)
        };
        // Parent-baseline invariant: the subtracted term uses the node's own
        // totals (g_total/h_total/gsq_total/cnt_total), NOT
        // lgt(left) + lgt(right).
        total += lgt(g_l, h_l, gsq_l, cnt_l) + lgt(g_r, h_r, gsq_r, cnt_r)
            - lgt(g_total, h_total, gsq_total, cnt_total);
    }
    total
}

/// MorphBoost-augmented multi-output split gain.
///
/// Sums per-output morph gain across K outputs. Each output uses its own
/// EMA `(grad_mean, grad_std)` snapshot from `MorphState::ema_stats[k]`.
///
/// In warmup (`iteration < morph_warmup_iters`) this is byte-equivalent to
/// [`compute_multi_output_split_gain`] — the morph branch only activates
/// post-warmup, matching the single-output [`crates/backend_cpu/src/morph.rs`]
/// precedent.
///
/// **Row-count approximation.** Single-output `compute_morph_gain` uses the
/// real per-side row count for the info-score term. The multi-output
/// histogram doesn't carry row counts (only `grad` + `hess` sums per bin),
/// so this helper derives an approximate count via `morph_count_proxy`
/// (see below): for `h > 0` it returns `max(1, ceil(h))` so any bin with
/// positive hessian mass contributes at least one row to the post-warmup
/// `info_side` and balance-penalty computations. The single-output exact
/// path uses true integer counts; on the joint trainer the per-bin
/// hessian is the closest available proxy without a 1.5× expansion of
/// `MultiOutputHistogram` (deferred).
///
/// PR #37 review (C2): a previous draft used `hess.max(0.0) as u32`,
/// which floors fractional hessians (common in ranking objectives where
/// per-row hessians are well below 1) to zero — disabling `info_side`
/// and the balance penalty for ranking. The `morph_count_proxy` rounds
/// up so any positive-hessian bin gets count ≥ 1, restoring both signals.
/// Warmup byte-equivalence with `compute_multi_output_split_gain` still
/// holds because the morph branch is only taken when
/// `!pre.in_warmup && !pre.info_score_negligible`.
///
/// `grad_means.len()` and `grad_stds.len()` must equal `histogram.n_outputs`.
#[allow(clippy::too_many_arguments)]
pub fn compute_multi_output_split_gain_morph(
    histogram: &MultiOutputHistogram,
    feature: usize,
    threshold_bin: usize,
    lambda_l2: f32,
    eps: f32,
    config: &alloygbm_core::MorphConfig,
    precomputed: &alloygbm_core::MorphPrecomputed,
    iteration: u32,
    total_iterations: u32,
    grad_means: &[f32],
    grad_stds: &[f32],
) -> f32 {
    debug_assert_eq!(grad_means.len(), histogram.n_outputs);
    debug_assert_eq!(grad_stds.len(), histogram.n_outputs);

    let n_outputs = histogram.n_outputs;
    let mut total = 0.0_f32;
    for k in 0..n_outputs {
        let (mut g_l, mut h_l, mut c_l) = (0.0_f32, 0.0_f32, 0u32);
        let (mut g_r, mut h_r, mut c_r) = (0.0_f32, 0.0_f32, 0u32);
        for b in 0..histogram.n_bins {
            let g = histogram.data[histogram.idx(feature, b, k, HistComponent::Grad)];
            let h = histogram.data[histogram.idx(feature, b, k, HistComponent::Hess)];
            // Approximate per-side count via hessian sum (see doc-comment).
            let approx_count = morph_count_proxy(h);
            if b <= threshold_bin {
                g_l += g;
                h_l += h;
                c_l = c_l.saturating_add(approx_count);
            } else {
                g_r += g;
                h_r += h;
                c_r = c_r.saturating_add(approx_count);
            }
        }
        total += morph_gain_per_output(
            g_l + g_r,
            h_l + h_r,
            c_l.saturating_add(c_r),
            g_l,
            h_l,
            c_l,
            g_r,
            h_r,
            c_r,
            lambda_l2,
            eps,
            config,
            precomputed,
            iteration,
            total_iterations,
            grad_means[k],
            grad_stds[k],
        );
    }
    total
}

/// Split-gain criterion for [`find_best_multi_output_numeric_split`].
#[derive(Clone, Copy)]
pub enum MultiOutputSplitCriterion<'a> {
    Standard {
        lambda_l2: f32,
        eps: f32,
    },
    Dro {
        grad_sq: &'a [f32],
        lambda_l1: f32,
        lambda_l2: f32,
        dro_config: Option<&'a alloygbm_core::DroConfig>,
    },
    Morph {
        lambda_l2: f32,
        eps: f32,
        config: &'a alloygbm_core::MorphConfig,
        precomputed: &'a alloygbm_core::MorphPrecomputed,
        iteration: u32,
        total_iterations: u32,
        grad_means: &'a [f32],
        grad_stds: &'a [f32],
    },
}

/// Factor-exposure split penalty context for numeric multi-output splits.
#[derive(Clone, Copy)]
pub struct MultiOutputNumericFactorPenaltyContext<'a> {
    pub binned_matrix: &'a alloygbm_core::BinnedMatrix,
    pub exposures: &'a alloygbm_core::FactorExposureMatrix,
    pub row_indices: &'a [u32],
    pub factor_penalty: f32,
    pub lambda_l1: f32,
    pub lambda_l2: f32,
    pub eps: f32,
    pub dro_config: Option<&'a alloygbm_core::DroConfig>,
}

/// Result of a numeric multi-output threshold scan.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MultiOutputNumericSplit {
    pub threshold_bin: usize,
    pub gain: f32,
}

/// Scan all active numeric thresholds `0..max_threshold` for `feature` in
/// `O(B * K)` time using running prefix sums instead of re-summing the full
/// histogram per threshold (`O(B^2 * K)`).
///
/// When `factor_penalty` is provided, per-bin factor exposures are accumulated
/// once in `O(node_rows * n_factors)` and swept with running prefix sums.
/// Empty bins that do not change cumulative stats or factor sums are skipped,
/// and trailing empty bins beyond the highest active bin are never scanned.
pub fn find_best_multi_output_numeric_split(
    histogram: &MultiOutputHistogram,
    feature: usize,
    max_threshold: usize,
    criterion: MultiOutputSplitCriterion<'_>,
    factor_penalty: Option<MultiOutputNumericFactorPenaltyContext<'_>>,
) -> Option<MultiOutputNumericSplit> {
    let n_outputs = histogram.n_outputs;
    let n_bins = histogram.n_bins;
    let scan_limit = max_threshold.min(n_bins);
    if scan_limit == 0 || n_outputs == 0 {
        return None;
    }
    let data = histogram.data();
    let stride = n_outputs * 2;
    let feature_offset = feature * n_bins * stride;

    let grad_sq_opt = match criterion {
        MultiOutputSplitCriterion::Dro { grad_sq, .. } => Some(grad_sq),
        _ => None,
    };
    let is_morph = matches!(criterion, MultiOutputSplitCriterion::Morph { .. });
    if let MultiOutputSplitCriterion::Morph {
        grad_means,
        grad_stds,
        ..
    } = criterion
    {
        debug_assert_eq!(grad_means.len(), n_outputs);
        debug_assert_eq!(grad_stds.len(), n_outputs);
    }

    let mut total_g = vec![0.0_f32; n_outputs];
    let mut total_h = vec![0.0_f32; n_outputs];
    let mut total_gsq = if grad_sq_opt.is_some() {
        vec![0.0_f32; n_outputs]
    } else {
        Vec::new()
    };
    let mut total_c = if is_morph {
        vec![0u32; n_outputs]
    } else {
        Vec::new()
    };

    let mut max_active_bin: Option<usize> = None;
    let gsq_feature_offset = feature * n_bins * n_outputs;
    for b in 0..n_bins {
        let bin_offset = feature_offset + b * stride;
        let gsq_bin_offset = gsq_feature_offset + b * n_outputs;
        let mut bin_nonzero = false;
        for k in 0..n_outputs {
            let g = data[bin_offset + k * 2];
            let h = data[bin_offset + k * 2 + 1];
            total_g[k] += g;
            total_h[k] += h;
            if let Some(grad_sq) = grad_sq_opt {
                let gsq = grad_sq[gsq_bin_offset + k];
                total_gsq[k] += gsq;
                if gsq != 0.0 {
                    bin_nonzero = true;
                }
            }
            if is_morph {
                total_c[k] = total_c[k].saturating_add(morph_count_proxy(h));
            }
            if g != 0.0 || h != 0.0 {
                bin_nonzero = true;
            }
        }
        if b < scan_limit && bin_nonzero {
            max_active_bin = Some(b);
        }
    }

    let factor_state = factor_penalty.map(|ctx| {
        let factor_count = ctx.exposures.factor_count;
        let feature_count = ctx.binned_matrix.feature_count;
        let missing_bin = alloygbm_core::MISSING_BIN_U8 as usize;
        let mut bin_factor_sums = vec![0.0_f32; scan_limit * factor_count];
        let mut total_factor_sums = vec![0.0_f32; factor_count];
        for &row_u32 in ctx.row_indices {
            let row = row_u32 as usize;
            let bin = ctx
                .binned_matrix
                .row_bin(row * feature_count + feature)
                .min(u16::from(u8::MAX)) as usize;
            if bin == missing_bin {
                continue;
            }
            let exposure_start = row * factor_count;
            let exposure_row = &ctx.exposures.values[exposure_start..exposure_start + factor_count];
            let mut row_nonzero = false;
            for f in 0..factor_count {
                let e = exposure_row[f];
                total_factor_sums[f] += e;
                if bin < scan_limit {
                    bin_factor_sums[bin * factor_count + f] += e;
                    if e != 0.0 {
                        row_nonzero = true;
                    }
                }
            }
            if bin < scan_limit && row_nonzero {
                max_active_bin = Some(max_active_bin.map_or(bin, |prev| prev.max(bin)));
            }
        }
        (
            ctx,
            factor_count,
            bin_factor_sums,
            total_factor_sums,
            vec![0.0_f32; factor_count],
            vec![0.0_f32; factor_count],
            vec![0.0_f32; n_outputs],
            vec![0.0_f32; n_outputs],
        )
    });

    let active_end = max_active_bin?.saturating_add(1).min(scan_limit);

    let parent_standard_terms = match criterion {
        MultiOutputSplitCriterion::Standard { lambda_l2, eps } => (0..n_outputs)
            .map(|k| (total_g[k] * total_g[k]) / (total_h[k] + lambda_l2 + eps))
            .collect::<Vec<_>>(),
        _ => Vec::new(),
    };

    let mut left_g = vec![0.0_f32; n_outputs];
    let mut left_h = vec![0.0_f32; n_outputs];
    let mut left_gsq = if grad_sq_opt.is_some() {
        vec![0.0_f32; n_outputs]
    } else {
        Vec::new()
    };
    let mut left_c = if is_morph {
        vec![0u32; n_outputs]
    } else {
        Vec::new()
    };

    let mut factor_state = factor_state;
    let mut best_gain = 0.0_f32;
    let mut best_threshold: Option<usize> = None;

    for b in 0..active_end {
        let bin_offset = feature_offset + b * stride;
        let gsq_bin_offset = gsq_feature_offset + b * n_outputs;
        let mut changed = false;
        for k in 0..n_outputs {
            let g = data[bin_offset + k * 2];
            let h = data[bin_offset + k * 2 + 1];
            left_g[k] += g;
            left_h[k] += h;
            if let Some(grad_sq) = grad_sq_opt {
                let gsq = grad_sq[gsq_bin_offset + k];
                left_gsq[k] += gsq;
                if gsq != 0.0 {
                    changed = true;
                }
            }
            if is_morph {
                left_c[k] = left_c[k].saturating_add(morph_count_proxy(h));
            }
            if g != 0.0 || h != 0.0 {
                changed = true;
            }
        }
        if let Some((_, factor_count, bin_factor_sums, _, left_factor_sums, _, _, _)) =
            factor_state.as_mut()
        {
            let base = b * *factor_count;
            for f in 0..*factor_count {
                let e = bin_factor_sums[base + f];
                if e != 0.0 {
                    left_factor_sums[f] += e;
                    changed = true;
                }
            }
        }
        if !changed {
            continue;
        }

        let base_gain = match criterion {
            MultiOutputSplitCriterion::Standard { lambda_l2, eps } => {
                let mut total = 0.0_f32;
                for k in 0..n_outputs {
                    let gl = left_g[k];
                    let hl = left_h[k];
                    let gr = total_g[k] - gl;
                    let hr = (total_h[k] - hl).max(0.0);
                    total += (gl * gl) / (hl + lambda_l2 + eps)
                        + (gr * gr) / (hr + lambda_l2 + eps)
                        - parent_standard_terms[k];
                }
                total
            }
            MultiOutputSplitCriterion::Dro {
                lambda_l1,
                lambda_l2,
                dro_config,
                ..
            } => {
                let mut total = 0.0_f32;
                for k in 0..n_outputs {
                    let gl = left_g[k];
                    let hl = left_h[k];
                    let gsql = left_gsq[k];
                    let gr = total_g[k] - gl;
                    let hr = (total_h[k] - hl).max(0.0);
                    let gsqr = (total_gsq[k] - gsql).max(0.0);
                    let cnt_l = morph_count_proxy(hl);
                    let cnt_r = morph_count_proxy(hr);
                    let cnt_total = cnt_l.saturating_add(cnt_r);
                    total += alloygbm_core::leaf_gain_term(
                        gl, hl, gsql, cnt_l, lambda_l1, lambda_l2, dro_config,
                    ) + alloygbm_core::leaf_gain_term(
                        gr, hr, gsqr, cnt_r, lambda_l1, lambda_l2, dro_config,
                    ) - alloygbm_core::leaf_gain_term(
                        total_g[k],
                        total_h[k],
                        total_gsq[k],
                        cnt_total,
                        lambda_l1,
                        lambda_l2,
                        dro_config,
                    );
                }
                total
            }
            MultiOutputSplitCriterion::Morph {
                lambda_l2,
                eps,
                config,
                precomputed,
                iteration,
                total_iterations,
                grad_means,
                grad_stds,
            } => {
                let mut total = 0.0_f32;
                for k in 0..n_outputs {
                    let gl = left_g[k];
                    let hl = left_h[k];
                    let cl = left_c[k];
                    let gr = total_g[k] - gl;
                    let hr = (total_h[k] - hl).max(0.0);
                    let cr = total_c[k].saturating_sub(cl);
                    total += morph_gain_per_output(
                        total_g[k],
                        total_h[k],
                        total_c[k],
                        gl,
                        hl,
                        cl,
                        gr,
                        hr,
                        cr,
                        lambda_l2,
                        eps,
                        config,
                        precomputed,
                        iteration,
                        total_iterations,
                        grad_means[k],
                        grad_stds[k],
                    );
                }
                total
            }
        };

        let gain = if let Some((
            ctx,
            factor_count,
            _,
            total_factor_sums,
            left_factor_sums,
            right_factor_sums,
            leaf_left,
            leaf_right,
        )) = factor_state.as_mut()
        {
            for k in 0..n_outputs {
                let gl = left_g[k];
                let hl = left_h[k];
                let gr = total_g[k] - gl;
                let hr = (total_h[k] - hl).max(0.0);
                let g_eff_l = alloygbm_core::leaf_effective_gradient(
                    gl,
                    0.0,
                    1,
                    ctx.lambda_l1,
                    ctx.dro_config,
                );
                let g_eff_r = alloygbm_core::leaf_effective_gradient(
                    gr,
                    0.0,
                    1,
                    ctx.lambda_l1,
                    ctx.dro_config,
                );
                leaf_left[k] = -g_eff_l / (hl + ctx.lambda_l2 + ctx.eps);
                leaf_right[k] = -g_eff_r / (hr + ctx.lambda_l2 + ctx.eps);
            }
            for f in 0..*factor_count {
                right_factor_sums[f] = total_factor_sums[f] - left_factor_sums[f];
            }
            let penalty = compute_multi_output_factor_split_penalty(
                left_factor_sums,
                right_factor_sums,
                leaf_left,
                leaf_right,
                ctx.factor_penalty,
                ctx.row_indices.len(),
            );
            base_gain - penalty
        } else {
            base_gain
        };

        if gain > best_gain {
            best_gain = gain;
            best_threshold = Some(b);
        }
    }

    best_threshold.map(|threshold_bin| MultiOutputNumericSplit {
        threshold_bin,
        gain: best_gain,
    })
}

/// MorphBoost-augmented multi-output categorical (Fisher-sort) split.
///
/// Mirrors [`find_best_multi_output_categorical_split`] but blends per-output
/// morph gain into the partition score. Output-0 Newton scores still order
/// the categories (consistent with the standard variant — Fisher-sort
/// ordering doesn't depend on which gain formula scores the candidates).
///
/// Returns `None` under the same conditions as the standard variant
/// (`num_categories < 2 || num_categories > 64 || no positive-gain partition`).
#[allow(clippy::too_many_arguments)]
pub fn find_best_multi_output_categorical_split_morph(
    hist: &MultiOutputHistogram,
    feature: usize,
    num_categories: usize,
    lambda_l2: f32,
    eps: f32,
    config: &alloygbm_core::MorphConfig,
    precomputed: &alloygbm_core::MorphPrecomputed,
    iteration: u32,
    total_iterations: u32,
    grad_means: &[f32],
    grad_stds: &[f32],
) -> Option<MultiOutputCategoricalSplit> {
    find_best_multi_output_categorical_split_morph_with_factor_penalty(
        hist,
        feature,
        num_categories,
        lambda_l2,
        eps,
        config,
        precomputed,
        iteration,
        total_iterations,
        grad_means,
        grad_stds,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn find_best_multi_output_categorical_split_morph_with_factor_penalty(
    hist: &MultiOutputHistogram,
    feature: usize,
    num_categories: usize,
    lambda_l2: f32,
    eps: f32,
    config: &alloygbm_core::MorphConfig,
    precomputed: &alloygbm_core::MorphPrecomputed,
    iteration: u32,
    total_iterations: u32,
    grad_means: &[f32],
    grad_stds: &[f32],
    factor_penalty: Option<MultiOutputCategoricalFactorPenaltyContext<'_>>,
) -> Option<MultiOutputCategoricalSplit> {
    if !(2..=64).contains(&num_categories) {
        return None;
    }
    debug_assert_eq!(grad_means.len(), hist.n_outputs);
    debug_assert_eq!(grad_stds.len(), hist.n_outputs);
    let k = hist.n_outputs;

    // Per-output totals across all categories (matches standard variant).
    let mut total_g = vec![0.0_f32; k];
    let mut total_h = vec![0.0_f32; k];
    let mut total_c = vec![0u32; k];
    for cat in 0..num_categories {
        for ko in 0..k {
            let g = hist.data()[hist.idx(feature, cat, ko, HistComponent::Grad)];
            let h = hist.data()[hist.idx(feature, cat, ko, HistComponent::Hess)];
            total_g[ko] += g;
            total_h[ko] += h;
            total_c[ko] = total_c[ko].saturating_add(morph_count_proxy(h));
        }
    }

    // Sort categories by output-0 Newton score ascending (Fisher-sort).
    let mut order: Vec<usize> = (0..num_categories).collect();
    order.sort_by(|&a, &b| {
        let sa = hist.data()[hist.idx(feature, a, 0, HistComponent::Grad)]
            / (hist.data()[hist.idx(feature, a, 0, HistComponent::Hess)] + lambda_l2 + eps);
        let sb = hist.data()[hist.idx(feature, b, 0, HistComponent::Grad)]
            / (hist.data()[hist.idx(feature, b, 0, HistComponent::Hess)] + lambda_l2 + eps);
        sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut factor_prefix = factor_penalty
        .as_ref()
        .map(|ctx| MultiOutputCategoricalFactorPrefix::new(ctx, feature, &order, num_categories));

    let mut left_g = vec![0.0_f32; k];
    let mut left_h = vec![0.0_f32; k];
    let mut left_c = vec![0u32; k];
    let mut best_gain = 0.0_f32;
    let mut best_prefix: i32 = -1;
    for (prefix_len, &cat) in order.iter().take(num_categories - 1).enumerate() {
        for ko in 0..k {
            let g = hist.data()[hist.idx(feature, cat, ko, HistComponent::Grad)];
            let h = hist.data()[hist.idx(feature, cat, ko, HistComponent::Hess)];
            left_g[ko] += g;
            left_h[ko] += h;
            left_c[ko] = left_c[ko].saturating_add(morph_count_proxy(h));
        }
        if let Some(prefix) = factor_prefix.as_mut() {
            prefix.add_category_order_index(prefix_len);
        }
        let mut gain = 0.0_f32;
        for ko in 0..k {
            let gl = left_g[ko];
            let gr = total_g[ko] - gl;
            let hl = left_h[ko];
            let hr = total_h[ko] - hl;
            let cl = left_c[ko];
            let cr = total_c[ko].saturating_sub(cl);
            gain += morph_gain_per_output(
                total_g[ko],
                total_h[ko],
                total_c[ko],
                gl,
                hl,
                cl,
                gr,
                hr,
                cr,
                lambda_l2,
                eps,
                config,
                precomputed,
                iteration,
                total_iterations,
                grad_means[ko],
                grad_stds[ko],
            );
        }
        if let (Some(ctx), Some(prefix)) = (factor_penalty.as_ref(), factor_prefix.as_ref()) {
            let (leaf_left, leaf_right) = derive_kvec_leaves_from_side_sums(
                &left_g,
                &left_h,
                &total_g,
                &total_h,
                lambda_l2,
                eps,
                ctx.lambda_l1,
                ctx.dro_config,
            );
            gain -= prefix.penalty(
                &leaf_left,
                &leaf_right,
                ctx.factor_penalty,
                ctx.row_indices.len(),
            );
        }
        if gain > best_gain {
            best_gain = gain;
            best_prefix = prefix_len as i32;
        }
    }
    if best_prefix < 0 {
        return None;
    }

    let mut left_bitset: u64 = 0;
    for &cat in order.iter().take((best_prefix as usize) + 1) {
        left_bitset |= 1u64 << cat;
    }
    Some(MultiOutputCategoricalSplit {
        gain: best_gain,
        left_bitset,
        n_categories: num_categories as u32,
    })
}

/// Bin-level row-count proxy for MorphBoost gain on the multi-output
/// histogram. Returns `0` when `h <= 0` (no row mass in this bin),
/// otherwise `max(1, ceil(h))` — guarantees any positive-hessian bin
/// contributes at least one count so `info_side` and the balance
/// penalty actually fire for ranking objectives where per-row hessians
/// can be well below 1.
///
/// See the doc-comment on `compute_multi_output_split_gain_morph` for
/// why this proxy lives in the morph-gain helpers rather than as a
/// general count field on `MultiOutputHistogram`.
#[inline]
fn morph_count_proxy(h: f32) -> u32 {
    if h <= 0.0 || !h.is_finite() {
        return 0;
    }
    // ceil() returns f32 in [1.0, ∞) for h in (0, ∞); cast to u32
    // saturates on overflow (well-defined per the Rust reference).
    (h.ceil() as u32).max(1)
}

/// Per-output morph gain calculation. Inlines the math from
/// `crates/backend_cpu/src/morph.rs::compute_morph_gain` (the engine can't
/// depend on backend-cpu; the formula is small and self-contained).
#[allow(clippy::too_many_arguments)]
fn morph_gain_per_output(
    g_parent: f32,
    h_parent: f32,
    c_parent: u32,
    g_l: f32,
    h_l: f32,
    c_l: u32,
    g_r: f32,
    h_r: f32,
    c_r: u32,
    lambda_l2: f32,
    _eps: f32,
    config: &alloygbm_core::MorphConfig,
    pre: &alloygbm_core::MorphPrecomputed,
    iteration: u32,
    total_iterations: u32,
    grad_mean: f32,
    grad_std: f32,
) -> f32 {
    // `GAIN_EPSILON` mirrors `crates/backend_cpu/src/morph.rs:39` so warmup
    // matches the standard gain to within float-rounding tolerance.
    const GAIN_EPSILON: f32 = 1e-6;
    const INFO_EPS: f32 = 1e-10;

    // Gradient gain (standard XGBoost-style; same formula as the standard
    // variant's per-output term, modulo `GAIN_EPSILON` matching).
    let gradient_score = (g_l * g_l) / (h_l + lambda_l2 + GAIN_EPSILON)
        + (g_r * g_r) / (h_r + lambda_l2 + GAIN_EPSILON)
        - (g_parent * g_parent) / (h_parent + lambda_l2 + GAIN_EPSILON);

    let mut gain = if pre.in_warmup || pre.info_score_negligible {
        gradient_score
    } else {
        // Info-score blend (Kriuk 2025).
        let smoothing =
            1.0 + config.evolution_pressure * (iteration as f32 / total_iterations.max(1) as f32);
        let info_side = |g_sum: f32, count: u32| -> f32 {
            if count == 0 {
                return 0.0;
            }
            let g_mean = g_sum / count as f32;
            let g_norm = (g_mean - grad_mean) / (grad_std + INFO_EPS);
            g_norm.abs() * (1.0 + g_norm.abs()).ln() / smoothing
        };
        let info_l = info_side(g_l, c_l);
        let info_r = info_side(g_r, c_r);
        let info_p = info_side(g_parent, c_parent);
        let info_score = info_l + info_r - info_p;
        let curvature = (h_parent + lambda_l2).max(GAIN_EPSILON);
        let gradient_scale = grad_std.abs().max(INFO_EPS);
        let normalized_gradient_score =
            gradient_score / (curvature * gradient_scale * gradient_scale).max(INFO_EPS);
        pre.gradient_score_coeff * normalized_gradient_score + pre.info_score_coeff * info_score
    };

    // Balance penalty for very-unbalanced splits.
    if !pre.in_warmup && pre.balance_penalty {
        let total = c_parent;
        if total > 0 {
            let min_side = c_l.min(c_r);
            let ratio = min_side as f32 / total as f32;
            if ratio < 0.1 {
                gain += -0.5 * (1.0 - (-10.0 * (0.1 - ratio)).exp());
            }
        }
    }

    gain
}

/// Result of a multi-output categorical (Fisher-sort) split search.
///
/// `left_bitset` has bit `k` set iff category `k` is on the left side of
/// the split (i.e. routed to the left child). Up to 64 categories are
/// supported per feature (one u64 bitset).
#[derive(Debug, Clone)]
pub struct MultiOutputCategoricalSplit {
    pub gain: f32,
    pub left_bitset: u64,
    pub n_categories: u32,
}

pub struct MultiOutputCategoricalFactorPenaltyContext<'a> {
    pub binned_matrix: &'a alloygbm_core::BinnedMatrix,
    pub exposures: &'a alloygbm_core::FactorExposureMatrix,
    pub row_indices: &'a [u32],
    pub factor_penalty: f32,
    pub lambda_l1: f32,
    pub dro_config: Option<&'a alloygbm_core::DroConfig>,
}

/// Find the best binary partition of categories for a single feature on the
/// multi-output joint trainer using Fisher-sort. Bin indices `0..num_categories`
/// are treated as category IDs (the binning layer maps raw categorical
/// values to these slots).
///
/// **Ordering choice (v0.10.2):** categories are sorted by their output-0
/// Newton-Raphson score `grad/(hess + λ + ε)` ascending, mirroring the
/// single-output Fisher-sort. The "primary output" convention follows
/// `MultiOutputLeafValues` where index 0 is the placeholder scalar leaf
/// used by single-output prediction paths.
///
/// The gain is summed across K outputs:
///   `Σₖ G_L_k² / (H_L_k + λ) + G_R_k² / (H_R_k + λ) − G_total_k² / (H_total_k + λ)`
///
/// Returns `None` when no positive-gain partition exists, or when
/// `num_categories < 2` (a single category can't be split), or when
/// `num_categories > 64` (bitset overflow).
pub fn find_best_multi_output_categorical_split(
    hist: &MultiOutputHistogram,
    feature: usize,
    num_categories: usize,
    lambda_l2: f32,
    eps: f32,
) -> Option<MultiOutputCategoricalSplit> {
    find_best_multi_output_categorical_split_with_factor_penalty(
        hist,
        feature,
        num_categories,
        lambda_l2,
        eps,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn find_best_multi_output_categorical_split_with_factor_penalty(
    hist: &MultiOutputHistogram,
    feature: usize,
    num_categories: usize,
    lambda_l2: f32,
    eps: f32,
    factor_penalty: Option<MultiOutputCategoricalFactorPenaltyContext<'_>>,
) -> Option<MultiOutputCategoricalSplit> {
    if !(2..=64).contains(&num_categories) {
        return None;
    }
    let k = hist.n_outputs;

    // Per-output totals across all categories (for symmetric gain).
    let mut total_g = vec![0.0_f32; k];
    let mut total_h = vec![0.0_f32; k];
    for cat in 0..num_categories {
        for ko in 0..k {
            total_g[ko] += hist.data()[hist.idx(feature, cat, ko, HistComponent::Grad)];
            total_h[ko] += hist.data()[hist.idx(feature, cat, ko, HistComponent::Hess)];
        }
    }

    // Sort categories by output-0 Newton score ascending (Fisher-sort).
    let mut order: Vec<usize> = (0..num_categories).collect();
    order.sort_by(|&a, &b| {
        let sa = hist.data()[hist.idx(feature, a, 0, HistComponent::Grad)]
            / (hist.data()[hist.idx(feature, a, 0, HistComponent::Hess)] + lambda_l2 + eps);
        let sb = hist.data()[hist.idx(feature, b, 0, HistComponent::Grad)]
            / (hist.data()[hist.idx(feature, b, 0, HistComponent::Hess)] + lambda_l2 + eps);
        sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut factor_prefix = factor_penalty
        .as_ref()
        .map(|ctx| MultiOutputCategoricalFactorPrefix::new(ctx, feature, &order, num_categories));

    // Prefix scan over sorted order. At each split position, evaluate the
    // K-output gain for "categories[0..=prefix_len] go left, rest go right".
    let mut left_g = vec![0.0_f32; k];
    let mut left_h = vec![0.0_f32; k];
    let mut best_gain = 0.0_f32;
    let mut best_prefix: i32 = -1;
    for (prefix_len, &cat) in order.iter().take(num_categories - 1).enumerate() {
        for ko in 0..k {
            left_g[ko] += hist.data()[hist.idx(feature, cat, ko, HistComponent::Grad)];
            left_h[ko] += hist.data()[hist.idx(feature, cat, ko, HistComponent::Hess)];
        }
        if let Some(prefix) = factor_prefix.as_mut() {
            prefix.add_category_order_index(prefix_len);
        }
        let term = |g: f32, h: f32| (g * g) / (h + lambda_l2 + eps);
        let mut gain = 0.0_f32;
        for ko in 0..k {
            let gl = left_g[ko];
            let gr = total_g[ko] - gl;
            let hl = left_h[ko];
            let hr = total_h[ko] - hl;
            gain += term(gl, hl) + term(gr, hr) - term(total_g[ko], total_h[ko]);
        }
        if let (Some(ctx), Some(prefix)) = (factor_penalty.as_ref(), factor_prefix.as_ref()) {
            let (leaf_left, leaf_right) = derive_kvec_leaves_from_side_sums(
                &left_g,
                &left_h,
                &total_g,
                &total_h,
                lambda_l2,
                eps,
                ctx.lambda_l1,
                ctx.dro_config,
            );
            gain -= prefix.penalty(
                &leaf_left,
                &leaf_right,
                ctx.factor_penalty,
                ctx.row_indices.len(),
            );
        }
        if gain > best_gain {
            best_gain = gain;
            best_prefix = prefix_len as i32;
        }
    }
    if best_prefix < 0 {
        return None;
    }

    // Build the bitset for the best partition (categories `order[0..=best_prefix]` are left).
    let mut left_bitset: u64 = 0;
    for &cat in order.iter().take((best_prefix as usize) + 1) {
        // Bounded by num_categories <= 64 (checked above).
        left_bitset |= 1u64 << cat;
    }
    Some(MultiOutputCategoricalSplit {
        gain: best_gain,
        left_bitset,
        n_categories: num_categories as u32,
    })
}

struct MultiOutputCategoricalFactorPrefix {
    factor_count: usize,
    category_factor_sums: Vec<f32>,
    total_factor_sums: Vec<f32>,
    left_factor_sums: Vec<f32>,
}

impl MultiOutputCategoricalFactorPrefix {
    fn new(
        ctx: &MultiOutputCategoricalFactorPenaltyContext<'_>,
        feature: usize,
        order: &[usize],
        num_categories: usize,
    ) -> Self {
        let factor_count = ctx.exposures.factor_count;
        let mut category_order = vec![usize::MAX; num_categories.min(64)];
        for (order_index, &category) in order.iter().enumerate() {
            if category < category_order.len() {
                category_order[category] = order_index;
            }
        }
        let mut category_factor_sums = vec![0.0_f32; order.len().saturating_mul(factor_count)];
        let mut total_factor_sums = vec![0.0_f32; factor_count];
        let feature_count = ctx.binned_matrix.feature_count;
        let missing_bin = ctx.binned_matrix.missing_bin();
        for &row_u32 in ctx.row_indices {
            let row = row_u32 as usize;
            let bin = ctx.binned_matrix.row_bin(row * feature_count + feature) as usize;
            if bin as u16 == missing_bin || bin >= category_order.len() {
                continue;
            }
            let order_index = category_order[bin];
            if order_index == usize::MAX {
                continue;
            }
            let exposure_start = row * factor_count;
            let exposure_row = &ctx.exposures.values[exposure_start..exposure_start + factor_count];
            let category_base = order_index * factor_count;
            for factor_index in 0..factor_count {
                let exposure = exposure_row[factor_index];
                category_factor_sums[category_base + factor_index] += exposure;
                total_factor_sums[factor_index] += exposure;
            }
        }
        Self {
            factor_count,
            category_factor_sums,
            total_factor_sums,
            left_factor_sums: vec![0.0; factor_count],
        }
    }

    fn add_category_order_index(&mut self, order_index: usize) {
        let base = order_index * self.factor_count;
        for factor_index in 0..self.factor_count {
            self.left_factor_sums[factor_index] += self.category_factor_sums[base + factor_index];
        }
    }

    fn penalty(
        &self,
        leaf_left: &[f32],
        leaf_right: &[f32],
        factor_penalty: f32,
        row_count: usize,
    ) -> f32 {
        if factor_penalty == 0.0 || row_count == 0 {
            return 0.0;
        }
        let mut penalty_sum = 0.0_f32;
        for output_index in 0..leaf_left.len() {
            let left_leaf = leaf_left[output_index];
            let right_leaf = leaf_right[output_index];
            let mut norm_sq = 0.0_f32;
            for factor_index in 0..self.factor_count {
                let left_sum = self.left_factor_sums[factor_index];
                let right_sum = self.total_factor_sums[factor_index] - left_sum;
                let load = left_sum * left_leaf + right_sum * right_leaf;
                norm_sq += load * load;
            }
            penalty_sum += norm_sq;
        }
        factor_penalty * penalty_sum / row_count as f32
    }
}

#[allow(clippy::too_many_arguments)]
fn derive_kvec_leaves_from_side_sums(
    left_g: &[f32],
    left_h: &[f32],
    total_g: &[f32],
    total_h: &[f32],
    lambda_l2: f32,
    eps: f32,
    lambda_l1: f32,
    dro_config: Option<&alloygbm_core::DroConfig>,
) -> (Vec<f32>, Vec<f32>) {
    let n_outputs = left_g.len();
    let mut left = vec![0.0_f32; n_outputs];
    let mut right = vec![0.0_f32; n_outputs];
    for k in 0..n_outputs {
        let gl = left_g[k];
        let hl = left_h[k];
        let gr = total_g[k] - gl;
        let hr = total_h[k] - hl;
        let g_eff_l = alloygbm_core::leaf_effective_gradient(gl, 0.0, 1, lambda_l1, dro_config);
        let g_eff_r = alloygbm_core::leaf_effective_gradient(gr, 0.0, 1, lambda_l1, dro_config);
        left[k] = -g_eff_l / (hl + lambda_l2 + eps);
        right[k] = -g_eff_r / (hr + lambda_l2 + eps);
    }
    (left, right)
}

/// v0.10.6: derive the K-output Newton-Raphson left/right leaf K-vectors for
/// a numeric (threshold-based) split from the multi-output histogram. Used by
/// the joint trainer's `split_penalty` mode at gain-evaluation time to compute
/// the factor-load penalty per candidate.
///
/// Returns `(leaf_left, leaf_right)` each of length `n_outputs`. Mirrors the
/// closed-form leaf step used inside the joint trainer's `leaf_values` closure
/// (sum bins 0..=threshold_bin into left, rest into right), including the
/// L1 / DRO shrinkage path via `alloygbm_core::leaf_effective_gradient`.
///
/// **PR #39 review (R1):** previously the helper used the bare
/// `-g_sum/(h_sum+λ2)` Newton step regardless of `lambda_l1` / `dro_config`.
/// That mis-ranked candidates whenever split_penalty was combined with L1
/// or DRO because the penalty was computed from leaf magnitudes that
/// differed from what `build_joint_round_*` would actually write at leaf
/// finalization. L1 routing is now exact (the soft-threshold uses only
/// `grad_sum` and `l1_alpha`). DRO routing is conservative: the multi-output
/// histogram doesn't carry per-bin `grad_sq_sum`, so we pass `g_sq_sum=0`
/// which collapses the DRO variance term to 0. The resulting leaf magnitudes
/// are an upper bound on the actual DRO-shrunk leaves, which means the
/// penalty is an upper bound too — splits with high factor load are slightly
/// MORE penalized under DRO than a fully-accurate per-bin g_sq accumulation
/// would penalize them. This is the same conservative tradeoff documented
/// for v0.10.5's leaf-only DRO (split-time DRO would require a 1.5× memory
/// inflation on the multi-output histogram).
pub fn derive_kvec_leaves_from_threshold_histogram(
    histogram: &MultiOutputHistogram,
    feature: usize,
    threshold_bin: usize,
    lambda_l2: f32,
    eps: f32,
    lambda_l1: f32,
    dro_config: Option<&alloygbm_core::DroConfig>,
) -> (Vec<f32>, Vec<f32>) {
    let n_outputs = histogram.n_outputs;
    let mut left = vec![0.0_f32; n_outputs];
    let mut right = vec![0.0_f32; n_outputs];
    for k in 0..n_outputs {
        let (mut g_l, mut h_l) = (0.0_f32, 0.0_f32);
        let (mut g_r, mut h_r) = (0.0_f32, 0.0_f32);
        for b in 0..histogram.n_bins {
            let g = histogram.data[histogram.idx(feature, b, k, HistComponent::Grad)];
            let h = histogram.data[histogram.idx(feature, b, k, HistComponent::Hess)];
            if b <= threshold_bin {
                g_l += g;
                h_l += h;
            } else {
                g_r += g;
                h_r += h;
            }
        }
        let g_eff_l = alloygbm_core::leaf_effective_gradient(g_l, 0.0, 1, lambda_l1, dro_config);
        let g_eff_r = alloygbm_core::leaf_effective_gradient(g_r, 0.0, 1, lambda_l1, dro_config);
        left[k] = -g_eff_l / (h_l + lambda_l2 + eps);
        right[k] = -g_eff_r / (h_r + lambda_l2 + eps);
    }
    (left, right)
}

/// v0.10.6: same as `derive_kvec_leaves_from_threshold_histogram` but for the
/// native-categorical split path — bin `cat` goes left iff bit `cat` of
/// `left_bitset` is set, mirroring the partition rule in
/// `find_best_multi_output_categorical_split`. Routes through
/// `leaf_effective_gradient` with the same L1-exact / DRO-conservative caveats
/// documented on the threshold variant above.
#[allow(clippy::too_many_arguments)]
pub fn derive_kvec_leaves_from_categorical_histogram(
    histogram: &MultiOutputHistogram,
    feature: usize,
    left_bitset: u64,
    num_categories: usize,
    lambda_l2: f32,
    eps: f32,
    lambda_l1: f32,
    dro_config: Option<&alloygbm_core::DroConfig>,
) -> (Vec<f32>, Vec<f32>) {
    let n_outputs = histogram.n_outputs;
    let mut left = vec![0.0_f32; n_outputs];
    let mut right = vec![0.0_f32; n_outputs];
    for k in 0..n_outputs {
        let (mut g_l, mut h_l) = (0.0_f32, 0.0_f32);
        let (mut g_r, mut h_r) = (0.0_f32, 0.0_f32);
        for cat in 0..num_categories.min(64) {
            let g = histogram.data[histogram.idx(feature, cat, k, HistComponent::Grad)];
            let h = histogram.data[histogram.idx(feature, cat, k, HistComponent::Hess)];
            if (left_bitset >> cat) & 1 == 1 {
                g_l += g;
                h_l += h;
            } else {
                g_r += g;
                h_r += h;
            }
        }
        let g_eff_l = alloygbm_core::leaf_effective_gradient(g_l, 0.0, 1, lambda_l1, dro_config);
        let g_eff_r = alloygbm_core::leaf_effective_gradient(g_r, 0.0, 1, lambda_l1, dro_config);
        left[k] = -g_eff_l / (h_l + lambda_l2 + eps);
        right[k] = -g_eff_r / (h_r + lambda_l2 + eps);
    }
    (left, right)
}

/// v0.10.6: K-output factor-load penalty for a candidate split on the joint
/// multi-output trainer. Generalizes the single-output
/// `factor_split_penalty_for_candidate` (in `crates/backend_cpu/src/lib.rs`)
/// to K outputs by summing the per-output factor-load squared-norm:
///
/// ```text
/// load_{i,k} = left_factor_sums[i] * leaf_left[k]
///            + right_factor_sums[i] * leaf_right[k]
/// penalty    = factor_penalty * Σₖ Σᵢ load_{i,k}^2 / row_count
/// ```
///
/// The caller performs the per-row scan that fills `left_factor_sums` /
/// `right_factor_sums` once per candidate, because the goes-left decision is
/// identical for all K outputs (it depends only on the candidate threshold and
/// row bin, not on output identity). This helper only consumes the
/// pre-computed sums.
pub fn compute_multi_output_factor_split_penalty(
    left_factor_sums: &[f32],
    right_factor_sums: &[f32],
    leaf_left: &[f32],
    leaf_right: &[f32],
    factor_penalty: f32,
    row_count: usize,
) -> f32 {
    if factor_penalty == 0.0 || row_count == 0 {
        return 0.0;
    }
    debug_assert_eq!(left_factor_sums.len(), right_factor_sums.len());
    debug_assert_eq!(leaf_left.len(), leaf_right.len());
    let mut penalty_sum = 0.0_f32;
    for k in 0..leaf_left.len() {
        let lv = leaf_left[k];
        let rv = leaf_right[k];
        let mut norm_sq = 0.0_f32;
        for i in 0..left_factor_sums.len() {
            let load = left_factor_sums[i] * lv + right_factor_sums[i] * rv;
            norm_sq += load * load;
        }
        penalty_sum += norm_sq;
    }
    factor_penalty * penalty_sum / row_count as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_output_histogram_layout_is_feature_bin_output_major() {
        // (n_features=2, n_bins=4, n_outputs=3)
        let h = MultiOutputHistogram::new(2, 4, 3);
        assert_eq!(h.len_flat(), 2 * 4 * 3 * 2); // *2 for (grad, hess)
        // Index for (feature=1, bin=2, output=0, GRAD) should be unique
        let idx_g = h.idx(1, 2, 0, HistComponent::Grad);
        let idx_h = h.idx(1, 2, 0, HistComponent::Hess);
        assert_ne!(idx_g, idx_h);
        assert!(idx_g < h.len_flat() && idx_h < h.len_flat());
    }

    #[test]
    fn build_kernel_accumulates_per_output_grad_hess() {
        // 3 rows, 1 feature, 4 bins (incl. missing=3), 2 outputs.
        let bins: Vec<u8> = vec![0, 1, 0]; // row → bin
        // grads/hess interleaved per output: [g0_r0, g1_r0, g0_r1, g1_r1, g0_r2, g1_r2]
        let grads = [1.0_f32, 10.0, 2.0, 20.0, 3.0, 30.0];
        let hess = [0.1_f32, 1.0, 0.2, 2.0, 0.3, 3.0];

        let mut h = MultiOutputHistogram::new(1, 4, 2);
        build_multi_output_histogram_inplace(
            &mut h, /*feature=*/ 0, &bins, &grads, &hess, /*n_outputs=*/ 2,
        );

        // Output 0, bin 0 should aggregate rows 0+2 → g=4.0, h=0.4
        let i = h.idx(0, 0, 0, HistComponent::Grad);
        assert!((h.data()[i] - 4.0).abs() < 1e-6);
        let i = h.idx(0, 0, 0, HistComponent::Hess);
        assert!((h.data()[i] - 0.4).abs() < 1e-6);

        // Output 1, bin 1 should aggregate row 1 only → g=20.0, h=2.0
        let i = h.idx(0, 1, 1, HistComponent::Grad);
        assert!((h.data()[i] - 20.0).abs() < 1e-6);
    }

    fn set(
        h: &mut MultiOutputHistogram,
        f: usize,
        b: usize,
        k: usize,
        comp: HistComponent,
        v: f32,
    ) {
        let i = h.idx(f, b, k, comp);
        h.data_mut()[i] = v;
    }

    #[test]
    fn subtract_yields_other_child_for_all_outputs() {
        let mut parent = MultiOutputHistogram::new(1, 4, 2);
        let mut left = MultiOutputHistogram::new(1, 4, 2);

        // Populate parent and left with synthetic data.
        for b in 0..4 {
            for k in 0..2 {
                set(
                    &mut parent,
                    0,
                    b,
                    k,
                    HistComponent::Grad,
                    (b * 10 + k + 1) as f32,
                );
                set(
                    &mut parent,
                    0,
                    b,
                    k,
                    HistComponent::Hess,
                    (b + k + 1) as f32 * 0.5,
                );
                set(&mut left, 0, b, k, HistComponent::Grad, (b * 3 + k) as f32);
                set(
                    &mut left,
                    0,
                    b,
                    k,
                    HistComponent::Hess,
                    (b + k) as f32 * 0.2,
                );
            }
        }

        let right = subtract_multi_output_histogram(&parent, &left);

        // Spot-check: right.grad[b=2, k=1] = parent - left
        //   parent = b*10 + k + 1 = 22, left = b*3 + k = 7 → 15
        let i = right.idx(0, 2, 1, HistComponent::Grad);
        let v = right.data()[i];
        assert!((v - 15.0).abs() < 1e-6, "got {v}");
    }

    #[test]
    fn multi_output_split_gain_sums_per_output_scalar_gain() {
        // Single feature, 2 bins, 2 outputs.
        // Each output: G_L=2, H_L=1, G_R=-2, H_R=1, λ=0
        //   gain = 2²/1 + (-2)²/1 − 0²/2 = 4 + 4 - 0 = 8 per output
        // total = 16
        let mut h = MultiOutputHistogram::new(1, 2, 2);
        // bin 0
        set(&mut h, 0, 0, 0, HistComponent::Grad, 2.0);
        set(&mut h, 0, 0, 0, HistComponent::Hess, 1.0);
        set(&mut h, 0, 0, 1, HistComponent::Grad, 2.0);
        set(&mut h, 0, 0, 1, HistComponent::Hess, 1.0);
        // bin 1
        set(&mut h, 0, 1, 0, HistComponent::Grad, -2.0);
        set(&mut h, 0, 1, 0, HistComponent::Hess, 1.0);
        set(&mut h, 0, 1, 1, HistComponent::Grad, -2.0);
        set(&mut h, 0, 1, 1, HistComponent::Hess, 1.0);

        let total_gain = compute_multi_output_split_gain(
            &h, /*feature=*/ 0, /*threshold_bin=*/ 0, /*lambda_l2=*/ 0.0,
            /*eps=*/ 0.0,
        );
        assert!((total_gain - 16.0).abs() < 1e-5, "got {total_gain}");
    }

    #[test]
    fn grad_sq_accumulate_and_subtract_round_trip() {
        // 3 rows, 1 feature, 4 bins (incl. missing=3), 2 outputs. Mirrors
        // `build_kernel_accumulates_per_output_grad_hess` but for the
        // parallel grad_sq buffer (no *2 component axis).
        let bins: Vec<u8> = vec![0, 1, 0];
        let grads = [1.0_f32, 10.0, 2.0, 20.0, 3.0, 30.0];
        let n_bins = 4;
        let n_outputs = 2;
        let feature = 0_usize;
        let gsq_idx = |bin: usize, output: usize| (feature * n_bins + bin) * n_outputs + output;
        let mut parent = vec![0.0_f32; n_bins * n_outputs];
        accumulate_multi_output_grad_sq_inplace(
            &mut parent,
            n_bins,
            n_outputs,
            feature,
            &bins,
            &grads,
        );
        // Output 0, bin 0 aggregates rows 0+2 -> 1^2 + 3^2 = 10.
        assert!((parent[gsq_idx(0, 0)] - 10.0).abs() < 1e-6);
        // Output 1, bin 1 aggregates row 1 only -> 20^2 = 400.
        assert!((parent[gsq_idx(1, 1)] - 400.0).abs() < 1e-6);

        // Subtract a "left child" that only saw row 2 (bin 0).
        let mut left = vec![0.0_f32; n_bins * n_outputs];
        accumulate_multi_output_grad_sq_inplace(
            &mut left,
            n_bins,
            n_outputs,
            feature,
            &[0_u8],
            &[3.0_f32, 30.0],
        );
        let mut right = parent.clone();
        subtract_multi_output_grad_sq(&mut right, &left);
        // Output 0, bin 0: parent(10.0) - left(9.0) = 1.0 (row 0's 1^2).
        assert!((right[gsq_idx(0, 0)] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn joint_dro_robust_split_gain_uses_parent_totals_not_sum_of_children() {
        // v0.10.5 follow-up (review 3.3): pin the parent-baseline invariant
        // for `compute_multi_output_split_gain_dro` against an INDEPENDENT
        // reference computed directly from `core::leaf_gain_term`, and prove
        // the fixture is strong enough to distinguish "parent from totals"
        // from the (buggy) "parent = sum of children" alternative.
        //
        // 1 output, 2 bins. Asymmetric per-side grad/grad_sq so all three
        // effective gradients are nonzero and eff(parent) != eff(l) + eff(r).
        use alloygbm_core::{DroConfig, DroMetric};

        let mut hist = MultiOutputHistogram::new(1, 2, 1);
        set(&mut hist, 0, 0, 0, HistComponent::Grad, 8.0);
        set(&mut hist, 0, 0, 0, HistComponent::Hess, 4.0);
        set(&mut hist, 0, 1, 0, HistComponent::Grad, 1.0);
        set(&mut hist, 0, 1, 0, HistComponent::Hess, 4.0);
        let grad_sq = vec![21.6_f32, 4.025_f32]; // [(f=0,b=0,k=0), (f=0,b=1,k=0)]

        let dro = DroConfig {
            radius: 0.1,
            metric: DroMetric::Wasserstein,
        };
        let lambda_l1 = 0.0_f32;
        let lambda_l2 = 0.7_f32;

        let gain = compute_multi_output_split_gain_dro(
            &hist,
            &grad_sq,
            /*feature=*/ 0,
            /*threshold_bin=*/ 0,
            lambda_l1,
            lambda_l2,
            Some(&dro),
        );

        // Independent reference: lgt(bin0) + lgt(bin1) - lgt(totals), where
        // `cnt` mirrors this module's own `morph_count_proxy(hess_sum)`.
        let lgt = |g: f32, h: f32, gsq: f32, cnt: u32| {
            alloygbm_core::leaf_gain_term(g, h, gsq, cnt, lambda_l1, lambda_l2, Some(&dro))
        };
        let cnt = morph_count_proxy;
        let expected = lgt(8.0, 4.0, 21.6, cnt(4.0)) + lgt(1.0, 4.0, 4.025, cnt(4.0))
            - lgt(9.0, 8.0, 25.625, cnt(8.0));
        assert!(
            (gain - expected).abs() < 1e-5,
            "gain {gain} != reference {expected}"
        );

        // The fixture must actually distinguish the correct parent-from-totals
        // baseline from the buggy "parent = sum of children" alternative
        // (which would cancel out to exactly the sum of the two child terms).
        let sum_of_children = lgt(8.0, 4.0, 21.6, cnt(4.0)) + lgt(1.0, 4.0, 4.025, cnt(4.0));
        assert!(
            (expected - sum_of_children).abs() > 1e-4,
            "fixture too weak to distinguish parent-baseline from sum-of-children"
        );
    }

    #[test]
    fn multi_output_fisher_sort_finds_optimal_binary_partition() {
        // 3 categories, 2 outputs. Categories 0 and 2 share the same
        // output-0 score (-2 / 1 = -2.0); category 1 has a different
        // score (+2 / 1 = +2.0). Fisher-sort places [0, 2] on the
        // low-score side (left) and [1] on the high-score side (right).
        let mut h = MultiOutputHistogram::new(1, 4, 2); // 1 feature, 4 bins, 2 outputs
        let writes = [
            (0_usize, 0_usize, -2.0_f32, 1.0_f32),
            (0, 1, 1.0, 1.0),
            (1, 0, 2.0, 1.0),
            (1, 1, -1.0, 1.0),
            (2, 0, -2.0, 1.0),
            (2, 1, 1.0, 1.0),
        ];
        for (bin, k, g, hess) in writes {
            let gi = h.idx(0, bin, k, HistComponent::Grad);
            let hi = h.idx(0, bin, k, HistComponent::Hess);
            h.data_mut()[gi] = g;
            h.data_mut()[hi] = hess;
        }
        let result = find_best_multi_output_categorical_split(
            &h, /*feature=*/ 0, /*num_categories=*/ 3, /*lambda_l2=*/ 0.0,
            /*eps=*/ 1e-6,
        )
        .expect("split found");
        // The Fisher partition must put 0 and 2 together (same output-0 score).
        let bit0 = result.left_bitset & 1;
        let bit1 = (result.left_bitset >> 1) & 1;
        let bit2 = (result.left_bitset >> 2) & 1;
        assert_eq!(bit0, bit2, "cats 0 and 2 must share a side");
        assert_ne!(bit0, bit1, "cat 1 must be on the opposite side from cat 0");
        assert!(
            result.gain > 0.0,
            "expected positive gain, got {}",
            result.gain
        );
        assert_eq!(result.n_categories, 3);
    }

    #[test]
    fn multi_output_fisher_sort_returns_none_for_single_category() {
        let h = MultiOutputHistogram::new(1, 4, 2);
        assert!(
            find_best_multi_output_categorical_split(&h, 0, 1, 0.0, 1e-6).is_none(),
            "single-category feature can't be split"
        );
    }

    #[test]
    fn multi_output_morph_gain_in_warmup_matches_standard_gain() {
        // v0.10.4: at iteration < morph_warmup_iters, morph gain MUST equal
        // the standard K-output gain so warmup is byte-equivalent to the
        // non-morph path. Mirrors the single-output warmup-byte-equivalence
        // guarantee in crates/backend_cpu/src/morph.rs.
        use alloygbm_core::{MorphConfig, MorphPrecomputed};
        let mut h = MultiOutputHistogram::new(1, 4, 2);
        for b in 0..3 {
            for k in 0..2 {
                set(&mut h, 0, b, k, HistComponent::Grad, (b * 2 + k + 1) as f32);
                set(&mut h, 0, b, k, HistComponent::Hess, 1.0_f32);
            }
        }
        let cfg = MorphConfig::default(); // morph_warmup_iters = 5
        let pre = MorphPrecomputed::for_iteration(0, 100, &cfg);
        let grad_means = vec![0.0_f32; 2];
        let grad_stds = vec![1.0_f32; 2];
        let morph_gain = compute_multi_output_split_gain_morph(
            &h,
            0,
            1,
            0.0,
            1e-6,
            &cfg,
            &pre,
            0,
            100,
            &grad_means,
            &grad_stds,
        );
        let standard_gain = compute_multi_output_split_gain(&h, 0, 1, 0.0, 1e-6);
        assert!(
            (morph_gain - standard_gain).abs() < 1e-5,
            "morph in warmup must match standard: morph={morph_gain} standard={standard_gain}"
        );
    }

    #[test]
    fn multi_output_morph_gain_post_warmup_differs_from_standard() {
        // After warmup, the info-score blend should produce a measurably
        // different gain than the pure XGBoost gain. Proves the morph
        // branch is reached and contributes.
        use alloygbm_core::{MorphConfig, MorphPrecomputed};
        let mut h = MultiOutputHistogram::new(1, 4, 2);
        for b in 0..3 {
            for k in 0..2 {
                set(&mut h, 0, b, k, HistComponent::Grad, (b * 2 + k + 1) as f32);
                set(&mut h, 0, b, k, HistComponent::Hess, 1.0_f32);
            }
        }
        let cfg = MorphConfig {
            morph_warmup_iters: 2,
            info_score_weight: 0.5,
            ..MorphConfig::default()
        };
        let pre = MorphPrecomputed::for_iteration(10, 100, &cfg);
        let grad_means = vec![0.5_f32; 2];
        let grad_stds = vec![1.0_f32; 2];
        let morph_gain = compute_multi_output_split_gain_morph(
            &h,
            0,
            1,
            0.0,
            1e-6,
            &cfg,
            &pre,
            10,
            100,
            &grad_means,
            &grad_stds,
        );
        let standard_gain = compute_multi_output_split_gain(&h, 0, 1, 0.0, 1e-6);
        assert!(
            (morph_gain - standard_gain).abs() > 1e-3,
            "morph post-warmup should differ from standard: morph={morph_gain} standard={standard_gain}"
        );
    }

    #[test]
    fn multi_output_morph_gain_is_invariant_to_gradient_scale() {
        use alloygbm_core::{MorphConfig, MorphPrecomputed};
        let mut histogram = MultiOutputHistogram::new(1, 3, 1);
        for (bin, gradient) in [3.0_f32, -1.0, 0.5].into_iter().enumerate() {
            let grad_idx = histogram.idx(0, bin, 0, HistComponent::Grad);
            let hess_idx = histogram.idx(0, bin, 0, HistComponent::Hess);
            histogram.data_mut()[grad_idx] = gradient;
            histogram.data_mut()[hess_idx] = 1.0;
        }
        let cfg = MorphConfig {
            morph_warmup_iters: 0,
            balance_penalty: false,
            ..MorphConfig::default()
        };
        let pre = MorphPrecomputed::for_iteration(30, 100, &cfg);
        let base = compute_multi_output_split_gain_morph(
            &histogram,
            0,
            0,
            0.0,
            1e-6,
            &cfg,
            &pre,
            30,
            100,
            &[0.1],
            &[0.5],
        );

        let mut scaled_histogram = histogram.clone();
        for bin in 0..scaled_histogram.n_bins {
            let grad_idx = scaled_histogram.idx(0, bin, 0, HistComponent::Grad);
            scaled_histogram.data_mut()[grad_idx] *= 10.0;
        }
        let scaled = compute_multi_output_split_gain_morph(
            &scaled_histogram,
            0,
            0,
            0.0,
            1e-6,
            &cfg,
            &pre,
            30,
            100,
            &[1.0],
            &[5.0],
        );

        assert!(
            (base - scaled).abs() < 1e-6,
            "joint MorphBoost gain must be independent of gradient units: base={base}, scaled={scaled}"
        );
    }

    #[test]
    fn multi_output_morph_balance_penalty_is_monotonic_and_continuous() {
        use alloygbm_core::{MorphConfig, MorphPrecomputed};
        let cfg_off = MorphConfig {
            morph_warmup_iters: 0,
            balance_penalty: false,
            ..MorphConfig::default()
        };
        let cfg_on = MorphConfig {
            morph_warmup_iters: 0,
            balance_penalty: true,
            ..MorphConfig::default()
        };
        let pre_off = MorphPrecomputed::for_iteration(30, 100, &cfg_off);
        let pre_on = MorphPrecomputed::for_iteration(30, 100, &cfg_on);

        let penalty_for_left_hess = |left_h: f32| -> f32 {
            let mut h = MultiOutputHistogram::new(1, 2, 1);
            let gi0 = h.idx(0, 0, 0, HistComponent::Grad);
            let hi0 = h.idx(0, 0, 0, HistComponent::Hess);
            let gi1 = h.idx(0, 1, 0, HistComponent::Grad);
            let hi1 = h.idx(0, 1, 0, HistComponent::Hess);
            h.data_mut()[gi0] = 1.0;
            h.data_mut()[hi0] = left_h;
            h.data_mut()[gi1] = -1.0;
            h.data_mut()[hi1] = 100.0 - left_h;
            let on = compute_multi_output_split_gain_morph(
                &h,
                0,
                0,
                1.0,
                1e-6,
                &cfg_on,
                &pre_on,
                30,
                100,
                &[0.0],
                &[1.0],
            );
            let off = compute_multi_output_split_gain_morph(
                &h,
                0,
                0,
                1.0,
                1e-6,
                &cfg_off,
                &pre_off,
                30,
                100,
                &[0.0],
                &[1.0],
            );
            on - off
        };
        let p01 = penalty_for_left_hess(1.0);
        let p05 = penalty_for_left_hess(5.0);
        let p09 = penalty_for_left_hess(9.0);
        let p10 = penalty_for_left_hess(10.0);
        assert!(
            p01 < p05 && p05 < p09 && p09 < p10,
            "expected monotonic balance penalty: p01={p01}, p05={p05}, p09={p09}, p10={p10}"
        );
        assert_eq!(p10, 0.0);
    }

    #[test]
    fn multi_output_morph_categorical_in_warmup_matches_standard() {
        // Warmup byte-equivalence for the categorical Fisher-sort variant.
        use alloygbm_core::{MorphConfig, MorphPrecomputed};
        let mut h = MultiOutputHistogram::new(1, 4, 2);
        let writes = [
            (0_usize, 0_usize, -2.0_f32, 1.0_f32),
            (0, 1, 1.0, 1.0),
            (1, 0, 2.0, 1.0),
            (1, 1, -1.0, 1.0),
            (2, 0, -2.0, 1.0),
            (2, 1, 1.0, 1.0),
        ];
        for (bin, k, g, hess) in writes {
            let gi = h.idx(0, bin, k, HistComponent::Grad);
            let hi = h.idx(0, bin, k, HistComponent::Hess);
            h.data_mut()[gi] = g;
            h.data_mut()[hi] = hess;
        }
        let cfg = MorphConfig::default();
        let pre = MorphPrecomputed::for_iteration(0, 100, &cfg);
        let grad_means = vec![0.0_f32; 2];
        let grad_stds = vec![1.0_f32; 2];
        let std_result = find_best_multi_output_categorical_split(&h, 0, 3, 0.0, 1e-6)
            .expect("standard split found");
        let morph_result = find_best_multi_output_categorical_split_morph(
            &h,
            0,
            3,
            0.0,
            1e-6,
            &cfg,
            &pre,
            0,
            100,
            &grad_means,
            &grad_stds,
        )
        .expect("morph split found");
        assert_eq!(
            std_result.left_bitset, morph_result.left_bitset,
            "warmup must pick same partition: std={} morph={}",
            std_result.left_bitset, morph_result.left_bitset
        );
    }

    #[test]
    fn multi_output_fisher_sort_returns_none_when_no_signal() {
        // All categories have identical (g, h) per output → no gain.
        let mut h = MultiOutputHistogram::new(1, 4, 2);
        for cat in 0..3 {
            for ko in 0..2 {
                let gi = h.idx(0, cat, ko, HistComponent::Grad);
                let hi = h.idx(0, cat, ko, HistComponent::Hess);
                h.data_mut()[gi] = 1.0;
                h.data_mut()[hi] = 1.0;
            }
        }
        // All categories have same score → any partition has zero gain.
        let result = find_best_multi_output_categorical_split(&h, 0, 3, 0.0, 1e-6);
        // Either None (best_prefix never updated) or gain exactly 0.0.
        if let Some(r) = result {
            assert!(
                r.gain.abs() < 1e-5,
                "expected ~0 gain on uniform fixture, got {}",
                r.gain
            );
        }
    }

    #[test]
    fn multi_output_categorical_split_penalty_scores_each_prefix() {
        let bins = vec![0_u8, 1, 2];
        let grads = vec![-3.0_f32, -1.0, 3.0];
        let hess = vec![1.0_f32, 1.0, 1.0];
        let mut hist = MultiOutputHistogram::new(1, 4, 1);
        build_multi_output_histogram_inplace(&mut hist, 0, &bins, &grads, &hess, 1);

        let raw =
            find_best_multi_output_categorical_split(&hist, 0, 3, 0.0, 1e-6).expect("raw split");
        assert_eq!(raw.left_bitset, 0b011);

        let binned = alloygbm_core::BinnedMatrix::new(3, 1, 2, bins).expect("binned matrix");
        let exposures =
            alloygbm_core::FactorExposureMatrix::new(3, 1, vec![1.0, 3.0, 0.0]).unwrap();
        let rows = vec![0_u32, 1, 2];
        let penalized = find_best_multi_output_categorical_split_with_factor_penalty(
            &hist,
            0,
            3,
            0.0,
            1e-6,
            Some(MultiOutputCategoricalFactorPenaltyContext {
                binned_matrix: &binned,
                exposures: &exposures,
                row_indices: &rows,
                factor_penalty: 1.0,
                lambda_l1: 0.0,
                dro_config: None,
            }),
        )
        .expect("penalized split");

        assert_eq!(penalized.left_bitset, 0b001);
        assert!(penalized.gain < raw.gain);
    }

    #[test]
    fn factor_split_penalty_zero_when_penalty_zero() {
        let p = compute_multi_output_factor_split_penalty(
            &[1.0, 2.0],
            &[3.0, 4.0],
            &[0.5, 0.25],
            &[0.1, 0.2],
            0.0,
            10,
        );
        assert_eq!(p, 0.0);
    }

    #[test]
    fn factor_split_penalty_zero_when_row_count_zero() {
        let p = compute_multi_output_factor_split_penalty(
            &[1.0, 2.0],
            &[3.0, 4.0],
            &[0.5, 0.25],
            &[0.1, 0.2],
            0.5,
            0,
        );
        assert_eq!(p, 0.0);
    }

    #[test]
    fn factor_split_penalty_matches_hand_computation() {
        // 1 factor, 2 outputs, row_count=4.
        // left_sum = 2.0, right_sum = -1.0.
        // leaf_left  = [0.5, 0.25]
        // leaf_right = [0.1, 0.2]
        // Output 0: load = 2.0 * 0.5 + (-1.0) * 0.1 = 0.9 → norm² = 0.81
        // Output 1: load = 2.0 * 0.25 + (-1.0) * 0.2 = 0.3 → norm² = 0.09
        // total norm² = 0.90; penalty = 0.5 * 0.90 / 4 = 0.1125
        let p = compute_multi_output_factor_split_penalty(
            &[2.0],
            &[-1.0],
            &[0.5, 0.25],
            &[0.1, 0.2],
            0.5,
            4,
        );
        assert!((p - 0.1125_f32).abs() < 1e-6, "got {p}");
    }

    #[test]
    #[ignore = "release-mode MorphBoost profiling"]
    fn benchmark_joint_morph_counts() {
        use alloygbm_core::{MorphConfig, MorphPrecomputed};
        use std::hint::black_box;
        use std::time::Instant;

        fn best_threshold(
            gradients: &[f32],
            hessians: &[f32],
            counts: &[u32],
            config: &MorphConfig,
            precomputed: &MorphPrecomputed,
        ) -> usize {
            let parent_gradient: f32 = gradients.iter().sum();
            let parent_hessian: f32 = hessians.iter().sum();
            let parent_count: u32 = counts.iter().sum();
            let mut left_gradient = 0.0;
            let mut left_hessian = 0.0;
            let mut left_count = 0_u32;
            let mut best_gain = f32::NEG_INFINITY;
            let mut best_threshold = 0;
            for threshold in 0..gradients.len() - 1 {
                left_gradient += gradients[threshold];
                left_hessian += hessians[threshold];
                left_count += counts[threshold];
                let gain = morph_gain_per_output(
                    parent_gradient,
                    parent_hessian,
                    parent_count,
                    left_gradient,
                    left_hessian,
                    left_count,
                    parent_gradient - left_gradient,
                    parent_hessian - left_hessian,
                    parent_count - left_count,
                    0.1,
                    1e-6,
                    config,
                    precomputed,
                    50,
                    100,
                    0.0,
                    1.0,
                );
                if gain > best_gain {
                    best_gain = gain;
                    best_threshold = threshold;
                }
            }
            black_box(best_gain);
            best_threshold
        }

        let config = MorphConfig {
            morph_warmup_iters: 0,
            ..MorphConfig::default()
        };
        let precomputed = MorphPrecomputed::for_iteration(50, 100, &config);
        let mut fixtures = Vec::new();
        let mut ordering_matches = 0;
        for seed in 0..5_u32 {
            let mut state = 0x9E37_79B9_u32 ^ seed;
            let mut gradients = Vec::with_capacity(64);
            let mut hessians = Vec::with_capacity(64);
            let mut exact_counts = Vec::with_capacity(64);
            for _ in 0..64 {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                gradients.push(((state >> 8) as i16 as f32) / 8192.0);
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                hessians.push(0.05 + (state % 850) as f32 / 1_000.0);
                exact_counts.push(2 + state % 19);
            }
            let proxy_counts: Vec<u32> = hessians
                .iter()
                .map(|&hessian| morph_count_proxy(hessian))
                .collect();
            let proxy = best_threshold(&gradients, &hessians, &proxy_counts, &config, &precomputed);
            let exact = best_threshold(&gradients, &hessians, &exact_counts, &config, &precomputed);
            ordering_matches += usize::from(proxy == exact);
            fixtures.push((gradients, hessians, proxy_counts));
        }
        println!("benchmark_joint_morph_counts: ordering_matches={ordering_matches}/5");

        for _ in 0..3 {
            for (gradients, hessians, counts) in &fixtures {
                black_box(best_threshold(
                    gradients,
                    hessians,
                    counts,
                    &config,
                    &precomputed,
                ));
            }
        }
        for _ in 0..7 {
            let started = Instant::now();
            for _ in 0..1_024 {
                for (gradients, hessians, counts) in &fixtures {
                    black_box(best_threshold(
                        gradients,
                        hessians,
                        counts,
                        &config,
                        &precomputed,
                    ));
                }
            }
            let ns_per_iter = started.elapsed().as_nanos() as f64 / (1_024.0 * 5.0);
            println!("benchmark_joint_morph_counts: ns_per_iter={ns_per_iter:.2}");
        }
    }

    #[test]
    fn prefix_numeric_scan_matches_reference_for_standard_dro_and_morph() {
        use alloygbm_core::{DroConfig, DroMetric, MorphConfig, MorphPrecomputed};
        let n_bins = 256;
        let n_outputs = 3;
        let mut hist = MultiOutputHistogram::new(2, n_bins, n_outputs);
        let mut grad_sq = vec![0.0_f32; 2 * n_bins * n_outputs];
        // Populate sparse bins including bin 0, interior gaps, and missing bin 255,
        // leaving trailing bins 41..255 completely empty.
        let active_bins = [0usize, 3, 7, 14, 28, 40, 255];
        let mut seed = 0x1234_5678_u32;
        let mut next_f32 = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 8) as f32 / (1u32 << 23) as f32) - 1.0
        };
        for &b in &active_bins {
            for k in 0..n_outputs {
                let g = next_f32() * 3.0;
                let h = 0.25 + next_f32().abs() * 2.0;
                let gi = hist.idx(1, b, k, HistComponent::Grad);
                let hi = hist.idx(1, b, k, HistComponent::Hess);
                hist.data_mut()[gi] = g;
                hist.data_mut()[hi] = h;
                grad_sq[(n_bins + b) * n_outputs + k] = g * g * 1.5;
            }
        }
        let max_threshold = 254;
        let lambda_l1 = 0.1;
        let lambda_l2 = 1.0;
        let eps = 1e-6;

        // Standard parity
        let mut ref_std: Option<(usize, f32)> = None;
        for t in 0..max_threshold {
            let g = compute_multi_output_split_gain(&hist, 1, t, lambda_l2, eps);
            if g > 0.0 && ref_std.is_none_or(|(_, bg)| g > bg) {
                ref_std = Some((t, g));
            }
        }
        let fast_std = find_best_multi_output_numeric_split(
            &hist,
            1,
            max_threshold,
            MultiOutputSplitCriterion::Standard { lambda_l2, eps },
            None,
        )
        .expect("standard split found");
        let (ref_t, ref_g) = ref_std.expect("ref standard split");
        assert_eq!(fast_std.threshold_bin, ref_t);
        assert!(
            (fast_std.gain - ref_g).abs() < 1e-5,
            "standard gain mismatch: fast={} ref={ref_g}",
            fast_std.gain
        );

        // DRO parity
        let dro = DroConfig {
            radius: 0.2,
            metric: DroMetric::Wasserstein,
        };
        let mut ref_dro: Option<(usize, f32)> = None;
        for t in 0..max_threshold {
            let g = compute_multi_output_split_gain_dro(
                &hist,
                &grad_sq,
                1,
                t,
                lambda_l1,
                lambda_l2,
                Some(&dro),
            );
            if g > 0.0 && ref_dro.is_none_or(|(_, bg)| g > bg) {
                ref_dro = Some((t, g));
            }
        }
        let fast_dro = find_best_multi_output_numeric_split(
            &hist,
            1,
            max_threshold,
            MultiOutputSplitCriterion::Dro {
                grad_sq: &grad_sq,
                lambda_l1,
                lambda_l2,
                dro_config: Some(&dro),
            },
            None,
        )
        .expect("dro split found");
        let (ref_t, ref_g) = ref_dro.expect("ref dro split");
        assert_eq!(fast_dro.threshold_bin, ref_t);
        assert!(
            (fast_dro.gain - ref_g).abs() < 1e-5,
            "dro gain mismatch: fast={} ref={ref_g}",
            fast_dro.gain
        );

        // Morph parity (post-warmup with balance penalty active)
        let cfg = MorphConfig {
            morph_warmup_iters: 0,
            balance_penalty: true,
            ..MorphConfig::default()
        };
        let pre = MorphPrecomputed::for_iteration(25, 100, &cfg);
        let grad_means = [-0.1_f32, 0.05, 0.2];
        let grad_stds = [0.8_f32, 1.1, 0.6];
        let mut ref_morph: Option<(usize, f32)> = None;
        for t in 0..max_threshold {
            let g = compute_multi_output_split_gain_morph(
                &hist,
                1,
                t,
                lambda_l2,
                eps,
                &cfg,
                &pre,
                25,
                100,
                &grad_means,
                &grad_stds,
            );
            if g > 0.0 && ref_morph.is_none_or(|(_, bg)| g > bg) {
                ref_morph = Some((t, g));
            }
        }
        let fast_morph = find_best_multi_output_numeric_split(
            &hist,
            1,
            max_threshold,
            MultiOutputSplitCriterion::Morph {
                lambda_l2,
                eps,
                config: &cfg,
                precomputed: &pre,
                iteration: 25,
                total_iterations: 100,
                grad_means: &grad_means,
                grad_stds: &grad_stds,
            },
            None,
        )
        .expect("morph split found");
        let (ref_t, ref_g) = ref_morph.expect("ref morph split");
        assert_eq!(fast_morph.threshold_bin, ref_t);
        assert!(
            (fast_morph.gain - ref_g).abs() < 1e-5,
            "morph gain mismatch: fast={} ref={ref_g}",
            fast_morph.gain
        );
    }
}
