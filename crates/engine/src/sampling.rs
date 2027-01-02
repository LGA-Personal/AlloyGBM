//! Deterministic row/feature sampling and GOSS helpers.
//!
//! All draws use the same stateless splitmix64-derived hash
//! ([`mixed_hash`]) as the rest of the engine — no `rand` crate
//! dependency, fully deterministic given a `seed_base` + round /
//! index pair.
//!
//! Consumers:
//!
//! * The single-output training loop calls
//!   [`select_row_indices_for_round`] each round to obtain the root
//!   `row_indices` (standard / GOSS / DART dispatch).
//! * The multiclass training loop calls
//!   [`select_row_indices_for_round_multiclass`] which shares a single
//!   mask across the K per-class gradient buffers.
//! * The joint multi-output trainer (`crates/engine/src/joint.rs`)
//!   reuses [`goss_sample_indices`] and [`mixed_hash`] directly.
//! * DART (`crates/engine/src/dart.rs`) reuses [`mixed_hash`].
//! * Feature subsampling uses [`sampled_indices`].

use std::cmp::Ordering;
use std::time::{SystemTime, UNIX_EPOCH};

use alloygbm_core::{BoostingMode, GradientPair};

pub(crate) fn sampling_seed_base(seed: u64, deterministic: bool) -> u64 {
    if deterministic {
        return seed;
    }
    let now_nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos() as u64)
        .unwrap_or(0);
    seed ^ now_nanos
}

pub(crate) fn mixed_hash(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

fn sampled_count(total_count: usize, subsample: f32) -> usize {
    ((total_count as f32) * subsample)
        .ceil()
        .max(1.0)
        .min(total_count as f32) as usize
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RoundRowSelection {
    pub(crate) selected: Vec<u32>,
    pub(crate) excluded: Vec<u32>,
}

fn round_seed_for(seed_base: u64, round_index: u64) -> u64 {
    mixed_hash(seed_base ^ round_index.wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

/// Rank key for one index: rows are ordered by a hash of (round seed, index),
/// so which rows are sampled depends only on the seed and the round -- never
/// on the thread count or on iteration order.
///
/// Indices are unique, so the (hash, index) pair is a strict total order and
/// the cut between kept and dropped rows is never ambiguous.
#[inline]
fn selection_key(round_seed: u64, index: usize) -> (u64, u32) {
    let index_seed = (index as u64).wrapping_mul(0xD6E8_FD50_89A4_7A4D);
    (mixed_hash(round_seed ^ index_seed), index as u32)
}

/// Split `0..total_count` into a kept sample of `keep_count` and its
/// complement, both in ascending index order.
///
/// The rank order is found with `select_nth_unstable` (O(n)) purely to locate
/// the pivot key; the two output lists then come from a single ascending scan.
/// The obvious alternative -- collect both halves out of the partitioned
/// buffer and sort each -- costs an O(n log n) sort of the whole index space
/// every round to recover an order the scan produces for free. Rehashing each
/// index in the scan is far cheaper than that sort.
fn sampled_index_partition(
    total_count: usize,
    subsample: f32,
    seed_base: u64,
    round_index: u64,
) -> (Vec<u32>, Vec<u32>) {
    if total_count == 0 {
        return (Vec::new(), Vec::new());
    }
    let keep_count = sampled_count(total_count, subsample);
    if keep_count >= total_count {
        return ((0..total_count as u32).collect(), Vec::new());
    }
    let round_seed = round_seed_for(seed_base, round_index);
    let hashes: Vec<u64> = (0..total_count)
        .map(|index| selection_key(round_seed, index).0)
        .collect();
    let pivot = selection_pivot(&hashes, keep_count);

    // Branch-free split: each index is written to both lists and only the
    // matching list's length advances (the sample is close to a coin flip
    // per row, so a branch here mispredicts often). Both lists come out in
    // ascending index order.
    let mut selected = vec![0_u32; keep_count + 1];
    let mut excluded = vec![0_u32; total_count - keep_count + 1];
    let mut selected_len = 0;
    let mut excluded_len = 0;
    for (index, &hash) in hashes.iter().enumerate() {
        let keep = (hash, index as u32) < pivot;
        selected[selected_len] = index as u32;
        excluded[excluded_len] = index as u32;
        selected_len += usize::from(keep);
        excluded_len += usize::from(!keep);
    }
    selected.truncate(selected_len);
    excluded.truncate(excluded_len);
    (selected, excluded)
}

/// The `keep_count`-th smallest `(hash, index)` key (0-based), i.e. the key
/// `select_nth_unstable(keep_count)` would place at `keep_count`.
///
/// Keys are bucketed by their top hash bits; only the bucket holding that
/// rank is materialized and selected within. Keys are unique, so the
/// result is exactly the pivot a full selection finds, at the cost of two
/// linear passes over the hashes instead of a selection over every key.
fn selection_pivot(hashes: &[u64], keep_count: usize) -> (u64, u32) {
    const BUCKET_BITS: u32 = 12;
    let shift = u64::BITS - BUCKET_BITS;
    let mut bucket_counts = vec![0_usize; 1 << BUCKET_BITS];
    for &hash in hashes {
        bucket_counts[(hash >> shift) as usize] += 1;
    }
    let mut rank = keep_count;
    let mut target_bucket = 0;
    for (bucket, &count) in bucket_counts.iter().enumerate() {
        if rank < count {
            target_bucket = bucket as u64;
            break;
        }
        rank -= count;
    }
    let mut bucket_keys: Vec<(u64, u32)> = hashes
        .iter()
        .enumerate()
        .filter(|&(_, &hash)| hash >> shift == target_bucket)
        .map(|(index, &hash)| (hash, index as u32))
        .collect();
    bucket_keys.select_nth_unstable(rank);
    bucket_keys[rank]
}

pub(crate) fn sampled_indices(
    total_count: usize,
    subsample: f32,
    seed_base: u64,
    round_index: u64,
) -> Vec<usize> {
    sampled_index_partition(total_count, subsample, seed_base, round_index)
        .0
        .into_iter()
        .map(|index| index as usize)
        .collect()
}

#[allow(dead_code)]
pub(crate) fn sampled_row_indices(
    row_count: usize,
    row_subsample: f32,
    seed_base: u64,
    round_index: u64,
) -> Vec<u32> {
    sampled_indices(row_count, row_subsample, seed_base, round_index)
        .into_iter()
        .map(|row_index| row_index as u32)
        .collect()
}

/// Per-round row-selection dispatcher.  Dispatches on
/// `TrainParams::boosting_mode`:
///
/// * `BoostingMode::Standard` — uniform subsampling under
///   `row_subsample`.  Byte-identical to v0.7.5.
/// * `BoostingMode::Goss` — gradient-based one-side sampling.
///   `gradients` MUST already be the post-projection gradient buffer
///   for this round; the function mutates it in place to apply the
///   `(n - top_n) / other_n` amplification on the sampled-low rows
///   (top-by-magnitude rows are *not* amplified — they appear with
///   their original gradient/hessian, exactly as in the reference
///   LightGBM implementation).  We use realized counts rather than
///   the configured `(1 - top_rate) / other_rate` symbolic form so
///   that `ceil()` rounding and the `other_n <= n - top_n` cap don't
///   bias the unbiasedness contract at small `n` (see
///   `goss_sample_indices` for details).
/// * `BoostingMode::Dart` — row-selection itself is uniform (same as
///   Standard); the dropout + normalize cycle that makes DART distinct
///   is applied separately in the iteration loop
///   (`fit_iterations_with_optional_validation_summary`) before
///   gradient computation.  See `crates/engine/src/dart.rs`.
/// * `BoostingMode::Mvs` — Minimal Variance Sampling (Ibragimov & Gusev,
///   NeurIPS 2019).  Importance-samples rows using `row_subsample` and
///   a deterministic log-spaced histogram threshold solver, reweighting
///   selected gradients/hessians in place by `1 / p`.
///
/// Returns the sorted selected and excluded row partitions for this round.
/// Multiply every row's `(grad, hess)` across all `planes` by the same
/// deterministic Bayesian bootstrap weight `(-ln(u_i))^bagging_temperature`,
/// keeping every row so era and query-group balance is preserved.
fn apply_bayesian_bootstrap_weights(
    planes: &mut [&mut [GradientPair]],
    seed_base: u64,
    round_index: u64,
    bagging_temperature: f32,
) {
    if bagging_temperature == 0.0 {
        return;
    }
    let row_count = planes.first().map_or(0, |p| p.len());
    let round_seed = round_seed_for(seed_base, round_index);
    let temp = f64::from(bagging_temperature);
    for row_index in 0..row_count {
        let h = selection_key(round_seed, row_index).0;
        let u = ((h >> 11) as f64 + 0.5) / ((1_u64 << 53) as f64);
        let w = (-u.ln()).powf(temp).clamp(1e-6, 1e6) as f32;
        for plane in planes.iter_mut() {
            plane[row_index].grad *= w;
            plane[row_index].hess *= w;
        }
    }
}

pub(crate) fn select_row_indices_for_round(
    boosting_mode: BoostingMode,
    row_count: usize,
    row_subsample: f32,
    seed_base: u64,
    round_index: u64,
    gradients: &mut [GradientPair],
) -> RoundRowSelection {
    match boosting_mode {
        BoostingMode::BayesianBootstrap {
            bagging_temperature,
        } => {
            debug_assert_eq!(gradients.len(), row_count);
            let mut planes = [gradients];
            apply_bayesian_bootstrap_weights(
                &mut planes,
                seed_base,
                round_index,
                bagging_temperature,
            );
            let all_active = planes[0].iter().all(|pair| pair.hess > 0.0);
            if all_active {
                RoundRowSelection {
                    selected: (0..row_count as u32).collect(),
                    excluded: Vec::new(),
                }
            } else {
                let mut selected = Vec::with_capacity(row_count);
                let mut excluded = Vec::new();
                for (index, pair) in planes[0].iter().enumerate() {
                    if pair.hess > 0.0 {
                        selected.push(index as u32);
                    } else {
                        excluded.push(index as u32);
                    }
                }
                RoundRowSelection { selected, excluded }
            }
        }
        BoostingMode::Mvs { reg } => {
            debug_assert_eq!(gradients.len(), row_count);
            let mut planes = [gradients];
            mvs_partition_and_reweight(&mut planes, row_subsample, reg, seed_base, round_index)
        }
        BoostingMode::Goss {
            top_rate,
            other_rate,
        } => {
            // Score rows by |gradient|.  Hessian could also be folded
            // in (e.g. `|grad| / sqrt(hess)`) but the LightGBM
            // reference uses |grad| only.
            let magnitudes: Vec<f32> = gradients.iter().map(|g| g.grad.abs()).collect();
            let selection =
                goss_index_partition(&magnitudes, top_rate, other_rate, seed_base, round_index);
            let amplification = selection.amplification;
            if (amplification - 1.0).abs() > f32::EPSILON {
                for &row in &selection.other {
                    let idx = row as usize;
                    gradients[idx].grad *= amplification;
                    gradients[idx].hess *= amplification;
                }
            }
            let mut selected = Vec::with_capacity(selection.top.len() + selection.other.len());
            selected.extend_from_slice(&selection.top);
            selected.extend_from_slice(&selection.other);
            selected.sort_unstable();
            RoundRowSelection {
                selected,
                excluded: selection.excluded,
            }
        }
        BoostingMode::Standard | BoostingMode::Dart { .. } => {
            // Every row usually has a positive hessian, and then the sample is
            // just a partition of `0..row_count`. Test that with a
            // short-circuiting scan rather than building the index list first:
            // materializing it costs a row_count-sized allocation every round
            // and is thrown away immediately in the common case.
            if gradients.iter().all(|pair| pair.hess > 0.0) {
                let (selected, excluded) =
                    sampled_index_partition(row_count, row_subsample, seed_base, round_index);
                return RoundRowSelection { selected, excluded };
            }
            let active = gradients
                .iter()
                .enumerate()
                .filter_map(|(index, pair)| (pair.hess > 0.0).then_some(index))
                .collect::<Vec<_>>();
            let (selected_positions, _) =
                sampled_index_partition(active.len(), row_subsample, seed_base, round_index);
            let selected = selected_positions
                .into_iter()
                .map(|position| active[position as usize])
                .collect::<Vec<_>>();
            let mut selected_mask = vec![false; row_count];
            for &row_index in &selected {
                selected_mask[row_index] = true;
            }
            let excluded = selected_mask
                .iter()
                .enumerate()
                .filter_map(|(index, selected)| (!selected).then_some(index))
                .collect::<Vec<_>>();
            RoundRowSelection {
                selected: selected
                    .into_iter()
                    .map(|row_index| row_index as u32)
                    .collect(),
                excluded: excluded
                    .into_iter()
                    .map(|row_index| row_index as u32)
                    .collect(),
            }
        }
    }
}

/// Multiclass variant of [`select_row_indices_for_round`].
///
/// For multiclass GOSS the per-row score is the L1 norm of the per-class
/// gradient vector: `s_i = sum_k |g_{i,k}|` (LightGBM convention).  A single
/// row mask is shared across all K class gradient buffers, and the
/// amplification factor is applied identically to every class's gradient and
/// hessian.
///
/// `class_gradient_buffers[k]` is the gradient/hessian buffer for class `k`;
/// every buffer must have length `row_count`.  Mutated in place to apply
/// amplification when GOSS is active.
pub(crate) fn select_row_indices_for_round_multiclass(
    boosting_mode: BoostingMode,
    row_count: usize,
    row_subsample: f32,
    seed_base: u64,
    round_index: u64,
    class_gradient_buffers: &mut [Vec<GradientPair>],
) -> RoundRowSelection {
    match boosting_mode {
        BoostingMode::BayesianBootstrap {
            bagging_temperature,
        } => {
            assert!(
                !class_gradient_buffers.is_empty(),
                "multiclass bayesian_bootstrap requires at least one class gradient buffer"
            );
            debug_assert!(
                class_gradient_buffers
                    .iter()
                    .all(|buf| buf.len() == row_count),
                "every class gradient buffer must have length row_count"
            );
            let mut refs: Vec<&mut [GradientPair]> = class_gradient_buffers
                .iter_mut()
                .map(Vec::as_mut_slice)
                .collect();
            apply_bayesian_bootstrap_weights(
                &mut refs,
                seed_base,
                round_index,
                bagging_temperature,
            );
            let all_active = (0..row_count)
                .all(|index| refs.iter().any(|gradients| gradients[index].hess > 0.0));
            if all_active {
                RoundRowSelection {
                    selected: (0..row_count as u32).collect(),
                    excluded: Vec::new(),
                }
            } else {
                let mut selected = Vec::with_capacity(row_count);
                let mut excluded = Vec::new();
                for index in 0..row_count {
                    if refs.iter().any(|gradients| gradients[index].hess > 0.0) {
                        selected.push(index as u32);
                    } else {
                        excluded.push(index as u32);
                    }
                }
                RoundRowSelection { selected, excluded }
            }
        }
        BoostingMode::Mvs { reg } => {
            assert!(
                !class_gradient_buffers.is_empty(),
                "multiclass MVS requires at least one class gradient buffer"
            );
            debug_assert!(
                class_gradient_buffers
                    .iter()
                    .all(|buf| buf.len() == row_count),
                "every class gradient buffer must have length row_count"
            );
            let mut refs: Vec<&mut [GradientPair]> = class_gradient_buffers
                .iter_mut()
                .map(Vec::as_mut_slice)
                .collect();
            mvs_partition_and_reweight(&mut refs, row_subsample, reg, seed_base, round_index)
        }
        BoostingMode::Goss {
            top_rate,
            other_rate,
        } => {
            let k = class_gradient_buffers.len();
            assert!(
                k > 0,
                "multiclass GOSS requires at least one class gradient buffer"
            );
            debug_assert!(
                class_gradient_buffers
                    .iter()
                    .all(|buf| buf.len() == row_count),
                "every class gradient buffer must have length row_count"
            );
            let magnitudes: Vec<f32> = (0..row_count)
                .map(|i| {
                    class_gradient_buffers
                        .iter()
                        .take(k)
                        .map(|buf| buf[i].grad.abs())
                        .sum::<f32>()
                })
                .collect();
            let selection =
                goss_index_partition(&magnitudes, top_rate, other_rate, seed_base, round_index);
            let amplification = selection.amplification;
            if (amplification - 1.0).abs() > f32::EPSILON {
                for &row in &selection.other {
                    let idx = row as usize;
                    for class_buf in class_gradient_buffers.iter_mut().take(k) {
                        let pair = &mut class_buf[idx];
                        pair.grad *= amplification;
                        pair.hess *= amplification;
                    }
                }
            }
            let mut selected = Vec::with_capacity(selection.top.len() + selection.other.len());
            selected.extend_from_slice(&selection.top);
            selected.extend_from_slice(&selection.other);
            selected.sort_unstable();
            RoundRowSelection {
                selected,
                excluded: selection.excluded,
            }
        }
        BoostingMode::Standard | BoostingMode::Dart { .. } => {
            // As in the single-output path: test for a fully active row set
            // with a short-circuiting scan instead of building the index list
            // and comparing its length, which allocates row_count entries per
            // round only to discard them in the common case.
            let all_active = (0..row_count).all(|index| {
                class_gradient_buffers
                    .iter()
                    .any(|gradients| gradients[index].hess > 0.0)
            });
            if all_active {
                let (selected, excluded) =
                    sampled_index_partition(row_count, row_subsample, seed_base, round_index);
                return RoundRowSelection { selected, excluded };
            }
            let active = (0..row_count)
                .filter(|&index| {
                    class_gradient_buffers
                        .iter()
                        .any(|gradients| gradients[index].hess > 0.0)
                })
                .collect::<Vec<_>>();
            let (selected_positions, _) =
                sampled_index_partition(active.len(), row_subsample, seed_base, round_index);
            let selected = selected_positions
                .into_iter()
                .map(|position| active[position as usize])
                .collect::<Vec<_>>();
            let mut selected_mask = vec![false; row_count];
            for &row_index in &selected {
                selected_mask[row_index] = true;
            }
            let excluded = selected_mask
                .iter()
                .enumerate()
                .filter_map(|(index, selected)| (!selected).then_some(index))
                .collect::<Vec<_>>();
            RoundRowSelection {
                selected: selected
                    .into_iter()
                    .map(|row_index| row_index as u32)
                    .collect(),
                excluded: excluded
                    .into_iter()
                    .map(|row_index| row_index as u32)
                    .collect(),
            }
        }
    }
}

/// Gradient-based One-Side Sampling (GOSS, from LightGBM).
///
/// Strategy: keep the top `top_rate` fraction of rows by
/// `|gradient_magnitude|`, then uniformly sample `other_rate` fraction
/// from the rest.  Sampled-low-gradient rows are *amplified* by
/// `(n - top_n) / other_n` at the gradient-accumulation stage so the
/// histogram statistics remain an unbiased estimator of the full-data
/// gradient sums.  We use realized counts rather than the configured
/// `(1 - top_rate) / other_rate` symbolic form because `ceil()`
/// rounding (and the `other_n <= n - top_n` cap) shifts the realized
/// fractions away from the configured ones at small `n` — the rate
/// form would double the sampled-low contribution in those edge
/// cases.  For large `n` the two forms agree (since `top_n ≈ top_rate
/// · n` and `other_n ≈ other_rate · n`).
///
/// Returns `(top_indices, other_indices, amplification)`:
///
/// * `top_indices` and `other_indices` — sorted ascending, include both kept-top
///   and sampled-low rows.  Suitable to feed
///   `NodeSlice::row_indices`.
/// * `amplification` — multiplier the caller applies to gradients and
///   hessians on the sampled-low rows (not on the kept-top rows!) to
///   preserve unbiasedness.  Always `>= 1.0`; equals `1.0` when
///   `other_rate == 0`.
///
/// The excluded side is retained internally by the round-selection
/// dispatchers; this compatibility wrapper returns only the historical
/// sampled tuple used by feature sampling, tests, and joint training.
struct GossRowSelection {
    top: Vec<u32>,
    other: Vec<u32>,
    excluded: Vec<u32>,
    amplification: f32,
}

fn goss_index_partition(
    gradient_magnitudes: &[f32],
    top_rate: f32,
    other_rate: f32,
    seed_base: u64,
    round_index: u64,
) -> GossRowSelection {
    let n = gradient_magnitudes.len();
    if n == 0 {
        return GossRowSelection {
            top: Vec::new(),
            other: Vec::new(),
            excluded: Vec::new(),
            amplification: 1.0,
        };
    }
    let top_n = ((top_rate * n as f32).ceil() as usize).max(1).min(n);
    let other_n = ((other_rate * n as f32).ceil() as usize).min(n - top_n);

    // Rank by |gradient| descending using select_nth_unstable_by.
    let mut indexed: Vec<(u32, f32)> = gradient_magnitudes
        .iter()
        .enumerate()
        .map(|(i, &g)| (i as u32, g.abs()))
        .collect();
    if top_n < n {
        // After this call indexed[..top_n] contains the top_n rows by
        // |gradient| (in arbitrary order); indexed[top_n..] contains
        // the rest.
        indexed.select_nth_unstable_by(top_n - 1, |a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
    }
    let mut top_indices: Vec<u32> = indexed[..top_n].iter().map(|(i, _)| *i).collect();

    let (mut other_indices, mut excluded_indices): (Vec<u32>, Vec<u32>) = if top_n < n {
        let mut rest_scored: Vec<(u32, u64)> = indexed[top_n..]
            .iter()
            .map(|(i, _)| {
                let seed = mixed_hash(
                    seed_base
                        ^ round_index.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        ^ (*i as u64).wrapping_mul(0xD6E8_FD50_89A4_7A4D),
                );
                (*i, seed)
            })
            .collect();
        if other_n > 0 {
            rest_scored.select_nth_unstable_by(other_n - 1, |a, b| {
                a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0))
            });
        }
        (
            rest_scored[..other_n].iter().map(|(i, _)| *i).collect(),
            rest_scored[other_n..].iter().map(|(i, _)| *i).collect(),
        )
    } else {
        (Vec::new(), Vec::new())
    };

    // Amplification uses **realized** counts (`(n - top_n) / other_n`)
    // rather than the configured rates (`(1 - top_rate) / other_rate`).
    // When `ceil()` rounding or the `other_n <= n - top_n` cap shifts the
    // realized fractions away from the configured ones — common at small
    // `n` — the rate-based form double-counts (or under-counts) the
    // sampled-low rows.  Example: `n=5`, `top_rate=0.2`, `other_rate=0.1`
    // gives `top_n=1`, `other_n=1`.  The unbiased multiplier for the
    // remaining pool of 4 rows sampled at size 1 is `4 / 1 = 4`, not
    // `(1 - 0.2) / 0.1 = 8`.  See `goss_amplification_uses_realized_counts`
    // for the contract test.
    let amplification = if other_n > 0 && top_n < n {
        (n - top_n) as f32 / other_n as f32
    } else {
        1.0
    };

    top_indices.sort_unstable();
    other_indices.sort_unstable();
    excluded_indices.sort_unstable();
    GossRowSelection {
        top: top_indices,
        other: other_indices,
        excluded: excluded_indices,
        amplification,
    }
}

pub(crate) fn goss_sample_indices(
    gradient_magnitudes: &[f32],
    top_rate: f32,
    other_rate: f32,
    seed_base: u64,
    round_index: u64,
) -> (Vec<u32>, Vec<u32>, f32) {
    let selection = goss_index_partition(
        gradient_magnitudes,
        top_rate,
        other_rate,
        seed_base,
        round_index,
    );
    (selection.top, selection.other, selection.amplification)
}

const MVS_HIST_BINS: usize = 1024;
const MVS_PROB_FLOOR_RATIO: f64 = 1e-4;

/// Deterministic Minimal Variance Sampling (Ibragimov & Gusev, NeurIPS 2019).
///
/// Assigns each row an importance weight `w_i = sqrt(sum_k (g_{i,k}^2 + lambda * h_{i,k}^2))`,
/// solves the sampling threshold `mu` via a deterministic 1024-bin log-spaced
/// histogram and 60-iteration bisection so `E[|selected|] ~= row_subsample * n`,
/// draws each row independently using a stateless `mixed_hash` Bernoulli sample,
/// and rescales selected gradients and hessians in place by `1 / p` in `f64`
/// for unbiasedness. All passes are strictly sequential for thread-count
/// determinism.
pub(crate) fn mvs_partition_and_reweight(
    planes: &mut [&mut [GradientPair]],
    row_subsample: f32,
    reg: Option<f32>,
    seed_base: u64,
    round_index: u64,
) -> RoundRowSelection {
    assert!(
        !planes.is_empty(),
        "MVS requires at least one gradient plane"
    );
    let n = planes[0].len();
    debug_assert!(
        planes.iter().all(|plane| plane.len() == n),
        "every gradient plane must share length n"
    );
    if n == 0 {
        return RoundRowSelection {
            selected: Vec::new(),
            excluded: Vec::new(),
        };
    }

    if row_subsample >= 1.0 {
        let all_active = (0..n).all(|i| planes.iter().any(|plane| plane[i].hess > 0.0));
        if all_active {
            return RoundRowSelection {
                selected: (0..n as u32).collect(),
                excluded: Vec::new(),
            };
        }
        let mut selected = Vec::with_capacity(n);
        let mut excluded = Vec::new();
        for i in 0..n {
            if planes.iter().any(|plane| plane[i].hess > 0.0) {
                selected.push(i as u32);
            } else {
                excluded.push(i as u32);
            }
        }
        return RoundRowSelection { selected, excluded };
    }

    if row_subsample <= 0.0 || !row_subsample.is_finite() {
        return RoundRowSelection {
            selected: (0..n as u32).collect(),
            excluded: Vec::new(),
        };
    }

    let f = f64::from(row_subsample);
    let p_floor = MVS_PROB_FLOOR_RATIO * f;

    // Sequential pass 1: global gradient/hessian squared sums for adaptive lambda.
    let mut sum_g2 = 0.0_f64;
    let mut sum_h2 = 0.0_f64;
    for plane in planes.iter() {
        for pair in plane.iter() {
            let g = f64::from(pair.grad);
            let h = f64::from(pair.hess);
            sum_g2 += g * g;
            sum_h2 += h * h;
        }
    }
    if !sum_g2.is_finite() || !sum_h2.is_finite() {
        return RoundRowSelection {
            selected: (0..n as u32).collect(),
            excluded: Vec::new(),
        };
    }

    let lambda = match reg {
        Some(r) => f64::from(r),
        None => (sum_g2 / sum_h2.max(1e-12)).max(1e-6),
    };

    // Sequential pass 2: per-row importance weights.
    let mut weights = vec![0.0_f64; n];
    let mut w_min_pos = f64::INFINITY;
    let mut w_max = 0.0_f64;
    for (i, w_slot) in weights.iter_mut().enumerate() {
        let mut sq = 0.0_f64;
        for plane in planes.iter() {
            let g = f64::from(plane[i].grad);
            let h = f64::from(plane[i].hess);
            sq += g * g + lambda * h * h;
        }
        let w = sq.sqrt();
        *w_slot = w;
        if w > 0.0 && w < w_min_pos {
            w_min_pos = w;
        }
        if w > w_max {
            w_max = w;
        }
    }

    let mu = if w_max > 1e-30 && w_max.is_finite() {
        let lo_floor = w_min_pos.max(w_max * 1e-15);
        let log_min = lo_floor.ln();
        let raw_log_max = (w_max * (1.0 + 1e-12)).ln();
        let log_max = if raw_log_max > log_min + 1e-12 {
            raw_log_max
        } else {
            log_min + 1e-12
        };
        let inv_log_w = (MVS_HIST_BINS - 1) as f64 / (log_max - log_min);
        let exp_log_min = log_min.exp();

        let mut hist_cnt = [0_u64; MVS_HIST_BINS + 1];
        let mut hist_sum = [0.0_f64; MVS_HIST_BINS + 1];
        for &w in &weights {
            let b = if w <= exp_log_min {
                0
            } else {
                (1 + ((w.ln() - log_min) * inv_log_w) as isize).clamp(1, MVS_HIST_BINS as isize)
                    as usize
            };
            hist_cnt[b] += 1;
            hist_sum[b] += w;
        }

        let log_step = (log_max - log_min) / (MVS_HIST_BINS - 1) as f64;
        let mut bin_w_rep = [0.0_f64; MVS_HIST_BINS + 1];
        for (b, rep) in bin_w_rep.iter_mut().enumerate() {
            *rep = if hist_cnt[b] > 0 {
                hist_sum[b] / hist_cnt[b] as f64
            } else if b == 0 {
                0.0
            } else {
                (log_min + (b as f64 - 0.5) * log_step).exp()
            };
        }

        let target = f * n as f64;
        let eval_expected = |cand_mu: f64| -> f64 {
            let mut total = 0.0_f64;
            for b in 0..=MVS_HIST_BINS {
                if hist_cnt[b] > 0 {
                    total += hist_cnt[b] as f64 * (bin_w_rep[b] / cand_mu).clamp(p_floor, 1.0);
                }
            }
            total
        };

        let lo = (w_min_pos * 0.5).clamp(f64::MIN_POSITIVE, 1e-30_f64);
        let mut hi = w_max / (f - p_floor).max(1e-12);
        if !hi.is_finite() {
            hi = f64::MAX * 0.5;
        }
        while eval_expected(hi) > target && hi < 1e200 {
            let next_hi = hi * 2.0;
            if !next_hi.is_finite() {
                break;
            }
            hi = next_hi;
        }
        let mut log_lo = lo.ln();
        let mut log_hi = hi.ln();
        if eval_expected(log_lo.exp()) <= target {
            Some(lo)
        } else if eval_expected(log_hi.exp()) >= target {
            Some(hi)
        } else {
            for _ in 0..64 {
                let log_mid = 0.5 * (log_lo + log_hi);
                let mid = log_mid.exp();
                if eval_expected(mid) > target {
                    log_lo = log_mid;
                } else {
                    log_hi = log_mid;
                }
            }
            Some((0.5 * (log_lo + log_hi)).exp())
        }
    } else {
        None
    };

    // Sequential pass 3: stateless Bernoulli draw + unbiased 1/p reweighting.
    let round_seed = round_seed_for(seed_base, round_index) ^ 0x4D56_5331_9E37_79B9_u64;
    let est_selected = ((f * n as f64).ceil() as usize).min(n);
    let mut selected = Vec::with_capacity(est_selected);
    let mut excluded = Vec::with_capacity(n.saturating_sub(est_selected));
    for (i, &w) in weights.iter().enumerate() {
        let h = mixed_hash(round_seed ^ (i as u64).wrapping_mul(0xD6E8_FD50_89A4_7A4D));
        let u = ((h >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64));
        let p = match mu {
            Some(m) if m > 0.0 => (w / m).clamp(p_floor, 1.0),
            Some(_) => 1.0,
            None => f,
        };
        if u < p {
            selected.push(i as u32);
            if p < 1.0 {
                let inv_p = 1.0 / p;
                for plane in planes.iter_mut() {
                    plane[i].grad = (f64::from(plane[i].grad) * inv_p) as f32;
                    plane[i].hess = (f64::from(plane[i].hess) * inv_p) as f32;
                }
            }
        } else {
            excluded.push(i as u32);
        }
    }

    if selected.is_empty() {
        return RoundRowSelection {
            selected: (0..n as u32).collect(),
            excluded: Vec::new(),
        };
    }

    RoundRowSelection { selected, excluded }
}

#[cfg(test)]
mod pivot_tests {
    use super::{round_seed_for, selection_key, selection_pivot};

    #[test]
    fn bucketed_pivot_matches_full_selection() {
        for total_count in [1_usize, 2, 7, 100, 4_097, 40_000] {
            for round in 0..3_u64 {
                let round_seed = round_seed_for(17, round);
                let hashes: Vec<u64> = (0..total_count)
                    .map(|index| selection_key(round_seed, index).0)
                    .collect();
                let mut keys: Vec<(u64, u32)> = (0..total_count)
                    .map(|index| selection_key(round_seed, index))
                    .collect();
                for keep_count in [0, total_count / 3, total_count.saturating_sub(1)] {
                    keys.select_nth_unstable(keep_count);
                    assert_eq!(selection_pivot(&hashes, keep_count), keys[keep_count]);
                }
            }
        }
    }

    #[test]
    fn bucketed_pivot_handles_one_crowded_bucket() {
        // Every hash shares its top bits, so the whole input lands in one bucket.
        let hashes: Vec<u64> = (0..500_u64).map(|value| (value * 7919) % 500).collect();
        let mut keys: Vec<(u64, u32)> = hashes
            .iter()
            .enumerate()
            .map(|(index, &hash)| (hash, index as u32))
            .collect();
        keys.select_nth_unstable(250);
        assert_eq!(selection_pivot(&hashes, 250), keys[250]);
    }
}

#[cfg(test)]
#[test]
fn bayesian_bootstrap_weights_are_deterministic_and_shared_across_outputs() {
    let original = vec![
        GradientPair {
            grad: 2.0,
            hess: 1.0
        };
        16_384
    ];
    let mut first = original.clone();
    apply_bayesian_bootstrap_weights(&mut [&mut first], 7, 3, 0.0);
    assert_eq!(first, original);
    let mut second = original;
    apply_bayesian_bootstrap_weights(&mut [&mut first, &mut second], 7, 3, 1.0);
    assert_eq!(first, second);
    let mean = first.iter().map(|pair| pair.hess).sum::<f32>() / first.len() as f32;
    assert!(
        (mean - 1.0).abs() < 0.03,
        "mean bootstrap weight was {mean}"
    );
}
