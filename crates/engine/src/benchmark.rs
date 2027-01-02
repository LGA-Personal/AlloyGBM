//! Benchmark-orthogonal boosting.
//!
//! Lets a model look for signal that an existing prediction set (a
//! benchmark, a submodel, a factor) does not already carry, inside the
//! boosting loop instead of by neutralizing inputs or targets beforehand.
//!
//! # What is measured
//!
//! For each benchmark column `k` the benchmark is standardized within every
//! era (weighted mean 0, weighted standard deviation 1). The *exposure* of a
//! score vector `f` to column `k` is the era-mean of the weighted within-era
//! covariance between `f` and that standardized benchmark:
//!
//! ```text
//! M_k(f) = (1/E) * sum_e cov_e(f, z_k) = sum_i a_ik * f_i,
//! a_ik   = w_i * z_ik / (W_e(i) * E)
//! ```
//!
//! Because every era's coefficients sum to zero, a constant shift of `f`
//! (or of any era) never changes `M_k`. `M_k` is linear in `f`, so a tree's
//! exposure is a linear function of its leaf values:
//! `M_k(tree) = sum_l v_l * C_kl` with `C_kl = sum_{i in leaf l} a_ik`.
//!
//! # Leaf projection
//!
//! After a tree is grown, its leaf values are moved the least possible
//! distance (measured in the Newton metric `diag(H_l + lambda)`) so that the
//! tree's exposure to every benchmark column lands inside the round's
//! covariance budget. With a zero budget this is an equality-constrained
//! Newton step and every tree, and therefore the whole ensemble, is exactly
//! orthogonal to the benchmark in the era-mean sense above.
//!
//! Exact zero covariance inside *every* era separately is not generally
//! reachable: a tree with `L` leaves has `L` free values, and there are
//! usually far more eras than leaves, so the only tree that satisfies every
//! era exactly is the empty one. The era-mean constraint is the strongest
//! constraint that keeps the tree useful; the per-era spread that remains is
//! reported by the evaluation write-up.
//!
//! # Budget
//!
//! * A schedule of caps `c_r` on the *ensemble's* era-mean correlation with
//!   the benchmark: tree `r` may only add exposure that keeps the ensemble
//!   inside `[-c_r, c_r]` (correlation is converted to exposure with the
//!   era-mean standard deviation of the ensemble including the new tree).
//!   `c = 0` is strictly orthogonal; a fixed number is a constant schedule.
//!   The cap is on the ensemble, not on each tree, because boosting keeps
//!   chasing the benchmark-aligned part of the residual: any fixed per-tree
//!   allowance adds up until the ensemble is as exposed as a plain model.
//! * Adaptive: each tree's exposure is chosen from the ensemble's current
//!   state so the ensemble, with the new tree, sits at `target_corr`.

use std::collections::HashMap;

use alloygbm_core::{BinnedMatrix, FactorExposureMatrix, GradientPair, LeafValue};
use rayon::prelude::*;

use crate::error::{EngineError, EngineResult};
use crate::round::binned_split_went_left;
use crate::split_options::{BenchmarkSplitTerms, FactorSplitContext};
use crate::tree_node::{decode_tree_node_id, left_child_node_id, right_child_node_id};
use crate::types::TrainedStump;

/// How much benchmark exposure each tree may keep.
#[derive(Debug, Clone, PartialEq)]
pub enum BenchmarkBudget {
    /// Caps on the ensemble's era-mean correlation with each benchmark
    /// column. After tree `r` (counted from 0 within this fit) the ensemble
    /// stays inside `[-cap_r, cap_r]`, `cap_r = schedule[min(r, len - 1)]`.
    /// Every value must be finite and `>= 0`; `0` keeps every tree, and so
    /// the ensemble, orthogonal. When the cap shrinks below the current
    /// correlation, trees pull the ensemble back toward the band.
    Schedule(Vec<f32>),
    /// Hold the ensemble's era-mean correlation with each benchmark column
    /// at `target_corr` (in `[-1, 1]`): every tree's exposure is set to
    /// whatever brings the ensemble, with that tree, back to the target.
    Adaptive { target_corr: f32 },
}

impl BenchmarkBudget {
    fn validate(&self) -> EngineResult<()> {
        match self {
            Self::Schedule(values) => {
                if values.is_empty() {
                    return Err(EngineError::InvalidConfig(
                        "benchmark budget schedule must not be empty".to_string(),
                    ));
                }
                if values.iter().any(|v| !v.is_finite() || *v < 0.0) {
                    return Err(EngineError::InvalidConfig(
                        "benchmark budget values must be finite and >= 0".to_string(),
                    ));
                }
            }
            Self::Adaptive { target_corr } => {
                if !target_corr.is_finite() || !(-1.0..=1.0).contains(target_corr) {
                    return Err(EngineError::InvalidConfig(
                        "benchmark target_corr must be finite and in [-1, 1]".to_string(),
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Configuration for benchmark-orthogonal boosting.
#[derive(Debug, Clone, PartialEq)]
pub struct BenchmarkOrthogonalConfig {
    /// Row-major benchmark matrix, `row_count * column_count` values.
    pub values: Vec<f32>,
    pub column_count: usize,
    /// Per-row era ids. When `None` the trainer's era ids, then the
    /// dataset's `time_index`, are used; without either the whole training
    /// set is one era.
    pub eras: Option<Vec<i64>>,
    /// Re-solve each tree's leaf values under the budget.
    pub leaf_projection: bool,
    pub budget: BenchmarkBudget,
    /// Steer the split search: before each tree, remove from the gradients
    /// the per-era benchmark direction that the budget does not allow the
    /// model to move along, so splits are found on what the benchmark misses.
    pub steer_gradients: bool,
    /// Extra split-search penalty strength by node depth (`split_penalty[d]`
    /// for depth `d`, the last value repeating). Empty or all zero: off.
    pub split_penalty: Vec<f32>,
}

impl BenchmarkOrthogonalConfig {
    pub fn validate(&self, row_count: usize) -> EngineResult<()> {
        if self.column_count == 0 {
            return Err(EngineError::InvalidConfig(
                "benchmark must have at least one column".to_string(),
            ));
        }
        let expected = row_count.checked_mul(self.column_count).ok_or_else(|| {
            EngineError::InvalidConfig("benchmark row_count * column_count overflow".to_string())
        })?;
        if self.values.len() != expected {
            return Err(EngineError::InvalidConfig(format!(
                "benchmark has {} values, expected row_count * column_count = {expected}",
                self.values.len()
            )));
        }
        if self.values.iter().any(|v| !v.is_finite()) {
            return Err(EngineError::InvalidConfig(
                "benchmark must contain only finite values".to_string(),
            ));
        }
        if self
            .split_penalty
            .iter()
            .any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err(EngineError::InvalidConfig(
                "benchmark split penalty values must be finite and >= 0".to_string(),
            ));
        }
        if let Some(eras) = &self.eras
            && eras.len() != row_count
        {
            return Err(EngineError::InvalidConfig(format!(
                "benchmark eras length {} does not match row_count {row_count}",
                eras.len()
            )));
        }
        self.budget.validate()
    }

    /// `true` when the config changes training at all.
    pub fn is_active(&self) -> bool {
        self.leaf_projection || self.steer_gradients || self.split_penalty_active()
    }

    pub fn split_penalty_active(&self) -> bool {
        self.split_penalty.iter().any(|&v| v > 0.0)
    }
}

/// What one round's projection did, for diagnostics and tests.
#[derive(Debug, Clone, PartialEq)]
pub struct BenchmarkRoundDiagnostics {
    /// Exposure of the tree as grown, per benchmark column.
    pub exposure_before: Vec<f32>,
    /// Exposure after the projection, per benchmark column.
    pub exposure_after: Vec<f32>,
    /// The budget interval the round used, per column.
    pub budget_low: Vec<f32>,
    pub budget_high: Vec<f32>,
}

/// Per-fit state: era-standardized benchmark coefficients and the budget.
#[derive(Debug, Clone)]
pub(crate) struct BenchmarkState {
    column_count: usize,
    /// `a_ik`, row-major `row_count * column_count`.
    coefficients: Vec<f64>,
    era_of_row: Vec<u32>,
    era_count: usize,
    row_weights: Option<Vec<f32>>,
    leaf_projection: bool,
    budget: BenchmarkBudget,
    split_penalty: Vec<f32>,
    /// `a_ik` as f32 for the split search; `None` when the penalty is off.
    split_exposures: Option<FactorExposureMatrix>,
    /// Era-standardized benchmark `z_ik` (row-major) for gradient steering;
    /// `None` when steering is off.
    standardized: Option<Vec<f32>>,
}

/// One round's benchmark split-penalty inputs, shared by every node.
#[derive(Debug, Clone)]
pub(crate) struct BenchmarkSplitRound<'a> {
    exposures: &'a FactorExposureMatrix,
    low: Vec<f32>,
    high: Vec<f32>,
    penalty_by_depth: &'a [f32],
    hess_total: f32,
    root_row_count: usize,
}

impl<'a> BenchmarkSplitRound<'a> {
    /// The split context for the node with heap-style `local_node_id`, or
    /// `None` when the penalty at its depth is zero.
    pub(crate) fn context_for_node<'b>(
        &'b self,
        binned_matrix: &'b BinnedMatrix,
        row_indices: &'b [u32],
        local_node_id: u32,
    ) -> Option<FactorSplitContext<'b>>
    where
        'a: 'b,
    {
        let depth = (local_node_id + 1).ilog2() as usize;
        let penalty = *self
            .penalty_by_depth
            .get(depth)
            .or(self.penalty_by_depth.last())?;
        if penalty <= 0.0 {
            return None;
        }
        // The backend computes `factor_penalty * excess^2 / node_rows`. A
        // split's exposure scales with the node's share of the rows while its
        // gain scales with the node's hessian, so the penalty is scaled by
        // `hess_total * root_rows / node_rows` overall: then `penalty = 1`
        // costs a split fully aligned with the benchmark roughly its whole
        // gain at every depth.
        Some(FactorSplitContext {
            binned_matrix,
            exposures: self.exposures,
            row_indices,
            factor_penalty: penalty * self.hess_total * self.root_row_count as f32,
            benchmark: Some(BenchmarkSplitTerms {
                low: &self.low,
                high: &self.high,
            }),
            validated: true,
        })
    }
}

impl BenchmarkState {
    pub(crate) fn new(
        config: &BenchmarkOrthogonalConfig,
        fallback_eras: Option<&[i64]>,
        sample_weights: Option<&[f32]>,
        row_count: usize,
    ) -> EngineResult<Self> {
        config.validate(row_count)?;
        if let Some(weights) = sample_weights
            && weights.len() != row_count
        {
            return Err(EngineError::ContractViolation(format!(
                "sample_weights length {} does not match row_count {row_count}",
                weights.len()
            )));
        }
        let eras = config.eras.as_deref().or(fallback_eras);
        if let Some(eras) = eras
            && eras.len() != row_count
        {
            return Err(EngineError::InvalidConfig(format!(
                "eras length {} does not match row_count {row_count}",
                eras.len()
            )));
        }
        let mut era_lookup: HashMap<i64, u32> = HashMap::new();
        let era_of_row: Vec<u32> = match eras {
            Some(eras) => eras
                .iter()
                .map(|era| {
                    let next = era_lookup.len() as u32;
                    *era_lookup.entry(*era).or_insert(next)
                })
                .collect(),
            None => vec![0; row_count],
        };
        let era_count = if eras.is_some() {
            era_lookup.len().max(1)
        } else {
            1
        };
        let m = config.column_count;
        let weight = |i: usize| sample_weights.map_or(1.0_f64, |w| f64::from(w[i]));

        let mut era_weight = vec![0.0_f64; era_count];
        let mut era_sum = vec![0.0_f64; era_count * m];
        for (i, &era) in era_of_row.iter().enumerate() {
            let e = era as usize;
            let w = weight(i);
            era_weight[e] += w;
            for k in 0..m {
                era_sum[e * m + k] += w * f64::from(config.values[i * m + k]);
            }
        }
        let mut era_mean = vec![0.0_f64; era_count * m];
        for e in 0..era_count {
            if era_weight[e] > 0.0 {
                for k in 0..m {
                    era_mean[e * m + k] = era_sum[e * m + k] / era_weight[e];
                }
            }
        }
        let mut era_var = vec![0.0_f64; era_count * m];
        for (i, &era) in era_of_row.iter().enumerate() {
            let e = era as usize;
            let w = weight(i);
            for k in 0..m {
                let d = f64::from(config.values[i * m + k]) - era_mean[e * m + k];
                era_var[e * m + k] += w * d * d;
            }
        }
        let mut era_inv_sd = vec![0.0_f64; era_count * m];
        for e in 0..era_count {
            if era_weight[e] > 0.0 {
                for k in 0..m {
                    let var = era_var[e * m + k] / era_weight[e];
                    if var > 1e-24 {
                        era_inv_sd[e * m + k] = 1.0 / var.sqrt();
                    }
                }
            }
        }
        let mut coefficients = vec![0.0_f64; row_count * m];
        let mut standardized = config.steer_gradients.then(|| vec![0.0_f32; row_count * m]);
        for i in 0..row_count {
            let e = era_of_row[i] as usize;
            if era_weight[e] <= 0.0 {
                continue;
            }
            let scale = weight(i) / (era_weight[e] * era_count as f64);
            for k in 0..m {
                let z = (f64::from(config.values[i * m + k]) - era_mean[e * m + k])
                    * era_inv_sd[e * m + k];
                coefficients[i * m + k] = scale * z;
                if let Some(zs) = standardized.as_mut() {
                    zs[i * m + k] = z as f32;
                }
            }
        }
        let split_exposures = if config.split_penalty_active() {
            Some(
                FactorExposureMatrix::new(
                    row_count,
                    m,
                    coefficients.iter().map(|&a| a as f32).collect(),
                )
                .map_err(EngineError::Core)?,
            )
        } else {
            None
        };
        Ok(Self {
            column_count: m,
            coefficients,
            era_of_row,
            era_count,
            row_weights: sample_weights.map(<[f32]>::to_vec),
            leaf_projection: config.leaf_projection,
            budget: config.budget.clone(),
            split_penalty: config.split_penalty.clone(),
            split_exposures,
            standardized,
        })
    }

    /// Remove from `gradients`, within each era, the part of each benchmark
    /// direction that the round's budget does not allow the next tree to
    /// move along. Hessians are untouched; rows with zero hessian keep zero
    /// gradient. Returns the number of columns (partly) projected out.
    pub(crate) fn steer_gradients(
        &self,
        round: usize,
        ensemble: &[f32],
        ensemble_exposure: &[f64],
        gradients: &mut [GradientPair],
        learning_rate: f32,
    ) -> EngineResult<usize> {
        let Some(z) = self.standardized.as_ref() else {
            return Ok(0);
        };
        let m = self.column_count;
        let row_count = gradients.len();
        if ensemble.len() != row_count || z.len() != row_count * m {
            return Err(EngineError::ContractViolation(
                "benchmark gradient steering inputs do not match the row count".to_string(),
            ));
        }
        // The tree fits the Newton pseudo-response `u = -g/h`. Removing a
        // share `r` of the benchmark part of `F + u` changes the exposure
        // the next tree would add from `lr * M(u)` to
        // `lr * (M(u) - r * M(F + u))`. Pick the smallest share in [0, 1]
        // that lands that inside the round's budget; the leaf projection
        // (when on) then makes the budget exact.
        let lr = f64::from(learning_rate);
        let response = regularized_response(gradients);
        let interval = self.budget_interval(round, ensemble, ensemble_exposure, |i| {
            (lr * f64::from(response[i])) as f32
        });
        let exposure_u = self.exposure(&response);
        let exposure_f = ensemble_exposure;
        let mut active = Vec::new();
        let mut remove_share = Vec::new();
        for k in 0..m {
            let (lo, hi) = interval[k];
            let added = lr * exposure_u[k];
            if added >= lo && added <= hi {
                continue;
            }
            let total = exposure_f[k] + exposure_u[k];
            if total.abs() < 1e-300 || lr <= 0.0 {
                continue;
            }
            let wanted = added.clamp(lo, hi);
            let share = ((added - wanted) / (lr * total)).clamp(0.0, 1.0);
            if share > 0.0 {
                active.push(k);
                remove_share.push(share);
            }
        }
        let s = active.len();
        if s == 0 {
            return Ok(0);
        }
        // Newton form of "fit the target's orthogonal part": the tree fits
        // the pseudo-response `u = -g/h` with weights `h`, so the new total
        // `F + u` has its benchmark part (h-weighted, per era, with an era
        // intercept) removed by subtracting `h * Z * gamma` from the
        // gradient, where `gamma` regresses `F + u = F - g/h` on `[1, Z]`.
        // For squared error this is exactly the gradient of the target
        // neutralized per era, while the model's own accidental exposure
        // stays visible to later trees.
        let e_count = self.era_count;
        let cols = s + 1; // intercept + active columns
        let mut gram = vec![0.0_f64; e_count * cols * cols];
        let mut rhs = vec![0.0_f64; e_count * cols];
        let mut basis = vec![0.0_f64; cols];
        for (i, g) in gradients.iter().enumerate() {
            if g.hess <= 0.0 {
                continue;
            }
            let e = self.era_of_row[i] as usize;
            let h = f64::from(g.hess);
            // `h * (F - g/h)`, written without dividing by a small `h`.
            let weighted_response = h * f64::from(ensemble[i]) - f64::from(g.grad);
            basis[0] = 1.0;
            for (a, &ka) in active.iter().enumerate() {
                basis[a + 1] = f64::from(z[i * m + ka]);
            }
            let gram_e = &mut gram[e * cols * cols..(e + 1) * cols * cols];
            for a in 0..cols {
                rhs[e * cols + a] += basis[a] * weighted_response;
                for b in 0..cols {
                    gram_e[a * cols + b] += h * basis[a] * basis[b];
                }
            }
        }
        let mut gamma = vec![0.0_f64; e_count * cols];
        for e in 0..e_count {
            let gram_e = &mut gram[e * cols * cols..(e + 1) * cols * cols];
            let mut r_e = rhs[e * cols..(e + 1) * cols].to_vec();
            let solved = solve_psd_dropping(gram_e, &mut r_e, cols);
            gamma[e * cols..(e + 1) * cols].copy_from_slice(&solved);
        }
        const BENCHMARK_PARALLEL_MIN_ROWS: usize = 4_096;
        let apply_row = |(i, g): (usize, &mut GradientPair)| {
            if g.hess <= 0.0 {
                return;
            }
            let e = self.era_of_row[i] as usize;
            let mut benchmark_part = 0.0_f64;
            for (a, &ka) in active.iter().enumerate() {
                benchmark_part +=
                    remove_share[a] * f64::from(z[i * m + ka]) * gamma[e * cols + a + 1];
            }
            // Removing `benchmark_part` from the pseudo-response adds
            // `h * benchmark_part` to the gradient.
            g.grad = (f64::from(g.grad) + f64::from(g.hess) * benchmark_part) as f32;
        };
        if row_count >= BENCHMARK_PARALLEL_MIN_ROWS && rayon::current_num_threads() > 1 {
            gradients.par_iter_mut().enumerate().for_each(apply_row);
        } else {
            gradients.iter_mut().enumerate().for_each(apply_row);
        }
        Ok(s)
    }

    fn is_zero_budget(&self, round: usize) -> bool {
        matches!(
            &self.budget,
            BenchmarkBudget::Schedule(schedule)
                if schedule[round.min(schedule.len() - 1)] == 0.0
        )
    }

    /// Split-penalty inputs for round `round`, or `None` when the penalty
    /// is off. The allowed interval comes from the budget with the ensemble
    /// as it stands before the tree, in unscaled (pre-learning-rate) units.
    pub(crate) fn split_round(
        &self,
        round: usize,
        ensemble: &[f32],
        ensemble_exposure: &[f64],
        learning_rate: f32,
        gradients: &[GradientPair],
        root_rows: &[u32],
    ) -> Option<BenchmarkSplitRound<'_>> {
        let exposures = self.split_exposures.as_ref()?;
        let lr = f64::from(learning_rate.max(f32::MIN_POSITIVE));
        let interval = if self.is_zero_budget(round) {
            // Strict-orthogonal budget is always [-cur, -cur], independent of
            // the tree's scale; skip computing the pseudo-response.
            self.budget_interval(round, ensemble, ensemble_exposure, |_| 0.0)
        } else {
            // The tree is not grown yet, so its scale is estimated from the
            // regularized Newton step (on round 0 the ensemble alone has none).
            let response = regularized_response(gradients);
            self.budget_interval(round, ensemble, ensemble_exposure, |i| {
                (lr * f64::from(response[i])) as f32
            })
        };
        let hess_total: f64 = root_rows
            .iter()
            .map(|&row| f64::from(gradients[row as usize].hess))
            .sum();
        Some(BenchmarkSplitRound {
            exposures,
            low: interval.iter().map(|&(lo, _)| (lo / lr) as f32).collect(),
            high: interval.iter().map(|&(_, hi)| (hi / lr) as f32).collect(),
            penalty_by_depth: &self.split_penalty,
            hess_total: hess_total as f32,
            root_row_count: root_rows.len(),
        })
    }

    pub(crate) fn leaf_projection(&self) -> bool {
        self.leaf_projection
    }

    /// `M_k(f)` for every benchmark column.
    pub(crate) fn exposure(&self, scores: &[f32]) -> Vec<f64> {
        let m = self.column_count;
        let mut out = vec![0.0_f64; m];
        for (i, &s) in scores.iter().enumerate() {
            let s = f64::from(s);
            for (k, slot) in out.iter_mut().enumerate() {
                *slot += self.coefficients[i * m + k] * s;
            }
        }
        out
    }

    /// Era-mean weighted standard deviation of `scores` (two-pass, so a
    /// large common offset does not cancel away the variance).
    #[cfg(test)]
    pub(crate) fn era_mean_sd(&self, scores: &[f32]) -> f64 {
        self.era_mean_sd_of(scores.len(), |i| scores[i])
    }

    /// [`Self::era_mean_sd`] of `score(i)` for rows `0..row_count`, without
    /// materializing the scores.
    fn era_mean_sd_of(&self, row_count: usize, score: impl Fn(usize) -> f32) -> f64 {
        let e_count = self.era_count;
        let weight = |i: usize| {
            self.row_weights
                .as_ref()
                .map_or(1.0_f64, |ws| f64::from(ws[i]))
        };
        let mut w_sum = vec![0.0_f64; e_count];
        let mut s_sum = vec![0.0_f64; e_count];
        for i in 0..row_count {
            let e = self.era_of_row[i] as usize;
            let w = weight(i);
            w_sum[e] += w;
            s_sum[e] += w * f64::from(score(i));
        }
        let mean: Vec<f64> = (0..e_count)
            .map(|e| {
                if w_sum[e] > 0.0 {
                    s_sum[e] / w_sum[e]
                } else {
                    0.0
                }
            })
            .collect();
        let mut sq_sum = vec![0.0_f64; e_count];
        for i in 0..row_count {
            let e = self.era_of_row[i] as usize;
            let d = f64::from(score(i)) - mean[e];
            sq_sum[e] += weight(i) * d * d;
        }
        let total: f64 = (0..e_count)
            .filter(|&e| w_sum[e] > 0.0)
            .map(|e| (sq_sum[e] / w_sum[e]).sqrt())
            .sum();
        total / e_count as f64
    }

    /// The exposure interval allowed for the tree grown in round `round`
    /// (counted from 0 within this fit). `ensemble` is the score before the
    /// tree and `ensemble_exposure` its [`Self::exposure`]; `tree_score(i)`
    /// is the unconstrained tree's output for row `i`.
    pub(crate) fn budget_interval(
        &self,
        round: usize,
        ensemble: &[f32],
        ensemble_exposure: &[f64],
        tree_score: impl Fn(usize) -> f32,
    ) -> Vec<(f64, f64)> {
        let combined_sd = || self.era_mean_sd_of(ensemble.len(), |i| ensemble[i] + tree_score(i));
        match &self.budget {
            BenchmarkBudget::Schedule(schedule) => {
                let cap = f64::from(schedule[round.min(schedule.len() - 1)]);
                let band = if cap == 0.0 { 0.0 } else { cap * combined_sd() };
                ensemble_exposure
                    .iter()
                    // Outside the band (the cap shrank) both ends share a
                    // sign, so the tree must pull the ensemble back in.
                    .map(|cur| (-band - cur, band - cur))
                    .collect()
            }
            BenchmarkBudget::Adaptive { target_corr } => {
                let scale = combined_sd();
                ensemble_exposure
                    .iter()
                    .map(|cur| {
                        let needed = f64::from(*target_corr) * scale - cur;
                        (needed, needed)
                    })
                    .collect()
            }
        }
    }

    /// Move this round's leaf values the least Newton-metric distance that
    /// puts the tree's benchmark exposure inside the round's budget.
    ///
    /// `ensemble` is the prediction vector before this tree and
    /// `ensemble_exposure` its [`Self::exposure`]. Leaf values are changed in
    /// place; split structure is untouched. When it returns `Some`,
    /// `candidate` holds `ensemble` plus the projected tree for every row,
    /// bit-for-bit what replaying the round's stumps onto `ensemble` gives,
    /// so the caller needs no separate replay.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn project_round(
        &self,
        stumps: &mut [TrainedStump],
        binned_matrix: &BinnedMatrix,
        gradients: &[GradientPair],
        ensemble: &[f32],
        ensemble_exposure: &[f64],
        candidate: &mut [f32],
        round: usize,
        l2_lambda: f32,
        max_abs_leaf_value: f32,
    ) -> EngineResult<Option<BenchmarkRoundDiagnostics>> {
        if stumps.is_empty() {
            return Ok(None);
        }
        let row_count = binned_matrix.row_count;
        if gradients.len() != row_count
            || ensemble.len() != row_count
            || candidate.len() != row_count
        {
            return Err(EngineError::ContractViolation(
                "benchmark projection inputs do not match the training row count".to_string(),
            ));
        }
        if stumps
            .iter()
            .any(|s| !matches!(s.left_leaf_value, LeafValue::Scalar(_)))
            || stumps
                .iter()
                .any(|s| !matches!(s.right_leaf_value, LeafValue::Scalar(_)))
        {
            return Err(EngineError::NotImplemented(
                "benchmark leaf projection supports constant leaves only".to_string(),
            ));
        }

        let tree = TreeLayout::new(stumps)?;
        // One walk gives each row's leaf and, in `candidate`, the ensemble
        // plus every split delta on its path (the terminal delta is added
        // once the leaves are projected).
        let leaf_of_row = tree.route_rows(binned_matrix, stumps, ensemble, candidate)?;
        let leaf_count = tree.terminals.len();
        let m = self.column_count;

        let v0: Vec<f64> = tree.terminal_values.iter().map(|&v| f64::from(v)).collect();
        let mut diag = vec![f64::from(l2_lambda.max(0.0)); leaf_count];
        let mut c = vec![0.0_f64; m * leaf_count]; // column-major by k: c[k * L + l]
        for i in 0..row_count {
            let l = leaf_of_row[i] as usize;
            diag[l] += f64::from(gradients[i].hess);
            for k in 0..m {
                c[k * leaf_count + l] += self.coefficients[i * m + k];
            }
        }
        let floor = diag.iter().copied().fold(0.0_f64, f64::max) * 1e-9 + 1e-12;
        for d in &mut diag {
            *d = d.max(floor);
        }

        let exposure_of = |v: &[f64]| -> Vec<f64> {
            (0..m)
                .map(|k| (0..leaf_count).map(|l| c[k * leaf_count + l] * v[l]).sum())
                .collect()
        };
        let e0 = exposure_of(&v0);
        let interval = self.budget_interval(round, ensemble, ensemble_exposure, |i| {
            tree.terminal_values[leaf_of_row[i] as usize]
        });

        let max_abs = f64::from(max_abs_leaf_value);
        let mut v = box_constrained_projection(&v0, &diag, &c, leaf_count, &interval)?;
        // A leaf pushed past the leaf-value cap is pinned at the cap and the
        // rest are projected again, so the cap does not silently break the
        // budget (unless the pinned leaves alone make it unreachable).
        if v.iter().any(|x| x.abs() > max_abs) {
            let mut pinned_v0 = v0.clone();
            let mut pinned_diag = diag.clone();
            for l in 0..leaf_count {
                if v[l].abs() > max_abs {
                    pinned_v0[l] = v[l].clamp(-max_abs, max_abs);
                    pinned_diag[l] = diag[l] * 1e12;
                }
            }
            v = box_constrained_projection(&pinned_v0, &pinned_diag, &c, leaf_count, &interval)?;
        }
        for value in &mut v {
            *value = value.clamp(-max_abs, max_abs);
            if !value.is_finite() {
                return Err(EngineError::ContractViolation(
                    "benchmark leaf projection produced a non-finite leaf value".to_string(),
                ));
            }
        }
        let e1 = exposure_of(&v);
        let new_terminals: Vec<f32> = v.iter().map(|&x| x as f32).collect();
        let terminal_deltas = tree.write_terminal_values(stumps, &new_terminals);
        candidate
            .par_iter_mut()
            .zip(leaf_of_row.par_iter())
            .for_each(|(value, &leaf)| *value += terminal_deltas[leaf as usize]);

        Ok(Some(BenchmarkRoundDiagnostics {
            exposure_before: e0.iter().map(|&x| x as f32).collect(),
            exposure_after: e1.iter().map(|&x| x as f32).collect(),
            budget_low: interval.iter().map(|&(lo, _)| lo as f32).collect(),
            budget_high: interval.iter().map(|&(_, hi)| hi as f32).collect(),
        }))
    }
}

/// Leaf values and `(column, multiplier)` for each active constraint.
type ProjectionSolution = (Vec<f64>, Vec<(usize, f64)>);

/// `argmin_v 1/2 (v - v0)' D (v - v0)` subject to `lo_k <= C_k v <= hi_k`
/// for every column `k`, with `D` diagonal. A small active-set method: it
/// adds violated columns at their nearest bound and drops active columns
/// whose multiplier has the wrong sign (the bound no longer binds).
fn box_constrained_projection(
    v0: &[f64],
    diag: &[f64],
    c: &[f64],
    leaf_count: usize,
    interval: &[(f64, f64)],
) -> EngineResult<Vec<f64>> {
    let m = interval.len();
    let exposure = |v: &[f64], k: usize| -> f64 {
        (0..leaf_count).map(|l| c[k * leaf_count + l] * v[l]).sum()
    };
    let reachable: Vec<bool> = (0..m)
        .map(|k| (0..leaf_count).any(|l| c[k * leaf_count + l] != 0.0))
        .collect();
    let mut active = vec![false; m];
    let mut targets = vec![0.0_f64; m];
    let mut v = v0.to_vec();
    for _ in 0..(4 * m + 4) {
        let mut changed = false;
        // Add violated columns at the nearest bound.
        for k in 0..m {
            if active[k] || !reachable[k] {
                continue;
            }
            let (lo, hi) = interval[k];
            let e = exposure(&v, k);
            let tol = 1e-9 * (lo.abs() + hi.abs() + e.abs()) + 1e-15;
            if e < lo - tol || e > hi + tol {
                active[k] = true;
                targets[k] = if e < lo { lo } else { hi };
                changed = true;
            }
        }
        let (solved, lambda) =
            constrained_newton_projection(v0, diag, c, leaf_count, &active, &targets)?;
        v = solved;
        // Drop active columns whose bound no longer binds. With
        // `v = v0 - D^-1 C' lambda`, an active upper bound needs
        // `lambda >= 0` and an active lower bound `lambda <= 0`; an
        // equality (`lo == hi`) always stays.
        let mut dropped = false;
        for (k, lambda_k) in lambda {
            let (lo, hi) = interval[k];
            if lo == hi {
                continue;
            }
            let at_upper = targets[k] == hi;
            if (at_upper && lambda_k < 0.0) || (!at_upper && lambda_k > 0.0) {
                active[k] = false;
                dropped = true;
            }
        }
        if dropped {
            let (solved, _) =
                constrained_newton_projection(v0, diag, c, leaf_count, &active, &targets)?;
            v = solved;
            changed = true;
        }
        if !changed {
            break;
        }
    }
    Ok(v)
}

/// Newton pseudo-response `-g / (h + 0.1 * mean h)` per row: the small
/// ridge keeps rows with a tiny hessian (confident binary rows, GLM tails)
/// from dominating, as their small weight inside a leaf would, while
/// leaving ordinary rows nearly unchanged. Rows with zero hessian get 0.
fn regularized_response(gradients: &[GradientPair]) -> Vec<f32> {
    let (sum, count) = gradients
        .iter()
        .filter(|g| g.hess > 0.0)
        .fold((0.0_f64, 0_usize), |(s, n), g| {
            (s + f64::from(g.hess), n + 1)
        });
    let mean_hess = if count > 0 { sum / count as f64 } else { 0.0 };
    let compute = |g: &GradientPair| {
        if g.hess > 0.0 {
            (-f64::from(g.grad) / (f64::from(g.hess) + 0.1 * mean_hess)) as f32
        } else {
            0.0
        }
    };
    const BENCHMARK_PARALLEL_MIN_ROWS: usize = 4_096;
    if gradients.len() >= BENCHMARK_PARALLEL_MIN_ROWS && rayon::current_num_threads() > 1 {
        gradients.par_iter().map(compute).collect()
    } else {
        gradients.iter().map(compute).collect()
    }
}

/// `argmin_v 1/2 (v - v0)' D (v - v0)` subject to `C_S v = t_S` for the
/// active columns `S`, with `D` diagonal. Returns the solution and each
/// active column's multiplier. A column whose constraint is implied by (or
/// conflicts with) the others is left out rather than solved with a huge
/// multiplier.
fn constrained_newton_projection(
    v0: &[f64],
    diag: &[f64],
    c: &[f64],
    leaf_count: usize,
    active: &[bool],
    targets: &[f64],
) -> EngineResult<ProjectionSolution> {
    let idx: Vec<usize> = (0..active.len()).filter(|&k| active[k]).collect();
    let s = idx.len();
    if s == 0 {
        return Ok((v0.to_vec(), Vec::new()));
    }
    // G = C_S D^-1 C_S', r = C_S v0 - t_S
    let mut g = vec![0.0_f64; s * s];
    let mut r = vec![0.0_f64; s];
    for (a, &ka) in idx.iter().enumerate() {
        let row_a = &c[ka * leaf_count..(ka + 1) * leaf_count];
        r[a] = row_a.iter().zip(v0).map(|(ci, vi)| ci * vi).sum::<f64>() - targets[ka];
        for (b, &kb) in idx.iter().enumerate() {
            let row_b = &c[kb * leaf_count..(kb + 1) * leaf_count];
            g[a * s + b] = (0..leaf_count).map(|l| row_a[l] * row_b[l] / diag[l]).sum();
        }
    }
    let lambda = solve_psd_dropping(&mut g, &mut r, s);
    let mut v = v0.to_vec();
    for l in 0..leaf_count {
        let mut adj = 0.0_f64;
        for (a, &ka) in idx.iter().enumerate() {
            adj += c[ka * leaf_count + l] * lambda[a];
        }
        v[l] -= adj / diag[l];
    }
    Ok((v, idx.iter().copied().zip(lambda).collect()))
}

/// Solve the symmetric positive semi-definite system `a x = b` (`n * n`,
/// row-major) by Cholesky, setting `x_j = 0` for any direction that is
/// (numerically) a combination of the earlier ones.
fn solve_psd_dropping(a: &mut [f64], b: &mut [f64], n: usize) -> Vec<f64> {
    let max_diag = (0..n).map(|i| a[i * n + i]).fold(0.0_f64, f64::max);
    let tol = max_diag * 1e-10 + 1e-300;
    let mut l = vec![0.0_f64; n * n];
    let mut kept = vec![true; n];
    for j in 0..n {
        let mut d = a[j * n + j];
        for k in 0..j {
            d -= l[j * n + k] * l[j * n + k];
        }
        if d <= tol {
            kept[j] = false;
            continue;
        }
        let d = d.sqrt();
        l[j * n + j] = d;
        for i in j + 1..n {
            let mut v = a[i * n + j];
            for k in 0..j {
                v -= l[i * n + k] * l[j * n + k];
            }
            l[i * n + j] = v / d;
        }
    }
    let mut y = vec![0.0_f64; n];
    for i in 0..n {
        if !kept[i] {
            continue;
        }
        let mut v = b[i];
        for k in 0..i {
            if kept[k] {
                v -= l[i * n + k] * y[k];
            }
        }
        y[i] = v / l[i * n + i];
    }
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        if !kept[i] {
            continue;
        }
        let mut v = y[i];
        for k in i + 1..n {
            if kept[k] {
                v -= l[k * n + i] * x[k];
            }
        }
        x[i] = v / l[i * n + i];
    }
    x
}

const TERMINAL_TAG: u32 = 1 << 31;

#[derive(Clone, Copy)]
struct LayoutNode {
    stump_index: u32,
    /// High bit clear: index into `TreeLayout::nodes`.
    /// High bit set: index into `TreeLayout::terminals` (`val & !TERMINAL_TAG`).
    left: u32,
    right: u32,
    left_delta: f32,
    right_delta: f32,
}

/// A tree's compact node layout: DFS-ordered split nodes with tagged child
/// references, avoiding heap-indexed `2 * max_local + 2` allocations.
struct TreeLayout {
    nodes: Vec<LayoutNode>,
    /// Absolute output of every split node, indexed like `nodes`.
    split_absolute: Vec<f32>,
    /// Terminal local ids, in DFS order.
    terminals: Vec<u32>,
    terminal_values: Vec<f32>,
    /// For each terminal: its parent compact node index, the stump it hangs
    /// from, and whether it is that stump's left child.
    terminal_parent: Vec<(usize, usize, bool)>,
}

impl TreeLayout {
    fn new(stumps: &[TrainedStump]) -> EngineResult<Self> {
        if stumps.len().saturating_add(1) >= TERMINAL_TAG as usize {
            return Err(EngineError::ContractViolation(
                "tree exceeds compact layout node limit".to_string(),
            ));
        }
        let mut local_to_stump: HashMap<u32, usize> = HashMap::with_capacity(stumps.len());
        for (index, stump) in stumps.iter().enumerate() {
            let (_, local) = decode_tree_node_id(stump.split.node_id);
            local_to_stump.insert(local, index);
        }
        if !local_to_stump.contains_key(&0) {
            return Err(EngineError::ContractViolation(
                "tree is missing its root split".to_string(),
            ));
        }
        let mut nodes: Vec<LayoutNode> = Vec::with_capacity(stumps.len());
        let mut split_absolute = Vec::with_capacity(stumps.len());
        let mut terminals = Vec::new();
        let mut terminal_values = Vec::new();
        let mut terminal_parent = Vec::new();
        struct StackFrame {
            local: u32,
            absolute: f32,
            parent: Option<(usize, bool)>,
        }
        let mut stack = vec![StackFrame {
            local: 0,
            absolute: 0.0,
            parent: None,
        }];
        while let Some(StackFrame {
            local,
            absolute,
            parent,
        }) = stack.pop()
        {
            let node_index = nodes.len();
            if let Some((parent_idx, is_left)) = parent {
                if is_left {
                    nodes[parent_idx].left = node_index as u32;
                } else {
                    nodes[parent_idx].right = node_index as u32;
                }
            }
            let stump_index = local_to_stump[&local];
            let stump = &stumps[stump_index];
            split_absolute.push(absolute);
            let left_delta = stump.left_leaf_value.as_scalar();
            let right_delta = stump.right_leaf_value.as_scalar();
            nodes.push(LayoutNode {
                stump_index: stump_index as u32,
                left: u32::MAX,
                right: u32::MAX,
                left_delta,
                right_delta,
            });
            for (child, delta, is_left) in [
                (left_child_node_id(local)?, left_delta, true),
                (right_child_node_id(local)?, right_delta, false),
            ] {
                let child_abs = absolute + delta;
                if local_to_stump.contains_key(&child) {
                    stack.push(StackFrame {
                        local: child,
                        absolute: child_abs,
                        parent: Some((node_index, is_left)),
                    });
                } else {
                    let tagged = TERMINAL_TAG | terminals.len() as u32;
                    if is_left {
                        nodes[node_index].left = tagged;
                    } else {
                        nodes[node_index].right = tagged;
                    }
                    terminals.push(child);
                    terminal_values.push(child_abs);
                    terminal_parent.push((node_index, stump_index, is_left));
                }
            }
        }
        Ok(Self {
            nodes,
            split_absolute,
            terminals,
            terminal_values,
            terminal_parent,
        })
    }

    /// Each row's terminal (index into `terminals`), and in `partial` the
    /// row's `ensemble` value plus the split deltas on its path, added in
    /// root-to-leaf order exactly as the round replay adds them.
    fn route_rows(
        &self,
        binned_matrix: &BinnedMatrix,
        stumps: &[TrainedStump],
        ensemble: &[f32],
        partial: &mut [f32],
    ) -> EngineResult<Vec<u32>> {
        let feature_count = binned_matrix.feature_count;
        let missing = binned_matrix.missing_bin();
        for stump in stumps {
            if stump.split.feature_index as usize >= feature_count {
                return Err(EngineError::ContractViolation(format!(
                    "split feature_index {} exceeds feature_count {feature_count}",
                    stump.split.feature_index
                )));
            }
        }
        let leaves: Vec<u32> = partial
            .par_iter_mut()
            .zip(ensemble.par_iter())
            .enumerate()
            .map(|(row, (partial, &start))| {
                let mut value = start;
                let mut node_index = 0_usize;
                loop {
                    let node = &self.nodes[node_index];
                    let stump = &stumps[node.stump_index as usize];
                    let bin = binned_matrix.bin_at(row, stump.split.feature_index as usize);
                    let (next, delta) = if binned_split_went_left(stump, bin, missing) {
                        (node.left, node.left_delta)
                    } else {
                        (node.right, node.right_delta)
                    };
                    if (next & TERMINAL_TAG) != 0 {
                        *partial = value;
                        return next & !TERMINAL_TAG;
                    }
                    value += delta;
                    node_index = next as usize;
                }
            })
            .collect();
        Ok(leaves)
    }

    /// Set every terminal's absolute output; split-node outputs stay as they
    /// were, so only the deltas into terminals change. Returns the new
    /// delta into each terminal, as written to its stump.
    fn write_terminal_values(
        &self,
        stumps: &mut [TrainedStump],
        new_terminal_values: &[f32],
    ) -> Vec<f32> {
        self.terminal_parent
            .iter()
            .zip(new_terminal_values)
            .map(|(&(node_index, stump_index, is_left), &value)| {
                let stump = &mut stumps[stump_index];
                let delta = value - self.split_absolute[node_index];
                if is_left {
                    stump.left_leaf_value = LeafValue::Scalar(delta);
                } else {
                    stump.right_leaf_value = LeafValue::Scalar(delta);
                }
                delta
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(values: Vec<f32>, eras: Vec<i64>, budget: BenchmarkBudget) -> BenchmarkState {
        let n = eras.len();
        BenchmarkState::new(
            &BenchmarkOrthogonalConfig {
                values,
                column_count: 1,
                eras: Some(eras),
                leaf_projection: true,
                budget,
                steer_gradients: false,
                split_penalty: Vec::new(),
            },
            None,
            None,
            n,
        )
        .unwrap()
    }

    #[test]
    fn exposure_ignores_constant_and_per_era_shifts() {
        let s = state(
            vec![1.0, 2.0, 3.0, 4.0, -1.0, 0.0, 5.0, 2.0],
            vec![0, 0, 0, 0, 1, 1, 1, 1],
            BenchmarkBudget::Schedule(vec![0.0]),
        );
        let f = [0.3, -0.2, 0.9, 0.1, 0.4, 0.4, -0.7, 0.2];
        let shifted: Vec<f32> = f
            .iter()
            .enumerate()
            .map(|(i, v)| v + if i < 4 { 3.0 } else { -2.0 })
            .collect();
        let a = s.exposure(&f)[0];
        let b = s.exposure(&shifted)[0];
        assert!((a - b).abs() < 1e-9, "{a} vs {b}");
    }

    #[test]
    fn exposure_of_the_benchmark_itself_is_its_era_mean_sd() {
        // Standardized within era, so M(benchmark) equals the era-mean sd.
        let b = vec![1.0, 2.0, 3.0, 4.0, 10.0, 0.0, 5.0, 5.0];
        let s = state(
            b.clone(),
            vec![0, 0, 0, 0, 1, 1, 1, 1],
            BenchmarkBudget::Schedule(vec![0.0]),
        );
        let exposure = s.exposure(&b)[0];
        let sd = s.era_mean_sd(&b);
        assert!((exposure - sd).abs() < 1e-6, "{exposure} vs {sd}");
    }

    #[test]
    fn projection_solver_hits_targets() {
        // Two constraints on four leaves.
        let v0 = [1.0, -0.5, 0.25, 2.0];
        let diag = [1.0, 2.0, 3.0, 4.0];
        let c = [0.5, -0.5, 1.0, 0.0, 0.0, 1.0, 1.0, -1.0];
        let (v, _) =
            constrained_newton_projection(&v0, &diag, &c, 4, &[true, true], &[0.0, 0.1]).unwrap();
        let e0: f64 = (0..4).map(|l| c[l] * v[l]).sum();
        let e1: f64 = (0..4).map(|l| c[4 + l] * v[l]).sum();
        assert!(e0.abs() < 1e-9);
        assert!((e1 - 0.1).abs() < 1e-9);
    }

    #[test]
    fn box_projection_releases_a_bound_that_stops_binding() {
        // Two nearly collinear columns: fixing the first at its upper bound
        // brings the second inside its interval, so it must not be pinned.
        let v0 = [2.0, -1.0, 0.5];
        let diag = [1.0, 1.0, 1.0];
        let c = [1.0, -1.0, 0.0, 1.0, -0.9, -0.1];
        let interval = [(-0.5, 0.5), (-0.5, 0.6)];
        let v = box_constrained_projection(&v0, &diag, &c, 3, &interval).unwrap();
        for (k, &(lo, hi)) in interval.iter().enumerate() {
            let e: f64 = (0..3).map(|l| c[k * 3 + l] * v[l]).sum();
            assert!(e >= lo - 1e-9 && e <= hi + 1e-9, "column {k}: {e}");
        }
        let first: f64 = (0..3).map(|l| c[l] * v[l]).sum();
        assert!((first - 0.5).abs() < 1e-9);
    }

    #[test]
    fn dependent_constraints_do_not_blow_up() {
        // The second column duplicates the first: the solver must not
        // return a huge multiplier.
        let v0 = [1.0, 0.0, -1.0];
        let diag = [1.0, 2.0, 1.0];
        let c = [1.0, 0.0, -1.0, 1.0, 0.0, -1.0];
        let (v, _) =
            constrained_newton_projection(&v0, &diag, &c, 3, &[true, true], &[0.0, 0.0]).unwrap();
        assert!(v.iter().all(|x| x.is_finite() && x.abs() < 10.0));
        let e: f64 = (0..3).map(|l| c[l] * v[l]).sum();
        assert!(e.abs() < 1e-9);
    }

    #[test]
    fn era_sd_survives_a_large_offset() {
        let s = state(
            vec![1.0, 2.0, 3.0, 4.0],
            vec![0, 0, 0, 0],
            BenchmarkBudget::Schedule(vec![0.0]),
        );
        let small = s.era_mean_sd(&[0.1, 0.2, 0.3, 0.4]);
        let offset = s.era_mean_sd(&[1000.1, 1000.2, 1000.3, 1000.4]);
        assert!((small - offset).abs() < 1e-3 * small, "{small} vs {offset}");
    }

    #[test]
    fn invalid_budgets_are_rejected() {
        assert!(BenchmarkBudget::Schedule(vec![]).validate().is_err());
        assert!(BenchmarkBudget::Schedule(vec![-0.1]).validate().is_err());
        assert!(
            BenchmarkBudget::Adaptive { target_corr: 1.5 }
                .validate()
                .is_err()
        );
        assert!(
            BenchmarkBudget::Adaptive { target_corr: 0.2 }
                .validate()
                .is_ok()
        );
    }
}
