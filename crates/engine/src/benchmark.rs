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
        let zeros = vec![0.0_f32; row_count];
        let interval = self.budget_interval(round, ensemble, &zeros);
        // The tree fits the Newton pseudo-response `u = -g/h`. Removing a
        // share `r` of the benchmark part of `F + u` changes the exposure
        // the next tree would add from `lr * M(u)` to
        // `lr * (M(u) - r * M(F + u))`. Pick the smallest share in [0, 1]
        // that lands that inside the round's budget; the leaf projection
        // (when on) then makes the budget exact.
        let lr = f64::from(learning_rate);
        let mut response = vec![0.0_f32; row_count];
        for (i, g) in gradients.iter().enumerate() {
            if g.hess > 0.0 {
                response[i] = -g.grad / g.hess;
            }
        }
        let exposure_u = self.exposure(&response);
        let exposure_f = self.exposure(ensemble);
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
            let response = f64::from(ensemble[i]) - f64::from(g.grad) / h;
            basis[0] = 1.0;
            for (a, &ka) in active.iter().enumerate() {
                basis[a + 1] = f64::from(z[i * m + ka]);
            }
            let gram_e = &mut gram[e * cols * cols..(e + 1) * cols * cols];
            for a in 0..cols {
                rhs[e * cols + a] += h * basis[a] * response;
                for b in 0..cols {
                    gram_e[a * cols + b] += h * basis[a] * basis[b];
                }
            }
        }
        let mut gamma = vec![0.0_f64; e_count * cols];
        for e in 0..e_count {
            let gram_e = &mut gram[e * cols * cols..(e + 1) * cols * cols];
            let trace: f64 = (0..cols).map(|a| gram_e[a * cols + a]).sum();
            if trace <= 0.0 {
                continue;
            }
            for a in 0..cols {
                gram_e[a * cols + a] += 1e-10 * trace;
            }
            let mut r_e = rhs[e * cols..(e + 1) * cols].to_vec();
            let solved = solve_dense(gram_e, &mut r_e, cols)?;
            gamma[e * cols..(e + 1) * cols].copy_from_slice(&solved);
        }
        for (i, g) in gradients.iter_mut().enumerate() {
            if g.hess <= 0.0 {
                continue;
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
        }
        Ok(s)
    }

    /// Split-penalty inputs for round `round`, or `None` when the penalty
    /// is off. The allowed interval comes from the budget with the ensemble
    /// as it stands before the tree, in unscaled (pre-learning-rate) units.
    pub(crate) fn split_round(
        &self,
        round: usize,
        ensemble: &[f32],
        learning_rate: f32,
        gradients: &[GradientPair],
        root_rows: &[u32],
    ) -> Option<BenchmarkSplitRound<'_>> {
        let exposures = self.split_exposures.as_ref()?;
        let zeros = vec![0.0_f32; ensemble.len()];
        let interval = self.budget_interval(round, ensemble, &zeros);
        let lr = f64::from(learning_rate.max(f32::MIN_POSITIVE));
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

    /// Era-mean weighted standard deviation of `scores`.
    pub(crate) fn era_mean_sd(&self, scores: &[f32]) -> f64 {
        let e_count = self.era_count;
        let mut w_sum = vec![0.0_f64; e_count];
        let mut s_sum = vec![0.0_f64; e_count];
        let mut sq_sum = vec![0.0_f64; e_count];
        for (i, &s) in scores.iter().enumerate() {
            let e = self.era_of_row[i] as usize;
            let w = self
                .row_weights
                .as_ref()
                .map_or(1.0_f64, |ws| f64::from(ws[i]));
            let s = f64::from(s);
            w_sum[e] += w;
            s_sum[e] += w * s;
            sq_sum[e] += w * s * s;
        }
        let mut total = 0.0_f64;
        for e in 0..e_count {
            if w_sum[e] > 0.0 {
                let mean = s_sum[e] / w_sum[e];
                let var = (sq_sum[e] / w_sum[e] - mean * mean).max(0.0);
                total += var.sqrt();
            }
        }
        total / e_count as f64
    }

    /// The exposure interval allowed for the tree grown in round `round`
    /// (counted from 0 within this fit). `ensemble` is the score before the
    /// tree; `tree_scores` is the unconstrained tree's output per row.
    pub(crate) fn budget_interval(
        &self,
        round: usize,
        ensemble: &[f32],
        tree_scores: &[f32],
    ) -> Vec<(f64, f64)> {
        match &self.budget {
            BenchmarkBudget::Schedule(schedule) => {
                let cap = f64::from(schedule[round.min(schedule.len() - 1)]);
                let combined: Vec<f32> = ensemble
                    .iter()
                    .zip(tree_scores)
                    .map(|(a, b)| a + b)
                    .collect();
                let band = cap * self.era_mean_sd(&combined);
                let current = self.exposure(ensemble);
                current
                    .iter()
                    // Outside the band (the cap shrank) both ends share a
                    // sign, so the tree must pull the ensemble back in.
                    .map(|cur| (-band - cur, band - cur))
                    .collect()
            }
            BenchmarkBudget::Adaptive { target_corr } => {
                let combined: Vec<f32> = ensemble
                    .iter()
                    .zip(tree_scores)
                    .map(|(a, b)| a + b)
                    .collect();
                let scale = self.era_mean_sd(&combined);
                let current = self.exposure(ensemble);
                current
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
    /// `ensemble` is the prediction vector before this tree. Leaf values are
    /// changed in place; split structure is untouched.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn project_round(
        &self,
        stumps: &mut [TrainedStump],
        binned_matrix: &BinnedMatrix,
        gradients: &[GradientPair],
        ensemble: &[f32],
        round: usize,
        l2_lambda: f32,
        max_abs_leaf_value: f32,
    ) -> EngineResult<Option<BenchmarkRoundDiagnostics>> {
        if stumps.is_empty() {
            return Ok(None);
        }
        let row_count = binned_matrix.row_count;
        if gradients.len() != row_count || ensemble.len() != row_count {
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
        let leaf_of_row = tree.leaf_of_rows(binned_matrix, stumps)?;
        let leaf_count = tree.terminals.len();
        let m = self.column_count;

        let v0: Vec<f64> = tree.terminal_values.iter().map(|&v| f64::from(v)).collect();
        let mut diag = vec![f64::from(l2_lambda.max(0.0)); leaf_count];
        let mut c = vec![0.0_f64; m * leaf_count]; // column-major by k: c[k * L + l]
        let mut tree_scores = vec![0.0_f32; row_count];
        for i in 0..row_count {
            let l = leaf_of_row[i] as usize;
            diag[l] += f64::from(gradients[i].hess);
            tree_scores[i] = tree.terminal_values[l];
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
        let interval = self.budget_interval(round, ensemble, &tree_scores);

        let mut active = vec![false; m];
        let mut targets = vec![0.0_f64; m];
        let mut v = v0.clone();
        for _ in 0..=m {
            let e = exposure_of(&v);
            let mut changed = false;
            for k in 0..m {
                if active[k] {
                    continue;
                }
                let (lo, hi) = interval[k];
                let scale = 1e-9 * (lo.abs() + hi.abs() + e[k].abs()) + 1e-15;
                if e[k] < lo - scale || e[k] > hi + scale {
                    // A column with no reachable exposure cannot be moved.
                    if (0..leaf_count).all(|l| c[k * leaf_count + l] == 0.0) {
                        continue;
                    }
                    active[k] = true;
                    targets[k] = e[k].clamp(lo, hi);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
            v = constrained_newton_projection(&v0, &diag, &c, leaf_count, &active, &targets)?;
        }

        let max_abs = f64::from(max_abs_leaf_value);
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
        tree.write_terminal_values(stumps, &new_terminals)?;

        Ok(Some(BenchmarkRoundDiagnostics {
            exposure_before: e0.iter().map(|&x| x as f32).collect(),
            exposure_after: e1.iter().map(|&x| x as f32).collect(),
            budget_low: interval.iter().map(|&(lo, _)| lo as f32).collect(),
            budget_high: interval.iter().map(|&(_, hi)| hi as f32).collect(),
        }))
    }
}

/// `argmin_v 1/2 (v - v0)' D (v - v0)` subject to `C_S v = t_S` for the
/// active columns `S`, with `D` diagonal.
fn constrained_newton_projection(
    v0: &[f64],
    diag: &[f64],
    c: &[f64],
    leaf_count: usize,
    active: &[bool],
    targets: &[f64],
) -> EngineResult<Vec<f64>> {
    let idx: Vec<usize> = (0..active.len()).filter(|&k| active[k]).collect();
    let s = idx.len();
    if s == 0 {
        return Ok(v0.to_vec());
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
    let trace: f64 = (0..s).map(|a| g[a * s + a]).sum();
    for a in 0..s {
        g[a * s + a] += 1e-12 * trace.max(1e-300);
    }
    let lambda = solve_dense(&mut g, &mut r, s)?;
    let mut v = v0.to_vec();
    for l in 0..leaf_count {
        let mut adj = 0.0_f64;
        for (a, &ka) in idx.iter().enumerate() {
            adj += c[ka * leaf_count + l] * lambda[a];
        }
        v[l] -= adj / diag[l];
    }
    Ok(v)
}

/// Gaussian elimination with partial pivoting; `a` is `n * n` row-major.
fn solve_dense(a: &mut [f64], b: &mut [f64], n: usize) -> EngineResult<Vec<f64>> {
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&x, &y| a[x * n + col].abs().total_cmp(&a[y * n + col].abs()))
            .unwrap_or(col);
        if a[pivot * n + col].abs() < 1e-300 {
            return Err(EngineError::ContractViolation(
                "benchmark projection system is singular".to_string(),
            ));
        }
        if pivot != col {
            for j in 0..n {
                a.swap(col * n + j, pivot * n + j);
            }
            b.swap(col, pivot);
        }
        for row in col + 1..n {
            let f = a[row * n + col] / a[col * n + col];
            if f != 0.0 {
                for j in col..n {
                    a[row * n + j] -= f * a[col * n + j];
                }
                b[row] -= f * b[col];
            }
        }
    }
    let mut x = vec![0.0_f64; n];
    for row in (0..n).rev() {
        let mut sum = b[row];
        for j in row + 1..n {
            sum -= a[row * n + j] * x[j];
        }
        x[row] = sum / a[row * n + row];
    }
    Ok(x)
}

/// A tree's node layout: which local ids are splits and which are leaves,
/// with the absolute output at every node.
struct TreeLayout {
    /// `stump_at[local_id]` is the stump index, `usize::MAX` when not a split.
    stump_at: Vec<usize>,
    /// Absolute output of every split node, indexed like `stump_at`.
    split_absolute: Vec<f32>,
    /// Terminal local ids, in a fixed order.
    terminals: Vec<u32>,
    terminal_values: Vec<f32>,
    terminal_index: HashMap<u32, usize>,
}

impl TreeLayout {
    fn new(stumps: &[TrainedStump]) -> EngineResult<Self> {
        let mut max_local = 0_u32;
        for stump in stumps {
            let (_, local) = decode_tree_node_id(stump.split.node_id);
            max_local = max_local.max(local);
        }
        let mut stump_at = vec![usize::MAX; max_local as usize + 1];
        for (index, stump) in stumps.iter().enumerate() {
            let (_, local) = decode_tree_node_id(stump.split.node_id);
            stump_at[local as usize] = index;
        }
        if stump_at[0] == usize::MAX {
            return Err(EngineError::ContractViolation(
                "tree is missing its root split".to_string(),
            ));
        }
        let mut split_absolute = vec![0.0_f32; stump_at.len()];
        let mut terminals = Vec::new();
        let mut terminal_values = Vec::new();
        let mut stack = vec![(0_u32, 0.0_f32)];
        while let Some((local, absolute)) = stack.pop() {
            let stump = &stumps[stump_at[local as usize]];
            split_absolute[local as usize] = absolute;
            for (child, delta) in [
                (
                    left_child_node_id(local)?,
                    stump.left_leaf_value.as_scalar(),
                ),
                (
                    right_child_node_id(local)?,
                    stump.right_leaf_value.as_scalar(),
                ),
            ] {
                let child_abs = absolute + delta;
                if (child as usize) < stump_at.len() && stump_at[child as usize] != usize::MAX {
                    stack.push((child, child_abs));
                } else {
                    terminals.push(child);
                    terminal_values.push(child_abs);
                }
            }
        }
        let terminal_index = terminals
            .iter()
            .enumerate()
            .map(|(index, &local)| (local, index))
            .collect();
        Ok(Self {
            stump_at,
            split_absolute,
            terminals,
            terminal_values,
            terminal_index,
        })
    }

    fn is_split(&self, local: u32) -> bool {
        (local as usize) < self.stump_at.len() && self.stump_at[local as usize] != usize::MAX
    }

    fn leaf_of_rows(
        &self,
        binned_matrix: &BinnedMatrix,
        stumps: &[TrainedStump],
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
        let leaves: Vec<u32> = (0..binned_matrix.row_count)
            .into_par_iter()
            .map(|row| {
                let mut local = 0_u32;
                loop {
                    let stump = &stumps[self.stump_at[local as usize]];
                    let bin = binned_matrix
                        .row_bin(row * feature_count + stump.split.feature_index as usize);
                    let child = if binned_split_went_left(stump, bin, missing) {
                        2 * local + 1
                    } else {
                        2 * local + 2
                    };
                    if !self.is_split(child) {
                        return self
                            .terminal_index
                            .get(&child)
                            .map_or(u32::MAX, |&i| i as u32);
                    }
                    local = child;
                }
            })
            .collect();
        if leaves.contains(&u32::MAX) {
            return Err(EngineError::ContractViolation(
                "row routed to an unknown leaf".to_string(),
            ));
        }
        Ok(leaves)
    }

    /// Set every terminal's absolute output; split-node outputs stay as they
    /// were, so only the deltas into terminals change.
    fn write_terminal_values(
        &self,
        stumps: &mut [TrainedStump],
        new_terminal_values: &[f32],
    ) -> EngineResult<()> {
        for local in 0..self.stump_at.len() as u32 {
            if !self.is_split(local) {
                continue;
            }
            let parent_abs = self.split_absolute[local as usize];
            let stump = &mut stumps[self.stump_at[local as usize]];
            let left = left_child_node_id(local)?;
            let right = right_child_node_id(local)?;
            if let Some(&i) = self.terminal_index.get(&left) {
                stump.left_leaf_value = LeafValue::Scalar(new_terminal_values[i] - parent_abs);
            }
            if let Some(&i) = self.terminal_index.get(&right) {
                stump.right_leaf_value = LeafValue::Scalar(new_terminal_values[i] - parent_abs);
            }
        }
        Ok(())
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
        let v =
            constrained_newton_projection(&v0, &diag, &c, 4, &[true, true], &[0.0, 0.1]).unwrap();
        let e0: f64 = (0..4).map(|l| c[l] * v[l]).sum();
        let e1: f64 = (0..4).map(|l| c[4 + l] * v[l]).sum();
        assert!(e0.abs() < 1e-9);
        assert!((e1 - 0.1).abs() < 1e-9);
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
