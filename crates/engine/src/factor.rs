//! Factor neutralization helpers — projection of gradients (or target values)
//! onto a factor-exposure matrix.
//!
//! Used by the single-output trainer in `lib.rs` and the joint multi-output
//! trainer in `joint.rs` (see CLAUDE.md v0.10.6 entry).

use crate::error::{EngineError, EngineResult};
use alloygbm_core::{
    FactorExposureMatrix, GradientPair, NeutralizationKind, TrainParams, TrainingDataset,
};
use rayon::prelude::*;

#[allow(dead_code)]
pub(crate) struct FactorProjector<'a> {
    exposures: &'a FactorExposureMatrix,
    weights: Option<&'a [f32]>,
    cholesky_lower: Vec<f64>,
}

#[allow(dead_code)]
impl<'a> FactorProjector<'a> {
    pub(crate) fn new(
        exposures: &'a FactorExposureMatrix,
        weights: Option<&'a [f32]>,
        ridge_lambda: f32,
    ) -> EngineResult<Self> {
        if let Some(w) = weights
            && w.len() != exposures.row_count
        {
            return Err(EngineError::ContractViolation(
                "sample_weight length must match factor_exposures row_count".to_string(),
            ));
        }
        validate_exposure_shape(exposures)?;
        let k = exposures.factor_count;
        let mut gram = exposures
            .values
            .par_chunks_exact(k)
            .enumerate()
            .fold(
                || vec![0.0_f64; k * k],
                |mut local, (row, factors)| {
                    let weight = weights.map_or(1.0_f64, |w| f64::from(w[row]));
                    for a in 0..k {
                        for b in 0..=a {
                            local[a * k + b] +=
                                weight * f64::from(factors[a]) * f64::from(factors[b]);
                        }
                    }
                    local
                },
            )
            .reduce(
                || vec![0.0_f64; k * k],
                |mut left, right| {
                    for (left_value, right_value) in left.iter_mut().zip(right) {
                        *left_value += right_value;
                    }
                    left
                },
            );
        for i in 0..k {
            gram[i * k + i] += f64::from(ridge_lambda);
        }
        let cholesky_lower = cholesky_lower(gram, k)?;
        Ok(Self {
            exposures,
            weights,
            cholesky_lower,
        })
    }

    pub(crate) fn project_gradient_pairs_in_place(
        &self,
        gradients: &mut [GradientPair],
    ) -> EngineResult<()> {
        let mut residualized = Vec::new();
        self.project_gradient_pairs_in_place_with_scratch(gradients, &mut residualized)
    }

    pub(crate) fn project_gradient_pairs_in_place_with_scratch(
        &self,
        gradients: &mut [GradientPair],
        residualized: &mut Vec<f32>,
    ) -> EngineResult<()> {
        if gradients.len() != self.exposures.row_count {
            return Err(EngineError::ContractViolation(
                "gradient length must match factor_exposures row_count".to_string(),
            ));
        }
        let coefficients = self.projection_coefficients_for_gradients(gradients)?;
        residualized.clear();
        residualized.resize(gradients.len(), 0.0);
        let k = self.exposures.factor_count;
        residualized
            .par_iter_mut()
            .enumerate()
            .for_each(|(row, residual)| {
                let factors = &self.exposures.values[row * k..row * k + k];
                *residual = (f64::from(gradients[row].grad)
                    - projected_row_value(factors, &coefficients))
                    as f32;
            });
        if residualized.iter().any(|residual| !residual.is_finite()) {
            return Err(EngineError::ContractViolation(
                "projected gradient must be finite".to_string(),
            ));
        }
        gradients
            .par_iter_mut()
            .zip(residualized.par_iter())
            .for_each(|(gradient, residual)| {
                gradient.grad = *residual;
            });
        Ok(())
    }

    pub(crate) fn residualize_values_in_place(&self, values: &mut [f32]) -> EngineResult<()> {
        let mut residualized = Vec::new();
        self.residualize_values_in_place_with_scratch(values, &mut residualized)
    }

    pub(crate) fn residualize_values_in_place_with_scratch(
        &self,
        values: &mut [f32],
        residualized: &mut Vec<f32>,
    ) -> EngineResult<()> {
        if values.len() != self.exposures.row_count {
            return Err(EngineError::ContractViolation(
                "value length must match factor_exposures row_count".to_string(),
            ));
        }
        let coefficients = self.projection_coefficients_for_values(values)?;
        residualized.clear();
        residualized.resize(values.len(), 0.0);
        let k = self.exposures.factor_count;
        residualized
            .par_iter_mut()
            .enumerate()
            .for_each(|(row, residual)| {
                let factors = &self.exposures.values[row * k..row * k + k];
                *residual =
                    (f64::from(values[row]) - projected_row_value(factors, &coefficients)) as f32;
            });
        if residualized.iter().any(|residual| !residual.is_finite()) {
            return Err(EngineError::ContractViolation(
                "residualized value must be finite".to_string(),
            ));
        }
        values
            .par_iter_mut()
            .zip(residualized.par_iter())
            .for_each(|(value, residual)| {
                *value = *residual;
            });
        Ok(())
    }

    pub(crate) fn projection_coefficients(
        &self,
        values: impl IntoIterator<Item = f32>,
    ) -> EngineResult<Vec<f64>> {
        let values = values.into_iter().collect::<Vec<_>>();
        self.projection_coefficients_for_values(&values)
    }

    fn projection_coefficients_for_gradients(
        &self,
        gradients: &[GradientPair],
    ) -> EngineResult<Vec<f64>> {
        if gradients.len() != self.exposures.row_count {
            return Err(EngineError::ContractViolation(
                "value length must match factor_exposures row_count".to_string(),
            ));
        }
        self.projection_coefficients_from_rows(|row| gradients[row].grad)
    }

    fn projection_coefficients_for_values(&self, values: &[f32]) -> EngineResult<Vec<f64>> {
        if values.len() != self.exposures.row_count {
            return Err(EngineError::ContractViolation(
                "value length must match factor_exposures row_count".to_string(),
            ));
        }
        self.projection_coefficients_from_rows(|row| values[row])
    }

    fn projection_coefficients_from_rows(
        &self,
        value_at: impl Fn(usize) -> f32 + Sync,
    ) -> EngineResult<Vec<f64>> {
        let k = self.exposures.factor_count;
        let rhs = self
            .exposures
            .values
            .par_chunks_exact(k)
            .enumerate()
            .fold(
                || vec![0.0_f64; k],
                |mut local, (row, factors)| {
                    let weight = self.weights.map_or(1.0_f64, |w| f64::from(w[row]));
                    let value = f64::from(value_at(row));
                    for a in 0..k {
                        local[a] += weight * f64::from(factors[a]) * value;
                    }
                    local
                },
            )
            .reduce(
                || vec![0.0_f64; k],
                |mut left, right| {
                    for (left_value, right_value) in left.iter_mut().zip(right) {
                        *left_value += right_value;
                    }
                    left
                },
            );
        self.solve_cholesky(&rhs)
    }

    fn solve_cholesky(&self, rhs: &[f64]) -> EngineResult<Vec<f64>> {
        let k = self.exposures.factor_count;
        if rhs.len() != k {
            return Err(EngineError::ContractViolation(
                "factor projection rhs length must match factor count".to_string(),
            ));
        }

        let mut y = vec![0.0_f64; k];
        for i in 0..k {
            let mut sum = rhs[i];
            for (j, y_j) in y.iter().enumerate().take(i) {
                sum -= self.cholesky_lower[i * k + j] * *y_j;
            }
            y[i] = sum / self.cholesky_lower[i * k + i];
        }

        let mut x = vec![0.0_f64; k];
        for i in (0..k).rev() {
            let mut sum = y[i];
            for (j, x_j) in x.iter().enumerate().take(k).skip(i + 1) {
                sum -= self.cholesky_lower[j * k + i] * *x_j;
            }
            x[i] = sum / self.cholesky_lower[i * k + i];
        }
        Ok(x)
    }
}

#[allow(dead_code)]
fn cholesky_lower(mut matrix: Vec<f64>, k: usize) -> EngineResult<Vec<f64>> {
    for i in 0..k {
        for j in 0..=i {
            let mut sum = matrix[i * k + j];
            for p in 0..j {
                sum -= matrix[i * k + p] * matrix[j * k + p];
            }
            if i == j {
                if sum <= 1e-12 {
                    return Err(EngineError::ContractViolation(
                        "factor exposure Gram matrix is singular; increase factor_neutralization_lambda"
                            .to_string(),
                    ));
                }
                matrix[i * k + j] = sum.sqrt();
            } else {
                matrix[i * k + j] = sum / matrix[j * k + j];
            }
        }
        for j in i + 1..k {
            matrix[i * k + j] = 0.0;
        }
    }
    Ok(matrix)
}

fn validate_exposure_shape(exposures: &FactorExposureMatrix) -> EngineResult<()> {
    if exposures.row_count == 0 {
        return Err(EngineError::ContractViolation(
            "factor_exposures row_count must be greater than 0".to_string(),
        ));
    }
    if exposures.factor_count == 0 {
        return Err(EngineError::ContractViolation(
            "factor_exposures factor_count must be greater than 0".to_string(),
        ));
    }
    let expected_len = exposures
        .row_count
        .checked_mul(exposures.factor_count)
        .ok_or_else(|| {
            EngineError::ContractViolation(
                "factor_exposures row_count * factor_count overflow".to_string(),
            )
        })?;
    if exposures.values.len() != expected_len {
        return Err(EngineError::ContractViolation(format!(
            "factor_exposures values length {} does not match row_count * factor_count {}",
            exposures.values.len(),
            expected_len
        )));
    }
    Ok(())
}

#[allow(dead_code)]
fn projected_row_value(exposures: &[f32], coefficients: &[f64]) -> f64 {
    exposures
        .iter()
        .zip(coefficients.iter())
        .map(|(factor, coefficient)| f64::from(*factor) * coefficient)
        .sum::<f64>()
}

pub(crate) fn apply_pre_target_neutralization(
    dataset: &mut TrainingDataset,
    ridge_lambda: f32,
) -> EngineResult<()> {
    let exposures = dataset.factor_exposures.as_ref().ok_or_else(|| {
        EngineError::ContractViolation(
            "factor_exposures are required when neutralization is active".to_string(),
        )
    })?;
    FactorProjector::new(exposures, dataset.sample_weights.as_deref(), ridge_lambda)?
        .residualize_values_in_place(&mut dataset.targets)
}

// ── Spectral-normalized, LR-damped exposure-penalty neutralizer ──────────

/// Learning-rate-damped diagonal Hessian contribution for `ExposurePenalty`.
#[inline]
pub(crate) fn exposure_penalty_hess_lambda(lambda: f32, learning_rate: f32) -> f64 {
    let c = (1.5_f64 * f64::from(learning_rate).max(0.01)).min(1.0);
    c * f64::from(lambda)
}

#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15_u64);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9_u64);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB_u64);
    z ^ (z >> 31)
}

/// Estimates `max(1.0, 1.05 * lambda_max(G))` for `G = (1/W) X_hat^T D_w X_hat`
/// via 24 sequential power iterations with a deterministic SplitMix64 seed.
fn estimate_spectral_scale(
    x_hat: &[f32],
    weights: &[f64],
    slice_len: usize,
    num_cols: usize,
    wsum: f64,
) -> f64 {
    if num_cols <= 1 || !wsum.is_finite() || wsum <= 0.0 || slice_len == 0 {
        return 1.0;
    }
    let mut state = 0x9E37_79B9_7F4A_7C15_u64 ^ (num_cols as u64);
    let mut v = vec![0.0_f64; num_cols];
    let mut init_norm_sq = 0.0_f64;
    for vj in &mut v {
        let u01 = (splitmix64_next(&mut state) >> 11) as f64 * (1.0 / ((1_u64 << 53) as f64));
        let val = 2.0 * u01 - 1.0;
        *vj = val;
        init_norm_sq += val * val;
    }
    let init_norm = init_norm_sq.sqrt();
    if init_norm > 0.0 && init_norm.is_finite() {
        let inv = 1.0 / init_norm;
        for vj in &mut v {
            *vj *= inv;
        }
    } else {
        v.fill(1.0 / (num_cols as f64).sqrt());
    }

    let inv_w = 1.0 / wsum;
    let mut u = vec![0.0_f64; slice_len];
    let mut v_next = vec![0.0_f64; num_cols];
    let mut lambda_est = 1.0_f64;

    for _ in 0..24 {
        u.fill(0.0);
        for (j, &vj) in v.iter().enumerate() {
            let col = &x_hat[j * slice_len..(j + 1) * slice_len];
            for (uk, &xk) in u.iter_mut().zip(col.iter()) {
                *uk += vj * f64::from(xk);
            }
        }
        let mut norm_sq = 0.0_f64;
        for (j, v_out) in v_next.iter_mut().enumerate() {
            let col = &x_hat[j * slice_len..(j + 1) * slice_len];
            let mut acc = 0.0_f64;
            for ((&wk, &uk), &xk) in weights.iter().zip(u.iter()).zip(col.iter()) {
                acc += wk * uk * f64::from(xk);
            }
            let val = acc * inv_w;
            *v_out = val;
            norm_sq += val * val;
        }
        let norm = norm_sq.sqrt();
        if !norm.is_finite() || norm <= 0.0 {
            break;
        }
        lambda_est = norm;
        let inv_norm = 1.0 / norm;
        for (vj, &vn) in v.iter_mut().zip(v_next.iter()) {
            *vj = vn * inv_norm;
        }
    }

    1.0_f64.max(1.05 * lambda_est)
}

/// Standardizes one column into `out` (length `slice_len`), returning `true`
/// if the column has non-zero weighted variance and was appended.
#[allow(clippy::too_many_arguments)]
fn standardize_column_into(
    slice_len: usize,
    row_at: impl Fn(usize) -> usize,
    values: &[f32],
    col_count: usize,
    col: usize,
    local_weights: &[f64],
    total_weight: f64,
    out: &mut Vec<f32>,
) -> bool {
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    let mut v_ref = 0.0_f64;
    let mut w_fin = 0.0_f64;
    let mut has_pos = false;

    for (k, &wk) in local_weights.iter().enumerate().take(slice_len) {
        if wk <= 0.0 {
            continue;
        }
        let vk = f64::from(values[row_at(k) * col_count + col]);
        if !vk.is_finite() {
            continue;
        }
        if !has_pos {
            v_ref = vk;
            v_min = vk;
            v_max = vk;
            has_pos = true;
        } else {
            if vk < v_min {
                v_min = vk;
            }
            if vk > v_max {
                v_max = vk;
            }
        }
        w_fin += wk;
    }

    if !has_pos || !w_fin.is_finite() || w_fin <= 0.0 {
        return false;
    }
    let v_scale = 1.0_f64.max(v_min.abs().max(v_max.abs()));
    if v_max - v_min <= 1e-12 * v_scale {
        return false;
    }

    let mut sum_centered = 0.0_f64;
    for (k, &wk) in local_weights.iter().enumerate().take(slice_len) {
        if wk <= 0.0 {
            continue;
        }
        let vk = f64::from(values[row_at(k) * col_count + col]);
        if !vk.is_finite() {
            continue;
        }
        sum_centered += wk * (vk - v_ref);
    }
    let mean = v_ref + sum_centered / w_fin;

    let mut sum_wvar = 0.0_f64;
    for (k, &wk) in local_weights.iter().enumerate().take(slice_len) {
        if wk <= 0.0 {
            continue;
        }
        let vk = f64::from(values[row_at(k) * col_count + col]);
        if !vk.is_finite() {
            continue;
        }
        let d = vk - mean;
        sum_wvar += wk * d * d;
    }
    let std = (sum_wvar / total_weight).sqrt();
    if !std.is_finite() || std <= 1e-12 * v_scale {
        return false;
    }

    let inv_std = 1.0 / std;
    out.reserve(slice_len);
    for (k, &wk) in local_weights.iter().enumerate().take(slice_len) {
        let vk = f64::from(values[row_at(k) * col_count + col]);
        if wk > 0.0 && vk.is_finite() {
            let z_f32 = ((vk - mean) * inv_std) as f32;
            out.push(if z_f32.is_finite() { z_f32 } else { 0.0 });
        } else {
            out.push(0.0);
        }
    }
    true
}

enum SpectralLayout {
    Global {
        num_cols: usize,
        total_weight: f64,
        gamma: f64,
        /// Column-major standardized exposures: `x_hat[col * row_count + row]`.
        x_hat: Vec<f32>,
    },
    PerEra {
        era_offsets: Vec<usize>,
        era_rows: Vec<usize>,
        era_wsum: Vec<f64>,
        era_gamma: Vec<f64>,
        era_active_cols: Vec<usize>,
        /// Column-major standardized exposures per era slice.
        era_x_hat: Vec<Vec<f32>>,
        #[cfg_attr(not(test), allow(dead_code))]
        mean_gamma: f64,
        #[cfg_attr(not(test), allow(dead_code))]
        active_column_count: usize,
    },
}

/// In-training spectral-normalized, learning-rate-damped quadratic
/// exposure-penalty neutralizer (ported from Falcata `feature_neutral.cpp`).
///
/// All standardization, power-iteration, and per-round gradient update passes
/// are strictly sequential so fixed-seed fits remain byte-identical across
/// `n_jobs` thread counts.
pub(crate) struct SpectralExposureNeutralizer {
    row_count: usize,
    lambda: f32,
    weights: Option<Vec<f64>>,
    layout: SpectralLayout,
}

impl SpectralExposureNeutralizer {
    pub(crate) fn new(
        row_count: usize,
        col_count: usize,
        row_major_values: &[f32],
        weights: Option<&[f32]>,
        era_ids: Option<&[i64]>,
        lambda: f32,
        skip_cols: &[usize],
    ) -> EngineResult<Option<Self>> {
        if !lambda.is_finite() || lambda < 0.0 {
            return Err(EngineError::InvalidConfig(
                "factor_penalty must be finite and >= 0".to_string(),
            ));
        }
        let expected_len = row_count.checked_mul(col_count).ok_or_else(|| {
            EngineError::ContractViolation(
                "exposure matrix row_count * col_count overflow".to_string(),
            )
        })?;
        if row_major_values.len() != expected_len {
            return Err(EngineError::ContractViolation(format!(
                "exposure matrix values length {} does not match row_count * col_count {}",
                row_major_values.len(),
                expected_len
            )));
        }
        let weights_f64 = if let Some(w) = weights {
            if w.len() != row_count {
                return Err(EngineError::ContractViolation(
                    "sample_weight length must match exposure matrix row_count".to_string(),
                ));
            }
            let mut out = Vec::with_capacity(row_count);
            for &wi in w {
                if !wi.is_finite() || wi < 0.0 {
                    return Err(EngineError::ContractViolation(
                        "sample_weight values must be finite and >= 0".to_string(),
                    ));
                }
                out.push(f64::from(wi));
            }
            Some(out)
        } else {
            None
        };
        if let Some(eras) = era_ids
            && eras.len() != row_count
        {
            return Err(EngineError::ContractViolation(
                "time_index length must match exposure matrix row_count".to_string(),
            ));
        }

        if lambda == 0.0 || row_count < 2 || col_count == 0 {
            return Ok(None);
        }

        let mut skip_mask = vec![false; col_count];
        for &col in skip_cols {
            if col < col_count {
                skip_mask[col] = true;
            }
        }
        if skip_mask.iter().all(|&skip| skip) {
            return Ok(None);
        }

        let layout = if let Some(eras) = era_ids {
            let mut era_rows: Vec<usize> = (0..row_count).collect();
            era_rows.sort_by_key(|&row| eras[row]);

            let mut era_offsets = vec![0_usize];
            let mut pos = 0_usize;
            while pos < row_count {
                let current_era = eras[era_rows[pos]];
                while pos < row_count && eras[era_rows[pos]] == current_era {
                    pos += 1;
                }
                era_offsets.push(pos);
            }

            let num_eras = era_offsets.len() - 1;
            let mut era_wsum = Vec::with_capacity(num_eras);
            let mut era_gamma = Vec::with_capacity(num_eras);
            let mut era_active_cols = Vec::with_capacity(num_eras);
            let mut era_x_hat = Vec::with_capacity(num_eras);
            let mut col_seen_active = vec![false; col_count];
            let mut gamma_sum = 0.0_f64;
            let mut valid_era_count = 0_usize;
            let mut local_weights = Vec::new();

            for e in 0..num_eras {
                let beg = era_offsets[e];
                let end = era_offsets[e + 1];
                let slice_len = end - beg;
                let rows = &era_rows[beg..end];
                if slice_len < 2 {
                    era_wsum.push(0.0);
                    era_gamma.push(1.0);
                    era_active_cols.push(0);
                    era_x_hat.push(Vec::new());
                    continue;
                }
                local_weights.clear();
                let mut wsum = 0.0_f64;
                if let Some(ref wf) = weights_f64 {
                    local_weights.reserve(slice_len);
                    for &row in rows {
                        let wr = wf[row];
                        local_weights.push(wr);
                        wsum += wr;
                    }
                } else {
                    local_weights.resize(slice_len, 1.0);
                    wsum = slice_len as f64;
                }
                if !wsum.is_finite() || wsum <= 0.0 {
                    era_wsum.push(0.0);
                    era_gamma.push(1.0);
                    era_active_cols.push(0);
                    era_x_hat.push(Vec::new());
                    continue;
                }

                let mut x_era = Vec::new();
                let mut active_cols = 0_usize;
                for (col, &skipped) in skip_mask.iter().enumerate() {
                    if skipped {
                        continue;
                    }
                    if standardize_column_into(
                        slice_len,
                        |k| rows[k],
                        row_major_values,
                        col_count,
                        col,
                        &local_weights,
                        wsum,
                        &mut x_era,
                    ) {
                        active_cols += 1;
                        col_seen_active[col] = true;
                    }
                }

                if active_cols == 0 {
                    era_wsum.push(0.0);
                    era_gamma.push(1.0);
                    era_active_cols.push(0);
                    era_x_hat.push(Vec::new());
                    continue;
                }

                let gamma =
                    estimate_spectral_scale(&x_era, &local_weights, slice_len, active_cols, wsum);
                gamma_sum += gamma;
                valid_era_count += 1;
                era_wsum.push(wsum);
                era_gamma.push(gamma);
                era_active_cols.push(active_cols);
                era_x_hat.push(x_era);
            }

            if valid_era_count == 0 {
                return Ok(None);
            }
            let mean_gamma = gamma_sum / (valid_era_count as f64);
            let active_column_count = col_seen_active.iter().filter(|&&active| active).count();

            SpectralLayout::PerEra {
                era_offsets,
                era_rows,
                era_wsum,
                era_gamma,
                era_active_cols,
                era_x_hat,
                mean_gamma,
                active_column_count,
            }
        } else {
            let local_weights_owned: Vec<f64>;
            let (local_weights, total_weight): (&[f64], f64) = if let Some(ref wf) = weights_f64 {
                let wsum: f64 = wf.iter().copied().sum();
                (wf.as_slice(), wsum)
            } else {
                local_weights_owned = vec![1.0_f64; row_count];
                (local_weights_owned.as_slice(), row_count as f64)
            };
            if !total_weight.is_finite() || total_weight <= 0.0 {
                return Ok(None);
            }

            let mut x_hat = Vec::new();
            let mut num_cols = 0_usize;
            for (col, &skipped) in skip_mask.iter().enumerate() {
                if skipped {
                    continue;
                }
                if standardize_column_into(
                    row_count,
                    |k| k,
                    row_major_values,
                    col_count,
                    col,
                    local_weights,
                    total_weight,
                    &mut x_hat,
                ) {
                    num_cols += 1;
                }
            }
            if num_cols == 0 {
                return Ok(None);
            }

            let gamma =
                estimate_spectral_scale(&x_hat, local_weights, row_count, num_cols, total_weight);
            SpectralLayout::Global {
                num_cols,
                total_weight,
                gamma,
                x_hat,
            }
        };

        Ok(Some(Self {
            row_count,
            lambda,
            weights: weights_f64,
            layout,
        }))
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn spectral_scale(&self) -> f64 {
        match &self.layout {
            SpectralLayout::Global { gamma, .. } => *gamma,
            SpectralLayout::PerEra { mean_gamma, .. } => *mean_gamma,
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn active_column_count(&self) -> usize {
        match &self.layout {
            SpectralLayout::Global { num_cols, .. } => *num_cols,
            SpectralLayout::PerEra {
                active_column_count,
                ..
            } => *active_column_count,
        }
    }

    pub(crate) fn apply_in_place(
        &self,
        scores: &[f32],
        gradients: &mut [GradientPair],
        learning_rate: f32,
    ) -> EngineResult<()> {
        if scores.len() != self.row_count || gradients.len() != self.row_count {
            return Err(EngineError::ContractViolation(format!(
                "exposure_penalty scores ({}) and gradients ({}) must match row_count ({})",
                scores.len(),
                gradients.len(),
                self.row_count
            )));
        }

        let lambda_f64 = f64::from(self.lambda);
        let hess_lambda = exposure_penalty_hess_lambda(self.lambda, learning_rate);

        match &self.layout {
            SpectralLayout::Global {
                num_cols,
                total_weight,
                gamma,
                x_hat,
            } => {
                let mut sum_ws = 0.0_f64;
                for (i, &score) in scores.iter().enumerate() {
                    let wi = self.weights.as_deref().map_or(1.0_f64, |w| w[i]);
                    if wi > 0.0 {
                        sum_ws += wi * f64::from(score);
                    }
                }
                let sm = sum_ws / *total_weight;
                let scale = lambda_f64 / (*gamma * *total_weight);
                let mut alpha = vec![0.0_f64; *num_cols];
                for (j, alpha_j) in alpha.iter_mut().enumerate() {
                    let col = &x_hat[j * self.row_count..(j + 1) * self.row_count];
                    let mut dot = 0.0_f64;
                    for (i, (&score, &xij)) in scores.iter().zip(col.iter()).enumerate() {
                        let wi = self.weights.as_deref().map_or(1.0_f64, |w| w[i]);
                        if wi > 0.0 {
                            dot += wi * (f64::from(score) - sm) * f64::from(xij);
                        }
                    }
                    *alpha_j = scale * dot;
                }
                for (i, grad) in gradients.iter_mut().enumerate() {
                    let wi = self.weights.as_deref().map_or(1.0_f64, |w| w[i]);
                    if wi > 0.0 {
                        let mut acc = 0.0_f64;
                        for (j, &alpha_j) in alpha.iter().enumerate() {
                            acc += alpha_j * f64::from(x_hat[j * self.row_count + i]);
                        }
                        grad.grad += (wi * acc) as f32;
                        grad.hess += (hess_lambda * wi) as f32;
                    }
                }
            }
            SpectralLayout::PerEra {
                era_offsets,
                era_rows,
                era_wsum,
                era_gamma,
                era_active_cols,
                era_x_hat,
                ..
            } => {
                let mut alpha = Vec::new();
                for e in 0..era_active_cols.len() {
                    let ncols = era_active_cols[e];
                    if ncols == 0 {
                        continue;
                    }
                    let beg = era_offsets[e];
                    let end = era_offsets[e + 1];
                    let slice_len = end - beg;
                    let rows = &era_rows[beg..end];
                    let wsum = era_wsum[e];
                    let gamma = era_gamma[e];
                    let x_era = &era_x_hat[e];

                    let mut sum_ws = 0.0_f64;
                    for &row in rows {
                        let wi = self.weights.as_deref().map_or(1.0_f64, |w| w[row]);
                        if wi > 0.0 {
                            sum_ws += wi * f64::from(scores[row]);
                        }
                    }
                    let sm = sum_ws / wsum;
                    let scale = lambda_f64 / (gamma * wsum);
                    alpha.clear();
                    alpha.resize(ncols, 0.0);
                    for (j, alpha_j) in alpha.iter_mut().enumerate() {
                        let col = &x_era[j * slice_len..(j + 1) * slice_len];
                        let mut dot = 0.0_f64;
                        for (&row, &xkj) in rows.iter().zip(col.iter()) {
                            let wi = self.weights.as_deref().map_or(1.0_f64, |w| w[row]);
                            if wi > 0.0 {
                                dot += wi * (f64::from(scores[row]) - sm) * f64::from(xkj);
                            }
                        }
                        *alpha_j = scale * dot;
                    }
                    for (k, &row) in rows.iter().enumerate() {
                        let wi = self.weights.as_deref().map_or(1.0_f64, |w| w[row]);
                        if wi > 0.0 {
                            let mut acc = 0.0_f64;
                            for (j, &alpha_j) in alpha.iter().enumerate() {
                                acc += alpha_j * f64::from(x_era[j * slice_len + k]);
                            }
                            gradients[row].grad += (wi * acc) as f32;
                            gradients[row].hess += (hess_lambda * wi) as f32;
                        }
                    }
                }
            }
        }

        if gradients
            .iter()
            .any(|g| !g.grad.is_finite() || !g.hess.is_finite())
        {
            return Err(EngineError::ContractViolation(
                "exposure_penalty neutralization produced non-finite gradient/hessian values"
                    .to_string(),
            ));
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_spectral_exposure_neutralizer_from_parts(
    params: &TrainParams,
    row_count: usize,
    feature_count: usize,
    raw_features: Option<&[f32]>,
    factor_exposures: Option<&FactorExposureMatrix>,
    weights: Option<&[f32]>,
    time_index: Option<&[i64]>,
    categorical_skip_cols: &[usize],
) -> EngineResult<Option<SpectralExposureNeutralizer>> {
    let Some(config) = params.neutralization_config else {
        return Ok(None);
    };
    if config.kind != NeutralizationKind::ExposurePenalty {
        return Ok(None);
    }
    if params.neutralization_per_era && time_index.is_none() {
        return Err(EngineError::ContractViolation(
            "time_index is required when neutralization_per_era=True".to_string(),
        ));
    }
    if !config.split_penalty.is_finite() || config.split_penalty < 0.0 {
        return Err(EngineError::InvalidConfig(
            "factor_penalty must be finite and >= 0".to_string(),
        ));
    }
    if config.split_penalty == 0.0 {
        return Ok(None);
    }
    let era_ids = if params.neutralization_per_era {
        time_index
    } else {
        None
    };
    if let Some(exposures) = factor_exposures {
        SpectralExposureNeutralizer::new(
            exposures.row_count,
            exposures.factor_count,
            &exposures.values,
            weights,
            era_ids,
            config.split_penalty,
            &[],
        )
    } else {
        let values = raw_features.filter(|v| !v.is_empty()).ok_or_else(|| {
            EngineError::ContractViolation(
                "exposure_penalty neutralization without factor_exposures requires dense training feature values"
                    .to_string(),
            )
        })?;
        SpectralExposureNeutralizer::new(
            row_count,
            feature_count,
            values,
            weights,
            era_ids,
            config.split_penalty,
            categorical_skip_cols,
        )
    }
}

pub(crate) fn build_spectral_exposure_neutralizer(
    params: &TrainParams,
    dataset: &TrainingDataset,
    categorical_skip_cols: &[usize],
) -> EngineResult<Option<SpectralExposureNeutralizer>> {
    build_spectral_exposure_neutralizer_from_parts(
        params,
        dataset.matrix.row_count,
        dataset.matrix.feature_count,
        Some(&dataset.matrix.values),
        dataset.factor_exposures.as_ref(),
        dataset.sample_weights.as_deref(),
        dataset.time_index.as_deref(),
        categorical_skip_cols,
    )
}
