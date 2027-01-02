use alloygbm_core::GradientPair;

use super::{fill_rowwise_gradients, weighted_quantile};
use crate::error::{EngineError, EngineResult};
use crate::traits::ObjectiveOps;

fn validate_delta(delta: f32, name: &str) -> EngineResult<()> {
    if !delta.is_finite() || delta <= 0.0 {
        return Err(EngineError::InvalidConfig(format!(
            "{name} delta must be finite and > 0 (got {delta})"
        )));
    }
    Ok(())
}

fn validate_lengths_and_weights(
    predictions: &[f32],
    targets: &[f32],
    sample_weights: Option<&[f32]>,
) -> EngineResult<()> {
    if predictions.len() != targets.len() {
        return Err(EngineError::ContractViolation(format!(
            "predictions length {} does not match targets length {}",
            predictions.len(),
            targets.len()
        )));
    }
    if let Some(weights) = sample_weights
        && weights.len() != targets.len()
    {
        return Err(EngineError::ContractViolation(format!(
            "weights length {} does not match targets length {}",
            weights.len(),
            targets.len()
        )));
    }
    Ok(())
}

fn weighted_mean_target(targets: &[f32], sample_weights: Option<&[f32]>) -> EngineResult<f32> {
    if targets.is_empty() {
        return Err(EngineError::ContractViolation(
            "targets cannot be empty".to_string(),
        ));
    }
    if let Some(weights) = sample_weights {
        if weights.len() != targets.len() {
            return Err(EngineError::ContractViolation(format!(
                "weights length {} does not match targets length {}",
                weights.len(),
                targets.len()
            )));
        }
        let mut weighted_sum = 0.0_f64;
        let mut weight_sum = 0.0_f64;
        for (&target, &weight) in targets.iter().zip(weights) {
            if !weight.is_finite() || weight < 0.0 {
                return Err(EngineError::ContractViolation(
                    "sample weights must be finite and non-negative".to_string(),
                ));
            }
            weighted_sum += f64::from(target) * f64::from(weight);
            weight_sum += f64::from(weight);
        }
        if weight_sum <= 0.0 {
            return Err(EngineError::ContractViolation(
                "sample weight sum must be greater than 0".to_string(),
            ));
        }
        return Ok((weighted_sum / weight_sum) as f32);
    }
    let sum: f64 = targets.iter().map(|&t| f64::from(t)).sum();
    Ok((sum / targets.len() as f64) as f32)
}

/// Huber loss objective (LightGBM formulation: clipped linear gradient with unit Hessian).
///
/// For residual `r = pred - target` and scale `delta > 0`:
/// - `loss = 0.5 * r^2` if `|r| <= delta`, else `delta * (|r| - 0.5 * delta)`
/// - `grad = r.clamp(-delta, delta)`
/// - `hess = 1.0` (strictly positive everywhere for valid Newton steps)
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HuberObjective {
    pub delta: f32,
}

impl HuberObjective {
    pub fn new(delta: f32) -> EngineResult<Self> {
        validate_delta(delta, "huber")?;
        Ok(Self { delta })
    }
}

impl Default for HuberObjective {
    fn default() -> Self {
        Self { delta: 1.0 }
    }
}

impl ObjectiveOps for HuberObjective {
    fn objective_name(&self) -> &str {
        "huber"
    }

    fn initial_prediction(
        &self,
        targets: &[f32],
        sample_weights: Option<&[f32]>,
    ) -> EngineResult<f32> {
        validate_delta(self.delta, "huber")?;
        weighted_mean_target(targets, sample_weights)
    }

    fn compute_gradients(
        &self,
        predictions: &[f32],
        targets: &[f32],
        sample_weights: Option<&[f32]>,
    ) -> EngineResult<Vec<GradientPair>> {
        validate_delta(self.delta, "huber")?;
        validate_lengths_and_weights(predictions, targets, sample_weights)?;
        let delta = self.delta;
        let mut gradients = Vec::with_capacity(predictions.len());
        for index in 0..predictions.len() {
            let weight = sample_weights.map_or(1.0, |weights| weights[index]);
            if !weight.is_finite() || weight < 0.0 {
                return Err(EngineError::ContractViolation(
                    "sample weights must be finite and non-negative".to_string(),
                ));
            }
            if weight == 0.0 {
                gradients.push(GradientPair {
                    grad: 0.0,
                    hess: 0.0,
                });
            } else {
                let r = predictions[index] - targets[index];
                let grad = r.clamp(-delta, delta) * weight;
                gradients.push(GradientPair::new(grad, weight)?);
            }
        }
        Ok(gradients)
    }

    fn compute_gradients_into(
        &self,
        predictions: &[f32],
        targets: &[f32],
        sample_weights: Option<&[f32]>,
        buffer: &mut Vec<GradientPair>,
    ) -> EngineResult<()> {
        validate_delta(self.delta, "huber")?;
        validate_lengths_and_weights(predictions, targets, sample_weights)?;
        let delta = self.delta;
        fill_rowwise_gradients(buffer, predictions.len(), |index| {
            let weight = sample_weights.map_or(1.0, |weights| weights[index]);
            let r = predictions[index] - targets[index];
            GradientPair {
                grad: r.clamp(-delta, delta) * weight,
                hess: weight,
            }
        });
        Ok(())
    }

    fn loss(
        &self,
        predictions: &[f32],
        targets: &[f32],
        sample_weights: Option<&[f32]>,
    ) -> EngineResult<f32> {
        validate_delta(self.delta, "huber")?;
        validate_lengths_and_weights(predictions, targets, sample_weights)?;
        if predictions.is_empty() {
            return Err(EngineError::ContractViolation(
                "predictions cannot be empty".to_string(),
            ));
        }
        let delta = f64::from(self.delta);
        let mut loss_sum = 0.0_f64;
        let mut weight_sum = 0.0_f64;
        for index in 0..predictions.len() {
            let weight = f64::from(sample_weights.map_or(1.0, |w| w[index]));
            if !weight.is_finite() || weight < 0.0 {
                return Err(EngineError::ContractViolation(
                    "sample weights must be finite and non-negative".to_string(),
                ));
            }
            let abs_r = (f64::from(predictions[index]) - f64::from(targets[index])).abs();
            let row_loss = if abs_r <= delta {
                0.5 * abs_r * abs_r
            } else {
                delta * (abs_r - 0.5 * delta)
            };
            loss_sum += row_loss * weight;
            weight_sum += weight;
        }
        if weight_sum <= 0.0 {
            return Err(EngineError::ContractViolation(
                "sample weight sum must be greater than 0".to_string(),
            ));
        }
        Ok((loss_sum / weight_sum) as f32)
    }
}

/// Smooth Pseudo-Huber loss objective (twice differentiable everywhere).
///
/// For residual `r = pred - target`, scale `delta > 0`, and `t = sqrt(1 + (r / delta)^2)`:
/// - `loss = delta^2 * (t - 1)`
/// - `grad = r / t` (bounded in `(-delta, delta)`)
/// - `hess = 1.0` (the exact global quadratic majorizer `1 >= 1 / t^3`, which
///   matches the true second derivative near `r = 0` while preventing the
///   `-r * t^2` Newton-step explosion on extreme outliers where `1 / t^3 -> 0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PseudoHuberObjective {
    pub delta: f32,
}

impl PseudoHuberObjective {
    pub fn new(delta: f32) -> EngineResult<Self> {
        validate_delta(delta, "pseudo_huber")?;
        Ok(Self { delta })
    }
}

impl Default for PseudoHuberObjective {
    fn default() -> Self {
        Self { delta: 1.0 }
    }
}

#[inline]
fn pseudo_huber_grad_hess(pred: f32, target: f32, delta: f64) -> (f32, f32) {
    let r = f64::from(pred) - f64::from(target);
    let scaled = r / delta;
    let t = (1.0 + scaled * scaled).sqrt();
    let grad = (r / t) as f32;
    (grad, 1.0)
}

impl ObjectiveOps for PseudoHuberObjective {
    fn objective_name(&self) -> &str {
        "pseudo_huber"
    }

    fn initial_prediction(
        &self,
        targets: &[f32],
        sample_weights: Option<&[f32]>,
    ) -> EngineResult<f32> {
        validate_delta(self.delta, "pseudo_huber")?;
        weighted_mean_target(targets, sample_weights)
    }

    fn compute_gradients(
        &self,
        predictions: &[f32],
        targets: &[f32],
        sample_weights: Option<&[f32]>,
    ) -> EngineResult<Vec<GradientPair>> {
        validate_delta(self.delta, "pseudo_huber")?;
        validate_lengths_and_weights(predictions, targets, sample_weights)?;
        let delta = f64::from(self.delta);
        let mut gradients = Vec::with_capacity(predictions.len());
        for index in 0..predictions.len() {
            let weight = sample_weights.map_or(1.0, |weights| weights[index]);
            if !weight.is_finite() || weight < 0.0 {
                return Err(EngineError::ContractViolation(
                    "sample weights must be finite and non-negative".to_string(),
                ));
            }
            if weight == 0.0 {
                gradients.push(GradientPair {
                    grad: 0.0,
                    hess: 0.0,
                });
            } else {
                let (grad, hess) =
                    pseudo_huber_grad_hess(predictions[index], targets[index], delta);
                gradients.push(GradientPair::new(grad * weight, hess * weight)?);
            }
        }
        Ok(gradients)
    }

    fn compute_gradients_into(
        &self,
        predictions: &[f32],
        targets: &[f32],
        sample_weights: Option<&[f32]>,
        buffer: &mut Vec<GradientPair>,
    ) -> EngineResult<()> {
        validate_delta(self.delta, "pseudo_huber")?;
        validate_lengths_and_weights(predictions, targets, sample_weights)?;
        let delta = f64::from(self.delta);
        fill_rowwise_gradients(buffer, predictions.len(), |index| {
            let weight = sample_weights.map_or(1.0, |weights| weights[index]);
            let (grad, hess) = pseudo_huber_grad_hess(predictions[index], targets[index], delta);
            GradientPair {
                grad: grad * weight,
                hess: hess * weight,
            }
        });
        Ok(())
    }

    fn loss(
        &self,
        predictions: &[f32],
        targets: &[f32],
        sample_weights: Option<&[f32]>,
    ) -> EngineResult<f32> {
        validate_delta(self.delta, "pseudo_huber")?;
        validate_lengths_and_weights(predictions, targets, sample_weights)?;
        if predictions.is_empty() {
            return Err(EngineError::ContractViolation(
                "predictions cannot be empty".to_string(),
            ));
        }
        let delta = f64::from(self.delta);
        let delta_sq = delta * delta;
        let mut loss_sum = 0.0_f64;
        let mut weight_sum = 0.0_f64;
        for index in 0..predictions.len() {
            let weight = f64::from(sample_weights.map_or(1.0, |w| w[index]));
            if !weight.is_finite() || weight < 0.0 {
                return Err(EngineError::ContractViolation(
                    "sample weights must be finite and non-negative".to_string(),
                ));
            }
            let scaled = (f64::from(predictions[index]) - f64::from(targets[index])) / delta;
            let t = (1.0 + scaled * scaled).sqrt();
            loss_sum += delta_sq * (t - 1.0) * weight;
            weight_sum += weight;
        }
        if weight_sum <= 0.0 {
            return Err(EngineError::ContractViolation(
                "sample weight sum must be greater than 0".to_string(),
            ));
        }
        Ok((loss_sum / weight_sum) as f32)
    }
}

/// Absolute error (L1 / MAE) regression objective.
///
/// Uses the weighted median as initial prediction and `quantile_alpha() -> Some(0.5)`
/// so empirical-median leaf refinement runs automatically after every tree.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AbsoluteErrorObjective;

impl ObjectiveOps for AbsoluteErrorObjective {
    fn objective_name(&self) -> &str {
        "absolute_error"
    }

    fn quantile_alpha(&self) -> Option<f32> {
        Some(0.5)
    }

    fn supports_leaf_refinement(&self) -> bool {
        false
    }

    fn initial_prediction(
        &self,
        targets: &[f32],
        sample_weights: Option<&[f32]>,
    ) -> EngineResult<f32> {
        weighted_quantile(targets, sample_weights, 0.5)
    }

    fn compute_gradients(
        &self,
        predictions: &[f32],
        targets: &[f32],
        sample_weights: Option<&[f32]>,
    ) -> EngineResult<Vec<GradientPair>> {
        validate_lengths_and_weights(predictions, targets, sample_weights)?;
        let mut gradients = Vec::with_capacity(predictions.len());
        for index in 0..predictions.len() {
            let weight = sample_weights.map_or(1.0, |weights| weights[index]);
            if !weight.is_finite() || weight <= 0.0 {
                return Err(EngineError::ContractViolation(
                    "sample weights must be finite and > 0".to_string(),
                ));
            }
            let pred = predictions[index];
            let target = targets[index];
            let sign = if pred > target {
                1.0
            } else if pred < target {
                -1.0
            } else {
                0.0
            };
            gradients.push(GradientPair::new(sign * weight, weight)?);
        }
        Ok(gradients)
    }

    fn compute_gradients_into(
        &self,
        predictions: &[f32],
        targets: &[f32],
        sample_weights: Option<&[f32]>,
        buffer: &mut Vec<GradientPair>,
    ) -> EngineResult<()> {
        validate_lengths_and_weights(predictions, targets, sample_weights)?;
        fill_rowwise_gradients(buffer, predictions.len(), |index| {
            let weight = sample_weights.map_or(1.0, |weights| weights[index]);
            let pred = predictions[index];
            let target = targets[index];
            let sign = if pred > target {
                1.0
            } else if pred < target {
                -1.0
            } else {
                0.0
            };
            GradientPair {
                grad: sign * weight,
                hess: weight,
            }
        });
        Ok(())
    }

    fn loss(
        &self,
        predictions: &[f32],
        targets: &[f32],
        sample_weights: Option<&[f32]>,
    ) -> EngineResult<f32> {
        validate_lengths_and_weights(predictions, targets, sample_weights)?;
        if predictions.is_empty() {
            return Err(EngineError::ContractViolation(
                "predictions cannot be empty".to_string(),
            ));
        }
        let mut loss_sum = 0.0_f64;
        let mut weight_sum = 0.0_f64;
        for index in 0..predictions.len() {
            let weight = f64::from(sample_weights.map_or(1.0, |w| w[index]));
            if !weight.is_finite() || weight <= 0.0 {
                return Err(EngineError::ContractViolation(
                    "sample weights must be finite and > 0".to_string(),
                ));
            }
            loss_sum += (f64::from(predictions[index]) - f64::from(targets[index])).abs() * weight;
            weight_sum += weight;
        }
        Ok((loss_sum / weight_sum) as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn robust_gradients_match_loss_and_reusable_buffer() {
        for objective in [
            &HuberObjective::default() as &dyn ObjectiveOps,
            &PseudoHuberObjective::default(),
        ] {
            let targets = [0.0; 3];
            let predictions = [-2.0, 0.4, 3.0];
            let weights = [2.0, 3.0, 0.0];
            let gradients = objective
                .compute_gradients(&predictions, &targets, Some(&weights))
                .unwrap();
            let mut reused = Vec::new();
            objective
                .compute_gradients_into(&predictions, &targets, Some(&weights), &mut reused)
                .unwrap();
            assert_eq!(reused, gradients);
            let eps = 0.001;
            for index in 0..targets.len() {
                let mut upper = predictions;
                let mut lower = predictions;
                upper[index] += eps;
                lower[index] -= eps;
                let finite_difference = (objective.loss(&upper, &targets, Some(&weights)).unwrap()
                    - objective.loss(&lower, &targets, Some(&weights)).unwrap())
                    / (2.0 * eps);
                assert!((finite_difference * 5.0 - gradients[index].grad).abs() < 0.001);
                assert_eq!(gradients[index].hess, weights[index]);
            }
        }
    }

    #[test]
    fn absolute_error_initial_prediction_is_weighted_median() {
        let targets = [30.0, 1.0, 5.0];
        assert_eq!(
            AbsoluteErrorObjective
                .initial_prediction(&targets, Some(&[10.0, 1.0, 2.0]))
                .unwrap(),
            30.0
        );
    }
}
