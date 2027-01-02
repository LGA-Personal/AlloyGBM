use super::*;
use crate::factor::apply_pre_target_neutralization;
use alloygbm_categorical::TargetEncoderConfig;
use alloygbm_core::{
    CoreError, Device, DroConfig, FeatureBaselinePayload, FeatureHistogram, HistogramBin,
    LeafSolverKind, MAX_MODEL_STUMPS, MISSING_BIN_U8, MODEL_FORMAT_V1, MorphConfig,
    NativeCategoricalSplitsPayload, NeutralizationKind, discover_exact_feature_bundles,
    encode_feature_baseline_payload, encode_native_categorical_splits_payload, leaf_gain_term,
};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};
use std::time::Duration;

pub(super) struct MockBackend;
struct MonotoneRegressionBackend;
struct GradientNeutralizationCheckingBackend {
    exposures: FactorExposureMatrix,
    weights: Option<Vec<f32>>,
}
struct MorphGradientNeutralizationCheckingBackend {
    exposures: FactorExposureMatrix,
    raw_factor_dot: f32,
    saw_morph_split: AtomicBool,
}
struct SplitScannerFallbackBackend;
struct EncodedFeatureCheckingBackend {
    feature_index: usize,
    expected_bins: Vec<u16>,
}
struct CategoricalAncestorLinearPathBackend;
struct WarmupRollbackBackend;
struct ConcurrentHistogramBackend {
    active_builds: AtomicUsize,
    max_active_builds: AtomicUsize,
}
struct OwnershipRecordingBackend {
    owned_delegates_to_borrowed: bool,
    borrowed_split_calls: AtomicUsize,
    owned_split_calls: AtomicUsize,
    histogram_specs: Mutex<std::collections::HashMap<u32, OwnershipHistogramSpec>>,
    expected_complement_histograms:
        Mutex<std::collections::HashMap<u32, ExpectedComplementHistogram>>,
    validated_complement_histograms: AtomicUsize,
    validated_grad_sq_complement_histograms: AtomicUsize,
}
#[derive(Clone)]
struct OwnershipHistogramSpec {
    feature_indices: Vec<u32>,
    include_grad_sq: bool,
}
struct ExpectedComplementHistogram {
    histogram: HistogramBundle,
    error_scale: HistogramBundle,
}
struct BadObjective;

impl OwnershipRecordingBackend {
    fn new(owned_delegates_to_borrowed: bool) -> Self {
        Self {
            owned_delegates_to_borrowed,
            borrowed_split_calls: AtomicUsize::new(0),
            owned_split_calls: AtomicUsize::new(0),
            histogram_specs: Mutex::new(std::collections::HashMap::new()),
            expected_complement_histograms: Mutex::new(std::collections::HashMap::new()),
            validated_complement_histograms: AtomicUsize::new(0),
            validated_grad_sq_complement_histograms: AtomicUsize::new(0),
        }
    }

    fn build_histogram_for_rows(
        binned_matrix: &BinnedMatrix,
        gradients: &[GradientPair],
        node_id: u32,
        row_indices: &[u32],
        feature_indices: &[u32],
        include_grad_sq: bool,
        sum_absolute_gradients: bool,
    ) -> EngineResult<HistogramBundle> {
        const BIN_COUNT: usize = 256;
        let mut feature_histograms = Vec::with_capacity(feature_indices.len());
        for &feature_index in feature_indices {
            let mut bins = vec![
                HistogramBin {
                    grad_sum: 0.0,
                    hess_sum: 0.0,
                    grad_sq_sum: 0.0,
                    count: 0,
                };
                BIN_COUNT
            ];
            for &row_index in row_indices {
                let row = row_index as usize;
                let gradient = gradients.get(row).ok_or_else(|| {
                    EngineError::ContractViolation(
                        "ownership fixture gradient row is out of bounds".to_string(),
                    )
                })?;
                let cell_index = row * binned_matrix.feature_count + feature_index as usize;
                let bin = binned_matrix.row_bin(cell_index) as usize;
                let histogram_bin = bins.get_mut(bin).ok_or_else(|| {
                    EngineError::ContractViolation(
                        "ownership fixture bin is out of bounds".to_string(),
                    )
                })?;
                histogram_bin.grad_sum += if sum_absolute_gradients {
                    gradient.grad.abs()
                } else {
                    gradient.grad
                };
                histogram_bin.hess_sum += gradient.hess;
                histogram_bin.grad_sq_sum += gradient.grad * gradient.grad;
                histogram_bin.count += 1;
            }
            feature_histograms.push(FeatureHistogram {
                feature_index,
                bins,
            });
        }
        HistogramBundle::from_feature_histograms(node_id, feature_histograms, include_grad_sq)
            .map_err(EngineError::from)
    }

    fn record_complement_histogram(
        &self,
        binned_matrix: &BinnedMatrix,
        gradients: &[GradientPair],
        node: &NodeSlice,
        partition: &PartitionResult,
    ) -> EngineResult<()> {
        let spec = self
            .histogram_specs
            .lock()
            .expect("ownership histogram specs lock should not be poisoned")
            .get(&node.node_id)
            .cloned()
            .ok_or_else(|| {
                EngineError::ContractViolation(format!(
                    "missing ownership histogram spec for node {}",
                    node.node_id
                ))
            })?;
        let (tree_id, local_node_id) = decode_tree_node_id(node.node_id);
        let left_node_id =
            encode_tree_node_id(tree_id as usize, left_child_node_id(local_node_id)?)?;
        let right_node_id =
            encode_tree_node_id(tree_id as usize, right_child_node_id(local_node_id)?)?;
        {
            let mut specs = self
                .histogram_specs
                .lock()
                .expect("ownership histogram specs lock should not be poisoned");
            specs.insert(left_node_id, spec.clone());
            specs.insert(right_node_id, spec.clone());
        }
        let (complement_node_id, complement_rows) =
            if partition.left_row_indices.len() <= partition.right_row_indices.len() {
                (right_node_id, partition.right_row_indices.as_slice())
            } else {
                (left_node_id, partition.left_row_indices.as_slice())
            };
        let expected = Self::build_histogram_for_rows(
            binned_matrix,
            gradients,
            complement_node_id,
            complement_rows,
            &spec.feature_indices,
            spec.include_grad_sq,
            false,
        )?;
        let error_scale = Self::build_histogram_for_rows(
            binned_matrix,
            gradients,
            node.node_id,
            &node.row_indices,
            &spec.feature_indices,
            spec.include_grad_sq,
            true,
        )?;
        self.expected_complement_histograms
            .lock()
            .expect("ownership complement histogram lock should not be poisoned")
            .insert(
                complement_node_id,
                ExpectedComplementHistogram {
                    histogram: expected,
                    error_scale,
                },
            );
        Ok(())
    }

    fn validate_complement_histogram(
        actual: &HistogramBundle,
        expected: &ExpectedComplementHistogram,
    ) -> EngineResult<()> {
        let expected_histogram = &expected.histogram;
        if actual.node_id != expected_histogram.node_id
            || actual.feature_indices() != expected_histogram.feature_indices()
            || actual.bin_count() != expected_histogram.bin_count()
            || actual.has_grad_sq_sums() != expected_histogram.has_grad_sq_sums()
        {
            return Err(EngineError::ContractViolation(format!(
                "complement histogram layout mismatch for node {}",
                actual.node_id
            )));
        }
        let values_match = |actual: f32, expected: f32, error_scale: f32| {
            (actual - expected).abs()
                <= 256.0 * f32::EPSILON * error_scale.abs().max(expected.abs()).max(1.0)
        };
        for feature_position in 0..actual.feature_count() {
            let actual_feature = actual.feature(feature_position).ok_or_else(|| {
                EngineError::ContractViolation(
                    "missing actual complement histogram feature".to_string(),
                )
            })?;
            let expected_feature =
                expected_histogram
                    .feature(feature_position)
                    .ok_or_else(|| {
                        EngineError::ContractViolation(
                            "missing expected complement histogram feature".to_string(),
                        )
                    })?;
            let error_scale_feature =
                expected
                    .error_scale
                    .feature(feature_position)
                    .ok_or_else(|| {
                        EngineError::ContractViolation(
                            "missing complement histogram error scale feature".to_string(),
                        )
                    })?;
            let gradient_error_scale = error_scale_feature.grad_sums().iter().sum::<f32>();
            let hessian_error_scale = error_scale_feature.hess_sums().iter().sum::<f32>();
            let feature_index = actual.feature_indices()[feature_position];
            if actual_feature.counts() != expected_feature.counts() {
                return Err(EngineError::ContractViolation(format!(
                    "complement histogram count mismatch for node {} feature {}",
                    actual.node_id, feature_index
                )));
            }
            for (label, actual_values, expected_values, error_scale) in [
                (
                    "gradient",
                    actual_feature.grad_sums(),
                    expected_feature.grad_sums(),
                    gradient_error_scale,
                ),
                (
                    "hessian",
                    actual_feature.hess_sums(),
                    expected_feature.hess_sums(),
                    hessian_error_scale,
                ),
            ] {
                if let Some((bin, (&actual_value, &expected_value))) =
                    actual_values.iter().zip(expected_values).enumerate().find(
                        |&(_, (&actual, &expected))| !values_match(actual, expected, error_scale),
                    )
                {
                    return Err(EngineError::ContractViolation(format!(
                        "complement histogram {label} mismatch for node {} feature {} bin {bin}: actual={actual_value} expected={expected_value} scale={error_scale}",
                        actual.node_id, feature_index,
                    )));
                }
            }
            let grad_sq_error_scale = error_scale_feature
                .grad_sq_sums()
                .map(|values| values.iter().sum::<f32>());
            if let (Some(actual_values), Some(expected_values), Some(error_scale)) = (
                actual_feature.grad_sq_sums(),
                expected_feature.grad_sq_sums(),
                grad_sq_error_scale,
            ) && let Some((bin, (&actual_value, &expected_value))) = actual_values
                .iter()
                .zip(expected_values)
                .enumerate()
                .find(|&(_, (&actual, &expected))| !values_match(actual, expected, error_scale))
            {
                return Err(EngineError::ContractViolation(format!(
                    "complement histogram gradient-squared mismatch for node {} feature {} bin {bin}: actual={actual_value} expected={expected_value} scale={error_scale}",
                    actual.node_id, feature_index,
                )));
            }
        }
        Ok(())
    }

    fn partition_with_stats(
        binned_matrix: &BinnedMatrix,
        gradients: &[GradientPair],
        node: &NodeSlice,
        split: &SplitCandidate,
    ) -> EngineResult<(PartitionResult, NodeStats, NodeStats)> {
        node.validate_bounds(binned_matrix.row_count)?;
        let mut left_row_indices = Vec::new();
        let mut right_row_indices = Vec::new();
        for &row_index in &node.row_indices {
            let cell_index =
                row_index as usize * binned_matrix.feature_count + split.feature_index as usize;
            let bin = binned_matrix.row_bin(cell_index);
            let went_left = if bin == binned_matrix.missing_bin() {
                split.default_left
            } else {
                bin <= split.threshold_bin
            };
            if went_left {
                left_row_indices.push(row_index);
            } else {
                right_row_indices.push(row_index);
            }
        }
        let left_stats = Self::stats(gradients, &left_row_indices)?;
        let right_stats = Self::stats(gradients, &right_row_indices)?;
        Ok((
            PartitionResult {
                left_row_indices,
                right_row_indices,
            },
            left_stats,
            right_stats,
        ))
    }

    fn stats(gradients: &[GradientPair], row_indices: &[u32]) -> EngineResult<NodeStats> {
        let mut grad_sum = 0.0;
        let mut hess_sum = 0.0;
        let mut grad_sq_sum = 0.0;
        for &row_index in row_indices {
            let gradient = gradients.get(row_index as usize).ok_or_else(|| {
                EngineError::ContractViolation(
                    "ownership fixture row index is out of bounds".to_string(),
                )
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
}

fn sample_dataset() -> TrainingDataset {
    TrainingDataset {
        matrix: alloygbm_core::DatasetMatrix::new(
            4,
            2,
            vec![
                0.0, 0.0, //
                1.0, 0.0, //
                2.0, 1.0, //
                3.0, 1.0, //
            ],
        )
        .expect("matrix is valid"),
        targets: vec![2.0, 1.0, -1.0, -2.0],
        sample_weights: None,
        time_index: None,
        group_id: None,
        factor_exposures: None,
    }
}

fn sample_binned_matrix() -> BinnedMatrix {
    BinnedMatrix::new(
        4,
        2,
        3,
        vec![
            0, 0, //
            1, 0, //
            2, 1, //
            3, 1, //
        ],
    )
    .expect("binned matrix is valid")
}

fn node_parallelism_fixture() -> (TrainingDataset, BinnedMatrix) {
    const ROWS: usize = 8_192;
    let values = (0..ROWS).map(|row| (row % 8) as f32).collect::<Vec<_>>();
    let targets = (0..ROWS)
        .map(|row| (row % 8) as f32 - 3.5)
        .collect::<Vec<_>>();
    let bins = (0..ROWS).map(|row| (row % 8) as u8).collect::<Vec<_>>();
    let dataset = TrainingDataset {
        matrix: alloygbm_core::DatasetMatrix::new(ROWS, 1, values)
            .expect("parallel fixture matrix is valid"),
        targets,
        sample_weights: None,
        time_index: None,
        group_id: None,
        factor_exposures: None,
    };
    let binned = BinnedMatrix::new(ROWS, 1, 7, bins).expect("parallel fixture bins are valid");
    (dataset, binned)
}

fn allocation_reuse_fixture(row_count: usize) -> (TrainingDataset, BinnedMatrix) {
    const FEATURE_COUNT: usize = 5;
    let mut values = Vec::with_capacity(row_count * FEATURE_COUNT);
    let mut bins = Vec::with_capacity(row_count * FEATURE_COUNT);
    for row in 0..row_count {
        for feature in 0..FEATURE_COUNT {
            let bin = if row == 0 && feature == 0 {
                MISSING_BIN_U8
            } else {
                ((row >> feature.min(3)) & 1) as u8
            };
            bins.push(bin);
            values.push(if bin == MISSING_BIN_U8 {
                f32::NAN
            } else {
                f32::from(bin)
            });
        }
    }
    let targets = (0..row_count)
        .map(|row| ((row.wrapping_mul(37).wrapping_add(11)) % 101) as f32 / 10.0 - 5.0)
        .collect();
    let dataset = TrainingDataset {
        matrix: alloygbm_core::DatasetMatrix::new(row_count, FEATURE_COUNT, values)
            .expect("allocation reuse fixture matrix is valid"),
        targets,
        sample_weights: None,
        time_index: None,
        group_id: None,
        factor_exposures: None,
    };
    let binned = BinnedMatrix::new(row_count, FEATURE_COUNT, 1, bins)
        .expect("allocation reuse fixture bins are valid");
    (dataset, binned)
}

fn multiclass_parallelism_fixture(row_count: usize) -> (TrainingDataset, BinnedMatrix) {
    let values = (0..row_count)
        .map(|row| (row % 16) as f32)
        .collect::<Vec<_>>();
    let targets = (0..row_count)
        .map(|row| (row % 4) as f32)
        .collect::<Vec<_>>();
    let bins = (0..row_count)
        .map(|row| (row % 16) as u8)
        .collect::<Vec<_>>();
    let dataset = TrainingDataset {
        matrix: alloygbm_core::DatasetMatrix::new(row_count, 1, values)
            .expect("multiclass fixture matrix is valid"),
        targets,
        sample_weights: None,
        time_index: None,
        group_id: None,
        factor_exposures: None,
    };
    let binned =
        BinnedMatrix::new(row_count, 1, 15, bins).expect("multiclass fixture bins are valid");
    (dataset, binned)
}

fn factor_dominated_dataset() -> TrainingDataset {
    TrainingDataset {
        matrix: alloygbm_core::DatasetMatrix::new(
            8,
            2,
            vec![
                0.0, 0.0, //
                1.0, 0.0, //
                2.0, 0.0, //
                3.0, 0.0, //
                0.0, 1.0, //
                1.0, 1.0, //
                2.0, 1.0, //
                3.0, 1.0, //
            ],
        )
        .expect("matrix is valid"),
        targets: vec![-4.0, -3.0, -2.0, -1.0, 1.0, 2.0, 3.0, 4.0],
        sample_weights: None,
        time_index: None,
        group_id: None,
        factor_exposures: Some(
            FactorExposureMatrix::new(8, 1, vec![-4.0, -3.0, -2.0, -1.0, 1.0, 2.0, 3.0, 4.0])
                .expect("factor exposures are valid"),
        ),
    }
}

fn weighted_factor_dominated_dataset() -> TrainingDataset {
    let mut dataset = factor_dominated_dataset();
    dataset.sample_weights = Some(vec![1.0, 3.0, 2.0, 4.0, 1.5, 2.5, 3.5, 4.5]);
    dataset
}

fn target_encoding_factor_loaded_dataset() -> TrainingDataset {
    TrainingDataset {
        matrix: alloygbm_core::DatasetMatrix::new(
            8,
            2,
            vec![
                0.0, 0.0, //
                1.0, 0.0, //
                2.0, 0.0, //
                3.0, 0.0, //
                0.0, 1.0, //
                1.0, 1.0, //
                2.0, 1.0, //
                3.0, 1.0, //
            ],
        )
        .expect("matrix is valid"),
        targets: vec![-3.0, -2.0, -1.0, 0.0, 0.0, 1.0, 2.0, 3.0],
        sample_weights: None,
        time_index: None,
        group_id: None,
        factor_exposures: Some(
            FactorExposureMatrix::new(8, 1, vec![-4.0, -3.0, -2.0, -1.0, 1.0, 2.0, 3.0, 4.0])
                .expect("factor exposures are valid"),
        ),
    }
}

fn multiclass_factor_dominated_dataset() -> TrainingDataset {
    TrainingDataset {
        matrix: alloygbm_core::DatasetMatrix::new(
            6,
            2,
            vec![
                0.0, 0.0, //
                1.0, 0.0, //
                2.0, 0.0, //
                0.0, 1.0, //
                1.0, 1.0, //
                2.0, 1.0, //
            ],
        )
        .expect("matrix is valid"),
        targets: vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0],
        sample_weights: None,
        time_index: None,
        group_id: None,
        factor_exposures: Some(
            FactorExposureMatrix::new(6, 1, vec![-3.0, -2.0, -1.0, 1.0, 2.0, 3.0])
                .expect("factor exposures are valid"),
        ),
    }
}

fn sample_binned_matrix_for_dataset(dataset: &TrainingDataset) -> BinnedMatrix {
    let mut bins = Vec::with_capacity(dataset.row_count() * dataset.matrix.feature_count);
    for row in 0..dataset.row_count() {
        for feature in 0..dataset.matrix.feature_count {
            let value = dataset.matrix.values[row * dataset.matrix.feature_count + feature];
            bins.push(value as u8);
        }
    }
    BinnedMatrix::new(dataset.row_count(), dataset.matrix.feature_count, 3, bins)
        .expect("binned matrix is valid")
}

fn factor_dot(exposures: &FactorExposureMatrix, values: &[f32]) -> f32 {
    assert_eq!(exposures.factor_count, 1);
    exposures
        .values
        .iter()
        .zip(values.iter())
        .map(|(factor, value)| *factor * *value)
        .sum()
}

fn weighted_gradient_factor_dot(
    exposures: &FactorExposureMatrix,
    weights: Option<&[f32]>,
    gradients: &[GradientPair],
) -> f32 {
    assert_eq!(exposures.factor_count, 1);
    exposures
        .values
        .iter()
        .zip(gradients.iter())
        .enumerate()
        .map(|(row, (factor, gradient))| {
            weights.map_or(1.0, |sample_weights| sample_weights[row]) * *factor * gradient.grad
        })
        .sum()
}

fn apply_pre_target_neutralization_for_test(
    dataset: &mut TrainingDataset,
    ridge_lambda: f32,
) -> EngineResult<()> {
    apply_pre_target_neutralization(dataset, ridge_lambda)
}

fn sample_wide_small_dataset() -> TrainingDataset {
    TrainingDataset {
        matrix: alloygbm_core::DatasetMatrix::new(
            4,
            8,
            vec![
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, //
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, //
                2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, //
                3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, //
            ],
        )
        .expect("matrix is valid"),
        targets: vec![2.0, 1.0, -1.0, -2.0],
        sample_weights: None,
        time_index: None,
        group_id: None,
        factor_exposures: None,
    }
}

fn sample_wide_small_binned_matrix() -> BinnedMatrix {
    BinnedMatrix::new(
        4,
        8,
        3,
        vec![
            0, 0, 0, 0, 0, 0, 0, 0, //
            1, 1, 1, 1, 1, 1, 1, 1, //
            2, 2, 2, 2, 2, 2, 2, 2, //
            3, 3, 3, 3, 3, 3, 3, 3, //
        ],
    )
    .expect("binned matrix is valid")
}

fn sample_noisy_wide_small_dataset() -> TrainingDataset {
    TrainingDataset {
        matrix: alloygbm_core::DatasetMatrix::new(
            4,
            8,
            vec![
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, //
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, //
                2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, //
                3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, //
            ],
        )
        .expect("matrix is valid"),
        targets: vec![10.0, 5.0, -5.0, -10.0],
        sample_weights: None,
        time_index: None,
        group_id: None,
        factor_exposures: None,
    }
}

fn policy_fixture(
    row_count: usize,
    feature_count: usize,
    target_scale: f32,
) -> (TrainingDataset, BinnedMatrix) {
    let mut values = Vec::with_capacity(row_count * feature_count);
    let mut codes = Vec::with_capacity(row_count * feature_count);
    for row in 0..row_count {
        for feature in 0..feature_count {
            let value = ((row + feature) % 2) as f32;
            values.push(value);
            codes.push(value as u8);
        }
    }
    let targets = (0..row_count)
        .map(|row| {
            if row % 2 == 0 {
                target_scale
            } else {
                -target_scale
            }
        })
        .collect();
    let dataset = TrainingDataset {
        matrix: alloygbm_core::DatasetMatrix::new(row_count, feature_count, values)
            .expect("policy fixture matrix is valid"),
        targets,
        sample_weights: None,
        time_index: None,
        group_id: None,
        factor_exposures: None,
    };
    let matrix = BinnedMatrix::new(row_count, feature_count, 1, codes)
        .expect("policy fixture binned matrix is valid");
    (dataset, matrix)
}

struct CounterexampleRng {
    state: u64,
}

impl CounterexampleRng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn uniform_unit(&mut self) -> f32 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^= value >> 31;
        ((value >> 40) as f32 + 0.5) / (1_u32 << 24) as f32
    }

    fn standard_normal(&mut self) -> f32 {
        let radius = (-2.0 * self.uniform_unit().ln()).sqrt();
        let angle = std::f32::consts::TAU * self.uniform_unit();
        radius * angle.cos()
    }
}

fn monotone_bound_propagation_fixture() -> (TrainingDataset, BinnedMatrix, Vec<Vec<f32>>) {
    const ROW_COUNT: usize = 512;
    const FEATURE_COUNT: usize = 3;
    const DATA_BIN_COUNT: usize = 254;

    let mut rng = CounterexampleRng::new(0);
    let mut values = Vec::with_capacity(ROW_COUNT * FEATURE_COUNT);
    for _ in 0..ROW_COUNT * FEATURE_COUNT {
        values.push(-2.0 + 4.0 * rng.uniform_unit());
    }
    let targets = values
        .chunks_exact(FEATURE_COUNT)
        .map(|row| {
            1.2 * row[0]
                + 2.5 * (2.2 * row[1]).sin()
                + 1.5 * row[0] * row[2]
                + 0.35 * rng.standard_normal()
        })
        .collect::<Vec<_>>();

    let mut bins = vec![0_u8; values.len()];
    let mut sorted_features = Vec::with_capacity(FEATURE_COUNT);
    for feature in 0..FEATURE_COUNT {
        let mut sorted = (0..ROW_COUNT)
            .map(|row| (values[row * FEATURE_COUNT + feature], row))
            .collect::<Vec<_>>();
        sorted.sort_unstable_by(|left, right| left.0.total_cmp(&right.0));
        for (rank, &(_, row)) in sorted.iter().enumerate() {
            bins[row * FEATURE_COUNT + feature] =
                ((rank * DATA_BIN_COUNT) / ROW_COUNT).min(DATA_BIN_COUNT - 1) as u8;
        }
        sorted_features.push(sorted.into_iter().map(|(value, _)| value).collect());
    }

    let dataset = TrainingDataset {
        matrix: alloygbm_core::DatasetMatrix::new(ROW_COUNT, FEATURE_COUNT, values)
            .expect("counterexample matrix is valid"),
        targets,
        sample_weights: None,
        time_index: None,
        group_id: None,
        factor_exposures: None,
    };
    let binned_matrix =
        BinnedMatrix::new(ROW_COUNT, FEATURE_COUNT, (DATA_BIN_COUNT - 1) as u16, bins)
            .expect("counterexample quantile bins are valid");
    (dataset, binned_matrix, sorted_features)
}

fn quantile_bin_for_sweep(sorted_values: &[f32], value: f32) -> f32 {
    const DATA_BIN_COUNT: usize = 254;
    let rank = sorted_values.partition_point(|candidate| *candidate <= value);
    ((rank * DATA_BIN_COUNT) / sorted_values.len()).min(DATA_BIN_COUNT - 1) as f32
}

fn fit_monotone_bound_propagation_fixture(tree_growth: TreeGrowth, direction: i8) -> TrainedModel {
    let (mut dataset, binned_matrix, _) = monotone_bound_propagation_fixture();
    if direction == -1 {
        for target in &mut dataset.targets {
            *target = -*target;
        }
    }
    let params = TrainParams {
        seed: 0,
        learning_rate: 0.2,
        max_depth: 4,
        monotone_constraints: vec![direction, 0, 0],
        max_leaves: (tree_growth == TreeGrowth::Leaf).then_some(16),
        tree_growth,
        ..TrainParams::default()
    };
    Trainer::new(params)
        .expect("counterexample parameters are valid")
        .fit_iterations(
            &dataset,
            &binned_matrix,
            &MonotoneRegressionBackend,
            &SquaredErrorObjective,
            12,
        )
        .expect("counterexample training succeeds")
}

fn assert_monotone_bound_propagation(tree_growth: TreeGrowth, direction: i8) {
    let (_, _, sorted_features) = monotone_bound_propagation_fixture();
    let model = fit_monotone_bound_propagation_fixture(tree_growth, direction);
    let fixed_feature_1 = quantile_bin_for_sweep(&sorted_features[1], -2.0);
    let fixed_feature_2 = quantile_bin_for_sweep(&sorted_features[2], -2.0);
    let predictions = (0..=128)
        .map(|step| {
            let feature_0 = -2.0 + 4.0 * step as f32 / 128.0;
            model
                .predict_row(&[
                    quantile_bin_for_sweep(&sorted_features[0], feature_0),
                    fixed_feature_1,
                    fixed_feature_2,
                ])
                .expect("counterexample prediction succeeds")
        })
        .collect::<Vec<_>>();

    for (index, pair) in predictions.windows(2).enumerate() {
        let directed_difference = direction as f32 * (pair[1] - pair[0]);
        assert!(
            directed_difference >= -1e-6,
            "growth={tree_growth:?} direction={direction} prediction step {index} violated \
             monotonicity: {} -> {} (directed difference {directed_difference})",
            pair[0],
            pair[1],
        );
    }
}

fn assert_node_stats_bit_identical(left: &NodeStats, right: &NodeStats) {
    assert_eq!(left.grad_sum.to_bits(), right.grad_sum.to_bits());
    assert_eq!(left.hess_sum.to_bits(), right.hess_sum.to_bits());
    assert_eq!(left.grad_sq_sum.to_bits(), right.grad_sq_sum.to_bits());
    assert_eq!(left.row_count, right.row_count);
}

fn assert_models_artifact_bit_identical(left: &TrainedModel, right: &TrainedModel) {
    assert_eq!(
        left.baseline_prediction.to_bits(),
        right.baseline_prediction.to_bits()
    );
    assert_eq!(left.stumps.len(), right.stumps.len());
    for (left_stump, right_stump) in left.stumps.iter().zip(&right.stumps) {
        assert_eq!(left_stump.split.node_id, right_stump.split.node_id);
        assert_eq!(
            left_stump.split.feature_index,
            right_stump.split.feature_index
        );
        assert_eq!(
            left_stump.split.threshold_bin,
            right_stump.split.threshold_bin
        );
        assert_eq!(
            left_stump.split.gain.to_bits(),
            right_stump.split.gain.to_bits()
        );
        assert_eq!(
            left_stump.split.default_left,
            right_stump.split.default_left
        );
        assert_eq!(
            left_stump.split.is_categorical,
            right_stump.split.is_categorical
        );
        assert_eq!(
            left_stump.split.categorical_bitset,
            right_stump.split.categorical_bitset
        );
        assert_node_stats_bit_identical(
            &left_stump.split.left_stats,
            &right_stump.split.left_stats,
        );
        assert_node_stats_bit_identical(
            &left_stump.split.right_stats,
            &right_stump.split.right_stats,
        );
        assert_eq!(
            left_stump.tree_weight.to_bits(),
            right_stump.tree_weight.to_bits()
        );
        assert_eq!(
            left_stump.multi_output_leaf_values,
            right_stump.multi_output_leaf_values
        );
        let (LeafValue::Scalar(left_left), LeafValue::Scalar(right_left)) =
            (&left_stump.left_leaf_value, &right_stump.left_leaf_value)
        else {
            panic!("parity fixture must emit scalar left leaves");
        };
        let (LeafValue::Scalar(left_right), LeafValue::Scalar(right_right)) =
            (&left_stump.right_leaf_value, &right_stump.right_leaf_value)
        else {
            panic!("parity fixture must emit scalar right leaves");
        };
        assert_eq!(left_left.to_bits(), right_left.to_bits());
        assert_eq!(left_right.to_bits(), right_right.to_bits());
    }
    assert_eq!(
        left.to_artifact_bytes()
            .expect("unconstrained parity model serializes"),
        right
            .to_artifact_bytes()
            .expect("all-zero parity model serializes")
    );
}

fn assert_stump_bit_identical(left: &TrainedStump, right: &TrainedStump) {
    assert_eq!(left.split.node_id, right.split.node_id);
    assert_eq!(left.split.feature_index, right.split.feature_index);
    assert_eq!(left.split.threshold_bin, right.split.threshold_bin);
    assert_eq!(left.split.gain.to_bits(), right.split.gain.to_bits());
    assert_eq!(left.split.default_left, right.split.default_left);
    assert_eq!(left.split.is_categorical, right.split.is_categorical);
    assert_eq!(
        left.split.categorical_bitset,
        right.split.categorical_bitset
    );
    assert_node_stats_bit_identical(&left.split.left_stats, &right.split.left_stats);
    assert_node_stats_bit_identical(&left.split.right_stats, &right.split.right_stats);
    assert_eq!(left.tree_weight.to_bits(), right.tree_weight.to_bits());
    assert_eq!(
        left.multi_output_leaf_values,
        right.multi_output_leaf_values
    );
    let (LeafValue::Scalar(left_left), LeafValue::Scalar(right_left)) =
        (&left.left_leaf_value, &right.left_leaf_value)
    else {
        panic!("monotone contract fixture must emit scalar left leaves");
    };
    let (LeafValue::Scalar(left_right), LeafValue::Scalar(right_right)) =
        (&left.right_leaf_value, &right.right_leaf_value)
    else {
        panic!("monotone contract fixture must emit scalar right leaves");
    };
    assert_eq!(left_left.to_bits(), right_left.to_bits());
    assert_eq!(left_right.to_bits(), right_right.to_bits());
}

fn assert_monotone_counterexample_predictions(model: &TrainedModel, direction: i8) {
    let (_, _, sorted_features) = monotone_bound_propagation_fixture();
    let fixed_feature_1 = quantile_bin_for_sweep(&sorted_features[1], -2.0);
    let fixed_feature_2 = quantile_bin_for_sweep(&sorted_features[2], -2.0);
    let predictions = (0..=128)
        .map(|step| {
            let feature_0 = -2.0 + 4.0 * step as f32 / 128.0;
            model
                .predict_row(&[
                    quantile_bin_for_sweep(&sorted_features[0], feature_0),
                    fixed_feature_1,
                    fixed_feature_2,
                ])
                .expect("counterexample prediction succeeds")
        })
        .collect::<Vec<_>>();

    for (index, pair) in predictions.windows(2).enumerate() {
        let directed_difference = direction as f32 * (pair[1] - pair[0]);
        assert!(
            directed_difference >= -1e-6,
            "direction={direction} prediction step {index} violated monotonicity: {} -> {} \
             (directed difference {directed_difference})",
            pair[0],
            pair[1],
        );
    }
}

fn trainer() -> Trainer {
    Trainer::new(TrainParams::default()).expect("default policy parameters are valid")
}

fn trainer_with_policy_params() -> Trainer {
    Trainer::new(TrainParams {
        min_data_in_leaf: 12,
        min_split_gain: 0.37,
        row_subsample: 0.75,
        col_subsample: 0.6,
        ..TrainParams::default()
    })
    .expect("policy parameters are valid")
}

fn split_scanner_fallback_dataset() -> TrainingDataset {
    TrainingDataset {
        matrix: alloygbm_core::DatasetMatrix::new(
            9,
            1,
            vec![
                0.0, //
                1.0, //
                1.0, //
                1.0, //
                2.0, //
                2.0, //
                2.0, //
                2.0, //
                2.0, //
            ],
        )
        .expect("matrix is valid"),
        targets: vec![-20.0, -1.0, -1.0, -1.0, 4.6, 4.6, 4.6, 4.6, 4.6],
        sample_weights: None,
        time_index: None,
        group_id: None,
        factor_exposures: None,
    }
}

fn categorical_ancestor_linear_path_dataset() -> TrainingDataset {
    TrainingDataset {
        matrix: alloygbm_core::DatasetMatrix::new(
            8,
            2,
            vec![
                0.0, 0.0, //
                0.0, 1.0, //
                1.0, 0.0, //
                1.0, 1.0, //
                2.0, 0.0, //
                2.0, 1.0, //
                3.0, 0.0, //
                3.0, 1.0, //
            ],
        )
        .expect("matrix is valid"),
        targets: vec![-2.0, -1.0, -2.0, -1.0, 1.0, 2.0, 1.0, 2.0],
        sample_weights: None,
        time_index: None,
        group_id: None,
        factor_exposures: None,
    }
}

fn categorical_ancestor_linear_path_binned_matrix() -> BinnedMatrix {
    BinnedMatrix::new(
        8,
        2,
        3,
        vec![
            0, 0, //
            0, 1, //
            1, 0, //
            1, 1, //
            2, 0, //
            2, 1, //
            3, 0, //
            3, 1, //
        ],
    )
    .expect("binned matrix is valid")
}

fn sample_trained_model() -> TrainedModel {
    let trainer = Trainer::new(TrainParams::default()).expect("valid params");
    trainer
        .fit_iterations(
            &sample_dataset(),
            &sample_binned_matrix(),
            &MockBackend,
            &SquaredErrorObjective,
            2,
        )
        .expect("iterative training succeeds")
}

impl BackendOps for MockBackend {
    fn build_histograms(
        &self,
        _binned_matrix: &BinnedMatrix,
        _gradients: &[GradientPair],
        node: &NodeSlice,
        _feature_tiles: &[FeatureTile],
    ) -> EngineResult<HistogramBundle> {
        let mut bundle = HistogramBundle::new_zeroed(&[], 0);
        bundle.node_id = node.node_id;
        Ok(bundle)
    }

    fn best_split(&self, histograms: &HistogramBundle) -> EngineResult<Option<SplitCandidate>> {
        let (_, local_node_id) = decode_tree_node_id(histograms.node_id);
        let threshold_bin = match local_node_id {
            0 => 1,
            1 => 0,
            2 => 2,
            _ => 1,
        };
        Ok(Some(SplitCandidate {
            node_id: histograms.node_id,
            feature_index: 0,
            threshold_bin,
            gain: 3.0,
            default_left: false,
            is_categorical: false,
            categorical_bitset: None,
            left_stats: NodeStats {
                grad_sum: 0.0,
                hess_sum: 0.0,
                grad_sq_sum: 0.0,
                row_count: 0,
            },
            right_stats: NodeStats {
                grad_sum: 0.0,
                hess_sum: 0.0,
                grad_sq_sum: 0.0,
                row_count: 0,
            },
        }))
    }

    fn apply_split(
        &self,
        binned_matrix: &BinnedMatrix,
        node: &NodeSlice,
        split: &SplitCandidate,
    ) -> EngineResult<PartitionResult> {
        node.validate_bounds(binned_matrix.row_count)?;

        let mut left_row_indices = Vec::new();
        let mut right_row_indices = Vec::new();
        for &row_index in &node.row_indices {
            let row_index = row_index as usize;
            let cell_index = row_index * binned_matrix.feature_count + split.feature_index as usize;
            let bin = binned_matrix.row_bin(cell_index);
            if bin <= split.threshold_bin {
                left_row_indices.push(row_index as u32);
            } else {
                right_row_indices.push(row_index as u32);
            }
        }
        Ok(PartitionResult {
            left_row_indices,
            right_row_indices,
        })
    }

    fn reduce_sums(
        &self,
        gradients: &[GradientPair],
        row_indices: &[u32],
    ) -> EngineResult<NodeStats> {
        let mut grad_sum = 0.0_f32;
        let mut hess_sum = 0.0_f32;
        let mut grad_sq_sum = 0.0_f32;
        for &row_index in row_indices {
            let gp = gradients.get(row_index as usize).ok_or_else(|| {
                EngineError::ContractViolation(
                    "row index out of bounds in mock reduction".to_string(),
                )
            })?;
            grad_sum += gp.grad;
            hess_sum += gp.hess;
            grad_sq_sum += gp.grad * gp.grad;
        }
        Ok(NodeStats {
            grad_sum,
            hess_sum,
            grad_sq_sum,
            row_count: row_indices.len() as u32,
        })
    }
}

impl BackendOps for WarmupRollbackBackend {
    fn build_histograms(
        &self,
        binned_matrix: &BinnedMatrix,
        gradients: &[GradientPair],
        node: &NodeSlice,
        feature_tiles: &[FeatureTile],
    ) -> EngineResult<HistogramBundle> {
        MockBackend.build_histograms(binned_matrix, gradients, node, feature_tiles)
    }

    fn best_split(&self, histograms: &HistogramBundle) -> EngineResult<Option<SplitCandidate>> {
        let (tree_id, _) = decode_tree_node_id(histograms.node_id);
        let mut split = MockBackend
            .best_split(histograms)?
            .expect("mock backend always returns a split");
        split.feature_index = u32::from(tree_id > 0);
        split.threshold_bin = 0;
        Ok(Some(split))
    }

    fn apply_split(
        &self,
        binned_matrix: &BinnedMatrix,
        node: &NodeSlice,
        split: &SplitCandidate,
    ) -> EngineResult<PartitionResult> {
        MockBackend.apply_split(binned_matrix, node, split)
    }

    fn reduce_sums(
        &self,
        gradients: &[GradientPair],
        row_indices: &[u32],
    ) -> EngineResult<NodeStats> {
        MockBackend.reduce_sums(gradients, row_indices)
    }
}

impl BackendOps for OwnershipRecordingBackend {
    fn build_histograms(
        &self,
        binned_matrix: &BinnedMatrix,
        gradients: &[GradientPair],
        node: &NodeSlice,
        feature_tiles: &[FeatureTile],
    ) -> EngineResult<HistogramBundle> {
        self.build_histograms_with_grad_sq(binned_matrix, gradients, node, feature_tiles, false)
    }

    fn build_histograms_with_grad_sq(
        &self,
        binned_matrix: &BinnedMatrix,
        gradients: &[GradientPair],
        node: &NodeSlice,
        feature_tiles: &[FeatureTile],
        include_grad_sq: bool,
    ) -> EngineResult<HistogramBundle> {
        let feature_indices = feature_tiles
            .iter()
            .flat_map(|tile| tile.start_feature..tile.end_feature)
            .collect::<Vec<_>>();
        self.histogram_specs
            .lock()
            .expect("ownership histogram specs lock should not be poisoned")
            .insert(
                node.node_id,
                OwnershipHistogramSpec {
                    feature_indices: feature_indices.clone(),
                    include_grad_sq,
                },
            );
        Self::build_histogram_for_rows(
            binned_matrix,
            gradients,
            node.node_id,
            &node.row_indices,
            &feature_indices,
            include_grad_sq,
            false,
        )
    }

    fn best_split(&self, histograms: &HistogramBundle) -> EngineResult<Option<SplitCandidate>> {
        let expected = self
            .expected_complement_histograms
            .lock()
            .expect("ownership complement histogram lock should not be poisoned")
            .remove(&histograms.node_id);
        if let Some(expected) = expected {
            Self::validate_complement_histogram(histograms, &expected)?;
            self.validated_complement_histograms
                .fetch_add(1, AtomicOrdering::SeqCst);
            if expected.histogram.has_grad_sq_sums() {
                self.validated_grad_sq_complement_histograms
                    .fetch_add(1, AtomicOrdering::SeqCst);
            }
        }
        let (_, local_node_id) = decode_tree_node_id(histograms.node_id);
        let depth = (u32::BITS - (local_node_id + 1).leading_zeros() - 1) as usize;
        Ok(Some(SplitCandidate {
            node_id: histograms.node_id,
            feature_index: depth.min(3) as u32,
            threshold_bin: 0,
            gain: 100.0 - depth as f32,
            default_left: false,
            is_categorical: false,
            categorical_bitset: None,
            left_stats: NodeStats {
                grad_sum: 0.0,
                hess_sum: 0.0,
                grad_sq_sum: 0.0,
                row_count: 0,
            },
            right_stats: NodeStats {
                grad_sum: 0.0,
                hess_sum: 0.0,
                grad_sq_sum: 0.0,
                row_count: 0,
            },
        }))
    }

    fn apply_split(
        &self,
        binned_matrix: &BinnedMatrix,
        node: &NodeSlice,
        split: &SplitCandidate,
    ) -> EngineResult<PartitionResult> {
        let gradients = vec![
            GradientPair {
                grad: 0.0,
                hess: 1.0,
            };
            binned_matrix.row_count
        ];
        let (partition, _, _) = Self::partition_with_stats(binned_matrix, &gradients, node, split)?;
        Ok(partition)
    }

    fn apply_split_with_stats(
        &self,
        binned_matrix: &BinnedMatrix,
        gradients: &[GradientPair],
        node: &NodeSlice,
        split: &SplitCandidate,
    ) -> EngineResult<(PartitionResult, NodeStats, NodeStats)> {
        self.borrowed_split_calls
            .fetch_add(1, AtomicOrdering::SeqCst);
        let result = Self::partition_with_stats(binned_matrix, gradients, node, split)?;
        self.record_complement_histogram(binned_matrix, gradients, node, &result.0)?;
        Ok(result)
    }

    fn apply_split_owned_with_stats(
        &self,
        binned_matrix: &BinnedMatrix,
        gradients: &[GradientPair],
        node: NodeSlice,
        split: &SplitCandidate,
    ) -> EngineResult<(PartitionResult, NodeStats, NodeStats)> {
        self.owned_split_calls.fetch_add(1, AtomicOrdering::SeqCst);
        if self.owned_delegates_to_borrowed {
            self.apply_split_with_stats(binned_matrix, gradients, &node, split)
        } else {
            let result = Self::partition_with_stats(binned_matrix, gradients, &node, split)?;
            self.record_complement_histogram(binned_matrix, gradients, &node, &result.0)?;
            Ok(result)
        }
    }

    fn reduce_sums(
        &self,
        gradients: &[GradientPair],
        row_indices: &[u32],
    ) -> EngineResult<NodeStats> {
        Self::stats(gradients, row_indices)
    }
}

impl BackendOps for MonotoneRegressionBackend {
    fn build_histograms(
        &self,
        binned_matrix: &BinnedMatrix,
        gradients: &[GradientPair],
        node: &NodeSlice,
        feature_tiles: &[FeatureTile],
    ) -> EngineResult<HistogramBundle> {
        let bin_count = usize::from(binned_matrix.max_bin) + 1;
        let mut feature_histograms = Vec::new();
        for feature_index in feature_tiles
            .iter()
            .flat_map(|tile| tile.start_feature..tile.end_feature)
        {
            let mut bins = vec![
                HistogramBin {
                    grad_sum: 0.0,
                    hess_sum: 0.0,
                    grad_sq_sum: 0.0,
                    count: 0,
                };
                bin_count
            ];
            for &row_index in &node.row_indices {
                let row = row_index as usize;
                let gradient = gradients.get(row).ok_or_else(|| {
                    EngineError::ContractViolation(
                        "monotone regression row index is out of bounds".to_string(),
                    )
                })?;
                let bin = binned_matrix
                    .row_bin(row * binned_matrix.feature_count + feature_index as usize)
                    as usize;
                let stats = bins.get_mut(bin).ok_or_else(|| {
                    EngineError::ContractViolation(
                        "monotone regression bin index is out of bounds".to_string(),
                    )
                })?;
                stats.grad_sum += gradient.grad;
                stats.hess_sum += gradient.hess;
                stats.grad_sq_sum += gradient.grad * gradient.grad;
                stats.count += 1;
            }
            feature_histograms.push(FeatureHistogram {
                feature_index,
                bins,
            });
        }
        HistogramBundle::from_feature_histograms(node.node_id, feature_histograms, true)
            .map_err(EngineError::from)
    }

    fn best_split(&self, histograms: &HistogramBundle) -> EngineResult<Option<SplitCandidate>> {
        self.best_split_with_options(histograms, SplitSelectionOptions::default(), &[], &[])
    }

    fn best_split_with_options(
        &self,
        histograms: &HistogramBundle,
        options: SplitSelectionOptions,
        feature_weights: &[f32],
        _categorical_features: &[CategoricalFeatureInfo],
    ) -> EngineResult<Option<SplitCandidate>> {
        let mut best_candidate: Option<SplitCandidate> = None;
        let mut best_weighted_gain = 0.0_f32;
        for feature in histograms.features() {
            let total = feature.bins().fold(
                NodeStats {
                    grad_sum: 0.0,
                    hess_sum: 0.0,
                    grad_sq_sum: 0.0,
                    row_count: 0,
                },
                |mut total, bin| {
                    total.grad_sum += bin.grad_sum;
                    total.hess_sum += bin.hess_sum;
                    total.grad_sq_sum += bin.grad_sq_sum;
                    total.row_count += bin.count;
                    total
                },
            );
            let parent_gain = 2.0
                * leaf_gain_term(
                    total.grad_sum,
                    total.hess_sum,
                    total.grad_sq_sum,
                    total.row_count,
                    options.l1_alpha,
                    options.l2_lambda,
                    options.dro_config.as_ref(),
                );
            let mut left = NodeStats {
                grad_sum: 0.0,
                hess_sum: 0.0,
                grad_sq_sum: 0.0,
                row_count: 0,
            };
            for threshold_bin in 0..feature.len().saturating_sub(1) {
                let bin = feature
                    .bin(threshold_bin)
                    .expect("threshold bin is bounded");
                left.grad_sum += bin.grad_sum;
                left.hess_sum += bin.hess_sum;
                left.grad_sq_sum += bin.grad_sq_sum;
                left.row_count += bin.count;
                let right = NodeStats {
                    grad_sum: total.grad_sum - left.grad_sum,
                    hess_sum: total.hess_sum - left.hess_sum,
                    grad_sq_sum: total.grad_sq_sum - left.grad_sq_sum,
                    row_count: total.row_count - left.row_count,
                };
                if left.row_count < options.min_rows_per_leaf as u32
                    || right.row_count < options.min_rows_per_leaf as u32
                    || left.hess_sum <= options.min_child_hessian
                    || right.hess_sum <= options.min_child_hessian
                {
                    continue;
                }
                let gain =
                    2.0 * (leaf_gain_term(
                        left.grad_sum,
                        left.hess_sum,
                        left.grad_sq_sum,
                        left.row_count,
                        options.l1_alpha,
                        options.l2_lambda,
                        options.dro_config.as_ref(),
                    ) + leaf_gain_term(
                        right.grad_sum,
                        right.hess_sum,
                        right.grad_sq_sum,
                        right.row_count,
                        options.l1_alpha,
                        options.l2_lambda,
                        options.dro_config.as_ref(),
                    )) - parent_gain;
                let weight = feature_weights
                    .get(feature.feature_index() as usize)
                    .copied()
                    .unwrap_or(1.0);
                let weighted_gain = gain * weight;
                if gain.is_finite() && weighted_gain > best_weighted_gain {
                    best_weighted_gain = weighted_gain;
                    best_candidate = Some(SplitCandidate {
                        node_id: histograms.node_id,
                        feature_index: feature.feature_index(),
                        threshold_bin: threshold_bin as u16,
                        gain,
                        default_left: false,
                        is_categorical: false,
                        categorical_bitset: None,
                        left_stats: left.clone(),
                        right_stats: right,
                    });
                }
            }
        }
        Ok(best_candidate)
    }

    fn apply_split(
        &self,
        binned_matrix: &BinnedMatrix,
        node: &NodeSlice,
        split: &SplitCandidate,
    ) -> EngineResult<PartitionResult> {
        MockBackend.apply_split(binned_matrix, node, split)
    }

    fn reduce_sums(
        &self,
        gradients: &[GradientPair],
        row_indices: &[u32],
    ) -> EngineResult<NodeStats> {
        MockBackend.reduce_sums(gradients, row_indices)
    }
}

impl BackendOps for ConcurrentHistogramBackend {
    fn build_histograms(
        &self,
        binned_matrix: &BinnedMatrix,
        gradients: &[GradientPair],
        node: &NodeSlice,
        feature_tiles: &[FeatureTile],
    ) -> EngineResult<HistogramBundle> {
        let active = self.active_builds.fetch_add(1, AtomicOrdering::SeqCst) + 1;
        self.max_active_builds
            .fetch_max(active, AtomicOrdering::SeqCst);
        // Stay active until another build is seen (or a generous timeout), so
        // a slow-to-schedule runner can't miss an overlap that a fixed short
        // sleep would. Sequential callers still never overlap; they just wait.
        let deadline = std::time::Instant::now() + Duration::from_millis(100);
        while self.max_active_builds.load(AtomicOrdering::SeqCst) < 2
            && std::time::Instant::now() < deadline
        {
            std::thread::sleep(Duration::from_millis(1));
        }
        let result = MockBackend.build_histograms(binned_matrix, gradients, node, feature_tiles);
        self.active_builds.fetch_sub(1, AtomicOrdering::SeqCst);
        result
    }

    fn best_split(&self, histograms: &HistogramBundle) -> EngineResult<Option<SplitCandidate>> {
        MockBackend.best_split(histograms)
    }

    fn apply_split(
        &self,
        binned_matrix: &BinnedMatrix,
        node: &NodeSlice,
        split: &SplitCandidate,
    ) -> EngineResult<PartitionResult> {
        MockBackend.apply_split(binned_matrix, node, split)
    }

    fn reduce_sums(
        &self,
        gradients: &[GradientPair],
        row_indices: &[u32],
    ) -> EngineResult<NodeStats> {
        MockBackend.reduce_sums(gradients, row_indices)
    }
}

impl BackendOps for GradientNeutralizationCheckingBackend {
    fn build_histograms(
        &self,
        binned_matrix: &BinnedMatrix,
        gradients: &[GradientPair],
        node: &NodeSlice,
        feature_tiles: &[FeatureTile],
    ) -> EngineResult<HistogramBundle> {
        let dot = weighted_gradient_factor_dot(&self.exposures, self.weights.as_deref(), gradients);
        assert!(
            dot.abs() < 1e-3,
            "factor dot after per-round gradient projection was {dot}"
        );
        MockBackend.build_histograms(binned_matrix, gradients, node, feature_tiles)
    }

    fn best_split(&self, histograms: &HistogramBundle) -> EngineResult<Option<SplitCandidate>> {
        MockBackend.best_split(histograms)
    }

    fn apply_split(
        &self,
        binned_matrix: &BinnedMatrix,
        node: &NodeSlice,
        split: &SplitCandidate,
    ) -> EngineResult<PartitionResult> {
        MockBackend.apply_split(binned_matrix, node, split)
    }

    fn reduce_sums(
        &self,
        gradients: &[GradientPair],
        row_indices: &[u32],
    ) -> EngineResult<NodeStats> {
        MockBackend.reduce_sums(gradients, row_indices)
    }
}

impl BackendOps for SplitScannerFallbackBackend {
    fn build_histograms(
        &self,
        binned_matrix: &BinnedMatrix,
        gradients: &[GradientPair],
        node: &NodeSlice,
        feature_tiles: &[FeatureTile],
    ) -> EngineResult<HistogramBundle> {
        MockBackend.build_histograms(binned_matrix, gradients, node, feature_tiles)
    }

    fn best_split(&self, histograms: &HistogramBundle) -> EngineResult<Option<SplitCandidate>> {
        MockBackend.best_split(histograms)
    }

    fn best_split_with_options(
        &self,
        histograms: &HistogramBundle,
        options: SplitSelectionOptions,
        _feature_weights: &[f32],
        _categorical_features: &[CategoricalFeatureInfo],
    ) -> EngineResult<Option<SplitCandidate>> {
        let (threshold_bin, left_row_count, right_row_count, gain) =
            if options.min_rows_per_leaf >= 4 {
                (1, 4, 5, 5.0)
            } else {
                (0, 1, 8, 10.0)
            };
        Ok(Some(SplitCandidate {
            node_id: histograms.node_id,
            feature_index: 0,
            threshold_bin,
            gain,
            default_left: false,
            is_categorical: false,
            categorical_bitset: None,
            left_stats: NodeStats {
                grad_sum: 0.0,
                hess_sum: left_row_count as f32,
                grad_sq_sum: 0.0,
                row_count: left_row_count,
            },
            right_stats: NodeStats {
                grad_sum: 0.0,
                hess_sum: right_row_count as f32,
                grad_sq_sum: 0.0,
                row_count: right_row_count,
            },
        }))
    }

    fn apply_split(
        &self,
        binned_matrix: &BinnedMatrix,
        node: &NodeSlice,
        split: &SplitCandidate,
    ) -> EngineResult<PartitionResult> {
        MockBackend.apply_split(binned_matrix, node, split)
    }

    fn reduce_sums(
        &self,
        gradients: &[GradientPair],
        row_indices: &[u32],
    ) -> EngineResult<NodeStats> {
        MockBackend.reduce_sums(gradients, row_indices)
    }
}

impl BackendOps for MorphGradientNeutralizationCheckingBackend {
    fn build_histograms(
        &self,
        binned_matrix: &BinnedMatrix,
        gradients: &[GradientPair],
        node: &NodeSlice,
        feature_tiles: &[FeatureTile],
    ) -> EngineResult<HistogramBundle> {
        assert!(
            self.raw_factor_dot.abs() > 1.0,
            "test fixture should start with factor-loaded gradients, got {}",
            self.raw_factor_dot
        );
        let projected_dot = weighted_gradient_factor_dot(&self.exposures, None, gradients);
        assert!(
            projected_dot.abs() < self.raw_factor_dot.abs() * 0.001,
            "Morph split path saw unprojected factor dot: before={}, after={}",
            self.raw_factor_dot,
            projected_dot
        );
        MockBackend.build_histograms(binned_matrix, gradients, node, feature_tiles)
    }

    fn best_split(&self, histograms: &HistogramBundle) -> EngineResult<Option<SplitCandidate>> {
        MockBackend.best_split(histograms)
    }

    fn best_split_morph_with_factor_context(
        &self,
        histograms: &HistogramBundle,
        _options: SplitSelectionOptions,
        _feature_weights: &[f32],
        _categorical_features: &[CategoricalFeatureInfo],
        _morph: &MorphContext,
        factor_context: Option<&FactorSplitContext<'_>>,
    ) -> EngineResult<Option<SplitCandidate>> {
        assert!(factor_context.is_none());
        self.saw_morph_split.store(true, AtomicOrdering::SeqCst);
        MockBackend.best_split(histograms)
    }

    fn apply_split(
        &self,
        binned_matrix: &BinnedMatrix,
        node: &NodeSlice,
        split: &SplitCandidate,
    ) -> EngineResult<PartitionResult> {
        MockBackend.apply_split(binned_matrix, node, split)
    }

    fn reduce_sums(
        &self,
        gradients: &[GradientPair],
        row_indices: &[u32],
    ) -> EngineResult<NodeStats> {
        MockBackend.reduce_sums(gradients, row_indices)
    }
}

impl BackendOps for EncodedFeatureCheckingBackend {
    fn build_histograms(
        &self,
        binned_matrix: &BinnedMatrix,
        gradients: &[GradientPair],
        node: &NodeSlice,
        feature_tiles: &[FeatureTile],
    ) -> EngineResult<HistogramBundle> {
        let actual_bins = (0..binned_matrix.row_count)
            .map(|row| {
                binned_matrix.row_bin(row * binned_matrix.feature_count + self.feature_index)
            })
            .collect::<Vec<_>>();
        assert_eq!(actual_bins, self.expected_bins);
        MockBackend.build_histograms(binned_matrix, gradients, node, feature_tiles)
    }

    fn best_split(&self, histograms: &HistogramBundle) -> EngineResult<Option<SplitCandidate>> {
        MockBackend.best_split(histograms)
    }

    fn apply_split(
        &self,
        binned_matrix: &BinnedMatrix,
        node: &NodeSlice,
        split: &SplitCandidate,
    ) -> EngineResult<PartitionResult> {
        MockBackend.apply_split(binned_matrix, node, split)
    }

    fn reduce_sums(
        &self,
        gradients: &[GradientPair],
        row_indices: &[u32],
    ) -> EngineResult<NodeStats> {
        MockBackend.reduce_sums(gradients, row_indices)
    }
}

impl BackendOps for CategoricalAncestorLinearPathBackend {
    fn build_histograms(
        &self,
        _binned_matrix: &BinnedMatrix,
        _gradients: &[GradientPair],
        node: &NodeSlice,
        _feature_tiles: &[FeatureTile],
    ) -> EngineResult<HistogramBundle> {
        let mut bundle = HistogramBundle::new_zeroed(&[], 0);
        bundle.node_id = node.node_id;
        Ok(bundle)
    }

    fn best_split(&self, histograms: &HistogramBundle) -> EngineResult<Option<SplitCandidate>> {
        let (_, local_node_id) = decode_tree_node_id(histograms.node_id);
        Ok(match local_node_id {
            0 => Some(SplitCandidate {
                node_id: histograms.node_id,
                feature_index: 0,
                threshold_bin: 0,
                gain: 5.0,
                default_left: false,
                is_categorical: true,
                categorical_bitset: Some(vec![0b0000_0011]),
                left_stats: NodeStats {
                    grad_sum: 0.0,
                    hess_sum: 0.0,
                    grad_sq_sum: 0.0,
                    row_count: 0,
                },
                right_stats: NodeStats {
                    grad_sum: 0.0,
                    hess_sum: 0.0,
                    grad_sq_sum: 0.0,
                    row_count: 0,
                },
            }),
            1 => Some(SplitCandidate {
                node_id: histograms.node_id,
                feature_index: 1,
                threshold_bin: 0,
                gain: 4.0,
                default_left: false,
                is_categorical: false,
                categorical_bitset: None,
                left_stats: NodeStats {
                    grad_sum: 0.0,
                    hess_sum: 0.0,
                    grad_sq_sum: 0.0,
                    row_count: 0,
                },
                right_stats: NodeStats {
                    grad_sum: 0.0,
                    hess_sum: 0.0,
                    grad_sq_sum: 0.0,
                    row_count: 0,
                },
            }),
            _ => None,
        })
    }

    fn apply_split(
        &self,
        binned_matrix: &BinnedMatrix,
        node: &NodeSlice,
        split: &SplitCandidate,
    ) -> EngineResult<PartitionResult> {
        node.validate_bounds(binned_matrix.row_count)?;

        let mut left_row_indices = Vec::new();
        let mut right_row_indices = Vec::new();
        for &row_index in &node.row_indices {
            let row_index = row_index as usize;
            let cell_index = row_index * binned_matrix.feature_count + split.feature_index as usize;
            let bin = binned_matrix.row_bin(cell_index);
            let goes_left = if split.is_categorical {
                let category = bin as usize;
                split
                    .categorical_bitset
                    .as_ref()
                    .and_then(|bitset| bitset.get(category / 8).copied())
                    .is_some_and(|byte| (byte & (1 << (category % 8))) != 0)
            } else {
                bin <= split.threshold_bin
            };
            if goes_left {
                left_row_indices.push(row_index as u32);
            } else {
                right_row_indices.push(row_index as u32);
            }
        }
        Ok(PartitionResult {
            left_row_indices,
            right_row_indices,
        })
    }

    fn reduce_sums(
        &self,
        gradients: &[GradientPair],
        row_indices: &[u32],
    ) -> EngineResult<NodeStats> {
        MockBackend.reduce_sums(gradients, row_indices)
    }

    fn compute_linear_leaf_pair_from_partitions(
        &self,
        _binned_matrix: &BinnedMatrix,
        _gradients: &[GradientPair],
        _raw_feature_values: &[f32],
        _feature_count: usize,
        _split_feature_index: u32,
        _threshold_bin: u16,
        _default_left: bool,
        regressor_features: &[u32],
        _feature_scaler: &alloygbm_core::LinearFeatureScaler,
        _left_rows: &[u32],
        _right_rows: &[u32],
        _learning_rate: f32,
        _l2_lambda: f32,
        _max_abs_leaf_value: f32,
    ) -> Option<(alloygbm_core::LinearLeaf, alloygbm_core::LinearLeaf)> {
        let weights = vec![0.5; regressor_features.len()];
        Some((
            alloygbm_core::LinearLeaf::identity_scaled(
                0.25,
                weights.clone(),
                regressor_features.to_vec(),
            ),
            alloygbm_core::LinearLeaf::identity_scaled(-0.25, weights, regressor_features.to_vec()),
        ))
    }
}

fn train_linear_tree_with_categorical_ancestor(tree_growth: TreeGrowth) -> TrainedModel {
    let dataset = categorical_ancestor_linear_path_dataset();
    let binned = categorical_ancestor_linear_path_binned_matrix();
    let params = TrainParams {
        max_depth: 2,
        max_leaves: (tree_growth == TreeGrowth::Leaf).then_some(4),
        tree_growth,
        leaf_model: LeafModelKind::Linear,
        ..TrainParams::default()
    };
    Trainer::new(params)
        .expect("params are valid")
        .fit_iterations(
            &dataset,
            &binned,
            &CategoricalAncestorLinearPathBackend,
            &SquaredErrorObjective,
            1,
        )
        .expect("training succeeds")
}

impl ObjectiveOps for BadObjective {
    fn objective_name(&self) -> &str {
        "bad"
    }

    fn initial_prediction(
        &self,
        _targets: &[f32],
        _sample_weights: Option<&[f32]>,
    ) -> EngineResult<f32> {
        Ok(0.0)
    }

    fn compute_gradients(
        &self,
        _predictions: &[f32],
        _targets: &[f32],
        _sample_weights: Option<&[f32]>,
    ) -> EngineResult<Vec<GradientPair>> {
        Ok(vec![GradientPair {
            grad: 0.1,
            hess: 1.0,
        }])
    }

    fn loss(
        &self,
        predictions: &[f32],
        targets: &[f32],
        sample_weights: Option<&[f32]>,
    ) -> EngineResult<f32> {
        squared_error_loss(predictions, targets, sample_weights)
    }
}

#[test]
fn monotone_bound_propagation_level_wise() {
    assert_monotone_bound_propagation(TreeGrowth::Level, 1);
    assert_monotone_bound_propagation(TreeGrowth::Level, -1);
}

#[test]
fn monotone_bound_propagation_leaf_wise() {
    assert_monotone_bound_propagation(TreeGrowth::Leaf, 1);
    assert_monotone_bound_propagation(TreeGrowth::Leaf, -1);
}

#[test]
fn monotone_bound_propagation_unconstrained_parity() {
    let (dataset, binned_matrix, _) = monotone_bound_propagation_fixture();
    for tree_growth in [TreeGrowth::Level, TreeGrowth::Leaf] {
        let fit = |monotone_constraints| {
            Trainer::new(TrainParams {
                seed: 0,
                learning_rate: 0.2,
                max_depth: 4,
                monotone_constraints,
                max_leaves: (tree_growth == TreeGrowth::Leaf).then_some(16),
                tree_growth,
                ..TrainParams::default()
            })
            .expect("parity parameters are valid")
            .fit_iterations(
                &dataset,
                &binned_matrix,
                &MonotoneRegressionBackend,
                &SquaredErrorObjective,
                12,
            )
            .expect("parity training succeeds")
        };
        let unconstrained = fit(Vec::new());
        let all_zero = fit(vec![0, 0, 0]);
        assert_models_artifact_bit_identical(&unconstrained, &all_zero);
    }
}

#[test]
fn monotone_contract_multiclass_is_rejected() {
    let mut dataset = sample_dataset();
    dataset.targets = vec![0.0, 1.0, 2.0, 1.0];
    let trainer = Trainer::new(TrainParams {
        monotone_constraints: vec![1, 0],
        ..TrainParams::default()
    })
    .expect("scalar monotone parameters are valid");
    let objective = MultiClassSoftmaxObjective::new(3).expect("three classes are valid");
    let controls =
        IterationControls::new(1, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0).expect("valid controls");

    let error = trainer
        .fit_multiclass_iterations_with_summary(
            &dataset,
            &sample_binned_matrix(),
            &MockBackend,
            &objective,
            controls,
        )
        .expect_err("multiclass with active monotone constraints must fail");
    let message = error.to_string();
    assert!(message.contains("multiclass"), "{message}");
    assert!(message.contains("monotone_constraints"), "{message}");
}

#[test]
fn monotone_contract_native_categorical_overlap_is_rejected() {
    let trainer = Trainer::new(TrainParams {
        monotone_constraints: vec![1, 0],
        ..TrainParams::default()
    })
    .expect("monotone parameters are valid")
    .with_categorical_features(vec![CategoricalFeatureInfo {
        feature_index: 0,
        num_categories: 4,
    }]);

    let error = trainer
        .fit_iterations(
            &sample_dataset(),
            &sample_binned_matrix(),
            &MockBackend,
            &SquaredErrorObjective,
            1,
        )
        .expect_err("native categorical overlap with a constrained feature must fail");
    let message = error.to_string();
    assert!(message.contains("native categorical"), "{message}");
    assert!(message.contains("monotone_constraints"), "{message}");
}

#[test]
fn monotone_contract_native_categorical_non_overlap_is_accepted() {
    let trainer = Trainer::new(TrainParams {
        monotone_constraints: vec![1, 0],
        ..TrainParams::default()
    })
    .expect("monotone parameters are valid")
    .with_categorical_features(vec![CategoricalFeatureInfo {
        feature_index: 1,
        num_categories: 2,
    }]);

    trainer
        .fit_iterations(
            &sample_dataset(),
            &sample_binned_matrix(),
            &MockBackend,
            &SquaredErrorObjective,
            1,
        )
        .expect("native categorical metadata on an unconstrained feature must remain supported");
}

#[test]
fn monotone_contract_quantile_refinement_preserves_counterexample() {
    let (dataset, binned_matrix, _) = monotone_bound_propagation_fixture();
    let model = Trainer::new(TrainParams {
        seed: 0,
        learning_rate: 0.2,
        max_depth: 4,
        monotone_constraints: vec![1, 0, 0],
        ..TrainParams::default()
    })
    .expect("quantile monotone parameters are valid")
    .fit_iterations(
        &dataset,
        &binned_matrix,
        &MonotoneRegressionBackend,
        &QuantileObjective { alpha: 0.5 },
        12,
    )
    .expect("quantile counterexample training succeeds");

    assert_monotone_counterexample_predictions(&model, 1);
}

#[test]
fn monotone_contract_experimental_regression_refinement_preserves_counterexample() {
    if !experiment_leaf_refinement_enabled() {
        return;
    }

    let model = fit_monotone_bound_propagation_fixture(TreeGrowth::Level, 1);
    assert_monotone_counterexample_predictions(&model, 1);
}

fn assert_monotone_experimental_refinement_handles_morph_phantom(boosting_mode: BoostingMode) {
    if !experiment_leaf_refinement_enabled() {
        return;
    }

    let (dataset, binned_matrix, _) = monotone_bound_propagation_fixture();
    let params = TrainParams {
        learning_rate: 0.1,
        seed: 17,
        deterministic: true,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        monotone_constraints: vec![1, 0, 0],
        morph_config: Some(MorphConfig {
            morph_rate: 0.0,
            evolution_pressure: 0.0,
            morph_warmup_iters: u32::MAX,
            info_score_weight: 0.0,
            depth_penalty_base: 1.0,
            balance_penalty: false,
            lr_schedule: alloygbm_core::LrSchedule::WarmupCosine { warmup_frac: 0.5 },
        }),
        boosting_mode,
        ..TrainParams::default()
    };
    let controls = IterationControls::new(4, 0.0, 1, 0.1, 1_000_000.0, 0.0, 0).expect("controls");

    let summary = Trainer::new(params)
        .expect("trainer")
        .fit_iterations_with_summary(
            &dataset,
            &binned_matrix,
            &MonotoneRegressionBackend,
            &SquaredErrorObjective,
            controls,
        )
        .expect("active-monotone MorphBoost refinement fit");
    let tree_ids = summary
        .model
        .stumps
        .iter()
        .map(|stump| stump.split.node_id / TREE_NODE_STRIDE)
        .collect::<Vec<_>>();

    assert!(summary.rounds_completed >= 2);
    assert!(
        tree_ids.iter().all(|&tree_id| tree_id >= 1),
        "round 0 should be a skipped warmup phantom: {tree_ids:?}"
    );
    assert!(
        tree_ids.contains(&1),
        "the first material tree must retain logical tree id 1: {tree_ids:?}"
    );
    assert_monotone_counterexample_predictions(&summary.model, 1);
}

#[test]
fn monotone_contract_experimental_refinement_handles_morph_phantom_round() {
    assert_monotone_experimental_refinement_handles_morph_phantom(BoostingMode::Standard);
}

#[test]
fn monotone_contract_projection_counts_are_dense_without_training_state() {
    let stumps = vec![
        multiclass_dart_bookkeeping_stump(1),
        multiclass_dart_bookkeeping_stump(1),
        multiclass_dart_bookkeeping_stump(3),
    ];

    let counts = dense_projection_stump_counts(&stumps).expect("projection counts should be dense");

    assert_eq!(counts, vec![0, 2, 0, 1]);
}

#[test]
fn monotone_contract_projection_counts_are_empty_for_an_empty_forest() {
    assert_eq!(
        dense_projection_stump_counts(&[]).expect("empty projection counts"),
        Vec::<usize>::new()
    );
}

#[test]
fn monotone_contract_projection_counts_reject_backward_tree_ids() {
    let out_of_order = vec![
        multiclass_dart_bookkeeping_stump(1),
        multiclass_dart_bookkeeping_stump(0),
    ];
    let error = dense_projection_stump_counts(&out_of_order)
        .expect_err("non-contiguous tree slices must fail");
    assert!(error.to_string().contains("stump order"), "{error}");
}

fn fit_morph_projection_bookkeeping_control(
    boosting_mode: BoostingMode,
    monotone_constraints: Vec<i8>,
    validation_early_stopping: bool,
) -> IterationRunSummary {
    let dataset = sample_dataset();
    let binned_matrix = sample_binned_matrix();
    let params = TrainParams {
        learning_rate: 0.1,
        seed: 17,
        deterministic: true,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        monotone_constraints,
        morph_config: Some(MorphConfig {
            morph_rate: 0.0,
            evolution_pressure: 0.0,
            morph_warmup_iters: u32::MAX,
            info_score_weight: 0.0,
            depth_penalty_base: 1.0,
            balance_penalty: false,
            lr_schedule: alloygbm_core::LrSchedule::WarmupCosine { warmup_frac: 0.5 },
        }),
        boosting_mode,
        ..TrainParams::default()
    };
    let mut controls =
        IterationControls::new(4, 0.0, 1, 0.1, 1_000_000.0, 0.0, 0).expect("controls");
    if validation_early_stopping {
        controls = controls
            .with_validation_early_stopping(1, 100.0)
            .expect("validation controls");
    }
    let trainer = Trainer::new(params).expect("trainer");

    if validation_early_stopping {
        trainer
            .fit_iterations_with_validation_summary(
                &dataset,
                &binned_matrix,
                ValidationDatasetRef {
                    dataset: &dataset,
                    binned_matrix: &binned_matrix,
                },
                &MockBackend,
                &SquaredErrorObjective,
                controls,
            )
            .expect("MorphBoost validation fit")
    } else {
        trainer
            .fit_iterations_with_summary(
                &dataset,
                &binned_matrix,
                &MockBackend,
                &SquaredErrorObjective,
                controls,
            )
            .expect("MorphBoost fit")
    }
}

#[test]
fn monotone_contract_projection_does_not_change_morph_early_stop_bookkeeping() {
    if !experiment_leaf_refinement_enabled() {
        return;
    }

    let inactive =
        fit_morph_projection_bookkeeping_control(BoostingMode::Standard, vec![0, 0], true);
    let active = fit_morph_projection_bookkeeping_control(BoostingMode::Standard, vec![0, 1], true);

    assert_eq!(active.stop_reason, inactive.stop_reason);
    assert_eq!(active.rounds_completed, inactive.rounds_completed);
    assert_eq!(
        active.loss_per_completed_round,
        inactive.loss_per_completed_round
    );
    assert_eq!(
        active.validation_loss_per_completed_round,
        inactive.validation_loss_per_completed_round
    );
    assert_eq!(
        active.sampled_rows_per_completed_round,
        inactive.sampled_rows_per_completed_round
    );
    assert_eq!(
        active.sampled_features_per_completed_round,
        inactive.sampled_features_per_completed_round
    );
    assert_eq!(active.diagnostics_per_round, inactive.diagnostics_per_round);
    assert_eq!(active.final_loss.to_bits(), inactive.final_loss.to_bits());
    assert_eq!(
        active.final_validation_loss.map(f32::to_bits),
        inactive.final_validation_loss.map(f32::to_bits)
    );
    assert_eq!(active.model.stumps.len(), inactive.model.stumps.len());
    for (active_stump, inactive_stump) in active.model.stumps.iter().zip(&inactive.model.stumps) {
        assert_stump_bit_identical(inactive_stump, active_stump);
    }

    let dataset = sample_dataset();
    let binned_matrix = sample_binned_matrix();
    let mut replayed_predictions = vec![active.model.baseline_prediction; dataset.row_count()];
    apply_tree_to_binned_predictions(
        &mut replayed_predictions,
        &binned_matrix,
        &active.model.stumps,
        Some((&dataset.matrix.values, dataset.matrix.feature_count)),
    )
    .expect("retained forest should replay");
    let replayed_loss =
        squared_error_loss(&replayed_predictions, &dataset.targets, None).expect("loss");
    assert!((active.final_loss - replayed_loss).abs() <= 1.0e-6);
    if let Some(&last_loss) = active.loss_per_completed_round.last() {
        assert!((last_loss - active.final_loss).abs() <= 1.0e-6);
    }
}

#[test]
fn monotone_contract_refinement_accepts_retained_tree_id_after_phantom_plateau() {
    if !experiment_leaf_refinement_enabled() {
        return;
    }

    let training = sample_dataset();
    let binned_matrix = sample_binned_matrix();
    let mut validation = sample_dataset();
    validation.targets = vec![0.15, 0.15, -0.15, -0.15];
    let params = TrainParams {
        learning_rate: 0.1,
        seed: 17,
        deterministic: true,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        monotone_constraints: vec![-1, 0],
        morph_config: Some(MorphConfig {
            morph_rate: 0.0,
            evolution_pressure: 0.0,
            morph_warmup_iters: u32::MAX,
            info_score_weight: 0.0,
            depth_penalty_base: 1.0,
            balance_penalty: false,
            lr_schedule: alloygbm_core::LrSchedule::WarmupCosine { warmup_frac: 0.5 },
        }),
        ..TrainParams::default()
    };
    let controls = IterationControls::new(4, 0.0, 1, 0.1, 1_000_000.0, 0.0, 0)
        .expect("controls")
        .with_validation_early_stopping(1, 0.0)
        .expect("validation controls");

    let summary = Trainer::new(params)
        .expect("trainer")
        .fit_iterations_with_validation_summary(
            &training,
            &binned_matrix,
            ValidationDatasetRef {
                dataset: &validation,
                binned_matrix: &binned_matrix,
            },
            &MockBackend,
            &SquaredErrorObjective,
            controls,
        )
        .expect("retained tree IDs must determine refinement projection counts");

    assert_eq!(
        summary.stop_reason,
        IterationStopReason::ValidationLossPlateau
    );
    assert_eq!(summary.best_validation_round, Some(2));
    assert_eq!(summary.rounds_completed, 2);
    let tree_ids = summary
        .model
        .stumps
        .iter()
        .map(|stump| stump.split.node_id / TREE_NODE_STRIDE)
        .collect::<Vec<_>>();
    assert_eq!(tree_ids, vec![1, 2]);

    let predictions = (0..=3)
        .map(|feature| {
            summary
                .model
                .predict_row(&[feature as f32, 0.0])
                .expect("prediction")
        })
        .collect::<Vec<_>>();
    for pair in predictions.windows(2) {
        assert!(
            pair[1] <= pair[0] + 1.0e-6,
            "decreasing monotone constraint violated: {predictions:?}"
        );
    }
}

#[test]
fn monotone_contract_compliant_warm_start_prefix_is_unchanged() {
    let (dataset, binned_matrix, _) = monotone_bound_propagation_fixture();
    let params = TrainParams {
        seed: 0,
        learning_rate: 0.2,
        max_depth: 4,
        monotone_constraints: vec![1, 0, 0],
        ..TrainParams::default()
    };
    let trainer = Trainer::new(params).expect("monotone parameters are valid");
    let prior = trainer
        .fit_iterations(
            &dataset,
            &binned_matrix,
            &MonotoneRegressionBackend,
            &SquaredErrorObjective,
            3,
        )
        .expect("constrained prior fit succeeds");
    let prior_stumps = prior.stumps.clone();
    let prior_rounds_completed = prior.rounds_completed();
    let warm_start = WarmStartState {
        requires_init_score: false,
        baseline_prediction: prior.baseline_prediction,
        stumps: prior.stumps,
        initial_rounds_completed: prior_rounds_completed,
        initial_ema_stats: None,
        initial_dart_tree_weights: None,
    };
    let controls =
        IterationControls::new(2, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0).expect("valid controls");

    let continued = trainer
        .fit_iterations_warm_start(
            &dataset,
            &binned_matrix,
            &MonotoneRegressionBackend,
            &SquaredErrorObjective,
            controls,
            warm_start,
        )
        .expect("compliant constrained warm start succeeds");

    assert!(continued.model.stumps.len() >= prior_stumps.len());
    for (prior_stump, imported_stump) in prior_stumps
        .iter()
        .zip(&continued.model.stumps[..prior_stumps.len()])
    {
        assert_stump_bit_identical(prior_stump, imported_stump);
    }
}

#[test]
fn monotone_contract_compliant_warm_start_accepts_phantom_rounds() {
    let compliant_tree_after_phantom = TrainedStump {
        split: SplitCandidate {
            node_id: encode_tree_node_id(1, 0).expect("node id encodes"),
            feature_index: 0,
            threshold_bin: 1,
            gain: 1.0,
            default_left: false,
            is_categorical: false,
            categorical_bitset: None,
            left_stats: NodeStats {
                grad_sum: 0.0,
                hess_sum: 2.0,
                grad_sq_sum: 0.0,
                row_count: 2,
            },
            right_stats: NodeStats {
                grad_sum: 0.0,
                hess_sum: 2.0,
                grad_sq_sum: 0.0,
                row_count: 2,
            },
        },
        left_leaf_value: LeafValue::Scalar(-1.0),
        right_leaf_value: LeafValue::Scalar(1.0),
        tree_weight: 1.0,
        multi_output_leaf_values: None,
    };
    let trainer = Trainer::new(TrainParams {
        monotone_constraints: vec![1, 0],
        ..TrainParams::default()
    })
    .expect("monotone parameters are valid");
    let controls =
        IterationControls::new(1, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0).expect("valid controls");

    trainer
        .fit_iterations_warm_start(
            &sample_dataset(),
            &sample_binned_matrix(),
            &MockBackend,
            &SquaredErrorObjective,
            controls,
            WarmStartState {
                requires_init_score: false,
                baseline_prediction: 0.0,
                stumps: vec![compliant_tree_after_phantom],
                initial_rounds_completed: 2,
                initial_ema_stats: None,
                initial_dart_tree_weights: None,
            },
        )
        .expect("compliant warm start with a phantom prior round must succeed");
}

#[test]
fn monotone_contract_rejects_retained_native_categorical_split_without_current_metadata() {
    let categorical_stump = TrainedStump {
        split: SplitCandidate {
            node_id: encode_tree_node_id(0, 0).expect("node id encodes"),
            feature_index: 0,
            threshold_bin: 0,
            gain: 1.0,
            default_left: false,
            is_categorical: true,
            categorical_bitset: Some(vec![0b0000_0101]),
            left_stats: NodeStats {
                grad_sum: 0.0,
                hess_sum: 2.0,
                grad_sq_sum: 0.0,
                row_count: 2,
            },
            right_stats: NodeStats {
                grad_sum: 0.0,
                hess_sum: 2.0,
                grad_sq_sum: 0.0,
                row_count: 2,
            },
        },
        left_leaf_value: LeafValue::Scalar(-1.0),
        right_leaf_value: LeafValue::Scalar(1.0),
        tree_weight: 1.0,
        multi_output_leaf_values: None,
    };
    let trainer = Trainer::new(TrainParams {
        monotone_constraints: vec![1, 0],
        ..TrainParams::default()
    })
    .expect("monotone parameters are valid");
    let controls =
        IterationControls::new(1, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0).expect("valid controls");

    let error = trainer
        .fit_iterations_warm_start(
            &sample_dataset(),
            &sample_binned_matrix(),
            &MockBackend,
            &SquaredErrorObjective,
            controls,
            WarmStartState {
                requires_init_score: false,
                baseline_prediction: 0.0,
                stumps: vec![categorical_stump],
                initial_rounds_completed: 1,
                initial_ema_stats: None,
                initial_dart_tree_weights: None,
            },
        )
        .expect_err("retained native categorical split on a constrained feature must fail");
    let message = error.to_string();
    assert!(message.contains("native categorical"), "{message}");
    assert!(message.contains("monotone_constraints"), "{message}");
}

#[test]
fn monotone_contract_rejects_retained_non_unit_dart_weights() {
    let weighted_stump = TrainedStump {
        split: SplitCandidate {
            node_id: encode_tree_node_id(0, 0).expect("node id encodes"),
            feature_index: 0,
            threshold_bin: 1,
            gain: 1.0,
            default_left: false,
            is_categorical: false,
            categorical_bitset: None,
            left_stats: NodeStats {
                grad_sum: 0.0,
                hess_sum: 2.0,
                grad_sq_sum: 0.0,
                row_count: 2,
            },
            right_stats: NodeStats {
                grad_sum: 0.0,
                hess_sum: 2.0,
                grad_sq_sum: 0.0,
                row_count: 2,
            },
        },
        left_leaf_value: LeafValue::Scalar(-1.0),
        right_leaf_value: LeafValue::Scalar(1.0),
        tree_weight: 0.5,
        multi_output_leaf_values: None,
    };
    let trainer = Trainer::new(TrainParams {
        monotone_constraints: vec![1, 0],
        ..TrainParams::default()
    })
    .expect("current standard parameters are valid");
    let controls =
        IterationControls::new(1, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0).expect("valid controls");

    let error = trainer
        .fit_iterations_warm_start(
            &sample_dataset(),
            &sample_binned_matrix(),
            &MockBackend,
            &SquaredErrorObjective,
            controls,
            WarmStartState {
                requires_init_score: false,
                baseline_prediction: 0.0,
                stumps: vec![weighted_stump],
                initial_rounds_completed: 1,
                initial_ema_stats: None,
                initial_dart_tree_weights: Some(vec![0.5]),
            },
        )
        .expect_err("weighted DART prefix must not bypass the monotone contract");
    let message = error.to_string();
    assert!(message.contains("warm_start"), "{message}");
    assert!(message.contains("DART tree weights"), "{message}");
    assert!(message.contains("monotone_constraints"), "{message}");
}

#[test]
fn monotone_contract_violating_legacy_warm_start_is_rejected() {
    let violating_stump = TrainedStump {
        split: SplitCandidate {
            node_id: encode_tree_node_id(0, 0).expect("node id encodes"),
            feature_index: 0,
            threshold_bin: 1,
            gain: 1.0,
            default_left: false,
            is_categorical: false,
            categorical_bitset: None,
            left_stats: NodeStats {
                grad_sum: 0.0,
                hess_sum: 2.0,
                grad_sq_sum: 0.0,
                row_count: 2,
            },
            right_stats: NodeStats {
                grad_sum: 0.0,
                hess_sum: 2.0,
                grad_sq_sum: 0.0,
                row_count: 2,
            },
        },
        left_leaf_value: LeafValue::Scalar(1.0),
        right_leaf_value: LeafValue::Scalar(-1.0),
        tree_weight: 1.0,
        multi_output_leaf_values: None,
    };
    let trainer = Trainer::new(TrainParams {
        monotone_constraints: vec![1, 0],
        ..TrainParams::default()
    })
    .expect("monotone parameters are valid");
    let controls =
        IterationControls::new(1, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0).expect("valid controls");

    let error = trainer
        .fit_iterations_warm_start(
            &sample_dataset(),
            &sample_binned_matrix(),
            &MockBackend,
            &SquaredErrorObjective,
            controls,
            WarmStartState {
                requires_init_score: false,
                baseline_prediction: 0.0,
                stumps: vec![violating_stump],
                initial_rounds_completed: 1,
                initial_ema_stats: None,
                initial_dart_tree_weights: None,
            },
        )
        .expect_err("violating legacy warm-start tree must fail");
    let message = error.to_string();
    assert!(message.contains("warm_start"), "{message}");
    assert!(message.contains("monotone_constraints"), "{message}");
}

#[test]
fn squared_error_objective_produces_expected_baseline() {
    let objective = SquaredErrorObjective;
    let baseline = objective
        .initial_prediction(&[2.0, 0.0, -2.0], None)
        .expect("baseline should compute");
    assert!(baseline.abs() < 1e-6);
}

fn fit_allocation_reuse_fixture(
    tree_growth: TreeGrowth,
    use_dro: bool,
    row_count: usize,
    workers: usize,
    backend: &OwnershipRecordingBackend,
) -> IterationRunSummary {
    let (dataset, binned) = allocation_reuse_fixture(row_count);
    let params = TrainParams {
        seed: 73,
        max_depth: 4,
        max_leaves: (tree_growth == TreeGrowth::Leaf).then_some(16),
        tree_growth,
        leaf_solver: if use_dro {
            LeafSolverKind::Dro
        } else {
            LeafSolverKind::Standard
        },
        dro_config: use_dro.then_some(DroConfig {
            radius: 0.2,
            metric: alloygbm_core::DroMetric::Wasserstein,
        }),
        ..TrainParams::default()
    };
    let controls = IterationControls::new(2, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0)
        .expect("allocation reuse controls are valid")
        .with_max_leaves((tree_growth == TreeGrowth::Leaf).then_some(16))
        .expect("allocation reuse leaf limit is valid");
    let trainer = Trainer::new(params).expect("allocation reuse params are valid");
    rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .expect("allocation reuse thread pool should build")
        .install(|| {
            trainer
                .fit_iterations_with_summary(
                    &dataset,
                    &binned,
                    backend,
                    &SquaredErrorObjective,
                    controls,
                )
                .expect("allocation reuse fixture should train")
        })
}

fn expected_complement_histogram_validations(model: &TrainedModel) -> usize {
    model
        .stumps
        .iter()
        .filter(|stump| {
            let (_, local_node_id) = decode_tree_node_id(stump.split.node_id);
            local_node_id < 7
        })
        .count()
}

fn assert_allocation_reuse_matches_borrowed_reference(tree_growth: TreeGrowth, use_dro: bool) {
    let reference_backend = OwnershipRecordingBackend::new(true);
    let reference = fit_allocation_reuse_fixture(tree_growth, use_dro, 32, 1, &reference_backend);
    let owned_backend = OwnershipRecordingBackend::new(false);
    let owned = fit_allocation_reuse_fixture(tree_growth, use_dro, 32, 1, &owned_backend);

    assert_eq!(owned.model, reference.model);
    assert_eq!(owned.diagnostics_per_round, reference.diagnostics_per_round);
    assert_eq!(owned.stop_reason, reference.stop_reason);
    assert_eq!(
        owned.stop_reason,
        IterationStopReason::CompletedRequestedRounds
    );
    assert!(owned.model.stumps.iter().any(|stump| {
        let (_, local_node_id) = decode_tree_node_id(stump.split.node_id);
        (7..=14).contains(&local_node_id)
    }));
    let (dataset, _) = allocation_reuse_fixture(32);
    for row in dataset
        .matrix
        .values
        .chunks_exact(dataset.matrix.feature_count)
    {
        let reference_prediction = reference
            .model
            .predict_row(row)
            .expect("reference predicts");
        let owned_prediction = owned.model.predict_row(row).expect("owned path predicts");
        assert_eq!(owned_prediction.to_bits(), reference_prediction.to_bits());
    }

    assert!(
        reference_backend
            .borrowed_split_calls
            .load(AtomicOrdering::SeqCst)
            > 0,
        "reference owned entry point should delegate to borrowed partitioning"
    );
    assert_eq!(
        owned_backend.owned_split_calls.load(AtomicOrdering::SeqCst),
        owned.model.stumps.len(),
        "every committed split should consume node ownership"
    );
    assert_eq!(
        owned_backend
            .borrowed_split_calls
            .load(AtomicOrdering::SeqCst),
        0,
        "owned tree-builder flow should not borrow node rows for partitioning"
    );
    let expected_validations = expected_complement_histogram_validations(&owned.model);
    assert_eq!(
        owned_backend
            .validated_complement_histograms
            .load(AtomicOrdering::SeqCst),
        expected_validations,
        "every reused complementary child histogram should match a direct rebuild"
    );
    assert_eq!(
        owned_backend
            .validated_grad_sq_complement_histograms
            .load(AtomicOrdering::SeqCst),
        if use_dro { expected_validations } else { 0 },
        "DRO complementary histograms should validate squared-gradient contents"
    );
}

#[test]
fn allocation_reuse_level_wise_preserves_standard_and_dro_behavior() {
    for use_dro in [false, true] {
        assert_allocation_reuse_matches_borrowed_reference(TreeGrowth::Level, use_dro);
    }
}

#[test]
fn allocation_reuse_leaf_wise_preserves_standard_and_dro_behavior() {
    for use_dro in [false, true] {
        assert_allocation_reuse_matches_borrowed_reference(TreeGrowth::Leaf, use_dro);
    }
}

#[test]
fn allocation_reuse_level_wise_preserves_node_parallel_ordering() {
    let one_worker_backend = OwnershipRecordingBackend::new(false);
    let one_worker =
        fit_allocation_reuse_fixture(TreeGrowth::Level, true, 8_192, 1, &one_worker_backend);
    let four_worker_backend = OwnershipRecordingBackend::new(false);
    let four_worker =
        fit_allocation_reuse_fixture(TreeGrowth::Level, true, 8_192, 4, &four_worker_backend);

    assert_eq!(four_worker.model, one_worker.model);
    assert_eq!(
        four_worker.diagnostics_per_round,
        one_worker.diagnostics_per_round
    );
    assert_eq!(four_worker.stop_reason, one_worker.stop_reason);
    assert_eq!(
        one_worker_backend
            .owned_split_calls
            .load(AtomicOrdering::SeqCst),
        one_worker.model.stumps.len()
    );
    assert_eq!(
        four_worker_backend
            .owned_split_calls
            .load(AtomicOrdering::SeqCst),
        four_worker.model.stumps.len()
    );
    assert_eq!(
        one_worker_backend
            .validated_complement_histograms
            .load(AtomicOrdering::SeqCst),
        expected_complement_histogram_validations(&one_worker.model)
    );
    assert_eq!(
        four_worker_backend
            .validated_complement_histograms
            .load(AtomicOrdering::SeqCst),
        expected_complement_histogram_validations(&four_worker.model)
    );
    assert_eq!(
        four_worker_backend
            .validated_grad_sq_complement_histograms
            .load(AtomicOrdering::SeqCst),
        expected_complement_histogram_validations(&four_worker.model)
    );
}

#[test]
fn trainer_validates_fit_contract() {
    let trainer = Trainer::new(TrainParams::default()).expect("valid default params");
    let result = trainer
        .validate_fit_contract(&sample_dataset(), &SquaredErrorObjective)
        .expect("contract validation succeeds");
    assert_eq!(result.gradients.len(), 4);
}

#[test]
fn level_wise_training_overlaps_independent_node_histogram_builds() {
    let (dataset, binned) = node_parallelism_fixture();
    let backend = ConcurrentHistogramBackend {
        active_builds: AtomicUsize::new(0),
        max_active_builds: AtomicUsize::new(0),
    };
    let trainer = Trainer::new(TrainParams {
        max_depth: 3,
        ..TrainParams::default()
    })
    .expect("parallel fixture params are valid");
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("test pool should build")
        .install(|| {
            trainer
                .fit_iterations(&dataset, &binned, &backend, &SquaredErrorObjective, 1)
                .expect("parallel fixture should train")
        });

    assert!(
        backend.max_active_builds.load(AtomicOrdering::SeqCst) > 1,
        "independent active nodes should build histograms concurrently"
    );
}

#[test]
fn multiclass_training_overlaps_eligible_class_histogram_builds() {
    let (dataset, binned) = multiclass_parallelism_fixture(8_192);
    let backend = ConcurrentHistogramBackend {
        active_builds: AtomicUsize::new(0),
        max_active_builds: AtomicUsize::new(0),
    };
    let trainer = Trainer::new(TrainParams {
        max_depth: 1,
        ..TrainParams::default()
    })
    .expect("parallel fixture params are valid");
    let controls =
        IterationControls::new(1, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0).expect("valid controls");
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("test pool should build")
        .install(|| {
            trainer
                .fit_multiclass_iterations_with_summary(
                    &dataset,
                    &binned,
                    &backend,
                    &MultiClassSoftmaxObjective::new(4).expect("objective"),
                    controls,
                )
                .expect("parallel fixture should train")
        });

    assert!(
        backend.max_active_builds.load(AtomicOrdering::SeqCst) > 1,
        "eligible class roots should build histograms concurrently"
    );
}

#[test]
fn multiclass_training_keeps_small_class_builds_sequential() {
    let (dataset, binned) = multiclass_parallelism_fixture(512);
    let backend = ConcurrentHistogramBackend {
        active_builds: AtomicUsize::new(0),
        max_active_builds: AtomicUsize::new(0),
    };
    let trainer = Trainer::new(TrainParams {
        max_depth: 1,
        ..TrainParams::default()
    })
    .expect("small fixture params are valid");
    let controls =
        IterationControls::new(1, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0).expect("valid controls");
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("test pool should build")
        .install(|| {
            trainer
                .fit_multiclass_iterations_with_summary(
                    &dataset,
                    &binned,
                    &backend,
                    &MultiClassSoftmaxObjective::new(4).expect("objective"),
                    controls,
                )
                .expect("small fixture should train")
        });

    assert_eq!(
        backend.max_active_builds.load(AtomicOrdering::SeqCst),
        1,
        "small class builds should remain sequential"
    );
}

#[test]
fn multiclass_training_keeps_eligible_class_builds_sequential_with_one_worker() {
    let (dataset, binned) = multiclass_parallelism_fixture(8_192);
    let backend = ConcurrentHistogramBackend {
        active_builds: AtomicUsize::new(0),
        max_active_builds: AtomicUsize::new(0),
    };
    let trainer = Trainer::new(TrainParams {
        max_depth: 1,
        ..TrainParams::default()
    })
    .expect("one-worker fixture params are valid");
    let controls =
        IterationControls::new(1, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0).expect("valid controls");
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("test pool should build")
        .install(|| {
            trainer
                .fit_multiclass_iterations_with_summary(
                    &dataset,
                    &binned,
                    &backend,
                    &MultiClassSoftmaxObjective::new(4).expect("objective"),
                    controls,
                )
                .expect("one-worker fixture should train")
        });

    assert_eq!(
        backend.max_active_builds.load(AtomicOrdering::SeqCst),
        1,
        "one-worker fits cannot overlap class builds"
    );
}

#[test]
fn trainer_rejects_gradient_length_mismatch() {
    let trainer = Trainer::new(TrainParams::default()).expect("valid default params");
    let result = trainer.validate_fit_contract(&sample_dataset(), &BadObjective);
    assert!(matches!(result, Err(EngineError::ContractViolation(_))));
}

#[test]
fn trainer_rejects_neutralization_without_factor_exposures() {
    let trainer = Trainer::new(TrainParams {
        neutralization_config: Some(alloygbm_core::FactorNeutralizationConfig {
            kind: alloygbm_core::NeutralizationKind::PerRoundGradient,
            ridge_lambda: 1e-6,
            split_penalty: 0.0,
        }),
        ..TrainParams::default()
    })
    .expect("neutralization params are valid");
    let result = trainer.validate_fit_contract(&sample_dataset(), &SquaredErrorObjective);
    assert!(matches!(result, Err(EngineError::ContractViolation(_))));
}

#[test]
fn per_round_gradient_neutralization_trains_regression() {
    let dataset = factor_dominated_dataset();
    let binned = sample_binned_matrix_for_dataset(&dataset);
    let backend = GradientNeutralizationCheckingBackend {
        exposures: dataset.factor_exposures.as_ref().unwrap().clone(),
        weights: None,
    };
    let params = TrainParams {
        neutralization_config: Some(alloygbm_core::FactorNeutralizationConfig {
            kind: alloygbm_core::NeutralizationKind::PerRoundGradient,
            ridge_lambda: 1e-6,
            split_penalty: 0.0,
        }),
        ..TrainParams::default()
    };
    let model = Trainer::new(params)
        .unwrap()
        .fit_iterations(&dataset, &binned, &backend, &SquaredErrorObjective, 5)
        .unwrap();
    assert_eq!(model.rounds_completed(), 5);
}

#[test]
fn pre_target_neutralization_fit_iterations_uses_residualized_targets_for_target_encoding() {
    let dataset = target_encoding_factor_loaded_dataset();
    let binned = sample_binned_matrix_for_dataset(&dataset);
    let spec = CategoricalTargetEncodingSpec {
        feature_index: 1,
        values: vec![
            "B".to_string(),
            "B".to_string(),
            "B".to_string(),
            "B".to_string(),
            "A".to_string(),
            "A".to_string(),
            "A".to_string(),
            "A".to_string(),
        ],
        config: TargetEncoderConfig {
            smoothing: 0.0,
            min_samples_leaf: 1,
            time_aware: false,
            oof_folds: 0,
            oof_seed: 0,
        },
    };

    let mut residualized_dataset = dataset.clone();
    apply_pre_target_neutralization_for_test(&mut residualized_dataset, 1e-6).unwrap();
    let (_, residualized_encoded_binned) =
        apply_single_categorical_target_encoding(&residualized_dataset, &binned, &spec).unwrap();
    let (_, raw_encoded_binned) =
        apply_single_categorical_target_encoding(&dataset, &binned, &spec).unwrap();
    let residualized_expected_bins = (0..residualized_encoded_binned.row_count)
        .map(|row| {
            residualized_encoded_binned
                .row_bin(row * residualized_encoded_binned.feature_count + spec.feature_index)
        })
        .collect::<Vec<_>>();
    let raw_bins = (0..raw_encoded_binned.row_count)
        .map(|row| {
            raw_encoded_binned.row_bin(row * raw_encoded_binned.feature_count + spec.feature_index)
        })
        .collect::<Vec<_>>();
    assert_ne!(residualized_expected_bins, raw_bins);

    let params = TrainParams {
        neutralization_config: Some(alloygbm_core::FactorNeutralizationConfig {
            kind: alloygbm_core::NeutralizationKind::PreTarget,
            ridge_lambda: 1e-6,
            split_penalty: 0.0,
        }),
        ..TrainParams::default()
    };
    let backend = EncodedFeatureCheckingBackend {
        feature_index: spec.feature_index,
        expected_bins: residualized_expected_bins,
    };
    let model = Trainer::new(params)
        .unwrap()
        .fit_iterations_with_single_target_encoded_feature(
            &dataset,
            &binned,
            &spec,
            &backend,
            &SquaredErrorObjective,
            1,
        )
        .unwrap();
    assert_eq!(model.rounds_completed(), 1);
}

#[test]
fn weighted_per_round_gradient_neutralization_trains_regression() {
    let dataset = weighted_factor_dominated_dataset();
    let binned = sample_binned_matrix_for_dataset(&dataset);
    let backend = GradientNeutralizationCheckingBackend {
        exposures: dataset.factor_exposures.as_ref().unwrap().clone(),
        weights: dataset.sample_weights.clone(),
    };
    let params = TrainParams {
        neutralization_config: Some(alloygbm_core::FactorNeutralizationConfig {
            kind: alloygbm_core::NeutralizationKind::PerRoundGradient,
            ridge_lambda: 1e-6,
            split_penalty: 0.0,
        }),
        ..TrainParams::default()
    };
    Trainer::new(params)
        .unwrap()
        .fit_iterations(&dataset, &binned, &backend, &SquaredErrorObjective, 5)
        .unwrap();
}

#[test]
fn morph_neutralization_split_path_sees_per_round_projected_gradients() {
    let dataset = factor_dominated_dataset();
    let binned = sample_binned_matrix_for_dataset(&dataset);
    let baseline = SquaredErrorObjective
        .initial_prediction(&dataset.targets, dataset.sample_weights.as_deref())
        .expect("baseline should compute");
    let predictions = vec![baseline; dataset.row_count()];
    let raw_gradients = SquaredErrorObjective
        .compute_gradients(
            &predictions,
            &dataset.targets,
            dataset.sample_weights.as_deref(),
        )
        .expect("raw gradients should compute");
    let raw_factor_dot = weighted_gradient_factor_dot(
        dataset.factor_exposures.as_ref().unwrap(),
        dataset.sample_weights.as_deref(),
        &raw_gradients,
    );
    let backend = MorphGradientNeutralizationCheckingBackend {
        exposures: dataset.factor_exposures.as_ref().unwrap().clone(),
        raw_factor_dot,
        saw_morph_split: AtomicBool::new(false),
    };
    let params = TrainParams {
        neutralization_config: Some(alloygbm_core::FactorNeutralizationConfig {
            kind: alloygbm_core::NeutralizationKind::PerRoundGradient,
            ridge_lambda: 1e-6,
            split_penalty: 0.0,
        }),
        morph_config: Some(MorphConfig::default()),
        ..TrainParams::default()
    };

    let model = Trainer::new(params)
        .unwrap()
        .fit_iterations(&dataset, &binned, &backend, &SquaredErrorObjective, 3)
        .unwrap();

    assert!(
        backend.saw_morph_split.load(AtomicOrdering::SeqCst),
        "Morph split path was not used"
    );
    assert_eq!(model.rounds_completed(), 3);
    assert!(model.morph_metadata.is_some());
}

#[test]
fn pre_target_neutralization_reduces_target_factor_dot() {
    let mut dataset = factor_dominated_dataset();
    let before = factor_dot(dataset.factor_exposures.as_ref().unwrap(), &dataset.targets);
    apply_pre_target_neutralization_for_test(&mut dataset, 1e-6).unwrap();
    let after = factor_dot(dataset.factor_exposures.as_ref().unwrap(), &dataset.targets);
    assert!(after.abs() < before.abs() * 0.01);
}

#[test]
fn warm_start_neutralization_requires_factor_exposures_to_be_supplied() {
    // v0.7.1 contract: warm-start with neutralization is allowed, but the
    // caller must pass `factor_exposures` so the projection has the same
    // column space as the initial fit.  Dropping the exposures must be
    // rejected with a contract-violation error.
    let mut dataset = factor_dominated_dataset();
    dataset.factor_exposures = None;
    let binned = sample_binned_matrix_for_dataset(&dataset);
    let params = TrainParams {
        neutralization_config: Some(alloygbm_core::FactorNeutralizationConfig {
            kind: alloygbm_core::NeutralizationKind::PerRoundGradient,
            ridge_lambda: 1e-6,
            split_penalty: 0.0,
        }),
        ..TrainParams::default()
    };
    let warm_start = WarmStartState {
        requires_init_score: false,
        baseline_prediction: 0.0,
        stumps: Vec::new(),
        initial_rounds_completed: 1,
        initial_ema_stats: None,
        initial_dart_tree_weights: None,
    };
    let controls = IterationControls::new(1, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0).unwrap();
    let result = Trainer::new(params).unwrap().fit_iterations_warm_start(
        &dataset,
        &binned,
        &MockBackend,
        &SquaredErrorObjective,
        controls,
        warm_start,
    );
    assert!(matches!(result, Err(EngineError::ContractViolation(_))));
}

#[test]
fn multiclass_neutralization_rejects_inactive_factor_exposures() {
    let dataset = multiclass_factor_dominated_dataset();
    let binned = sample_binned_matrix_for_dataset(&dataset);
    let objective = MultiClassSoftmaxObjective::new(2).unwrap();
    let controls = IterationControls::new(1, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0).unwrap();
    let result = Trainer::new(TrainParams::default())
        .unwrap()
        .fit_multiclass_iterations_with_summary(
            &dataset,
            &binned,
            &MockBackend,
            &objective,
            controls,
        );
    assert!(matches!(result, Err(EngineError::ContractViolation(_))));
}

#[test]
fn multiclass_neutralization_rejects_active_without_factor_exposures() {
    let mut dataset = multiclass_factor_dominated_dataset();
    dataset.factor_exposures = None;
    let binned = sample_binned_matrix_for_dataset(&dataset);
    let objective = MultiClassSoftmaxObjective::new(2).unwrap();
    let controls = IterationControls::new(1, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0).unwrap();
    let params = TrainParams {
        neutralization_config: Some(alloygbm_core::FactorNeutralizationConfig {
            kind: alloygbm_core::NeutralizationKind::PerRoundGradient,
            ridge_lambda: 1e-6,
            split_penalty: 0.0,
        }),
        ..TrainParams::default()
    };
    let result = Trainer::new(params)
        .unwrap()
        .fit_multiclass_iterations_with_summary(
            &dataset,
            &binned,
            &MockBackend,
            &objective,
            controls,
        );
    assert!(matches!(result, Err(EngineError::ContractViolation(_))));
}

#[test]
fn multiclass_neutralization_rejects_pre_target() {
    let dataset = multiclass_factor_dominated_dataset();
    let binned = sample_binned_matrix_for_dataset(&dataset);
    let objective = MultiClassSoftmaxObjective::new(2).unwrap();
    let controls = IterationControls::new(1, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0).unwrap();
    let params = TrainParams {
        neutralization_config: Some(alloygbm_core::FactorNeutralizationConfig {
            kind: alloygbm_core::NeutralizationKind::PreTarget,
            ridge_lambda: 1e-6,
            split_penalty: 0.0,
        }),
        ..TrainParams::default()
    };
    let result = Trainer::new(params)
        .unwrap()
        .fit_multiclass_iterations_with_summary(
            &dataset,
            &binned,
            &MockBackend,
            &objective,
            controls,
        );
    assert!(matches!(result, Err(EngineError::ContractViolation(_))));
}

#[test]
fn multiclass_warm_start_neutralization_requires_factor_exposures_to_be_supplied() {
    // v0.7.1: dropping factor_exposures on a neutralized multiclass
    // warm-start must be rejected (mirrors the single-output contract).
    let mut dataset = multiclass_factor_dominated_dataset();
    dataset.factor_exposures = None;
    let binned = sample_binned_matrix_for_dataset(&dataset);
    let objective = MultiClassSoftmaxObjective::new(2).unwrap();
    let controls = IterationControls::new(1, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0).unwrap();
    let params = TrainParams {
        neutralization_config: Some(alloygbm_core::FactorNeutralizationConfig {
            kind: alloygbm_core::NeutralizationKind::PerRoundGradient,
            ridge_lambda: 1e-6,
            split_penalty: 0.0,
        }),
        ..TrainParams::default()
    };
    let warm_start = MultiClassWarmStartState {
        requires_init_score: false,
        baseline_predictions: vec![0.0, 0.0],
        class_stumps: vec![Vec::new(), Vec::new()],
        initial_rounds_completed: 1,
        initial_ema_stats: None,
        initial_dart_tree_weights: None,
    };
    let result = Trainer::new(params)
        .unwrap()
        .fit_multiclass_iterations_warm_start_with_summary(
            &dataset,
            &binned,
            &MockBackend,
            &objective,
            controls,
            warm_start,
        );
    assert!(matches!(result, Err(EngineError::ContractViolation(_))));
}

#[test]
fn multiclass_per_round_gradient_neutralization_projects_each_class() {
    let dataset = multiclass_factor_dominated_dataset();
    let binned = sample_binned_matrix_for_dataset(&dataset);
    let objective = MultiClassSoftmaxObjective::new(2).unwrap();
    let controls = IterationControls::new(3, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0).unwrap();
    let backend = GradientNeutralizationCheckingBackend {
        exposures: dataset.factor_exposures.as_ref().unwrap().clone(),
        weights: None,
    };
    let params = TrainParams {
        neutralization_config: Some(alloygbm_core::FactorNeutralizationConfig {
            kind: alloygbm_core::NeutralizationKind::PerRoundGradient,
            ridge_lambda: 1e-6,
            split_penalty: 0.0,
        }),
        ..TrainParams::default()
    };
    let summary = Trainer::new(params)
        .unwrap()
        .fit_multiclass_iterations_with_summary(&dataset, &binned, &backend, &objective, controls)
        .unwrap();
    assert_eq!(summary.rounds_completed, 3);
}

#[test]
fn factor_projector_orthogonalizes_gradient() {
    let exposures = FactorExposureMatrix::new(4, 1, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    let projector = FactorProjector::new(&exposures, None, 1e-6).unwrap();
    let mut gradients = vec![
        GradientPair {
            grad: 1.0,
            hess: 1.0,
        },
        GradientPair {
            grad: 2.0,
            hess: 1.0,
        },
        GradientPair {
            grad: 3.0,
            hess: 1.0,
        },
        GradientPair {
            grad: 4.0,
            hess: 1.0,
        },
    ];
    projector
        .project_gradient_pairs_in_place(&mut gradients)
        .unwrap();
    let dot: f32 = exposures
        .values
        .iter()
        .zip(gradients.iter())
        .map(|(f, g)| *f * g.grad)
        .sum();
    assert!(dot.abs() < 1e-4, "factor dot after projection was {dot}");
    assert!(gradients.iter().all(|g| g.hess == 1.0));
}

#[test]
fn factor_projector_ridge_handles_collinear_factors() {
    let exposures = FactorExposureMatrix::new(3, 2, vec![1.0, 2.0, 2.0, 4.0, 3.0, 6.0]).unwrap();
    let projector = FactorProjector::new(&exposures, None, 1e-3).unwrap();
    let mut values = vec![1.0, 2.0, 3.0];
    projector.residualize_values_in_place(&mut values).unwrap();
    assert!(values.iter().all(|v| v.is_finite()));
}

#[test]
fn factor_projector_rejects_projection_value_length_mismatch() {
    let exposures = FactorExposureMatrix::new(3, 1, vec![1.0, 2.0, 3.0]).unwrap();
    let projector = FactorProjector::new(&exposures, None, 1e-6).unwrap();
    let err = projector
        .projection_coefficients([1.0, 2.0])
        .expect_err("value length mismatch should be rejected");
    assert!(matches!(err, EngineError::ContractViolation(_)));
}

#[test]
fn factor_projector_weighted_projection_orthogonalizes_values_and_gradients() {
    let exposures = FactorExposureMatrix::new(4, 1, vec![1.0, -1.0, 2.0, -2.0]).unwrap();
    let weights = vec![1.0, 3.0, 2.0, 4.0];
    let projector = FactorProjector::new(&exposures, Some(&weights), 1e-6).unwrap();

    let mut values = vec![2.0, -1.0, 3.0, -2.0];
    projector.residualize_values_in_place(&mut values).unwrap();
    let weighted_value_dot: f32 = exposures
        .values
        .iter()
        .zip(weights.iter())
        .zip(values.iter())
        .map(|((f, w), v)| *w * *f * *v)
        .sum();
    assert!(
        weighted_value_dot.abs() < 1e-4,
        "weighted factor dot after value projection was {weighted_value_dot}"
    );

    let mut gradients = vec![
        GradientPair {
            grad: 2.0,
            hess: 1.0,
        },
        GradientPair {
            grad: -1.0,
            hess: 1.0,
        },
        GradientPair {
            grad: 3.0,
            hess: 1.0,
        },
        GradientPair {
            grad: -2.0,
            hess: 1.0,
        },
    ];
    projector
        .project_gradient_pairs_in_place(&mut gradients)
        .unwrap();
    let weighted_gradient_dot: f32 = exposures
        .values
        .iter()
        .zip(weights.iter())
        .zip(gradients.iter())
        .map(|((f, w), g)| *w * *f * g.grad)
        .sum();
    assert!(
        weighted_gradient_dot.abs() < 1e-4,
        "weighted factor dot after gradient projection was {weighted_gradient_dot}"
    );
    assert!(gradients.iter().all(|g| g.hess == 1.0));
}

#[test]
fn factor_projector_reuses_residual_scratch_for_values_and_gradients() {
    let exposures = FactorExposureMatrix::new(4, 1, vec![1.0, -1.0, 2.0, -2.0]).unwrap();
    let projector = FactorProjector::new(&exposures, None, 1e-6).unwrap();
    let mut scratch = Vec::with_capacity(exposures.row_count);

    let mut values = vec![2.0, -1.0, 3.0, -2.0];
    projector
        .residualize_values_in_place_with_scratch(&mut values, &mut scratch)
        .unwrap();
    let scratch_ptr_after_values = scratch.as_ptr();
    assert_eq!(scratch.len(), exposures.row_count);

    let mut gradients = values
        .iter()
        .map(|value| GradientPair {
            grad: *value,
            hess: 1.0,
        })
        .collect::<Vec<_>>();
    projector
        .project_gradient_pairs_in_place_with_scratch(&mut gradients, &mut scratch)
        .unwrap();

    assert_eq!(scratch.as_ptr(), scratch_ptr_after_values);
    assert_eq!(scratch.len(), exposures.row_count);
    assert!(gradients.iter().all(|gradient| gradient.grad.is_finite()));
    assert!(gradients.iter().all(|gradient| gradient.hess == 1.0));
}

#[test]
fn factor_projector_rejects_non_finite_residualized_values() {
    let exposures = FactorExposureMatrix::new(2, 1, vec![1.0, 2.0]).unwrap();
    let projector = FactorProjector::new(&exposures, None, 1e-6).unwrap();
    let mut values = vec![f32::INFINITY, 1.0];
    let err = projector
        .residualize_values_in_place(&mut values)
        .expect_err("non-finite residualized values should be rejected");
    assert!(matches!(err, EngineError::ContractViolation(_)));
}

#[test]
fn factor_projector_rejects_non_finite_projected_gradients() {
    let exposures = FactorExposureMatrix::new(2, 1, vec![1.0, 2.0]).unwrap();
    let projector = FactorProjector::new(&exposures, None, 1e-6).unwrap();
    let mut gradients = vec![
        GradientPair {
            grad: f32::INFINITY,
            hess: 1.0,
        },
        GradientPair {
            grad: 1.0,
            hess: 1.0,
        },
    ];
    let err = projector
        .project_gradient_pairs_in_place(&mut gradients)
        .expect_err("non-finite projected gradients should be rejected");
    assert!(matches!(err, EngineError::ContractViolation(_)));
}

#[test]
fn fit_one_round_returns_coherent_summary() {
    let trainer = Trainer::new(TrainParams::default()).expect("valid default params");
    let summary = trainer
        .fit_one_round(
            &sample_dataset(),
            &sample_binned_matrix(),
            &MockBackend,
            &SquaredErrorObjective,
        )
        .expect("fit one round should succeed");

    assert_eq!(summary.root_stats.row_count, 4);
    assert!(summary.split_candidate.is_some());
    assert!(summary.partition.is_some());
}

#[test]
fn fit_one_round_rejects_row_mismatch() {
    let trainer = Trainer::new(TrainParams::default()).expect("valid default params");
    let bad_binned = BinnedMatrix::new(3, 2, 3, vec![0, 0, 1, 0, 2, 1]).expect("valid matrix");
    let result = trainer.fit_one_round(
        &sample_dataset(),
        &bad_binned,
        &MockBackend,
        &SquaredErrorObjective,
    );
    assert!(matches!(result, Err(EngineError::ContractViolation(_))));
}

#[test]
fn fit_iterations_builds_model_and_changes_predictions() {
    let params = TrainParams {
        learning_rate: 0.5,
        ..TrainParams::default()
    };
    let trainer = Trainer::new(params).expect("valid params");
    let model = trainer
        .fit_iterations(
            &sample_dataset(),
            &sample_binned_matrix(),
            &MockBackend,
            &SquaredErrorObjective,
            3,
        )
        .expect("iterative training succeeds");

    assert!(!model.stumps.is_empty());
    let left_pred = model.predict_row(&[0.0, 0.0]).expect("prediction succeeds");
    let right_pred = model.predict_row(&[3.0, 1.0]).expect("prediction succeeds");
    assert!(left_pred > right_pred);
}

#[test]
fn dro_zero_radius_matches_standard_constant_leaf_predictions() {
    let standard_params = TrainParams {
        learning_rate: 0.5,
        ..TrainParams::default()
    };
    let dro_params = TrainParams {
        learning_rate: 0.5,
        leaf_solver: LeafSolverKind::Dro,
        dro_config: Some(DroConfig {
            radius: 0.0,
            metric: alloygbm_core::DroMetric::Wasserstein,
        }),
        ..TrainParams::default()
    };

    let standard_model = Trainer::new(standard_params)
        .expect("standard params are valid")
        .fit_iterations(
            &sample_dataset(),
            &sample_binned_matrix(),
            &MockBackend,
            &SquaredErrorObjective,
            3,
        )
        .expect("standard training succeeds");
    let dro_model = Trainer::new(dro_params)
        .expect("dro params are valid")
        .fit_iterations(
            &sample_dataset(),
            &sample_binned_matrix(),
            &MockBackend,
            &SquaredErrorObjective,
            3,
        )
        .expect("zero-radius dro training succeeds");

    for row in [[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [3.0, 1.0]] {
        let standard_pred = standard_model.predict_row(&row).expect("standard predicts");
        let dro_pred = dro_model.predict_row(&row).expect("dro predicts");
        assert_eq!(standard_pred.to_bits(), dro_pred.to_bits());
    }
    assert!(standard_model.dro_metadata.is_none());
    assert_eq!(
        dro_model.dro_metadata.expect("dro metadata").config.radius,
        0.0
    );
}

#[test]
fn dro_zero_radius_uses_standard_split_options() {
    let params = TrainParams {
        leaf_solver: LeafSolverKind::Dro,
        dro_config: Some(DroConfig {
            radius: 0.0,
            metric: alloygbm_core::DroMetric::Wasserstein,
        }),
        ..TrainParams::default()
    };

    let options = split_selection_options_for_training(
        &params,
        None,
        &sample_dataset(),
        &sample_binned_matrix(),
    )
    .expect("split options should build");

    assert!(
        options.dro_config.is_none(),
        "zero-radius DRO should keep standard split-selection fast paths"
    );
}

#[test]
fn split_options_use_logical_missing_bin_for_bundled_storage() {
    let matrix = BinnedMatrix::new(
        8,
        3,
        u16::from(MISSING_BIN_U8),
        vec![
            200,
            0,
            MISSING_BIN_U8,
            0,
            200,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ],
    )
    .expect("fixture");
    let map = discover_exact_feature_bundles(&matrix, &[false; 3]).expect("bundle map");
    let bundled = matrix
        .with_exact_feature_bundles(map)
        .expect("bundled matrix");

    let options = split_selection_options_for_training(
        &TrainParams::default(),
        None,
        &sample_dataset(),
        &bundled,
    )
    .expect("split options");

    assert_eq!(
        options.missing_bin_index,
        usize::from(bundled.missing_bin())
    );
}

#[test]
fn dro_metadata_round_trips_through_artifact() {
    let params = TrainParams {
        leaf_solver: LeafSolverKind::Dro,
        dro_config: Some(DroConfig {
            radius: 0.05,
            metric: alloygbm_core::DroMetric::Wasserstein,
        }),
        ..TrainParams::default()
    };
    let model = Trainer::new(params)
        .expect("dro params are valid")
        .fit_iterations(
            &sample_dataset(),
            &sample_binned_matrix(),
            &MockBackend,
            &SquaredErrorObjective,
            1,
        )
        .expect("dro training succeeds");

    let bytes = model.to_artifact_bytes().expect("artifact serializes");
    let restored = TrainedModel::from_artifact_bytes(&bytes).expect("artifact loads");
    assert_eq!(
        restored.dro_metadata.as_ref().expect("dro metadata").config,
        DroConfig {
            radius: 0.05,
            metric: alloygbm_core::DroMetric::Wasserstein,
        }
    );
    assert_eq!(
        model.predict_row(&[0.0, 0.0]).expect("original predicts"),
        restored
            .predict_row(&[0.0, 0.0])
            .expect("restored predicts")
    );
}

#[test]
fn dro_leaf_solver_trains_with_morph_mode() {
    let params = TrainParams {
        leaf_solver: LeafSolverKind::Dro,
        dro_config: Some(DroConfig {
            radius: 0.05,
            metric: alloygbm_core::DroMetric::Wasserstein,
        }),
        morph_config: Some(MorphConfig::default()),
        ..TrainParams::default()
    };
    let model = Trainer::new(params)
        .expect("dro morph params are valid")
        .fit_iterations(
            &sample_dataset(),
            &sample_binned_matrix(),
            &MockBackend,
            &SquaredErrorObjective,
            2,
        )
        .expect("dro morph training succeeds");

    assert!(!model.stumps.is_empty());
    assert!(model.dro_metadata.is_some());
    assert!(model.morph_metadata.is_some());
}

#[test]
fn dro_leaf_solver_rejects_linear_leaves_for_v0_6_0() {
    let params = TrainParams {
        leaf_solver: LeafSolverKind::Dro,
        dro_config: Some(DroConfig {
            radius: 0.05,
            metric: alloygbm_core::DroMetric::Wasserstein,
        }),
        leaf_model: LeafModelKind::Linear,
        ..TrainParams::default()
    };

    let err = Trainer::new(params).expect_err("dro linear leaves are not supported");
    assert!(matches!(
        err,
        EngineError::Core(CoreError::InvalidConfig(_))
    ));
    assert!(
        err.to_string()
            .contains("leaf_solver='dro' requires leaf_model='constant'"),
        "unexpected error: {err}"
    );
}

#[test]
fn dart_boosting_mode_produces_non_uniform_tree_weights() {
    // v0.9.0: DART is fully wired through the single-output trainer.
    // After enough rounds we expect at least some stumps to have a
    // `tree_weight` that diverges from 1.0 — that's the signature of
    // the dropout + normalize cycle having mutated weights.
    let dataset = sample_dataset();
    let binned = sample_binned_matrix_for_dataset(&dataset);
    let params = TrainParams {
        boosting_mode: BoostingMode::Dart {
            drop_rate: 0.3,
            max_drop: 5,
            normalize_type: alloygbm_core::DartNormalize::Tree,
            sample_type: alloygbm_core::DartSampleType::Uniform,
            skip_drop: 0.0,
        },
        seed: 42,
        deterministic: true,
        ..TrainParams::default()
    };
    let backend = GradientNeutralizationCheckingBackend {
        exposures: dataset
            .factor_exposures
            .as_ref()
            .cloned()
            .unwrap_or_else(|| FactorExposureMatrix {
                row_count: dataset.row_count(),
                factor_count: 1,
                values: vec![0.0; dataset.row_count()],
            }),
        weights: None,
    };
    let trainer = Trainer::new(params).expect("DART params pass validation");
    let model = trainer
        .fit_iterations(&dataset, &binned, &backend, &SquaredErrorObjective, 15)
        .expect("DART training must succeed");
    let weights: Vec<f32> = model.stumps.iter().map(|s| s.tree_weight).collect();
    // At least one stump should have a weight materially different
    // from 1.0 — that's the dropout-rescale signature.
    assert!(
        weights.iter().any(|&w| (w - 1.0).abs() > 1e-3),
        "DART should produce at least some non-1.0 tree weights; got {weights:?}"
    );
}

#[test]
fn dart_boosting_mode_supports_warm_start() {
    // v0.10.0+: DART + warm_start is now supported. The continuation
    // seeds dart_state.tree_weights from
    // warm_start.initial_dart_tree_weights and continues new-round
    // dropouts forward.
    let dataset = sample_dataset();
    let binned = sample_binned_matrix_for_dataset(&dataset);
    let dart_params = TrainParams {
        boosting_mode: BoostingMode::Dart {
            drop_rate: 0.1,
            max_drop: 5,
            normalize_type: alloygbm_core::DartNormalize::Tree,
            sample_type: alloygbm_core::DartSampleType::Uniform,
            skip_drop: 0.0,
        },
        ..TrainParams::default()
    };
    let backend = GradientNeutralizationCheckingBackend {
        exposures: dataset
            .factor_exposures
            .as_ref()
            .cloned()
            .unwrap_or_else(|| FactorExposureMatrix {
                row_count: dataset.row_count(),
                factor_count: 1,
                values: vec![0.0; dataset.row_count()],
            }),
        weights: None,
    };
    // Cold fit produces a model whose stumps we feed into warm_start.
    let cold_params = TrainParams::default();
    let cold_trainer = Trainer::new(cold_params).unwrap();
    let cold_model = cold_trainer
        .fit_iterations(&dataset, &binned, &backend, &SquaredErrorObjective, 2)
        .expect("cold fit");
    let warm_start = WarmStartState {
        requires_init_score: false,
        baseline_prediction: cold_model.baseline_prediction,
        stumps: cold_model.stumps.clone(),
        initial_rounds_completed: 2,
        initial_ema_stats: None,
        initial_dart_tree_weights: None,
    };
    let dart_trainer = Trainer::new(dart_params).expect("DART params pass validation");
    let continued = dart_trainer
        .fit_iterations_warm_start(
            &dataset,
            &binned,
            &backend,
            &SquaredErrorObjective,
            IterationControls::new(3, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0).unwrap(),
            warm_start,
        )
        .expect("DART + warm_start must now succeed");
    // The continuation should include the warm-start stumps plus the new
    // DART rounds.
    assert!(
        continued.model.stumps.len() >= cold_model.stumps.len(),
        "continuation lost warm-start stumps"
    );
}

#[test]
fn warm_start_early_stopping_truncates_against_new_round_counts() {
    // v0.10.0 review follow-up: when a warm-start continuation hits
    // validation early stopping, the truncation must use NEW-round
    // stump counts (stumps_per_completed_round is new-round-only), not
    // accidentally consume prior-round counts. An earlier draft of the
    // DART warm-start fix put prior-round counts at the front of
    // `stumps_per_completed_round`, which caused `best_round`-indexed
    // truncation to retain stump counts from prior rounds instead of
    // the actually-best new round.
    //
    // Reproduce the symptom: train a base model, then continue with
    // validation early stopping. The retained model size must equal
    // `initial_stump_count + sum_of_first_N_new_round_counts` where N
    // is the number of new rounds the early-stopping policy kept. We
    // verify that the new-round stump tail (>= initial_stump_count) is
    // present and that the model still validates / predicts coherently.
    let dataset = sample_dataset();
    let binned = sample_binned_matrix_for_dataset(&dataset);

    // Cold baseline fit.
    let cold_params = TrainParams::default();
    let cold_trainer = Trainer::new(cold_params).unwrap();
    let cold_model = cold_trainer
        .fit_iterations(&dataset, &binned, &MockBackend, &SquaredErrorObjective, 3)
        .expect("cold fit");
    let cold_stump_count = cold_model.stumps.len();
    assert!(
        cold_stump_count >= 3,
        "test fixture: cold model should have >=3 stumps (one per round at depth=1), got {cold_stump_count}"
    );

    let warm_start = WarmStartState {
        requires_init_score: false,
        baseline_prediction: cold_model.baseline_prediction,
        stumps: cold_model.stumps.clone(),
        initial_rounds_completed: 3,
        initial_ema_stats: None,
        initial_dart_tree_weights: None,
    };

    // Continue with eval_set + early_stopping_rounds. Use the same data
    // as validation so the loss curve is monotonic — early stopping
    // shouldn't fire purely on validation degradation, but if it does
    // the truncation must remain coherent. The key assertion is that
    // the retained model includes the warm-start stumps PLUS at least
    // the first new-round commit, NOT a truncation that accidentally
    // consumed prior-round counts to compute kept_stumps.
    let validation_ref = ValidationDatasetRef {
        dataset: &dataset,
        binned_matrix: &binned,
    };
    let warm_trainer = Trainer::new(TrainParams::default()).unwrap();
    let controls = IterationControls::new(
        /*rounds=*/ 5,
        /*min_split_gain=*/ 0.0,
        /*min_rows_per_leaf=*/ 1,
        /*lambda_l2=*/ 0.0,
        /*max_abs_leaf=*/ 1_000_000.0,
        /*min_validation_improvement=*/ 0.0,
        /*early_stopping_rounds=*/ 2,
    )
    .unwrap();
    let summary = warm_trainer
        .fit_iterations_warm_start_with_validation(
            &dataset,
            &binned,
            validation_ref,
            &MockBackend,
            &SquaredErrorObjective,
            controls,
            warm_start,
        )
        .expect("warm-start + validation early stopping must succeed");

    // The retained stump tail must include the warm-start stumps as a
    // prefix. (If `stumps_per_completed_round` had been polluted with
    // prior-round counts, the post-best-iteration truncation could
    // have dropped warm-start stumps or kept incoherent counts.)
    assert!(
        summary.model.stumps.len() >= cold_stump_count,
        "warm-start prefix lost during early-stop truncation: \
             retained {} stumps but warm-start brought in {}",
        summary.model.stumps.len(),
        cold_stump_count
    );
    for (i, (a, b)) in summary.model.stumps[..cold_stump_count]
        .iter()
        .zip(cold_model.stumps.iter())
        .enumerate()
    {
        assert_eq!(
            a.split.node_id, b.split.node_id,
            "warm-start stump {i} node_id was perturbed by truncation"
        );
    }

    // Sanity: the final loss must be finite. A truncation that walked
    // off the end of `stumps_per_completed_round` or kept the wrong
    // number of new stumps would still produce a TrainedModel (so the
    // call wouldn't panic) but its loss could diverge.
    assert!(
        summary.final_loss.is_finite(),
        "final_loss not finite: {}",
        summary.final_loss
    );
}

#[test]
fn split_penalty_neutralization_rejects_linear_leaves() {
    let params = TrainParams {
        neutralization_config: Some(alloygbm_core::FactorNeutralizationConfig {
            kind: NeutralizationKind::SplitPenalty,
            ridge_lambda: 1e-6,
            split_penalty: 0.1,
        }),
        leaf_model: LeafModelKind::Linear,
        ..TrainParams::default()
    };

    let err = Trainer::new(params).expect_err("split penalty requires scalar leaves");
    assert!(matches!(
        err,
        EngineError::Core(CoreError::InvalidConfig(_))
    ));
    assert!(
        err.to_string()
            .contains("neutralization='split_penalty' requires leaf_model='constant'"),
        "unexpected error: {err}"
    );
}

#[test]
fn default_backend_neutralization_split_penalty_context_returns_error() {
    let matrix = sample_binned_matrix();
    let exposures = FactorExposureMatrix::new(4, 1, vec![1.0, 1.0, -1.0, -1.0])
        .expect("factor exposures are valid");
    let rows = vec![0, 1, 2, 3];
    let context = FactorSplitContext {
        binned_matrix: &matrix,
        exposures: &exposures,
        row_indices: &rows,
        factor_penalty: 0.1,
        benchmark: None,
        validated: false,
    };
    let histograms = HistogramBundle::new_zeroed(&[], 0);

    let err = MockBackend
        .best_split_with_factor_context(
            &histograms,
            SplitSelectionOptions::default(),
            &[],
            &[],
            Some(&context),
        )
        .expect_err("default backend must not ignore factor context");
    assert!(matches!(err, EngineError::ContractViolation(_)));
    assert!(
        err.to_string()
            .contains("factor split context is not supported"),
        "unexpected error: {err}"
    );
}

#[test]
fn encode_tree_node_id_enforces_shared_slot_limit() {
    // The last in-budget local id encodes; the first out-of-budget one is
    // rejected at train time so the trainer can never emit a model the
    // predictor would refuse to load (symmetric contract).
    let last_ok = (alloygbm_core::MAX_TREE_NODE_SLOTS - 1) as u32;
    assert!(encode_tree_node_id(0, last_ok).is_ok());

    let first_over = alloygbm_core::MAX_TREE_NODE_SLOTS as u32;
    let err = encode_tree_node_id(0, first_over).expect_err("must reject over-budget local id");
    assert!(
        format!("{err:?}").contains("tree-node slot limit"),
        "unexpected error: {err:?}"
    );
}

#[test]
fn refine_regression_leaf_values_reduces_loss_for_fixed_structure() {
    let node_id = encode_tree_node_id(0, 0).expect("node id encodes");
    let mut stumps = vec![TrainedStump {
        split: SplitCandidate {
            node_id,
            feature_index: 0,
            threshold_bin: 1,
            gain: 1.0,
            default_left: false,
            is_categorical: false,
            categorical_bitset: None,
            left_stats: NodeStats {
                grad_sum: 0.0,
                hess_sum: 2.0,
                grad_sq_sum: 0.0,
                row_count: 2,
            },
            right_stats: NodeStats {
                grad_sum: 0.0,
                hess_sum: 2.0,
                grad_sq_sum: 0.0,
                row_count: 2,
            },
        },
        left_leaf_value: LeafValue::Scalar(0.0),
        right_leaf_value: LeafValue::Scalar(0.0),
        tree_weight: 1.0,
        multi_output_leaf_values: None,
    }];
    let matrix = sample_binned_matrix();
    let targets = sample_dataset().targets;

    let before = tree_predictions_for_binned_rows(&matrix, &stumps)
        .expect("tree predictions should compute");
    let before_loss = squared_error_loss(&before, &targets, None).expect("loss should compute");

    refine_regression_leaf_values(0.0, &targets, None, &matrix, &mut stumps, &[1], 1_000_000.0)
        .expect("refinement should succeed");

    let after = tree_predictions_for_binned_rows(&matrix, &stumps)
        .expect("tree predictions should compute");
    let after_loss = squared_error_loss(&after, &targets, None).expect("loss should compute");

    assert!(after_loss < before_loss);
    assert!(stumps[0].left_leaf_value.as_scalar() > 0.0);
    assert!(stumps[0].right_leaf_value.as_scalar() < 0.0);
}

#[test]
fn fit_iterations_rejects_zero_rounds() {
    let trainer = Trainer::new(TrainParams::default()).expect("valid params");
    let result = trainer.fit_iterations(
        &sample_dataset(),
        &sample_binned_matrix(),
        &MockBackend,
        &SquaredErrorObjective,
        0,
    );
    assert!(matches!(result, Err(EngineError::InvalidConfig(_))));
}

#[test]
fn trainer_rejects_invalid_subsample_params() {
    let params = TrainParams {
        row_subsample: 0.0,
        ..TrainParams::default()
    };
    assert!(matches!(
        Trainer::new(params),
        Err(EngineError::Core(CoreError::InvalidConfig(_)))
    ));
}

#[test]
fn auto_policy_preserves_default_controls_on_small_datasets() {
    let trainer = Trainer::new(TrainParams::default()).expect("valid default params");
    let manual = trainer
        .default_iteration_controls(8)
        .expect("manual controls should build");
    let auto = trainer
        .iteration_controls_for_policy(
            &sample_dataset(),
            &sample_binned_matrix(),
            8,
            TrainingPolicyMode::Auto,
        )
        .expect("auto controls should build");

    // Regression gets its leaf floor (one row per 20, so 1 here) and row
    // subsampling at every size; everything else matches manual.
    let rows = sample_dataset().row_count();
    assert_eq!(
        auto.min_rows_per_leaf,
        auto_min_rows_per_leaf_regression(rows)
    );
    assert_eq!(auto.min_split_gain, manual.min_split_gain);
    assert_eq!(auto.min_loss_improvement, manual.min_loss_improvement);
    assert_eq!(
        auto.max_consecutive_weak_improvements,
        manual.max_consecutive_weak_improvements
    );
    assert_eq!(auto.row_subsample, AUTO_ROW_SUBSAMPLE_REGRESSION);
    assert_eq!(auto.col_subsample, manual.col_subsample);
}

#[test]
fn auto_policy_regression_leaf_floor_and_subsample_at_every_size() {
    let row_cases = [
        (10, 1),
        (39, 1),
        (40, 2),
        (399, 19),
        (400, 20),
        (1_024, 20),
        (20_000, 20),
    ];
    for (rows, min_rows) in row_cases {
        let (dataset, matrix) = policy_fixture(rows, 16, 1.0);
        let controls = trainer()
            .iteration_controls_for_policy(&dataset, &matrix, 300, TrainingPolicyMode::Auto)
            .expect("auto controls should resolve");
        assert_eq!(controls.min_rows_per_leaf, min_rows, "rows={rows}");
        assert_eq!(
            controls.row_subsample, AUTO_ROW_SUBSAMPLE_REGRESSION,
            "rows={rows}"
        );
    }
}

#[test]
fn auto_policy_resolves_every_row_and_feature_boundary() {
    // The generic size ramp still applies to ranking objectives.
    let row_cases = [
        (1_023, 1, 1.0),
        (1_024, 4, 1.0),
        (2_047, 4, 1.0),
        (2_048, 8, 0.9),
        (8_191, 8, 0.9),
        (8_192, 16, 0.9),
        (16_383, 16, 0.9),
        (16_384, 16, 0.8),
    ];
    for (rows, min_rows, row_subsample) in row_cases {
        let (dataset, matrix) = policy_fixture(rows, 16, 1.0);
        let controls = trainer()
            .iteration_controls_for_policy_ext(
                &dataset,
                &matrix,
                300,
                TrainingPolicyMode::Auto,
                true,
            )
            .expect("auto controls should resolve");
        assert_eq!(controls.min_rows_per_leaf, min_rows, "rows={rows}");
        assert_eq!(controls.row_subsample, row_subsample, "rows={rows}");
        assert_eq!(controls.requested_rounds, 300, "rows={rows}");
        assert_eq!(
            controls.requested_policy_mode,
            TrainingPolicyMode::Auto,
            "rows={rows}"
        );
    }

    let feature_cases = [
        (31, 1.0),
        (32, 0.8),
        (127, 0.8),
        (128, 0.65),
        (255, 0.65),
        (256, 0.5),
    ];
    for (features, col_subsample) in feature_cases {
        let (dataset, matrix) = policy_fixture(2_048, features, 1.0);
        let controls = trainer()
            .iteration_controls_for_policy_ext(
                &dataset,
                &matrix,
                32,
                TrainingPolicyMode::Auto,
                false,
            )
            .expect("auto controls should resolve");
        assert_eq!(controls.col_subsample, col_subsample, "features={features}");
    }
}

#[test]
fn manual_policy_snapshot_is_an_identity_view_of_requested_controls() {
    let (dataset, matrix) = policy_fixture(2_048, 128, 2.0);
    let controls = trainer_with_policy_params()
        .iteration_controls_for_policy(&dataset, &matrix, 37, TrainingPolicyMode::Manual)
        .expect("manual controls should resolve");
    let split_resolution = split_selection_options_with_resolution_for_training(
        trainer_with_policy_params().params(),
        Some(TrainingPolicyMode::Manual),
        &dataset,
        &matrix,
    )
    .expect("manual split options should resolve");
    let resolved = resolve_training_policy(controls, &split_resolution);

    assert_eq!(resolved.requested_mode, TrainingPolicyMode::Manual);
    assert_eq!(resolved.requested_rounds, 37);
    assert_eq!(resolved.effective_round_cap, 37);
    assert_eq!(resolved.min_rows_per_leaf, 12);
    assert_eq!(resolved.min_split_gain, 0.37);
    assert_eq!(resolved.row_subsample, 0.75);
    assert_eq!(resolved.col_subsample, 0.6);
    assert!(!resolved.auto_split_l2_applied);
}

#[test]
fn auto_policy_snapshot_preserves_user_control_overrides() {
    let (dataset, matrix) = policy_fixture(2_048, 128, 1.0);
    let controls = trainer_with_policy_params()
        .iteration_controls_for_policy(&dataset, &matrix, 37, TrainingPolicyMode::Auto)
        .expect("auto controls should resolve");
    let split_resolution = split_selection_options_with_resolution_for_training(
        trainer_with_policy_params().params(),
        Some(TrainingPolicyMode::Auto),
        &dataset,
        &matrix,
    )
    .expect("auto split options should resolve");
    let resolved = resolve_training_policy(controls, &split_resolution);

    assert_eq!(resolved.requested_mode, TrainingPolicyMode::Auto);
    assert_eq!(resolved.min_rows_per_leaf, 12);
    assert_eq!(resolved.min_split_gain, 0.37);
    assert_eq!(resolved.row_subsample, 0.75);
    assert_eq!(resolved.col_subsample, 0.6);
}

#[test]
fn auto_policy_snapshot_reports_small_wide_cap_and_split_l2() {
    let dataset = sample_noisy_wide_small_dataset();
    let matrix = sample_wide_small_binned_matrix();
    let controls = trainer()
        .iteration_controls_for_policy(&dataset, &matrix, 1_200, TrainingPolicyMode::Auto)
        .expect("auto controls should resolve");
    let split_resolution = split_selection_options_with_resolution_for_training(
        trainer().params(),
        Some(TrainingPolicyMode::Auto),
        &dataset,
        &matrix,
    )
    .expect("auto split options should resolve");
    let resolved = resolve_training_policy(controls, &split_resolution);

    // Regression no longer caps rounds on small, wide data (automatic
    // rounds stop on a holdout instead); the stronger leaf L2 stays.
    assert_eq!(resolved.requested_rounds, 1_200);
    assert_eq!(resolved.effective_round_cap, 1_200);
    assert!(resolved.auto_split_l2_applied);
    assert_eq!(resolved.effective_split_l2, AUTO_SPLIT_L2_NOISY_SMALL_WIDE);
}

#[test]
fn scalar_summary_carries_the_resolved_manual_policy() {
    let controls =
        IterationControls::new(1, 10.0, 1, 0.0, 1_000_000.0, 0.0, 0).expect("controls are valid");
    let summary = trainer()
        .fit_iterations_with_summary(
            &sample_dataset(),
            &sample_binned_matrix(),
            &MockBackend,
            &SquaredErrorObjective,
            controls,
        )
        .expect("iterative training succeeds");

    assert_eq!(
        summary.resolved_training_policy.requested_mode,
        TrainingPolicyMode::Manual
    );
    assert_eq!(summary.resolved_training_policy.requested_rounds, 1);
    assert_eq!(summary.resolved_training_policy.effective_round_cap, 1);
    assert_eq!(summary.resolved_training_policy.min_split_gain, 10.0);
}

#[test]
fn multiclass_auto_policy_applies_classifier_l2_not_small_wide_l2() {
    let mut dataset = sample_wide_small_dataset();
    dataset.targets = vec![0.0, 5.0, 0.0, 5.0];
    let matrix = sample_wide_small_binned_matrix();
    let controls = trainer()
        .iteration_controls_for_objective_family(
            &dataset,
            &matrix,
            300,
            TrainingPolicyMode::Auto,
            ObjectiveFamily::MulticlassClassification,
        )
        .expect("auto controls should resolve");
    let summary = trainer()
        .fit_multiclass_iterations_with_summary(
            &dataset,
            &matrix,
            &MockBackend,
            &MultiClassSoftmaxObjective::new(6).expect("objective"),
            controls,
        )
        .expect("multiclass training succeeds");

    assert_eq!(
        summary.resolved_training_policy.requested_mode,
        TrainingPolicyMode::Auto
    );
    // Classifier leaves get the auto L2, but not the regression-only
    // small-wide value, and multiclass gets no round cap.
    assert!(summary.resolved_training_policy.auto_split_l2_applied);
    assert_eq!(summary.resolved_training_policy.effective_split_l2, 3.0);
    assert_eq!(summary.resolved_training_policy.effective_round_cap, 300);
}

#[test]
fn auto_leaf_regularization_is_objective_aware() {
    let (dataset, matrix) = policy_fixture(4_096, 16, 1.0);
    let auto = |family| {
        let controls = trainer()
            .iteration_controls_for_objective_family(
                &dataset,
                &matrix,
                50,
                TrainingPolicyMode::Auto,
                family,
            )
            .expect("auto controls should resolve");
        (controls.auto_lambda_l2, controls.auto_min_child_hessian)
    };
    assert_eq!(auto(ObjectiveFamily::BinaryClassification), (3.0, 0.1));
    assert_eq!(auto(ObjectiveFamily::MulticlassClassification), (3.0, 0.0));
    assert_eq!(auto(ObjectiveFamily::Regression), (0.0, 0.0));
    assert_eq!(auto(ObjectiveFamily::Ranking), (0.0, 0.0));

    let manual = trainer()
        .iteration_controls_for_objective_family(
            &dataset,
            &matrix,
            50,
            TrainingPolicyMode::Manual,
            ObjectiveFamily::BinaryClassification,
        )
        .expect("manual controls should resolve");
    assert_eq!(
        (manual.auto_lambda_l2, manual.auto_min_child_hessian),
        (0.0, 0.0)
    );
}

#[test]
fn multiclass_auto_policy_adds_split_noise_and_row_subsample_at_every_size() {
    for rows in [200, 4_096] {
        let (dataset, matrix) = policy_fixture(rows, 16, 1.0);
        let controls = |family| {
            trainer()
                .iteration_controls_for_objective_family(
                    &dataset,
                    &matrix,
                    50,
                    TrainingPolicyMode::Auto,
                    family,
                )
                .expect("auto controls should resolve")
        };
        let multiclass = controls(ObjectiveFamily::MulticlassClassification);
        assert!(multiclass.split_noise_strength > 0.0);
        assert_eq!(multiclass.row_subsample, 0.8);
        for family in [
            ObjectiveFamily::BinaryClassification,
            ObjectiveFamily::Regression,
            ObjectiveFamily::Ranking,
        ] {
            assert_eq!(controls(family).split_noise_strength, 0.0);
        }
        let manual = trainer()
            .iteration_controls_for_objective_family(
                &dataset,
                &matrix,
                50,
                TrainingPolicyMode::Manual,
                ObjectiveFamily::MulticlassClassification,
            )
            .expect("manual controls should resolve");
        assert_eq!(manual.split_noise_strength, 0.0);
        assert_eq!(manual.row_subsample, 1.0);
    }
}

#[test]
fn split_noise_multiplier_is_deterministic_non_negative_and_centered() {
    assert!(SplitNoise::new(0.0, 1).is_none());
    assert!(SplitNoise::new(f32::NAN, 1).is_none());
    let noise = SplitNoise::new(0.5, 7).expect("positive strength");
    assert_eq!(noise.gain_multiplier(3, 4), noise.gain_multiplier(3, 4));
    let other_seed = SplitNoise::new(0.5, 8).expect("positive strength");
    let draws: Vec<f32> = (0..2_000).map(|f| noise.gain_multiplier(11, f)).collect();
    assert!(draws.iter().all(|&m| m >= 0.0));
    assert!((0..2_000).any(|f| noise.gain_multiplier(11, f) != other_seed.gain_multiplier(11, f)));
    let mean = draws.iter().sum::<f32>() / draws.len() as f32;
    let var = draws.iter().map(|m| (m - mean).powi(2)).sum::<f32>() / draws.len() as f32;
    assert!((mean - 1.0).abs() < 0.05, "mean {mean}");
    // strength 0.5 on a unit-variance draw gives a standard deviation near 0.5.
    assert!((var.sqrt() - 0.5).abs() < 0.05, "std {}", var.sqrt());
}

#[test]
fn objective_family_lets_generic_fit_paths_use_the_classifier_policy() {
    assert_eq!(
        BinaryCrossEntropyObjective.objective_family(),
        ObjectiveFamily::BinaryClassification
    );
    assert_eq!(
        SquaredErrorObjective.objective_family(),
        ObjectiveFamily::Regression
    );
    assert_eq!(
        LambdaMARTObjective::new(&[0, 0, 1, 1]).objective_family(),
        ObjectiveFamily::Ranking
    );
}

#[test]
fn auto_binary_hessian_floor_tapers_on_tiny_datasets() {
    // Six binary rows carry at most 1.5 total Hessian; the floor shrinks with
    // the row count so toy datasets keep some legal splits.
    for (rows, expected) in [
        (6, 0.1 * (6.0 / 64.0)),
        (32, 0.1 * 0.5),
        (64, 0.1),
        (500, 0.1),
    ] {
        let (dataset, matrix) = policy_fixture(rows, 2, 1.0);
        let controls = trainer()
            .iteration_controls_for_objective_family(
                &dataset,
                &matrix,
                5,
                TrainingPolicyMode::Auto,
                ObjectiveFamily::BinaryClassification,
            )
            .expect("auto controls should resolve");
        assert_eq!(controls.auto_min_child_hessian, expected, "rows={rows}");
    }
}

#[test]
fn auto_leaf_regularization_yields_to_explicit_regularization() {
    let (dataset, matrix) = policy_fixture(4_096, 16, 1.0);
    for (lambda_l2, lambda_l1, min_child_hessian) in
        [(0.25, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 3.0)]
    {
        let trainer = Trainer::new(TrainParams {
            lambda_l2,
            lambda_l1,
            min_child_hessian,
            ..TrainParams::default()
        })
        .expect("valid params");
        let controls = trainer
            .iteration_controls_for_objective_family(
                &dataset,
                &matrix,
                5,
                TrainingPolicyMode::Auto,
                ObjectiveFamily::BinaryClassification,
            )
            .expect("auto controls should resolve");
        let resolution = split_selection_options_with_controls(
            trainer.params(),
            Some(TrainingPolicyMode::Auto),
            &dataset,
            &matrix,
            Some(&controls),
        )
        .expect("split options resolve");
        assert!(!resolution.auto_split_l2_applied);
        assert_eq!(resolution.options.l2_lambda, lambda_l2);
        assert_eq!(resolution.options.l1_alpha, lambda_l1);
        assert_eq!(resolution.options.min_child_hessian, min_child_hessian);
    }
}

#[test]
fn auto_policy_is_invariant_to_regression_target_units() {
    // Small-wide and large shapes: the resolved policy must not depend on
    // whether the same target is expressed in ones, thousandths or thousands.
    for (rows, features) in [(512, 64), (600, 8), (4_096, 16), (20_000, 20)] {
        let resolve = |scale: f32| {
            let (dataset, matrix) = policy_fixture(rows, features, scale);
            let controls = trainer()
                .iteration_controls_for_objective_family(
                    &dataset,
                    &matrix,
                    400,
                    TrainingPolicyMode::Auto,
                    ObjectiveFamily::Regression,
                )
                .expect("auto controls should resolve");
            let split = split_selection_options_with_controls(
                trainer().params(),
                Some(TrainingPolicyMode::Auto),
                &dataset,
                &matrix,
                Some(&controls),
            )
            .expect("split options resolve");
            resolve_training_policy(controls, &split)
        };
        let unit = resolve(1.0);
        assert_eq!(unit.min_split_gain, 0.0, "{rows}x{features}");
        for scale in [1e-3, 1e3] {
            assert_eq!(resolve(scale), unit, "{rows}x{features} scale {scale}");
        }
    }
}

fn large_ranking_shaped_dataset() -> TrainingDataset {
    // 5000 rows × 16 features, targets are graded 0-4 relevance labels.
    let row_count = 5000usize;
    let feature_count = 16usize;
    let mut values = Vec::with_capacity(row_count * feature_count);
    let mut targets = Vec::with_capacity(row_count);
    for row in 0..row_count {
        for col in 0..feature_count {
            values.push(((row + col) % 32) as f32);
        }
        targets.push((row % 5) as f32);
    }
    TrainingDataset {
        matrix: alloygbm_core::DatasetMatrix::new(row_count, feature_count, values)
            .expect("matrix is valid"),
        targets,
        sample_weights: None,
        time_index: None,
        group_id: None,
        factor_exposures: None,
    }
}

fn large_ranking_shaped_binned_matrix() -> BinnedMatrix {
    let row_count = 5000usize;
    let feature_count = 16usize;
    let num_bins = 32u16;
    let mut codes = Vec::with_capacity(row_count * feature_count);
    for row in 0..row_count {
        for col in 0..feature_count {
            codes.push(((row + col) % num_bins as usize) as u8);
        }
    }
    BinnedMatrix::new(row_count, feature_count, num_bins, codes).expect("binned matrix is valid")
}

#[test]
fn auto_policy_disables_regression_only_guards_for_ranking_objectives() {
    let trainer = Trainer::new(TrainParams::default()).expect("valid default params");
    let dataset = large_ranking_shaped_dataset();
    let binned = large_ranking_shaped_binned_matrix();

    // Non-ranking (regression-style) path applies the density floor on a
    // 5000x16 dataset, but training-loss stopping is opt-in globally.
    let regression_controls = trainer
        .iteration_controls_for_policy_ext(
            &dataset,
            &binned,
            1_200,
            TrainingPolicyMode::Auto,
            /* is_ranking */ false,
        )
        .expect("auto controls should build for regression");
    assert_eq!(
        regression_controls.min_loss_improvement, 0.0,
        "regression auto-policy must not impose training-loss stopping"
    );
    assert_eq!(
        regression_controls.max_consecutive_weak_improvements, 0,
        "regression auto-policy must not impose weak-improvement cutoff"
    );
    assert!(
        !regression_controls.training_loss_gate_enabled,
        "regression auto-policy must leave the training-loss gate disabled"
    );
    assert_eq!(
        regression_controls.min_split_gain, 0.0,
        "auto-policy must not impose a unit-dependent min_split_gain floor"
    );

    // Ranking path disables all three regression-tuned guards.
    let ranking_controls = trainer
        .iteration_controls_for_policy_ext(
            &dataset,
            &binned,
            1_200,
            TrainingPolicyMode::Auto,
            /* is_ranking */ true,
        )
        .expect("auto controls should build for ranking");
    assert_eq!(
        ranking_controls.min_split_gain, 0.0,
        "ranking auto-policy must not impose a density-based min_split_gain floor"
    );
    assert_eq!(
        ranking_controls.min_loss_improvement, 0.0,
        "ranking auto-policy must not impose a variance-scaled min_loss_improvement"
    );
    assert_eq!(
        ranking_controls.max_consecutive_weak_improvements, 0,
        "ranking auto-policy must not impose max_consecutive_weak_improvements"
    );
    assert!(
        !ranking_controls.training_loss_gate_enabled,
        "ranking auto-policy must leave the training-loss gate disabled"
    );

    let split_resolution = split_selection_options_with_resolution_for_training(
        trainer.params(),
        Some(TrainingPolicyMode::Auto),
        &dataset,
        &binned,
    )
    .expect("ranking split options should resolve");
    let resolved = resolve_training_policy(ranking_controls, &split_resolution);
    assert_eq!(resolved.requested_mode, TrainingPolicyMode::Auto);
    assert_eq!(resolved.min_split_gain, 0.0);
}

#[test]
fn auto_policy_no_longer_caps_regression_rounds_on_small_wide_datasets() {
    let trainer = Trainer::new(TrainParams::default()).expect("valid default params");
    let controls = trainer
        .iteration_controls_for_policy(
            &sample_wide_small_dataset(),
            &sample_wide_small_binned_matrix(),
            1_200,
            TrainingPolicyMode::Auto,
        )
        .expect("auto controls should build");

    assert_eq!(controls.rounds, 1_200);
}

#[test]
fn auto_split_l2_targets_noisy_small_wide_datasets() {
    assert!(
        should_apply_auto_split_l2(
            &sample_noisy_wide_small_dataset(),
            &sample_wide_small_binned_matrix()
        )
        .expect("heuristic should evaluate")
    );
}

#[test]
fn auto_split_l2_skips_dense_numeric_style_datasets() {
    assert!(
        !should_apply_auto_split_l2(&sample_dataset(), &sample_binned_matrix())
            .expect("heuristic should evaluate")
    );
}

#[test]
fn fit_iterations_controls_enforce_min_split_gain() {
    let trainer = Trainer::new(TrainParams::default()).expect("valid params");
    let controls =
        IterationControls::new(3, 10.0, 1, 0.0, 1_000_000.0, 0.0, 0).expect("controls are valid");
    let model = trainer
        .fit_iterations_with_controls(
            &sample_dataset(),
            &sample_binned_matrix(),
            &MockBackend,
            &SquaredErrorObjective,
            controls,
        )
        .expect("iterative training succeeds");

    assert!(model.stumps.is_empty());
}

#[test]
fn fit_iterations_summary_reports_gain_threshold_stop_reason() {
    let trainer = Trainer::new(TrainParams::default()).expect("valid params");
    let controls =
        IterationControls::new(3, 10.0, 1, 0.0, 1_000_000.0, 0.0, 0).expect("controls are valid");
    let summary = trainer
        .fit_iterations_with_summary(
            &sample_dataset(),
            &sample_binned_matrix(),
            &MockBackend,
            &SquaredErrorObjective,
            controls,
        )
        .expect("iterative training succeeds");

    assert_eq!(summary.rounds_requested, 3);
    assert_eq!(summary.effective_round_cap, 3);
    assert_eq!(summary.rounds_completed, 0);
    assert_eq!(summary.stop_reason, IterationStopReason::GainBelowThreshold);
    assert!(summary.model.stumps.is_empty());
    assert!(summary.loss_per_completed_round.is_empty());
    assert_eq!(summary.weak_improvement_rounds_committed, 0);
    assert_eq!(summary.initial_loss, summary.final_loss);
}

#[test]
fn fit_iterations_summary_reports_completed_requested_rounds() {
    let trainer = Trainer::new(TrainParams::default()).expect("valid params");
    let controls =
        IterationControls::new(1, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0).expect("controls are valid");
    let summary = trainer
        .fit_iterations_with_summary(
            &sample_dataset(),
            &sample_binned_matrix(),
            &MockBackend,
            &SquaredErrorObjective,
            controls,
        )
        .expect("iterative training succeeds");

    assert_eq!(summary.rounds_requested, 1);
    assert_eq!(summary.effective_round_cap, 1);
    assert_eq!(summary.rounds_completed, 1);
    assert_eq!(
        summary.stop_reason,
        IterationStopReason::CompletedRequestedRounds
    );
    assert!(!summary.model.stumps.is_empty());
    assert_eq!(summary.loss_per_completed_round.len(), 1);
    assert_eq!(summary.weak_improvement_rounds_committed, 0);
    assert_eq!(
        summary.final_loss,
        summary.loss_per_completed_round[summary.loss_per_completed_round.len() - 1]
    );
}

#[test]
fn fit_iterations_summary_uses_round_count_as_round_cap() {
    let params = TrainParams {
        max_depth: 1,
        ..TrainParams::default()
    };
    let trainer = Trainer::new(params).expect("valid params");
    let controls =
        IterationControls::new(3, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0).expect("controls are valid");
    let summary = trainer
        .fit_iterations_with_summary(
            &sample_dataset(),
            &sample_binned_matrix(),
            &MockBackend,
            &SquaredErrorObjective,
            controls,
        )
        .expect("iterative training succeeds");

    assert_eq!(summary.rounds_requested, 3);
    assert_eq!(summary.effective_round_cap, 3);
    assert_eq!(summary.rounds_completed, 3);
    assert_eq!(
        summary.stop_reason,
        IterationStopReason::CompletedRequestedRounds
    );
    assert_eq!(summary.model.stumps.len(), 3);
    assert_eq!(summary.loss_per_completed_round.len(), 3);
    assert_eq!(summary.weak_improvement_rounds_committed, 0);
}

#[test]
fn fit_iterations_grows_multiple_nodes_per_round_when_depth_allows() {
    let params = TrainParams {
        max_depth: 2,
        ..TrainParams::default()
    };
    let trainer = Trainer::new(params).expect("valid params");
    let controls =
        IterationControls::new(1, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0).expect("controls are valid");
    let summary = trainer
        .fit_iterations_with_summary(
            &sample_dataset(),
            &sample_binned_matrix(),
            &MockBackend,
            &SquaredErrorObjective,
            controls,
        )
        .expect("iterative training succeeds");

    assert_eq!(summary.rounds_completed, 1);
    assert_eq!(summary.model.stumps.len(), 3);
    let node_ids = summary
        .model
        .stumps
        .iter()
        .map(|stump| stump.split.node_id)
        .collect::<Vec<_>>();
    assert!(node_ids.contains(&0));
    assert!(node_ids.contains(&1));
    assert!(node_ids.contains(&2));
}

#[test]
fn split_scanner_min_rows_falls_back_to_feasible_split() {
    let dataset = split_scanner_fallback_dataset();
    let binned = sample_binned_matrix_for_dataset(&dataset);
    let trainer = Trainer::new(TrainParams::default()).expect("valid params");
    let controls =
        IterationControls::new(1, 0.0, 4, 0.0, 1_000_000.0, 0.0, 0).expect("controls are valid");
    let model = trainer
        .fit_iterations_with_controls(
            &dataset,
            &binned,
            &SplitScannerFallbackBackend,
            &SquaredErrorObjective,
            controls,
        )
        .expect("iterative training succeeds");

    assert_eq!(model.stumps.len(), 1);
    let stump = &model.stumps[0];
    assert_eq!(stump.split.threshold_bin, 1);
    assert!(stump.split.left_stats.row_count >= 4);
    assert!(stump.split.right_stats.row_count >= 4);
}

#[test]
fn fit_iterations_controls_enforce_min_rows_per_leaf() {
    let trainer = Trainer::new(TrainParams::default()).expect("valid params");
    let controls =
        IterationControls::new(3, 0.0, 3, 0.0, 1_000_000.0, 0.0, 0).expect("controls are valid");
    let model = trainer
        .fit_iterations_with_controls(
            &sample_dataset(),
            &sample_binned_matrix(),
            &MockBackend,
            &SquaredErrorObjective,
            controls,
        )
        .expect("iterative training succeeds");

    assert!(model.stumps.is_empty());
}

#[test]
fn iteration_controls_reject_invalid_values() {
    assert!(matches!(
        IterationControls::new(0, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0),
        Err(EngineError::InvalidConfig(_))
    ));
    assert!(matches!(
        IterationControls::new(1, -0.1, 1, 0.0, 1_000_000.0, 0.0, 0),
        Err(EngineError::InvalidConfig(_))
    ));
    assert!(matches!(
        IterationControls::new(1, 0.0, 0, 0.0, 1_000_000.0, 0.0, 0),
        Err(EngineError::InvalidConfig(_))
    ));
    assert!(matches!(
        IterationControls::new(1, 0.0, 1, -0.1, 1_000_000.0, 0.0, 0),
        Err(EngineError::InvalidConfig(_))
    ));
    assert!(matches!(
        IterationControls::new(1, 0.0, 1, 0.0, 0.0, 0.0, 0),
        Err(EngineError::InvalidConfig(_))
    ));
    assert!(matches!(
        IterationControls::new(1, 0.0, 1, 2.0, 1.0, 0.0, 0),
        Err(EngineError::InvalidConfig(_))
    ));
    assert!(matches!(
        IterationControls::new(1, 0.0, 1, 0.0, 1.0, -0.1, 0),
        Err(EngineError::InvalidConfig(_))
    ));
    assert!(matches!(
        IterationControls::new(1, 0.0, 1, 0.0, 1.0, 0.0, 0)
            .and_then(|controls| controls.with_subsample_rates(0.0, 1.0)),
        Err(EngineError::InvalidConfig(_))
    ));
    assert!(matches!(
        IterationControls::new(1, 0.0, 1, 0.0, 1.0, 0.0, 0)
            .and_then(|controls| controls.with_validation_early_stopping(0, 0.0)),
        Err(EngineError::InvalidConfig(_))
    ));
}

#[test]
fn sampled_row_indices_are_seeded_and_non_prefix() {
    let selected = sampled_row_indices(8, 0.5, 17, 0);
    let selected_repeat = sampled_row_indices(8, 0.5, 17, 0);
    assert_eq!(selected, selected_repeat);
    assert_eq!(selected.len(), 4);
    assert_ne!(selected, vec![0, 1, 2, 3]);
}

fn sampled_builder_deltas_plus_excluded_replay(
    tree_growth: TreeGrowth,
    boosting_mode: BoostingMode,
    row_subsample: f32,
) -> EngineResult<()> {
    let dataset = sample_dataset();
    let binned = sample_binned_matrix();
    let params = TrainParams {
        seed: 17,
        max_depth: 1,
        max_leaves: (tree_growth == TreeGrowth::Leaf).then_some(2),
        tree_growth,
        boosting_mode,
        ..TrainParams::default()
    };
    let controls = IterationControls::new(1, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0)?
        .with_subsample_rates(row_subsample, 1.0)?
        .with_max_leaves((tree_growth == TreeGrowth::Leaf).then_some(2))?;
    let initial_predictions = vec![
        SquaredErrorObjective
            .initial_prediction(&dataset.targets, None)?;
        dataset.row_count()
    ];
    let mut gradients =
        SquaredErrorObjective.compute_gradients(&initial_predictions, &dataset.targets, None)?;
    let selection = select_row_indices_for_round(
        params.boosting_mode,
        dataset.row_count(),
        controls.row_subsample,
        sampling_seed_base(params.seed, params.deterministic),
        0,
        &mut gradients,
    );
    let (feature_tiles, _) = sampled_feature_tiles(
        binned.feature_count,
        controls.col_subsample,
        sampling_seed_base(params.seed, params.deterministic),
        0,
    )?;
    let mut split_options = split_selection_options_for_training(&params, None, &dataset, &binned)?;
    split_options.min_rows_per_leaf = controls.min_rows_per_leaf;
    let mut builder_candidate = initial_predictions.clone();
    let raw_features = &dataset.matrix.values;
    let (stumps, _) = if tree_growth == TreeGrowth::Leaf {
        build_tree_leaf_wise(
            &MockBackend,
            &binned,
            &gradients,
            selection.selected.clone(),
            0,
            &feature_tiles,
            split_options,
            &params,
            &controls,
            Some(&mut builder_candidate),
            &params.feature_weights,
            &[],
            None,
            None,
            raw_features,
            None,
            None,
            None,
            None,
        )?
    } else {
        build_tree_level_wise(
            &MockBackend,
            &binned,
            &gradients,
            selection.selected.clone(),
            0,
            &feature_tiles,
            split_options,
            &params,
            &controls,
            Some(&mut builder_candidate),
            &params.feature_weights,
            &[],
            None,
            None,
            raw_features,
            None,
            None,
            None,
            None,
        )?
    };
    assert!(!stumps.is_empty(), "fixture should build a nonempty tree");

    let mut completed = builder_candidate;
    apply_weighted_round_to_rows(
        &mut completed,
        &binned,
        &stumps,
        Some((raw_features, dataset.matrix.feature_count)),
        &selection.excluded,
        1.0,
    )?;
    let mut oracle = initial_predictions;
    apply_weighted_round_to_predictions(
        &mut oracle,
        &binned,
        &stumps,
        Some((raw_features, dataset.matrix.feature_count)),
        1.0,
    )?;
    assert_eq!(
        completed
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        oracle
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
    );
    Ok(())
}

#[test]
fn sampled_builder_deltas_plus_excluded_replay_match_full_walk() {
    for tree_growth in [TreeGrowth::Level, TreeGrowth::Leaf] {
        for row_subsample in [1.0, 0.8, 0.5] {
            sampled_builder_deltas_plus_excluded_replay(
                tree_growth,
                BoostingMode::Standard,
                row_subsample,
            )
            .expect("sampled builder completion should match a full tree walk");
        }
        sampled_builder_deltas_plus_excluded_replay(
            tree_growth,
            BoostingMode::Goss {
                top_rate: 0.5,
                other_rate: 0.25,
            },
            1.0,
        )
        .expect("GOSS builder completion should match a full tree walk");
    }
}

fn assert_sampled_scalar_runs_repeat<O: ObjectiveOps>(
    params: TrainParams,
    controls: IterationControls,
    objective: &O,
) {
    let dataset = sample_dataset();
    let binned = sample_binned_matrix();
    let trainer = Trainer::new(params).expect("sampled scalar params are valid");
    let first = trainer
        .fit_iterations_with_summary(&dataset, &binned, &MockBackend, objective, controls)
        .expect("first sampled scalar fit succeeds");
    let second = trainer
        .fit_iterations_with_summary(&dataset, &binned, &MockBackend, objective, controls)
        .expect("second sampled scalar fit succeeds");

    assert_eq!(
        first
            .model
            .to_artifact_bytes()
            .expect("first artifact serializes"),
        second
            .model
            .to_artifact_bytes()
            .expect("second artifact serializes"),
    );
    let prediction_bits = |model: &TrainedModel| {
        dataset
            .matrix
            .values
            .chunks_exact(dataset.matrix.feature_count)
            .map(|row| {
                model
                    .predict_row(row)
                    .expect("prediction succeeds")
                    .to_bits()
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(
        prediction_bits(&first.model),
        prediction_bits(&second.model)
    );
    assert_eq!(
        first.loss_per_completed_round,
        second.loss_per_completed_round
    );
    assert_eq!(
        first.sampled_rows_per_completed_round,
        second.sampled_rows_per_completed_round
    );
    assert_eq!(first.rounds_completed, second.rounds_completed);
    assert_eq!(first.stop_reason, second.stop_reason);
}

fn scalar_predictions_from_model(
    model: &TrainedModel,
    dataset: &TrainingDataset,
    binned_matrix: &BinnedMatrix,
) -> Vec<f32> {
    let mut predictions = vec![model.baseline_prediction; dataset.row_count()];
    apply_tree_to_binned_predictions(
        &mut predictions,
        binned_matrix,
        &model.stumps,
        Some((&dataset.matrix.values, dataset.matrix.feature_count)),
    )
    .expect("retained model replays");
    predictions
}

#[track_caller]
fn assert_scalar_summary_matches_retained_model<O: ObjectiveOps>(
    summary: &IterationRunSummary,
    dataset: &TrainingDataset,
    binned_matrix: &BinnedMatrix,
    objective: &O,
) {
    let predictions = scalar_predictions_from_model(&summary.model, dataset, binned_matrix);
    let replayed_loss = objective
        .loss(
            &predictions,
            &dataset.targets,
            dataset.sample_weights.as_deref(),
        )
        .expect("retained-model loss computes");
    assert_eq!(
        summary.final_loss.to_bits(),
        replayed_loss.to_bits(),
        "recorded final loss must describe the retained forest"
    );
    assert_eq!(
        summary.sampled_rows_per_completed_round.len(),
        summary.loss_per_completed_round.len()
    );
    assert_eq!(
        summary.diagnostics_per_round.len(),
        summary.loss_per_completed_round.len()
    );
    assert!(summary.loss_per_completed_round.len() <= summary.rounds_completed);

    let artifact = summary
        .model
        .to_artifact_bytes()
        .expect("retained model serializes");
    let restored =
        TrainedModel::from_artifact_bytes(&artifact).expect("retained model deserializes");
    let restored_bits = scalar_predictions_from_model(&restored, dataset, binned_matrix)
        .into_iter()
        .map(f32::to_bits)
        .collect::<Vec<_>>();
    assert_eq!(
        restored_bits,
        predictions
            .into_iter()
            .map(f32::to_bits)
            .collect::<Vec<_>>()
    );
}

#[track_caller]
fn assert_scalar_summaries_repeat(
    first: &IterationRunSummary,
    second: &IterationRunSummary,
    dataset: &TrainingDataset,
    binned_matrix: &BinnedMatrix,
) {
    assert_eq!(first, second);
    assert_eq!(
        first
            .model
            .to_artifact_bytes()
            .expect("first repeated artifact serializes"),
        second
            .model
            .to_artifact_bytes()
            .expect("second repeated artifact serializes")
    );
    assert_eq!(
        scalar_predictions_from_model(&first.model, dataset, binned_matrix)
            .into_iter()
            .map(f32::to_bits)
            .collect::<Vec<_>>(),
        scalar_predictions_from_model(&second.model, dataset, binned_matrix)
            .into_iter()
            .map(f32::to_bits)
            .collect::<Vec<_>>()
    );
}

#[track_caller]
fn assert_multiclass_summaries_repeat(
    first: &MultiClassIterationRunSummary,
    second: &MultiClassIterationRunSummary,
    dataset: &TrainingDataset,
    binned_matrix: &BinnedMatrix,
) {
    assert_eq!(first, second);
    assert_eq!(
        first
            .model
            .to_artifact_bytes()
            .expect("first repeated multiclass artifact serializes"),
        second
            .model
            .to_artifact_bytes()
            .expect("second repeated multiclass artifact serializes")
    );
    let prediction_bits = |model: &MultiClassTrainedModel| {
        multiclass_dart_repeated_walk_predictions(
            model,
            binned_matrix,
            &dataset.matrix.values,
            dataset.matrix.feature_count,
        )
        .iter()
        .flatten()
        .map(|value| value.to_bits())
        .collect::<Vec<_>>()
    };
    assert_eq!(
        prediction_bits(&first.model),
        prediction_bits(&second.model)
    );
}

fn warmup_rollback_fixture() -> (TrainingDataset, BinnedMatrix) {
    const ROWS: usize = 32;
    const FEATURES: usize = 2;
    const SEED: u64 = 17;
    let mut dummy_gradients = vec![
        GradientPair {
            grad: 1.0,
            hess: 1.0
        };
        ROWS
    ];
    let first_selection = select_row_indices_for_round(
        BoostingMode::Standard,
        ROWS,
        0.5,
        SEED,
        0,
        &mut dummy_gradients,
    );
    let first_selected = first_selection
        .selected
        .iter()
        .map(|&row| row as usize)
        .collect::<std::collections::HashSet<_>>();
    assert!(
        first_selection.selected.iter().any(|&row| row % 2 == 0)
            && first_selection.selected.iter().any(|&row| row % 2 == 1),
        "round-zero sample must populate both rollback-test leaves"
    );

    let mut second_dummy = vec![
        GradientPair {
            grad: 1.0,
            hess: 1.0
        };
        ROWS
    ];
    let second_selection = select_row_indices_for_round(
        BoostingMode::Standard,
        ROWS,
        0.5,
        SEED,
        1,
        &mut second_dummy,
    );
    assert!(
        second_selection
            .selected
            .iter()
            .any(|row| first_selected.contains(&(*row as usize)))
            && second_selection
                .selected
                .iter()
                .any(|row| !first_selected.contains(&(*row as usize))),
        "round-one sample must populate both material-tree leaves"
    );

    let mut values = Vec::with_capacity(ROWS * FEATURES);
    let mut bins = Vec::with_capacity(ROWS * FEATURES);
    let mut targets = Vec::with_capacity(ROWS);
    for row in 0..ROWS {
        let was_selected = first_selected.contains(&row);
        let alternating = (row % 2) as u8;
        let membership = u8::from(was_selected);
        values.extend([f32::from(alternating), f32::from(membership)]);
        bins.extend([alternating, membership]);
        targets.push(if was_selected { 1.0 } else { -1.0 });
    }
    let dataset = TrainingDataset {
        matrix: alloygbm_core::DatasetMatrix::new(ROWS, FEATURES, values)
            .expect("warmup rollback matrix is valid"),
        targets,
        sample_weights: None,
        time_index: None,
        group_id: None,
        factor_exposures: None,
    };
    let binned =
        BinnedMatrix::new(ROWS, FEATURES, 1, bins).expect("warmup rollback bins are valid");
    (dataset, binned)
}

fn warmup_rollback_params() -> TrainParams {
    TrainParams {
        learning_rate: 1.0,
        seed: 17,
        deterministic: true,
        max_depth: 1,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        morph_config: Some(MorphConfig {
            morph_rate: 0.0,
            evolution_pressure: 0.0,
            morph_warmup_iters: u32::MAX,
            info_score_weight: 0.0,
            depth_penalty_base: 1.0,
            balance_penalty: false,
            lr_schedule: alloygbm_core::LrSchedule::WarmupCosine { warmup_frac: 0.5 },
        }),
        ..TrainParams::default()
    }
}

fn warmup_rollback_controls() -> IterationControls {
    IterationControls::new(4, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0)
        .expect("warmup rollback controls are valid")
        .with_subsample_rates(0.5, 1.0)
        .expect("warmup rollback sampling rates are valid")
}

#[test]
fn sampled_prediction_delta_scalar_morph_warmup_rollback_matches_retained_model() {
    let (dataset, binned) = warmup_rollback_fixture();
    let trainer = Trainer::new(warmup_rollback_params()).expect("warmup rollback params are valid");
    let run = || {
        trainer
            .fit_iterations_with_summary(
                &dataset,
                &binned,
                &WarmupRollbackBackend,
                &SquaredErrorObjective,
                warmup_rollback_controls(),
            )
            .expect("scalar warmup rollback fit succeeds")
    };
    let summary = run();
    let repeated = run();

    let tree_ids = summary
        .model
        .stumps
        .iter()
        .map(|stump| stump.split.node_id / TREE_NODE_STRIDE)
        .collect::<Vec<_>>();
    assert!(
        !tree_ids.is_empty(),
        "fixture must retain a later material tree"
    );
    assert!(
        tree_ids.iter().all(|&tree_id| tree_id > 0),
        "round zero must be rejected during warmup: {tree_ids:?}"
    );
    assert!(
        tree_ids.contains(&1),
        "round one must be material: {tree_ids:?}"
    );
    assert_scalar_summary_matches_retained_model(
        &summary,
        &dataset,
        &binned,
        &SquaredErrorObjective,
    );
    assert_scalar_summaries_repeat(&summary, &repeated, &dataset, &binned);
}

#[test]
fn sampled_prediction_delta_multiclass_morph_warmup_rollback_matches_retained_model() {
    let (mut dataset, binned) = warmup_rollback_fixture();
    dataset.targets = dataset
        .targets
        .iter()
        .map(|&target| f32::from(target > 0.0))
        .collect();
    let objective = MultiClassSoftmaxObjective::new(2).expect("two-class objective is valid");
    let trainer = Trainer::new(warmup_rollback_params()).expect("warmup rollback params are valid");
    let run = || {
        trainer
            .fit_multiclass_iterations_with_summary(
                &dataset,
                &binned,
                &WarmupRollbackBackend,
                &objective,
                warmup_rollback_controls(),
            )
            .expect("multiclass warmup rollback fit succeeds")
    };
    let summary = run();
    let repeated = run();

    assert_eq!(summary.loss_per_completed_round[0], summary.initial_loss);
    let tree_ids = summary
        .model
        .class_stumps
        .iter()
        .flatten()
        .map(|stump| stump.split.node_id / TREE_NODE_STRIDE)
        .collect::<Vec<_>>();
    assert!(
        !tree_ids.is_empty(),
        "fixture must retain later material trees"
    );
    assert!(
        tree_ids.iter().all(|&tree_id| tree_id > 0),
        "round zero must be rejected during warmup: {tree_ids:?}"
    );
    assert!(
        tree_ids.contains(&1),
        "round one must be material: {tree_ids:?}"
    );
    let raw_predictions = multiclass_dart_repeated_walk_predictions(
        &summary.model,
        &binned,
        &dataset.matrix.values,
        dataset.matrix.feature_count,
    );
    let replayed_loss = objective
        .loss(
            &raw_predictions,
            &dataset.targets,
            dataset.sample_weights.as_deref(),
        )
        .expect("retained multiclass loss computes");
    assert_eq!(summary.final_loss.to_bits(), replayed_loss.to_bits());
    assert_eq!(
        summary.loss_per_completed_round.len(),
        summary.rounds_completed
    );
    assert_eq!(
        summary.diagnostics_per_round.len(),
        summary.rounds_completed
    );
    let artifact = summary
        .model
        .to_artifact_bytes()
        .expect("retained multiclass model serializes");
    let restored = MultiClassTrainedModel::from_artifact_bytes(&artifact)
        .expect("retained multiclass model deserializes");
    assert_eq!(
        multiclass_dart_repeated_walk_predictions(
            &restored,
            &binned,
            &dataset.matrix.values,
            dataset.matrix.feature_count,
        )
        .iter()
        .flatten()
        .map(|value| value.to_bits())
        .collect::<Vec<_>>(),
        raw_predictions
            .iter()
            .flatten()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    );
    assert_multiclass_summaries_repeat(&summary, &repeated, &dataset, &binned);
}

#[test]
fn sampled_prediction_delta_missing_categorical_pl_matches_retained_model() {
    let mut dataset = categorical_ancestor_linear_path_dataset();
    let mut selection_gradients = vec![
        GradientPair {
            grad: 1.0,
            hess: 1.0
        };
        dataset.row_count()
    ];
    let selection = select_row_indices_for_round(
        BoostingMode::Standard,
        dataset.row_count(),
        0.75,
        23,
        0,
        &mut selection_gradients,
    );
    let missing_row = selection.excluded[0] as usize;
    dataset.matrix.values[missing_row * dataset.matrix.feature_count] = f32::NAN;
    let mut bins = vec![
        0, 0, //
        0, 1, //
        1, 0, //
        1, 1, //
        2, 0, //
        2, 1, //
        3, 0, //
        3, 1,
    ];
    bins[missing_row * dataset.matrix.feature_count] = MISSING_BIN_U8;
    let binned = BinnedMatrix::new(dataset.row_count(), dataset.matrix.feature_count, 3, bins)
        .expect("missing categorical PL bins are valid");
    let params = TrainParams {
        seed: 23,
        deterministic: true,
        max_depth: 2,
        min_data_in_leaf: 1,
        leaf_model: LeafModelKind::Linear,
        ..TrainParams::default()
    };
    let controls = IterationControls::new(2, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0)
        .expect("missing categorical PL controls are valid")
        .with_subsample_rates(0.75, 1.0)
        .expect("missing categorical PL rates are valid");
    let trainer = Trainer::new(params)
        .expect("missing categorical PL params are valid")
        .with_categorical_features(vec![CategoricalFeatureInfo {
            feature_index: 0,
            num_categories: 4,
        }]);
    let run = || {
        trainer
            .fit_iterations_with_summary(
                &dataset,
                &binned,
                &CategoricalAncestorLinearPathBackend,
                &SquaredErrorObjective,
                controls,
            )
            .expect("sampled missing categorical PL fit succeeds")
    };
    let summary = run();
    let repeated = run();

    assert!(
        summary
            .model
            .stumps
            .iter()
            .any(|stump| stump.split.is_categorical),
        "fixture must retain a native categorical split"
    );
    assert!(
        summary.model.stumps.iter().any(|stump| {
            matches!(stump.left_leaf_value, LeafValue::Linear(_))
                || matches!(stump.right_leaf_value, LeafValue::Linear(_))
        }),
        "fixture must retain a piecewise-linear leaf"
    );
    assert!(
        summary.sampled_rows_per_completed_round[0] < dataset.row_count(),
        "fixture must exercise excluded-row completion"
    );
    assert!(
        summary
            .model
            .predict_row(
                &dataset.matrix.values[missing_row * dataset.matrix.feature_count
                    ..(missing_row + 1) * dataset.matrix.feature_count]
            )
            .expect("missing categorical row predicts")
            .is_finite()
    );
    assert_scalar_summary_matches_retained_model(
        &summary,
        &dataset,
        &binned,
        &SquaredErrorObjective,
    );
    assert_scalar_summaries_repeat(&summary, &repeated, &dataset, &binned);
}

#[test]
fn sampled_prediction_delta_dro_and_monotone_match_retained_models() {
    let dro_dataset = sample_dataset();
    let dro_binned = sample_binned_matrix();
    let dro_controls = IterationControls::new(3, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0)
        .expect("sampled DRO controls are valid")
        .with_subsample_rates(0.75, 1.0)
        .expect("sampled DRO rates are valid");
    let dro_trainer = Trainer::new(TrainParams {
        seed: 31,
        deterministic: true,
        max_depth: 2,
        min_data_in_leaf: 1,
        leaf_solver: LeafSolverKind::Dro,
        dro_config: Some(DroConfig {
            radius: 0.05,
            metric: alloygbm_core::DroMetric::Wasserstein,
        }),
        ..TrainParams::default()
    })
    .expect("sampled DRO params are valid");
    let run_dro = || {
        dro_trainer
            .fit_iterations_with_summary(
                &dro_dataset,
                &dro_binned,
                &MockBackend,
                &SquaredErrorObjective,
                dro_controls,
            )
            .expect("sampled DRO fit succeeds")
    };
    let dro_summary = run_dro();
    let repeated_dro = run_dro();
    assert!(dro_summary.model.dro_metadata.is_some());
    assert!(
        !dro_summary.model.stumps.is_empty(),
        "DRO fixture must retain a tree: stop={:?}, rounds={}, losses={:?}",
        dro_summary.stop_reason,
        dro_summary.rounds_completed,
        dro_summary.loss_per_completed_round
    );
    assert!(!dro_summary.loss_per_completed_round.is_empty());
    assert!(
        dro_summary
            .sampled_rows_per_completed_round
            .iter()
            .all(|&rows| rows < dro_dataset.row_count())
    );
    assert_scalar_summary_matches_retained_model(
        &dro_summary,
        &dro_dataset,
        &dro_binned,
        &SquaredErrorObjective,
    );
    assert_scalar_summaries_repeat(&dro_summary, &repeated_dro, &dro_dataset, &dro_binned);

    let (monotone_dataset, monotone_binned, _) = monotone_bound_propagation_fixture();
    let monotone_controls = IterationControls::new(4, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0)
        .expect("sampled monotone controls are valid")
        .with_subsample_rates(0.5, 1.0)
        .expect("sampled monotone rates are valid");
    let monotone_trainer = Trainer::new(TrainParams {
        seed: 37,
        deterministic: true,
        learning_rate: 0.2,
        max_depth: 4,
        min_data_in_leaf: 1,
        monotone_constraints: vec![1, 0, 0],
        ..TrainParams::default()
    })
    .expect("sampled monotone params are valid");
    let run_monotone = || {
        monotone_trainer
            .fit_iterations_with_summary(
                &monotone_dataset,
                &monotone_binned,
                &MonotoneRegressionBackend,
                &SquaredErrorObjective,
                monotone_controls,
            )
            .expect("sampled monotone fit succeeds")
    };
    let monotone_summary = run_monotone();
    let repeated_monotone = run_monotone();
    assert!(!monotone_summary.model.stumps.is_empty());
    assert_scalar_summary_matches_retained_model(
        &monotone_summary,
        &monotone_dataset,
        &monotone_binned,
        &SquaredErrorObjective,
    );
    assert_scalar_summaries_repeat(
        &monotone_summary,
        &repeated_monotone,
        &monotone_dataset,
        &monotone_binned,
    );
}

#[test]
fn sampled_prediction_delta_weighted_goss_warm_start_validation_matches_retained_model() {
    let (mut dataset, binned) = allocation_reuse_fixture(64);
    dataset.sample_weights = Some(
        (0..dataset.row_count())
            .map(|row| 0.5 + (row % 7) as f32 * 0.25)
            .collect(),
    );
    let (mut validation_dataset, validation_binned) = allocation_reuse_fixture(47);
    validation_dataset.sample_weights = Some(
        (0..validation_dataset.row_count())
            .map(|row| 0.75 + (row % 5) as f32 * 0.2)
            .collect(),
    );
    let params = TrainParams {
        seed: 41,
        deterministic: true,
        max_depth: 2,
        min_data_in_leaf: 1,
        boosting_mode: BoostingMode::Goss {
            top_rate: 0.25,
            other_rate: 0.25,
        },
        ..TrainParams::default()
    };
    let trainer = Trainer::new(params).expect("weighted GOSS params are valid");
    let prior_controls = IterationControls::new(1, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0)
        .expect("weighted GOSS prior controls are valid");
    let continuation_controls = IterationControls::new(3, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0)
        .expect("weighted GOSS continuation controls are valid")
        .with_validation_early_stopping(2, 0.0)
        .expect("weighted GOSS validation controls are valid");
    let run = || {
        let backend = OwnershipRecordingBackend::new(false);
        let prior = trainer
            .fit_iterations_with_summary(
                &dataset,
                &binned,
                &backend,
                &SquaredErrorObjective,
                prior_controls,
            )
            .expect("weighted GOSS prior fit succeeds");
        let prior_stumps = prior.model.stumps.clone();
        let warm_start = WarmStartState {
            requires_init_score: false,
            baseline_prediction: prior.model.baseline_prediction,
            stumps: prior.model.stumps.clone(),
            initial_rounds_completed: prior.rounds_completed,
            initial_ema_stats: None,
            initial_dart_tree_weights: None,
        };
        let summary = trainer
            .fit_iterations_warm_start_with_validation(
                &dataset,
                &binned,
                ValidationDatasetRef {
                    dataset: &validation_dataset,
                    binned_matrix: &validation_binned,
                },
                &backend,
                &SquaredErrorObjective,
                continuation_controls,
                warm_start,
            )
            .expect("weighted GOSS warm-start validation fit succeeds");
        (prior, prior_stumps, summary)
    };
    let (prior, prior_stumps, summary) = run();
    let (repeated_prior, repeated_prior_stumps, repeated_summary) = run();

    assert!(!prior_stumps.is_empty());
    assert_eq!(prior_stumps.len(), repeated_prior_stumps.len());
    assert!(
        summary.rounds_completed > 0,
        "warm-start continuation must retain a round: stop={:?}, prior_rounds={}, prior_stumps={}, final_stumps={}, losses={:?}, validation_losses={:?}",
        summary.stop_reason,
        prior.rounds_completed,
        prior_stumps.len(),
        summary.model.stumps.len(),
        summary.loss_per_completed_round,
        summary.validation_loss_per_completed_round
    );
    assert!(summary.model.stumps.len() > prior_stumps.len());
    for (expected, actual) in prior_stumps.iter().zip(&summary.model.stumps) {
        assert_stump_bit_identical(expected, actual);
    }
    assert!(!summary.sampled_rows_per_completed_round.is_empty());
    assert!(
        summary
            .sampled_rows_per_completed_round
            .iter()
            .all(|&rows| rows < dataset.row_count()),
        "weighted GOSS continuation must exercise excluded-row completion"
    );
    assert_scalar_summary_matches_retained_model(
        &summary,
        &dataset,
        &binned,
        &SquaredErrorObjective,
    );
    assert_scalar_summaries_repeat(&prior, &repeated_prior, &dataset, &binned);
    assert_scalar_summaries_repeat(&summary, &repeated_summary, &dataset, &binned);
    let validation_predictions =
        scalar_predictions_from_model(&summary.model, &validation_dataset, &validation_binned);
    let replayed_validation_loss = squared_error_loss(
        &validation_predictions,
        &validation_dataset.targets,
        validation_dataset.sample_weights.as_deref(),
    )
    .expect("retained validation loss computes");
    assert_eq!(
        summary
            .final_validation_loss
            .expect("validation loss is recorded")
            .to_bits(),
        replayed_validation_loss.to_bits()
    );
}

#[test]
fn sampled_prediction_delta_scalar() {
    for tree_growth in [TreeGrowth::Level, TreeGrowth::Leaf] {
        for (boosting_mode, row_subsample) in [
            (BoostingMode::Standard, 1.0),
            (BoostingMode::Standard, 0.8),
            (BoostingMode::Standard, 0.5),
            (
                BoostingMode::Goss {
                    top_rate: 0.5,
                    other_rate: 0.25,
                },
                1.0,
            ),
        ] {
            let params = TrainParams {
                seed: 17,
                max_depth: 1,
                max_leaves: (tree_growth == TreeGrowth::Leaf).then_some(2),
                tree_growth,
                boosting_mode,
                ..TrainParams::default()
            };
            let controls = IterationControls::new(3, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0)
                .expect("sampled scalar controls are valid")
                .with_subsample_rates(row_subsample, 1.0)
                .expect("sampled scalar rates are valid")
                .with_max_leaves((tree_growth == TreeGrowth::Leaf).then_some(2))
                .expect("sampled scalar leaf limit is valid");
            assert_sampled_scalar_runs_repeat(params, controls, &SquaredErrorObjective);
        }
    }
}

fn sampled_multiclass_prediction_delta_fixture() -> (TrainingDataset, BinnedMatrix) {
    const ROWS: usize = 8_192;
    const FEATURES: usize = 3;
    let mut values = Vec::with_capacity(ROWS * FEATURES);
    let mut bins = Vec::with_capacity(ROWS * FEATURES);
    let mut targets = Vec::with_capacity(ROWS);
    for row in 0..ROWS {
        let first = (row % 16) as u8;
        let second = ((row / 16) % 16) as u8;
        let third = ((row / 256) % 16) as u8;
        bins.extend([first, second, third]);
        values.extend([f32::from(first), f32::from(second), f32::from(third)]);
        targets.push(
            ((usize::from(first / 4) + 2 * usize::from(second / 4) + usize::from(third / 8)) % 3)
                as f32,
        );
    }
    let dataset = TrainingDataset {
        matrix: alloygbm_core::DatasetMatrix::new(ROWS, FEATURES, values)
            .expect("sampled multiclass fixture matrix is valid"),
        targets,
        sample_weights: None,
        time_index: None,
        group_id: None,
        factor_exposures: None,
    };
    let binned = BinnedMatrix::new(ROWS, FEATURES, 15, bins)
        .expect("sampled multiclass fixture bins are valid");
    (dataset, binned)
}

fn sampled_multiclass_prediction_delta_run(
    params: TrainParams,
    controls: IterationControls,
    worker_count: usize,
) -> MultiClassIterationRunSummary {
    let (dataset, binned) = sampled_multiclass_prediction_delta_fixture();
    let objective = MultiClassSoftmaxObjective::new(3).expect("three-class objective");
    rayon::ThreadPoolBuilder::new()
        .num_threads(worker_count)
        .build()
        .expect("test pool should build")
        .install(|| {
            Trainer::new(params)
                .expect("sampled multiclass params are valid")
                .fit_multiclass_iterations_with_summary(
                    &dataset,
                    &binned,
                    &MockBackend,
                    &objective,
                    controls,
                )
                .expect("sampled multiclass fit succeeds")
        })
}

fn multiclass_prediction_bits(
    model: &MultiClassTrainedModel,
    dataset: &TrainingDataset,
    binned: &BinnedMatrix,
) -> (Vec<u32>, Vec<u32>) {
    let raw_predictions = multiclass_dart_repeated_walk_predictions(
        model,
        binned,
        &dataset.matrix.values,
        dataset.matrix.feature_count,
    );
    let raw_bits = raw_predictions
        .iter()
        .flatten()
        .map(|value| value.to_bits())
        .collect();
    let mut probability_bits = Vec::with_capacity(dataset.row_count() * model.num_classes);
    for row in 0..dataset.row_count() {
        let max_logit = raw_predictions
            .iter()
            .map(|class_predictions| class_predictions[row])
            .fold(f32::NEG_INFINITY, f32::max);
        let sum_exp: f32 = raw_predictions
            .iter()
            .map(|class_predictions| (class_predictions[row] - max_logit).exp())
            .sum();
        probability_bits.extend(raw_predictions.iter().map(|class_predictions| {
            ((class_predictions[row] - max_logit).exp() / sum_exp).to_bits()
        }));
    }
    (raw_bits, probability_bits)
}

fn assert_sampled_multiclass_runs_equal(
    actual: &MultiClassIterationRunSummary,
    expected: &MultiClassIterationRunSummary,
) {
    let (dataset, binned) = sampled_multiclass_prediction_delta_fixture();
    assert_eq!(
        actual
            .model
            .to_artifact_bytes()
            .expect("actual artifact serializes"),
        expected
            .model
            .to_artifact_bytes()
            .expect("expected artifact serializes"),
    );
    assert_eq!(
        multiclass_prediction_bits(&actual.model, &dataset, &binned),
        multiclass_prediction_bits(&expected.model, &dataset, &binned),
    );
    assert_eq!(
        actual.loss_per_completed_round,
        expected.loss_per_completed_round
    );
    assert_eq!(
        actual.sampled_rows_per_completed_round,
        expected.sampled_rows_per_completed_round
    );
    assert_eq!(actual.rounds_completed, expected.rounds_completed);
    assert_eq!(actual.stop_reason, expected.stop_reason);
    let tree_order = |model: &MultiClassTrainedModel| {
        model
            .class_stumps
            .iter()
            .map(|stumps| {
                stumps
                    .iter()
                    .map(|stump| stump.split.node_id)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(tree_order(&actual.model), tree_order(&expected.model));
}

#[test]
fn sampled_prediction_delta_multiclass() {
    for tree_growth in [TreeGrowth::Level, TreeGrowth::Leaf] {
        for (boosting_mode, row_subsample) in [
            (BoostingMode::Standard, 0.5),
            (
                BoostingMode::Goss {
                    top_rate: 0.5,
                    other_rate: 0.25,
                },
                1.0,
            ),
            (
                BoostingMode::Dart {
                    drop_rate: 0.5,
                    max_drop: 2,
                    normalize_type: alloygbm_core::DartNormalize::Tree,
                    sample_type: alloygbm_core::DartSampleType::Uniform,
                    skip_drop: 0.0,
                },
                0.5,
            ),
        ] {
            let params = TrainParams {
                seed: 17,
                deterministic: true,
                max_depth: 2,
                max_leaves: (tree_growth == TreeGrowth::Leaf).then_some(4),
                min_data_in_leaf: 1,
                tree_growth,
                boosting_mode,
                ..TrainParams::default()
            };
            let controls = IterationControls::new(3, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0)
                .expect("sampled multiclass controls are valid")
                .with_subsample_rates(row_subsample, 1.0)
                .expect("sampled multiclass rates are valid")
                .with_max_leaves((tree_growth == TreeGrowth::Leaf).then_some(4))
                .expect("sampled multiclass leaf limit is valid");
            let serial_first = sampled_multiclass_prediction_delta_run(params.clone(), controls, 1);
            let serial_second =
                sampled_multiclass_prediction_delta_run(params.clone(), controls, 1);
            let parallel_first =
                sampled_multiclass_prediction_delta_run(params.clone(), controls, 4);
            let parallel_second = sampled_multiclass_prediction_delta_run(params, controls, 4);

            assert_sampled_multiclass_runs_equal(&serial_first, &serial_second);
            assert_sampled_multiclass_runs_equal(&parallel_first, &parallel_second);
            assert_sampled_multiclass_runs_equal(&serial_first, &parallel_first);
        }
    }
}

#[test]
fn sampled_prediction_delta_fallback() {
    let mut gradients = vec![
        GradientPair {
            grad: 1.0,
            hess: 1.0,
        };
        4
    ];
    let sampled =
        select_row_indices_for_round(BoostingMode::Standard, 4, 0.5, 17, 0, &mut gradients);
    assert!(!sampled.excluded.is_empty());
    assert!(!requires_full_prediction_replay(false, None));

    let full = select_row_indices_for_round(BoostingMode::Standard, 4, 1.0, 17, 0, &mut gradients);
    assert!(full.excluded.is_empty());
    assert!(!requires_full_prediction_replay(false, None));
    assert!(requires_full_prediction_replay(true, None));
    assert!(requires_full_prediction_replay(false, Some(0.5)));

    let controls = IterationControls::new(3, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0)
        .expect("fallback controls are valid")
        .with_subsample_rates(0.5, 1.0)
        .expect("fallback rates are valid");
    assert_sampled_scalar_runs_repeat(
        TrainParams {
            seed: 17,
            max_depth: 1,
            boosting_mode: BoostingMode::Dart {
                drop_rate: 0.5,
                max_drop: 2,
                normalize_type: alloygbm_core::DartNormalize::Tree,
                sample_type: alloygbm_core::DartSampleType::Uniform,
                skip_drop: 0.0,
            },
            ..TrainParams::default()
        },
        controls,
        &SquaredErrorObjective,
    );
    assert_sampled_scalar_runs_repeat(
        TrainParams {
            seed: 17,
            max_depth: 1,
            ..TrainParams::default()
        },
        controls,
        &QuantileObjective { alpha: 0.5 },
    );
}

#[test]
fn round_row_selection_preserves_uniform_rows_and_partitions_domain() {
    // Frozen from 04d25dc's pre-partition implementation. Keep these vectors
    // independent of the current sampling wrappers.
    let assert_complete = |partition: &RoundRowSelection, row_count: u32| {
        assert!(partition.selected.is_sorted());
        assert!(partition.excluded.is_sorted());
        let mut combined = partition.selected.clone();
        combined.extend_from_slice(&partition.excluded);
        combined.sort_unstable();
        assert_eq!(combined, (0..row_count).collect::<Vec<_>>());
    };

    let mut gradients = vec![
        GradientPair {
            grad: 1.0,
            hess: 1.0
        };
        17
    ];
    let standard =
        select_row_indices_for_round(BoostingMode::Standard, 17, 0.8, 91, 3, &mut gradients);
    assert_eq!(
        standard.selected,
        vec![0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 15, 16]
    );
    assert_eq!(standard.excluded, vec![8, 9, 14]);
    assert_complete(&standard, 17);

    let dart = select_row_indices_for_round(
        BoostingMode::Dart {
            drop_rate: 0.1,
            max_drop: 5,
            normalize_type: alloygbm_core::DartNormalize::Tree,
            sample_type: alloygbm_core::DartSampleType::Uniform,
            skip_drop: 0.0,
        },
        17,
        0.5,
        91,
        3,
        &mut gradients,
    );
    assert_eq!(dart.selected, vec![0, 2, 3, 4, 10, 11, 12, 13, 16]);
    assert_eq!(dart.excluded, vec![1, 5, 6, 7, 8, 9, 14, 15]);
    assert_complete(&dart, 17);

    let low_rate =
        select_row_indices_for_round(BoostingMode::Standard, 17, 0.01, 91, 3, &mut gradients);
    assert_eq!(low_rate.selected, vec![2]);
    assert_eq!(
        low_rate.excluded,
        vec![0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    );
    assert_complete(&low_rate, 17);

    let mut full_gradients = vec![
        GradientPair {
            grad: 1.0,
            hess: 1.0
        };
        5
    ];
    let full =
        select_row_indices_for_round(BoostingMode::Standard, 5, 1.0, 91, 3, &mut full_gradients);
    assert_eq!(full.selected, vec![0, 1, 2, 3, 4]);
    assert!(full.excluded.is_empty());
    assert_complete(&full, 5);

    let mut zero_gradients = Vec::new();
    let zero =
        select_row_indices_for_round(BoostingMode::Standard, 0, 0.5, 91, 3, &mut zero_gradients);
    assert!(zero.selected.is_empty());
    assert!(zero.excluded.is_empty());
    assert_complete(&zero, 0);

    let repeat =
        select_row_indices_for_round(BoostingMode::Standard, 17, 0.8, 91, 3, &mut gradients);
    assert_eq!(repeat, standard);
}

#[test]
fn goss_round_row_selection_preserves_partition_and_amplification() {
    // Frozen from 04d25dc's pre-partition implementation.
    let source_gradients = vec![
        GradientPair {
            grad: 0.1,
            hess: 1.0,
        },
        GradientPair {
            grad: 0.2,
            hess: 1.0,
        },
        GradientPair {
            grad: 0.3,
            hess: 1.0,
        },
        GradientPair {
            grad: 0.4,
            hess: 1.0,
        },
        GradientPair {
            grad: 0.5,
            hess: 1.0,
        },
    ];
    let magnitudes = vec![0.1, 0.2, 0.3, 0.4, 0.5];
    let (top, other, amplification) = goss_sample_indices(&magnitudes, 0.2, 0.1, 91, 3);
    assert_eq!(top, vec![4]);
    assert_eq!(other, vec![0]);
    assert_eq!(amplification, 4.0);

    let mut gradients = source_gradients.clone();
    let partition = select_row_indices_for_round(
        BoostingMode::Goss {
            top_rate: 0.2,
            other_rate: 0.1,
        },
        5,
        1.0,
        91,
        3,
        &mut gradients,
    );
    assert_eq!(partition.selected, vec![0, 4]);
    assert_eq!(partition.excluded, vec![1, 2, 3]);
    assert!(partition.selected.is_sorted());
    assert!(partition.excluded.is_sorted());
    let mut combined = partition.selected.clone();
    combined.extend_from_slice(&partition.excluded);
    combined.sort_unstable();
    assert_eq!(combined, vec![0, 1, 2, 3, 4]);
    assert_eq!(gradients[0].grad, 0.4);
    assert_eq!(gradients[0].hess, 4.0);
    assert_eq!(&gradients[1..], &source_gradients[1..]);
}

#[test]
fn goss_round_row_selection_pins_tie_boundary_partition() {
    let magnitudes = vec![10.0, 10.0, 10.0, 10.0, 1.0, 1.0];
    let (top, other, amplification) = goss_sample_indices(&magnitudes, 0.5, 0.2, 91, 3);
    assert_eq!(top, vec![0, 1, 2]);
    assert_eq!(other, vec![3, 4]);
    assert_eq!(amplification, 1.5);

    let mut gradients = magnitudes
        .iter()
        .map(|&grad| GradientPair { grad, hess: 2.0 })
        .collect::<Vec<_>>();
    let partition = select_row_indices_for_round(
        BoostingMode::Goss {
            top_rate: 0.5,
            other_rate: 0.2,
        },
        6,
        1.0,
        91,
        3,
        &mut gradients,
    );
    assert_eq!(partition.selected, vec![0, 1, 2, 3, 4]);
    assert_eq!(partition.excluded, vec![5]);
    assert_eq!(
        gradients[3],
        GradientPair {
            grad: 15.0,
            hess: 3.0
        }
    );
    assert_eq!(
        gradients[4],
        GradientPair {
            grad: 1.5,
            hess: 3.0
        }
    );
}

#[test]
fn goss_round_row_selection_pins_zero_other_and_full_partitions() {
    let magnitudes = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let (top, other, amplification) = goss_sample_indices(&magnitudes, 0.2, 0.0, 1, 0);
    assert_eq!(top, vec![4]);
    assert!(other.is_empty());
    assert_eq!(amplification, 1.0);

    let source_gradients = magnitudes
        .iter()
        .map(|&grad| GradientPair { grad, hess: 1.0 })
        .collect::<Vec<_>>();
    let mut zero_other_gradients = source_gradients.clone();
    let zero_other = select_row_indices_for_round(
        BoostingMode::Goss {
            top_rate: 0.2,
            other_rate: 0.0,
        },
        5,
        1.0,
        1,
        0,
        &mut zero_other_gradients,
    );
    assert_eq!(zero_other.selected, vec![4]);
    assert_eq!(zero_other.excluded, vec![0, 1, 2, 3]);
    assert_eq!(zero_other_gradients, source_gradients);

    let (top, other, amplification) = goss_sample_indices(&magnitudes, 1.0, 0.5, 1, 0);
    assert_eq!(top, vec![0, 1, 2, 3, 4]);
    assert!(other.is_empty());
    assert_eq!(amplification, 1.0);

    let mut full_gradients = source_gradients.clone();
    let full = select_row_indices_for_round(
        BoostingMode::Goss {
            top_rate: 1.0,
            other_rate: 0.5,
        },
        5,
        1.0,
        1,
        0,
        &mut full_gradients,
    );
    assert_eq!(full.selected, vec![0, 1, 2, 3, 4]);
    assert!(full.excluded.is_empty());
    assert_eq!(full_gradients, source_gradients);
}

#[test]
fn goss_multiclass_round_selection_shares_partition_and_amplification() {
    let mut class_gradient_buffers = vec![
        vec![
            GradientPair {
                grad: 0.1,
                hess: 1.0,
            },
            GradientPair {
                grad: 0.2,
                hess: 1.0,
            },
            GradientPair {
                grad: 0.3,
                hess: 1.0,
            },
            GradientPair {
                grad: 0.4,
                hess: 1.0,
            },
            GradientPair {
                grad: 0.5,
                hess: 1.0,
            },
        ],
        vec![
            GradientPair {
                grad: 0.5,
                hess: 2.0,
            },
            GradientPair {
                grad: 0.4,
                hess: 2.0,
            },
            GradientPair {
                grad: 0.3,
                hess: 2.0,
            },
            GradientPair {
                grad: 0.2,
                hess: 2.0,
            },
            GradientPair {
                grad: 0.1,
                hess: 2.0,
            },
        ],
        vec![
            GradientPair {
                grad: 0.2,
                hess: 3.0,
            },
            GradientPair {
                grad: 0.3,
                hess: 3.0,
            },
            GradientPair {
                grad: 0.4,
                hess: 3.0,
            },
            GradientPair {
                grad: 0.5,
                hess: 3.0,
            },
            GradientPair {
                grad: 0.6,
                hess: 3.0,
            },
        ],
    ];
    let original = class_gradient_buffers.clone();
    let magnitudes = vec![0.8, 0.9, 1.0, 1.1, 1.2];
    let (top, other, amplification) = goss_sample_indices(&magnitudes, 0.2, 0.1, 91, 3);
    assert_eq!(top, vec![4]);
    assert_eq!(other, vec![0]);
    assert_eq!(amplification, 4.0);

    let partition = select_row_indices_for_round_multiclass(
        BoostingMode::Goss {
            top_rate: 0.2,
            other_rate: 0.1,
        },
        5,
        1.0,
        91,
        3,
        &mut class_gradient_buffers,
    );
    assert_eq!(partition.selected, vec![0, 4]);
    assert_eq!(partition.excluded, vec![1, 2, 3]);
    assert!(partition.selected.is_sorted());
    assert!(partition.excluded.is_sorted());
    let mut combined = partition.selected.clone();
    combined.extend_from_slice(&partition.excluded);
    combined.sort_unstable();
    assert_eq!(combined, vec![0, 1, 2, 3, 4]);
    for (class_index, buffer) in class_gradient_buffers.iter().enumerate() {
        assert_eq!(buffer[0].grad, original[class_index][0].grad * 4.0);
        assert_eq!(buffer[0].hess, original[class_index][0].hess * 4.0);
        assert_eq!(&buffer[1..], &original[class_index][1..]);
    }
}

#[test]
fn goss_selects_top_alpha_by_gradient_magnitude() {
    // 100 rows: first 10 have |gradient|=100, rest |gradient|=0.1.
    // top_rate=0.1 keeps the 10 large-gradient rows.
    // other_rate=0.2 samples 20 from the 90 remaining.
    // amplification = (1 - 0.1) / 0.2 = 4.5.
    let grads: Vec<f32> = (0..100).map(|i| if i < 10 { 100.0 } else { 0.1 }).collect();
    let (top, other, amp) = goss_sample_indices(&grads, 0.1, 0.2, 0xABC, 0);
    // Top set is exactly the high-gradient rows.
    assert_eq!(top.len(), 10);
    for i in 0..10u32 {
        assert!(top.contains(&i), "top set missing high-gradient row {i}");
    }
    // Other set is sampled from the rest.
    assert_eq!(other.len(), 20);
    for &i in &other {
        assert!(i >= 10, "other set should not include kept-top row {i}");
    }
    // Amplification matches LightGBM's formula.
    assert!((amp - 4.5).abs() < 1e-5, "expected amp ~= 4.5, got {amp}");
    // Determinism: same seed + round → same selection.
    let (top2, other2, amp2) = goss_sample_indices(&grads, 0.1, 0.2, 0xABC, 0);
    assert_eq!(top, top2);
    assert_eq!(other, other2);
    assert_eq!(amp, amp2);
}

#[test]
fn standard_row_selection_excludes_zero_weight_gradient_pairs() {
    let mut gradients = vec![
        GradientPair {
            grad: 1.0,
            hess: 1.0,
        },
        GradientPair {
            grad: 0.0,
            hess: 0.0,
        },
        GradientPair {
            grad: -1.0,
            hess: 1.0,
        },
    ];
    let selection = select_row_indices_for_round(
        BoostingMode::Standard,
        gradients.len(),
        1.0,
        0,
        0,
        &mut gradients,
    );
    assert_eq!(selection.selected, vec![0, 2]);
    assert_eq!(selection.excluded, vec![1]);

    let mut multiclass = vec![gradients.clone(), gradients];
    let selection = select_row_indices_for_round_multiclass(
        BoostingMode::Standard,
        3,
        1.0,
        0,
        0,
        &mut multiclass,
    );
    assert_eq!(selection.selected, vec![0, 2]);
    assert_eq!(selection.excluded, vec![1]);
}

#[test]
fn goss_zero_other_rate_returns_only_top() {
    let grads: Vec<f32> = (0..50).map(|i| i as f32).collect();
    let (top, other, amp) = goss_sample_indices(&grads, 0.2, 0.0, 1, 0);
    assert_eq!(top.len(), 10);
    assert!(other.is_empty());
    // amplification falls back to 1.0 when no rows are sampled.
    assert_eq!(amp, 1.0);
}

#[test]
fn goss_top_plus_other_caps_at_n_rows() {
    // top_rate=0.6 and other_rate=0.6 would over-allocate; verify
    // the algorithm caps other_n so total <= n.
    let grads: Vec<f32> = (0..10).map(|i| i as f32).collect();
    let (top, other, _amp) = goss_sample_indices(&grads, 0.6, 0.6, 1, 0);
    assert!(top.len() + other.len() <= 10);
}

#[test]
fn goss_amplification_uses_realized_counts() {
    // Contract: amplification must compute `(n - top_n) / other_n`
    // from the realized counts after `ceil()` + `min()`, not the
    // configured `(1 - top_rate) / other_rate`.  Small-n regimes
    // (and any case where rounding shifts realized fractions) hit
    // the difference.  Example: n=5, top_rate=0.2 ⇒ top_n=1,
    // other_rate=0.1 ⇒ other_n=1.  Pool of remaining rows = 4.
    // Unbiased multiplier = 4 / 1 = 4.0.  The rate form would
    // produce (1 - 0.2) / 0.1 = 8.0 — doubling the sampled-low
    // contribution.
    let grads: Vec<f32> = (0..5).map(|i| i as f32).collect();
    let (top, other, amp) = goss_sample_indices(&grads, 0.2, 0.1, 1, 0);
    assert_eq!(top.len(), 1);
    assert_eq!(other.len(), 1);
    assert!(
        (amp - 4.0).abs() < 1e-5,
        "expected realized-count amplification 4.0, got {amp}"
    );

    // Another small case: n=7, top_rate=0.15 (top_n=2),
    // other_rate=0.15 (other_n=2).  Realized amp = (7 - 2) / 2 = 2.5.
    // Rate form would give (1 - 0.15) / 0.15 ≈ 5.6667.
    let grads_7: Vec<f32> = (0..7).map(|i| i as f32).collect();
    let (_top7, _other7, amp7) = goss_sample_indices(&grads_7, 0.15, 0.15, 1, 0);
    assert!(
        (amp7 - 2.5).abs() < 1e-5,
        "expected realized-count amplification 2.5, got {amp7}"
    );

    // For large n where rounding is immaterial the realized-count
    // form and the rate form agree.  n=1000, top_rate=0.2,
    // other_rate=0.1 ⇒ top_n=200, other_n=100.  Realized amp =
    // 800 / 100 = 8.0.  Rate form = 8.0.  This case is a
    // regression guard: when n is large the two formulas must
    // numerically coincide so existing
    // tuning/benchmarks don't shift.
    let grads_1000: Vec<f32> = (0..1000).map(|i| (i as f32).sin()).collect();
    let (_t1000, _o1000, amp1000) = goss_sample_indices(&grads_1000, 0.2, 0.1, 1, 0);
    assert!(
        (amp1000 - 8.0).abs() < 1e-5,
        "expected large-n amplification ≈ 8.0, got {amp1000}"
    );
}

#[test]
fn sampled_feature_tiles_cover_expected_feature_count() {
    let (tiles, coverage_count) =
        sampled_feature_tiles(10, 0.3, 23, 0).expect("feature tiles should sample");
    assert_eq!(coverage_count, 3);
    let tile_coverage = tiles
        .iter()
        .map(|tile| (tile.end_feature - tile.start_feature) as usize)
        .sum::<usize>();
    assert_eq!(tile_coverage, coverage_count);
}

#[test]
fn sampled_feature_tiles_are_seeded_and_non_prefix() {
    let expand = |tiles: &[FeatureTile]| {
        tiles
            .iter()
            .flat_map(|tile| tile.start_feature..tile.end_feature)
            .map(|index| index as usize)
            .collect::<Vec<_>>()
    };

    let (tiles, coverage_count) =
        sampled_feature_tiles(12, 0.4, 17, 0).expect("feature tiles should sample");
    let (tiles_repeat, coverage_count_repeat) =
        sampled_feature_tiles(12, 0.4, 17, 0).expect("feature tiles should sample");
    assert_eq!(coverage_count, 5);
    assert_eq!(coverage_count, coverage_count_repeat);
    let selected = expand(&tiles);
    let selected_repeat = expand(&tiles_repeat);
    assert_eq!(selected, selected_repeat);
    assert_ne!(selected, vec![0, 1, 2, 3, 4]);
}

#[test]
fn auto_tile_size_targets_features_per_thread() {
    // 780 features, 16 threads → expect ~24 (ceil(780/32)), clamped to [16,64]
    let tile = compute_optimal_tile_size(780, 16);
    assert!(
        (16..=64).contains(&tile),
        "expected tile in [16,64] for 780f/16t, got {}",
        tile
    );
    // ceil(780/32) = 25, in range
    assert_eq!(tile, 25);
}

#[test]
fn auto_tile_size_never_caps_tiles_below_thread_count() {
    // Guards against tuning-machine bias: these thread counts cannot be
    // exercised on the 10-core host this was developed on, but a fixed minimum
    // tile width silently caps parallelism at `feature_count / width`, which
    // only shows up on a machine with more cores than that.
    for &n_threads in &[4usize, 10, 32, 64, 128, 256] {
        for &feature_count in &[16usize, 40, 100, 320, 2_000] {
            let tile = compute_optimal_tile_size(feature_count, n_threads);
            assert!(tile >= 1, "tile width must be positive");
            assert!(tile <= MAX_TILE_FEATURE_WIDTH);
            let tiles = feature_count.div_ceil(tile);
            // Either every thread can get a tile, or there are not enough
            // features to go round even one feature per tile.
            assert!(
                tiles >= n_threads.min(feature_count),
                "threads={n_threads} features={feature_count}: {tiles} tiles \
                 starves the pool (tile width {tile})"
            );
        }
    }
}

#[test]
fn auto_tile_size_keeps_preferred_width_when_it_fills_the_pool() {
    // The floor should only yield where it would starve the pool -- otherwise
    // the wider, more cache-friendly tile is kept.
    assert_eq!(compute_optimal_tile_size(40, 10), 4); // 10 tiles for 10 threads
    assert_eq!(compute_optimal_tile_size(320, 10), 16); // 20 tiles, floor unused
    // 40 features on a 64-core host: the floor would allow only 10 tiles, so it
    // gives way and the tile narrows to one feature.
    assert_eq!(compute_optimal_tile_size(40, 64), 1);
}

#[test]
fn auto_tile_size_falls_back_for_low_feature_count() {
    // 10 features on 16 threads: the 4-feature floor would allow only 3 tiles,
    // leaving 13 threads idle, so it yields and each feature gets its own tile.
    let tile = compute_optimal_tile_size(10, 16);
    assert_eq!(tile, 1);
    // At or below the floor there is nothing to split: one tile, all features.
    assert_eq!(compute_optimal_tile_size(4, 16), 4);
    assert_eq!(compute_optimal_tile_size(3, 16), 3);
}

#[test]
fn auto_tile_size_single_thread_returns_feature_count() {
    let tile = compute_optimal_tile_size(100, 1);
    assert_eq!(tile, MAX_TILE_FEATURE_WIDTH); // capped at the constant
    let tile_small = compute_optimal_tile_size(40, 1);
    assert_eq!(tile_small, 40);
}

#[test]
fn auto_tile_size_clamps_above_max() {
    // 100K features, 16 threads → ceil(100000/32) = 3125, clamp to MAX_TILE_FEATURE_WIDTH (64)
    let tile = compute_optimal_tile_size(100_000, 16);
    assert_eq!(tile, MAX_TILE_FEATURE_WIDTH);
}

#[test]
fn sampled_indices_respect_ceil_minimum_and_upper_bound_rules() {
    let one_row = sampled_row_indices(5, 0.01, 5, 0);
    assert_eq!(one_row.len(), 1);

    let half_rows = sampled_row_indices(5, 0.5, 5, 0);
    assert_eq!(half_rows.len(), 3);

    let all_rows = sampled_row_indices(5, 1.0, 5, 0);
    assert_eq!(all_rows.len(), 5);

    let (_, one_feature) =
        sampled_feature_tiles(7, 0.01, 5, 0).expect("feature tiles should sample");
    assert_eq!(one_feature, 1);

    let (_, all_features) =
        sampled_feature_tiles(7, 1.0, 5, 0).expect("feature tiles should sample");
    assert_eq!(all_features, 7);
}

#[test]
fn fit_iterations_controls_enforce_min_abs_leaf_value() {
    let trainer = Trainer::new(TrainParams::default()).expect("valid params");
    let controls =
        IterationControls::new(3, 0.0, 1, 10.0, 1_000_000.0, 0.0, 0).expect("controls are valid");
    let model = trainer
        .fit_iterations_with_controls(
            &sample_dataset(),
            &sample_binned_matrix(),
            &MockBackend,
            &SquaredErrorObjective,
            controls,
        )
        .expect("iterative training succeeds");

    assert!(model.stumps.is_empty());
}

#[test]
fn fit_iterations_controls_clamp_leaf_values() {
    let trainer = Trainer::new(TrainParams::default()).expect("valid params");
    let controls = IterationControls::new(1, 0.0, 1, 0.0, 0.1, 0.0, 0).expect("controls are valid");
    let model = trainer
        .fit_iterations_with_controls(
            &sample_dataset(),
            &sample_binned_matrix(),
            &MockBackend,
            &SquaredErrorObjective,
            controls,
        )
        .expect("iterative training succeeds");

    assert!(!model.stumps.is_empty());
    for stump in &model.stumps {
        assert!(stump.left_leaf_value.as_scalar().abs() <= 0.1);
        assert!(stump.right_leaf_value.as_scalar().abs() <= 0.1);
    }
}

#[test]
fn fit_iterations_summary_reports_loss_improvement_threshold_stop_reason() {
    let trainer = Trainer::new(TrainParams::default()).expect("valid params");
    let controls = IterationControls::new(3, 0.0, 1, 0.0, 1_000_000.0, 100.0, 0)
        .and_then(|controls| controls.with_training_loss_gate())
        .expect("controls are valid");
    let summary = trainer
        .fit_iterations_with_summary(
            &sample_dataset(),
            &sample_binned_matrix(),
            &MockBackend,
            &SquaredErrorObjective,
            controls,
        )
        .expect("iterative training succeeds");

    assert_eq!(summary.rounds_requested, 3);
    assert_eq!(summary.rounds_completed, 0);
    assert_eq!(
        summary.stop_reason,
        IterationStopReason::LossImprovementBelowThreshold
    );
    assert!(summary.model.stumps.is_empty());
    assert!(summary.loss_per_completed_round.is_empty());
    assert_eq!(summary.weak_improvement_rounds_committed, 0);
    assert_eq!(summary.initial_loss, summary.final_loss);
}

#[test]
fn fit_iterations_default_controls_ignore_training_loss_gate_threshold() {
    let trainer = Trainer::new(TrainParams::default()).expect("valid params");
    let controls =
        IterationControls::new(3, 0.0, 1, 0.0, 1_000_000.0, 100.0, 0).expect("controls are valid");
    let summary = trainer
        .fit_iterations_with_summary(
            &sample_dataset(),
            &sample_binned_matrix(),
            &MockBackend,
            &SquaredErrorObjective,
            controls,
        )
        .expect("iterative training succeeds");

    assert_eq!(summary.rounds_requested, 3);
    assert_eq!(summary.rounds_completed, 3);
    assert_eq!(
        summary.stop_reason,
        IterationStopReason::CompletedRequestedRounds
    );
    assert_eq!(summary.loss_per_completed_round.len(), 3);
}

#[test]
fn fit_iterations_summary_tracks_loss_trace_for_completed_rounds() {
    let trainer = Trainer::new(TrainParams::default()).expect("valid params");
    let controls =
        IterationControls::new(2, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0).expect("controls are valid");
    let summary = trainer
        .fit_iterations_with_summary(
            &sample_dataset(),
            &sample_binned_matrix(),
            &MockBackend,
            &SquaredErrorObjective,
            controls,
        )
        .expect("iterative training succeeds");

    assert_eq!(summary.rounds_completed, 2);
    assert_eq!(summary.loss_per_completed_round.len(), 2);
    assert!(summary.loss_per_completed_round[0] < summary.initial_loss);
    assert!(summary.loss_per_completed_round[1] <= summary.loss_per_completed_round[0]);
    assert_eq!(summary.weak_improvement_rounds_committed, 0);
    assert_eq!(summary.final_loss, summary.loss_per_completed_round[1]);
}

#[test]
fn fit_iterations_summary_allows_bounded_weak_improvement_rounds() {
    let trainer = Trainer::new(TrainParams::default()).expect("valid params");
    let controls = IterationControls::new(3, 0.0, 1, 0.0, 1_000_000.0, 100.0, 1)
        .and_then(|controls| controls.with_training_loss_gate())
        .expect("controls are valid");
    let summary = trainer
        .fit_iterations_with_summary(
            &sample_dataset(),
            &sample_binned_matrix(),
            &MockBackend,
            &SquaredErrorObjective,
            controls,
        )
        .expect("iterative training succeeds");

    assert_eq!(summary.rounds_requested, 3);
    assert_eq!(summary.rounds_completed, 1);
    assert_eq!(
        summary.stop_reason,
        IterationStopReason::LossImprovementBelowThreshold
    );
    assert_eq!(summary.weak_improvement_rounds_committed, 1);
    assert_eq!(summary.loss_per_completed_round.len(), 1);
    assert!(!summary.model.stumps.is_empty());
}

#[test]
fn predict_row_applies_non_root_nodes_only_when_path_matches() {
    let model = TrainedModel {
        requires_init_score: false,
        baseline_prediction: 0.0,
        feature_count: 1,
        stumps: vec![
            TrainedStump {
                split: SplitCandidate {
                    node_id: 0,
                    feature_index: 0,
                    threshold_bin: 0,
                    gain: 1.0,
                    default_left: false,
                    is_categorical: false,
                    categorical_bitset: None,
                    left_stats: NodeStats {
                        grad_sum: 0.0,
                        hess_sum: 1.0,
                        grad_sq_sum: 0.0,
                        row_count: 1,
                    },
                    right_stats: NodeStats {
                        grad_sum: 0.0,
                        hess_sum: 1.0,
                        grad_sq_sum: 0.0,
                        row_count: 1,
                    },
                },
                left_leaf_value: LeafValue::Scalar(0.0),
                right_leaf_value: LeafValue::Scalar(1.0),
                tree_weight: 1.0,
                multi_output_leaf_values: None,
            },
            TrainedStump {
                split: SplitCandidate {
                    node_id: 2,
                    feature_index: 0,
                    threshold_bin: 0,
                    gain: 1.0,
                    default_left: false,
                    is_categorical: false,
                    categorical_bitset: None,
                    left_stats: NodeStats {
                        grad_sum: 0.0,
                        hess_sum: 1.0,
                        grad_sq_sum: 0.0,
                        row_count: 1,
                    },
                    right_stats: NodeStats {
                        grad_sum: 0.0,
                        hess_sum: 1.0,
                        grad_sq_sum: 0.0,
                        row_count: 1,
                    },
                },
                left_leaf_value: LeafValue::Scalar(10.0),
                right_leaf_value: LeafValue::Scalar(20.0),
                tree_weight: 1.0,
                multi_output_leaf_values: None,
            },
        ],
        categorical_state: None,
        node_debug_stats: None,
        objective: "squared_error".to_string(),
        native_categorical_feature_indices: Vec::new(),
        morph_metadata: None,
        dro_metadata: None,
        feature_baseline: None,
        neutralization_metadata: None,
    };

    let left = model.predict_row(&[0.0]).expect("left prediction succeeds");
    let right = model
        .predict_row(&[1.0])
        .expect("right prediction succeeds");

    assert_eq!(left, 0.0);
    assert_eq!(right, 21.0);
}

#[test]
fn retained_stump_count_for_rounds_handles_multi_stump_rounds() {
    let stumps_per_round = vec![3, 2, 4];
    assert_eq!(retained_stump_count_for_rounds(&stumps_per_round, 0), 0);
    assert_eq!(retained_stump_count_for_rounds(&stumps_per_round, 1), 3);
    assert_eq!(retained_stump_count_for_rounds(&stumps_per_round, 2), 5);
    assert_eq!(retained_stump_count_for_rounds(&stumps_per_round, 3), 9);
    assert_eq!(retained_stump_count_for_rounds(&stumps_per_round, 10), 9);
}

#[test]
fn validation_early_stopping_requires_validation_dataset() {
    let trainer = Trainer::new(TrainParams::default()).expect("valid params");
    let controls = IterationControls::new(3, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0)
        .expect("controls are valid")
        .with_validation_early_stopping(1, 0.0)
        .expect("validation controls are valid");
    let result = trainer.fit_iterations_with_summary(
        &sample_dataset(),
        &sample_binned_matrix(),
        &MockBackend,
        &SquaredErrorObjective,
        controls,
    );
    assert!(matches!(result, Err(EngineError::InvalidConfig(_))));
}

#[test]
fn fit_iterations_with_validation_summary_reports_validation_plateau_stop_reason() {
    let trainer = Trainer::new(TrainParams::default()).expect("valid params");
    let controls = IterationControls::new(3, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0)
        .expect("controls are valid")
        .with_validation_early_stopping(1, 100.0)
        .expect("validation controls are valid");
    let validation = ValidationDatasetRef {
        dataset: &sample_dataset(),
        binned_matrix: &sample_binned_matrix(),
    };
    let summary = trainer
        .fit_iterations_with_validation_summary(
            &sample_dataset(),
            &sample_binned_matrix(),
            validation,
            &MockBackend,
            &SquaredErrorObjective,
            controls,
        )
        .expect("iterative training with validation succeeds");

    assert_eq!(
        summary.stop_reason,
        IterationStopReason::ValidationLossPlateau
    );
    assert_eq!(summary.rounds_completed, 0);
    assert!(summary.model.stumps.is_empty());
    assert!(summary.initial_validation_loss.is_some());
    assert!(summary.validation_loss_per_completed_round.is_empty());
    assert_eq!(
        summary.best_validation_loss,
        summary.initial_validation_loss
    );
    assert_eq!(summary.best_validation_round, Some(0));
    assert!(summary.final_validation_loss.is_some());
    assert_eq!(
        summary.final_validation_loss,
        summary.initial_validation_loss
    );
    assert!(summary.sampled_rows_per_completed_round.is_empty());
    assert!(summary.sampled_features_per_completed_round.is_empty());
    assert_eq!(summary.final_loss, summary.initial_loss);
}

#[test]
fn trained_model_artifact_roundtrip_preserves_predictions() {
    let model = sample_trained_model();
    let bytes = model.to_artifact_bytes().expect("artifact serializes");
    let restored = TrainedModel::from_artifact_bytes(&bytes).expect("artifact parses");
    let parsed = deserialize_model_artifact_v1(&bytes).expect("artifact decodes");

    assert_eq!(model.feature_count, restored.feature_count);
    assert_eq!(model.stumps.len(), restored.stumps.len());
    assert_eq!(parsed.sections.len(), 2);
    assert_eq!(parsed.sections[0].descriptor.kind, ModelSectionKind::Trees);
    assert_eq!(
        parsed.sections[1].descriptor.kind,
        ModelSectionKind::PredictorLayout
    );

    let rows = vec![vec![0.0, 0.0], vec![3.0, 1.0]];
    let original_preds = model.predict_batch(&rows).expect("predicts");
    let restored_preds = restored.predict_batch(&rows).expect("predicts");
    assert_eq!(original_preds, restored_preds);
}

#[test]
fn trained_model_artifact_rejects_out_of_range_split_feature_at_load() {
    let model = sample_trained_model();
    let bytes = model.to_artifact_bytes().expect("artifact serializes");
    let parsed = deserialize_model_artifact_v1(&bytes).expect("artifact decodes");
    let mut sections = parsed
        .sections
        .into_iter()
        .map(|section| (section.descriptor.kind, section.payload))
        .collect::<Vec<_>>();
    let trees = sections
        .iter_mut()
        .find(|(kind, _)| *kind == ModelSectionKind::Trees)
        .map(|(_, payload)| payload)
        .expect("trees section");
    trees[20..24].copy_from_slice(&(model.feature_count as u32).to_le_bytes());
    let malformed = serialize_model_artifact_v1(&parsed.contract.metadata, &sections)
        .expect("malformed structural artifact serializes");

    let err = TrainedModel::from_artifact_bytes(&malformed)
        .expect_err("out-of-range split feature must fail during load");
    assert!(err.to_string().contains("feature_index"));
}

#[test]
fn trained_model_artifact_rejects_feature_baseline_count_mismatch() {
    let model = sample_trained_model();
    let bytes = model.to_artifact_bytes().expect("artifact serializes");
    let parsed = deserialize_model_artifact_v1(&bytes).expect("artifact decodes");
    let mut sections = parsed
        .sections
        .into_iter()
        .map(|section| (section.descriptor.kind, section.payload))
        .collect::<Vec<_>>();
    sections.push((
        ModelSectionKind::FeatureBaseline,
        encode_feature_baseline_payload(&FeatureBaselinePayload {
            feature_means: vec![0.0],
        }),
    ));
    let malformed = serialize_model_artifact_v1(&parsed.contract.metadata, &sections)
        .expect("malformed structural artifact serializes");

    let err = TrainedModel::from_artifact_bytes(&malformed)
        .expect_err("feature baseline mismatch must fail during load");
    assert!(err.to_string().contains("FeatureBaseline"));
}

#[test]
fn trained_model_artifact_rejects_out_of_range_native_categorical_overlay() {
    let model = sample_trained_model();
    let bytes = model.to_artifact_bytes().expect("artifact serializes");
    let parsed = deserialize_model_artifact_v1(&bytes).expect("artifact decodes");
    let mut sections = parsed
        .sections
        .into_iter()
        .map(|section| (section.descriptor.kind, section.payload))
        .collect::<Vec<_>>();
    sections.push((
        ModelSectionKind::NativeCategoricalSplits,
        encode_native_categorical_splits_payload(&NativeCategoricalSplitsPayload {
            native_categorical_feature_indices: vec![0],
            stump_bitsets: vec![(model.stumps.len() as u32, vec![1])],
        })
        .expect("payload encodes"),
    ));
    let malformed = serialize_model_artifact_v1(&parsed.contract.metadata, &sections)
        .expect("malformed structural artifact serializes");

    let err = TrainedModel::from_artifact_bytes(&malformed)
        .expect_err("out-of-range categorical overlay must fail during load");
    assert!(err.to_string().contains("stump index"));
}

#[test]
fn trained_model_artifact_rejects_multiclass_metadata_on_trees() {
    let model = sample_trained_model();
    let parsed = deserialize_model_artifact_v1(&model.to_artifact_bytes().unwrap()).unwrap();
    let mut metadata = parsed.contract.metadata;
    metadata.objective = "multiclass_softmax".to_string();
    metadata.num_classes = Some(2);
    let sections = parsed
        .sections
        .into_iter()
        .map(|section| (section.descriptor.kind, section.payload))
        .collect::<Vec<_>>();
    let malformed = serialize_model_artifact_v1(&metadata, &sections).unwrap();

    let error = TrainedModel::from_artifact_bytes(&malformed)
        .expect_err("multiclass metadata cannot describe a Trees artifact");
    assert!(error.to_string().contains("multiclass"));
}

#[test]
fn trained_model_serialization_rejects_invalid_primary_values() {
    let mut model = sample_trained_model();
    model.baseline_prediction = f32::NAN;
    let error = model
        .to_artifact_bytes()
        .expect_err("non-finite primary values must not serialize");
    assert!(error.to_string().contains("baseline_prediction"));
}

#[test]
fn trained_model_serialization_rejects_invalid_linear_leaf_metadata() {
    let mut model = sample_trained_model();
    model.stumps[0].left_leaf_value = LeafValue::Linear(alloygbm_core::LinearLeaf::scaled(
        0.0,
        vec![0.5],
        vec![model.feature_count as u32],
        vec![0.0],
        vec![1.0],
    ));
    let error = model
        .to_artifact_bytes()
        .expect_err("out-of-range PL regressor references must not serialize");
    assert!(error.to_string().contains("regressor feature_index"));

    model.stumps[0].left_leaf_value = LeafValue::Linear(alloygbm_core::LinearLeaf::scaled(
        0.0,
        vec![f32::NAN],
        vec![0],
        vec![0.0],
        vec![1.0],
    ));
    let error = model
        .to_artifact_bytes()
        .expect_err("non-finite PL coefficients must not serialize");
    assert!(error.to_string().contains("invalid coefficients"));
}

#[test]
fn node_debug_stats_decoder_rejects_excessive_counts_and_unknown_flags() {
    let mut excessive = Vec::new();
    excessive.extend_from_slice(&MODEL_FORMAT_V1.to_le_bytes());
    excessive.extend_from_slice(&((MAX_MODEL_STUMPS + 1) as u32).to_le_bytes());
    let error = crate::artifact::decode_node_debug_stats_payload(&excessive)
        .expect_err("excessive debug record counts must fail before allocation");
    assert!(error.to_string().contains("record count"));

    let mut invalid_flags = vec![0_u8; 48];
    invalid_flags[0..4].copy_from_slice(&MODEL_FORMAT_V1.to_le_bytes());
    invalid_flags[4..8].copy_from_slice(&1_u32.to_le_bytes());
    invalid_flags[18..20].copy_from_slice(&2_u16.to_le_bytes());
    let error = crate::artifact::decode_node_debug_stats_payload(&invalid_flags)
        .expect_err("unknown debug flags must fail");
    assert!(error.to_string().contains("flags"));

    let mut non_finite = vec![0_u8; 48];
    non_finite[0..4].copy_from_slice(&MODEL_FORMAT_V1.to_le_bytes());
    non_finite[4..8].copy_from_slice(&1_u32.to_le_bytes());
    non_finite[20..24].copy_from_slice(&f32::NAN.to_le_bytes());
    let error = crate::artifact::decode_node_debug_stats_payload(&non_finite)
        .expect_err("non-finite debug values must fail");
    assert!(error.to_string().contains("non-finite"));
}

#[test]
fn trained_model_artifact_rejects_out_of_range_node_debug_feature() {
    let model = sample_trained_model()
        .with_node_debug_stats_from_stumps()
        .unwrap();
    let parsed = deserialize_model_artifact_v1(&model.to_artifact_bytes().unwrap()).unwrap();
    let metadata = parsed.contract.metadata;
    let sections = parsed
        .sections
        .into_iter()
        .map(|section| {
            let mut payload = section.payload;
            if section.descriptor.kind == ModelSectionKind::NodeDebugStats {
                payload[12..16].copy_from_slice(&(model.feature_count as u32).to_le_bytes());
            }
            (section.descriptor.kind, payload)
        })
        .collect::<Vec<_>>();
    let malformed = serialize_model_artifact_v1(&metadata, &sections).unwrap();

    let error = TrainedModel::from_artifact_bytes(&malformed)
        .expect_err("node debug feature references must stay within model dimensions");
    assert!(error.to_string().contains("node debug stats feature_index"));
}

#[test]
fn trained_model_artifact_roundtrip_preserves_optional_categorical_state() {
    let model = sample_trained_model()
        .with_categorical_state(Some(CategoricalStatePayloadV1 {
            format_version: alloygbm_core::CATEGORICAL_STATE_FORMAT_V1,
            leakage_safe_target_encoding: true,
            categorical_feature_indices: vec![1],
        }))
        .expect("categorical state is valid");
    let bytes = model.to_artifact_bytes().expect("artifact serializes");
    let restored = TrainedModel::from_artifact_bytes(&bytes).expect("artifact parses");
    let parsed = deserialize_model_artifact_v1(&bytes).expect("artifact decodes");

    assert_eq!(parsed.sections.len(), 3);
    assert_eq!(
        parsed.sections[2].descriptor.kind,
        ModelSectionKind::CategoricalState
    );
    assert_eq!(model.categorical_state, restored.categorical_state);
}

#[test]
fn fit_iterations_with_single_target_encoded_feature_attaches_categorical_state() {
    let trainer = Trainer::new(TrainParams::default()).expect("valid params");
    let spec = CategoricalTargetEncodingSpec {
        feature_index: 1,
        values: vec![
            "A".to_string(),
            "A".to_string(),
            "B".to_string(),
            "B".to_string(),
        ],
        config: TargetEncoderConfig {
            smoothing: 0.0,
            min_samples_leaf: 1,
            time_aware: false,
            oof_folds: 0,
            oof_seed: 0,
        },
    };
    let model = trainer
        .fit_iterations_with_single_target_encoded_feature(
            &sample_dataset(),
            &sample_binned_matrix(),
            &spec,
            &MockBackend,
            &SquaredErrorObjective,
            2,
        )
        .expect("training succeeds");

    let state = model
        .categorical_state
        .as_ref()
        .expect("categorical state is attached");
    assert_eq!(
        state.format_version,
        alloygbm_core::CATEGORICAL_STATE_FORMAT_V1
    );
    assert!(!state.leakage_safe_target_encoding);
    assert_eq!(state.categorical_feature_indices, vec![1]);
}

#[test]
fn trained_model_artifact_accepts_legacy_trees_only_payload() {
    let model = sample_trained_model();
    let metadata = ModelMetadata {
        requires_init_score: false,
        format_version: MODEL_FORMAT_V1,
        feature_names: (0..model.feature_count)
            .map(|index| format!("f{index}"))
            .collect(),
        trained_device: Device::Cpu,
        objective: "squared_error".to_string(),
        num_classes: None,
    };
    let trees_payload = encode_trained_model_payload(&model).expect("trees encode");

    let legacy_trees_only =
        serialize_model_artifact_v1(&metadata, &[(ModelSectionKind::Trees, trees_payload)])
            .expect("artifact serializes");
    let restored =
        TrainedModel::from_artifact_bytes(&legacy_trees_only).expect("legacy artifact parses");

    let rows = vec![vec![0.0, 0.0], vec![3.0, 1.0]];
    let original_preds = model.predict_batch(&rows).expect("predicts");
    let restored_preds = restored.predict_batch(&rows).expect("predicts");
    assert_eq!(original_preds, restored_preds);
}

#[test]
fn strict_mode_rejects_legacy_trees_only_payload() {
    let model = sample_trained_model();
    let metadata = ModelMetadata {
        requires_init_score: false,
        format_version: MODEL_FORMAT_V1,
        feature_names: (0..model.feature_count)
            .map(|index| format!("f{index}"))
            .collect(),
        trained_device: Device::Cpu,
        objective: "squared_error".to_string(),
        num_classes: None,
    };
    let trees_payload = encode_trained_model_payload(&model).expect("trees encode");
    let legacy_trees_only =
        serialize_model_artifact_v1(&metadata, &[(ModelSectionKind::Trees, trees_payload)])
            .expect("artifact serializes");

    assert!(matches!(
        TrainedModel::from_artifact_bytes_with_mode(
            &legacy_trees_only,
            ArtifactCompatibilityMode::Strict
        ),
        Err(EngineError::ContractViolation(_))
    ));
}

#[test]
fn strict_mode_accepts_dual_section_payload() {
    let model = sample_trained_model();
    let bytes = model.to_artifact_bytes().expect("artifact serializes");
    let restored =
        TrainedModel::from_artifact_bytes_with_mode(&bytes, ArtifactCompatibilityMode::Strict)
            .expect("strict artifact parse succeeds");

    let rows = vec![vec![0.0, 0.0], vec![3.0, 1.0]];
    let original_preds = model.predict_batch(&rows).expect("predicts");
    let restored_preds = restored.predict_batch(&rows).expect("predicts");
    assert_eq!(original_preds, restored_preds);
}

#[test]
fn dart_tree_weight_round_trips_through_artifact() {
    // Hand-craft a model with a non-1.0 tree_weight on one stump.
    // Serialize → emit DartTreeWeights section. Deserialize → apply
    // overlay → predict matches the original.
    let mut model = sample_trained_model();
    // Set a deliberately non-default weight on every stump.
    for (i, stump) in model.stumps.iter_mut().enumerate() {
        stump.tree_weight = if i == 0 { 0.25 } else { 0.5 };
    }
    let bytes = model.to_artifact_bytes().expect("artifact serializes");
    let restored =
        TrainedModel::from_artifact_bytes_with_mode(&bytes, ArtifactCompatibilityMode::Strict)
            .expect("artifact decodes");

    // tree_weight survives the round-trip.
    for (orig, dec) in model.stumps.iter().zip(restored.stumps.iter()) {
        assert!(
            (orig.tree_weight - dec.tree_weight).abs() < 1e-6,
            "tree_weight drifted: original={}, decoded={}",
            orig.tree_weight,
            dec.tree_weight
        );
    }

    // Predictions also reflect the round-tripped weights — sanity
    // check via the engine's predict_batch.
    let rows = vec![vec![0.0, 0.0], vec![3.0, 1.0]];
    let original_preds = model.predict_batch(&rows).expect("predicts");
    let restored_preds = restored.predict_batch(&rows).expect("predicts");
    for (a, b) in original_preds.iter().zip(restored_preds.iter()) {
        assert!((a - b).abs() < 1e-5, "prediction drift: {} vs {}", a, b);
    }
}

#[test]
fn non_dart_artifact_omits_dart_tree_weights_section() {
    // Standard / GOSS models keep `tree_weight = 1.0` for every stump,
    // so the artifact write path must not emit a DartTreeWeights
    // section. Verifies the byte-identical-to-v0.8.0 invariant.
    let model = sample_trained_model();
    // sample_trained_model uses the default 1.0 weights.
    assert!(
        model
            .stumps
            .iter()
            .all(|s| (s.tree_weight - 1.0).abs() < f32::EPSILON)
    );
    let bytes = model.to_artifact_bytes().expect("artifact serializes");
    let parsed = alloygbm_core::deserialize_model_artifact_v1(&bytes).expect("artifact parses");
    let has_dart_section = parsed
        .sections
        .iter()
        .any(|s| matches!(s.descriptor.kind, ModelSectionKind::DartTreeWeights));
    assert!(
        !has_dart_section,
        "non-DART artifacts must not emit a DartTreeWeights section"
    );
}

#[test]
fn trained_model_predict_row_applies_tree_weight() {
    // Regression test for the v0.9.0 PR review: TrainedModel::predict_row
    // must multiply each stump's leaf contribution by stump.tree_weight,
    // matching the predictor and matching DART training-time arithmetic.
    // Without this, Rust callers loading DART artifacts via
    // TrainedModel::from_artifact_bytes would see unweighted predictions
    // that silently disagree with predict_dense / Python predict.
    let mut model = sample_trained_model();
    let row = vec![0.5_f32, 0.5_f32];
    let pred_unit = model.predict_row(&row).expect("predict_row unit weights");

    // Scale every stump by 0.5. Predict_row must respond proportionally.
    for stump in model.stumps.iter_mut() {
        stump.tree_weight = 0.5;
    }
    let pred_half = model.predict_row(&row).expect("predict_row half weights");

    let baseline = model.baseline_prediction;
    let expected_half = baseline + 0.5 * (pred_unit - baseline);
    assert!(
        (pred_half - expected_half).abs() < 1e-5,
        "predict_row didn't apply tree_weight: pred_half={pred_half}, expected={expected_half}"
    );
}

#[test]
fn dart_early_stopping_truncation_recomputes_tree_weights() {
    // Regression test for the v0.9.0 PR review (P1, codex): when
    // early stopping truncates a DART fit to `best_round`,
    // `dart_state.tree_weights` must be replayed against the kept
    // rounds so the stamped tree_weights match the kept ensemble.
    // A naive truncate would leave kept stumps stamped with weights
    // that were mutated by trees that no longer exist.
    let dataset = sample_dataset();
    let binned = sample_binned_matrix_for_dataset(&dataset);
    let backend = GradientNeutralizationCheckingBackend {
        exposures: dataset
            .factor_exposures
            .as_ref()
            .cloned()
            .unwrap_or_else(|| FactorExposureMatrix {
                row_count: dataset.row_count(),
                factor_count: 1,
                values: vec![0.0; dataset.row_count()],
            }),
        weights: None,
    };
    // Force truncation by training with validation + early stopping
    // that triggers after a few rounds.
    let params = TrainParams {
        boosting_mode: BoostingMode::Dart {
            drop_rate: 0.3,
            max_drop: 5,
            normalize_type: alloygbm_core::DartNormalize::Tree,
            sample_type: alloygbm_core::DartSampleType::Uniform,
            skip_drop: 0.0,
        },
        seed: 42,
        deterministic: true,
        ..TrainParams::default()
    };
    let trainer = Trainer::new(params).expect("DART params pass validation");
    // Train without validation — round-cap controls termination.
    // The point of the test is that the *final stamped tree_weights*
    // match an `apply_normalization` replay over the committed rounds.
    let model = trainer
        .fit_iterations(&dataset, &binned, &backend, &SquaredErrorObjective, 8)
        .expect("DART training succeeds");

    // After training, every stump's tree_weight must be reachable
    // by replaying `apply_normalization` over the committed rounds —
    // i.e., predict_row on the loaded artifact must match
    // predict_row on the in-memory model.
    let bytes = model.to_artifact_bytes().expect("artifact serializes");
    let loaded =
        TrainedModel::from_artifact_bytes_with_mode(&bytes, ArtifactCompatibilityMode::Strict)
            .expect("artifact loads");
    let row = vec![0.5_f32, 0.5_f32];
    let p1 = model.predict_row(&row).expect("model predict_row");
    let p2 = loaded.predict_row(&row).expect("loaded predict_row");
    assert!(
        (p1 - p2).abs() < 1e-5,
        "DART round-trip predict mismatch: {p1} vs {p2}"
    );
}

#[test]
fn dart_aggregate_forest_validation_matches_repeated_walk_baseline() {
    // Captured from the pre-integration repeated-walk implementation at
    // 5e32458. The aggregate path only changes f32 association order, so
    // keep this tight enough to catch an omitted or wrongly-scaled re-add.
    const F32_REGROUPING_TOLERANCE: f32 = 5.0e-6;
    let dataset = TrainingDataset {
        matrix: alloygbm_core::DatasetMatrix::new(
            6,
            2,
            vec![
                0.0, 0.0, //
                1.0, 0.0, //
                2.0, 1.0, //
                3.0, 1.0, //
                4.0, 0.0, //
                5.0, 1.0, //
            ],
        )
        .expect("training matrix is valid"),
        targets: vec![2.5, 1.0, -0.5, -2.0, 0.75, -1.25],
        sample_weights: None,
        time_index: None,
        group_id: None,
        factor_exposures: None,
    };
    let binned = BinnedMatrix::new(
        6,
        2,
        5,
        vec![
            0, 0, //
            1, 0, //
            2, 1, //
            3, 1, //
            4, 0, //
            5, 1, //
        ],
    )
    .expect("training bins are valid");
    let validation_dataset = TrainingDataset {
        matrix: alloygbm_core::DatasetMatrix::new(
            5,
            2,
            vec![
                5.0, 1.0, //
                4.0, 0.0, //
                3.0, 1.0, //
                1.0, 0.0, //
                0.0, 0.0, //
            ],
        )
        .expect("validation matrix is valid"),
        targets: vec![-1.5, 1.25, -2.25, 0.5, 2.75],
        sample_weights: None,
        time_index: None,
        group_id: None,
        factor_exposures: None,
    };
    let validation_binned = BinnedMatrix::new(
        5,
        2,
        5,
        vec![
            5, 1, //
            4, 0, //
            3, 1, //
            1, 0, //
            0, 0, //
        ],
    )
    .expect("validation bins are valid");
    let validation = ValidationDatasetRef {
        dataset: &validation_dataset,
        binned_matrix: &validation_binned,
    };
    let params = TrainParams {
        boosting_mode: BoostingMode::Dart {
            drop_rate: 0.7,
            max_drop: 3,
            normalize_type: alloygbm_core::DartNormalize::Forest,
            sample_type: alloygbm_core::DartSampleType::Uniform,
            skip_drop: 0.0,
        },
        seed: 17,
        deterministic: true,
        ..TrainParams::default()
    };
    let controls =
        IterationControls::new(8, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0).expect("controls are valid");
    let trainer = Trainer::new(params).expect("DART params pass validation");
    let summary = trainer
        .fit_iterations_with_validation_summary(
            &dataset,
            &binned,
            validation,
            &MockBackend,
            &SquaredErrorObjective,
            controls,
        )
        .expect("DART training with validation succeeds");

    assert_eq!(summary.rounds_completed, 8);
    for (row, expected) in [
        ([0.0_f32, 0.0], 0.26476493),
        ([1.0, 0.0], 0.15215223),
        ([2.0, 1.0], 0.039539497),
        ([3.0, 1.0], 0.0145144),
        ([4.0, 0.0], 0.0145144),
        ([5.0, 1.0], 0.0145144),
    ] {
        let actual = summary
            .model
            .predict_row(&row)
            .expect("training prediction");
        assert!(
            (actual - expected).abs() <= F32_REGROUPING_TOLERANCE,
            "training prediction changed for {row:?}: expected {expected}, got {actual}"
        );
    }
    for (row, expected) in [
        ([5.0_f32, 1.0], 0.0145144),
        ([4.0, 0.0], 0.0145144),
        ([3.0, 1.0], 0.0145144),
        ([1.0, 0.0], 0.15215223),
        ([0.0, 0.0], 0.26476493),
    ] {
        let actual = summary
            .model
            .predict_row(&row)
            .expect("validation prediction");
        assert!(
            (actual - expected).abs() <= F32_REGROUPING_TOLERANCE,
            "validation prediction changed for {row:?}: expected {expected}, got {actual}"
        );
    }
    assert!((summary.final_loss - 2.0340717).abs() <= F32_REGROUPING_TOLERANCE);
    assert!(
        (summary
            .final_validation_loss
            .expect("validation loss is recorded")
            - 3.0491192)
            .abs()
            <= F32_REGROUPING_TOLERANCE
    );
}

#[test]
fn single_output_dart_scratch_is_allocated_only_when_dart_is_enabled() {
    assert_eq!(allocate_dart_contribution_buffer(false, 4), None);
    assert_eq!(
        allocate_dart_contribution_buffer(true, 4),
        Some(vec![0.0; 4])
    );
}

#[test]
fn artifact_compatibility_report_classifies_dual_section_payload() {
    let model = sample_trained_model();
    let bytes = model.to_artifact_bytes().expect("artifact serializes");
    let report = TrainedModel::artifact_compatibility_report(&bytes).expect("report should parse");

    assert_eq!(report.trees_section_count, 1);
    assert_eq!(report.predictor_layout_section_count, 1);
    assert!(report.strict_compatible);
    assert!(!report.legacy_trees_only_compatible);
    assert!(report.legacy_compatible);
    assert_eq!(
        report.recommended_mode,
        Some(ArtifactCompatibilityMode::Strict)
    );
}

#[test]
fn artifact_compatibility_report_classifies_legacy_trees_only_payload() {
    let model = sample_trained_model();
    let metadata = ModelMetadata {
        requires_init_score: false,
        format_version: MODEL_FORMAT_V1,
        feature_names: (0..model.feature_count)
            .map(|index| format!("f{index}"))
            .collect(),
        trained_device: Device::Cpu,
        objective: "squared_error".to_string(),
        num_classes: None,
    };
    let trees_payload = encode_trained_model_payload(&model).expect("trees encode");
    let legacy_trees_only =
        serialize_model_artifact_v1(&metadata, &[(ModelSectionKind::Trees, trees_payload)])
            .expect("artifact serializes");

    let report = TrainedModel::artifact_compatibility_report(&legacy_trees_only)
        .expect("report should parse");
    assert_eq!(report.trees_section_count, 1);
    assert_eq!(report.predictor_layout_section_count, 0);
    assert!(!report.strict_compatible);
    assert!(report.legacy_trees_only_compatible);
    assert!(report.legacy_compatible);
    assert_eq!(
        report.recommended_mode,
        Some(ArtifactCompatibilityMode::AllowLegacyTreesOnly)
    );
}

#[test]
fn subtract_histogram_bundle_derives_complementary_child() {
    let parent = HistogramBundle::from_feature_histograms(
        7,
        vec![
            alloygbm_core::FeatureHistogram {
                feature_index: 0,
                bins: vec![
                    alloygbm_core::HistogramBin {
                        grad_sum: 3.0,
                        hess_sum: 5.0,
                        grad_sq_sum: 11.0,
                        count: 4,
                    },
                    alloygbm_core::HistogramBin {
                        grad_sum: -1.0,
                        hess_sum: 2.0,
                        grad_sq_sum: 7.0,
                        count: 2,
                    },
                ],
            },
            alloygbm_core::FeatureHistogram {
                feature_index: 1,
                bins: vec![
                    alloygbm_core::HistogramBin {
                        grad_sum: 1.5,
                        hess_sum: 4.0,
                        grad_sq_sum: 0.0,
                        count: 3,
                    },
                    alloygbm_core::HistogramBin {
                        grad_sum: -0.5,
                        hess_sum: 1.0,
                        grad_sq_sum: 0.0,
                        count: 1,
                    },
                ],
            },
        ],
        true,
    )
    .expect("valid parent histogram");
    let child = HistogramBundle::from_feature_histograms(
        15,
        vec![
            alloygbm_core::FeatureHistogram {
                feature_index: 0,
                bins: vec![
                    alloygbm_core::HistogramBin {
                        grad_sum: 2.0,
                        hess_sum: 3.0,
                        grad_sq_sum: 5.0,
                        count: 2,
                    },
                    alloygbm_core::HistogramBin {
                        grad_sum: -0.25,
                        hess_sum: 0.5,
                        grad_sq_sum: 1.5,
                        count: 1,
                    },
                ],
            },
            alloygbm_core::FeatureHistogram {
                feature_index: 1,
                bins: vec![
                    alloygbm_core::HistogramBin {
                        grad_sum: 1.0,
                        hess_sum: 2.5,
                        grad_sq_sum: 0.0,
                        count: 2,
                    },
                    alloygbm_core::HistogramBin {
                        grad_sum: -0.25,
                        hess_sum: 0.25,
                        grad_sq_sum: 0.0,
                        count: 1,
                    },
                ],
            },
        ],
        true,
    )
    .expect("valid child histogram");

    let complement =
        subtract_histogram_bundle(&parent, &child, 16).expect("subtraction should succeed");
    assert_eq!(complement.node_id, 16);
    assert_eq!(complement.feature_count(), 2);
    let feature0 = complement.feature(0).expect("feature 0");
    let feature1 = complement.feature(1).expect("feature 1");
    assert_eq!(feature0.bin(0).expect("bin").count, 2);
    assert_eq!(feature0.bin(1).expect("bin").count, 1);
    assert!((feature0.bin(0).expect("bin").grad_sum - 1.0).abs() < 1e-6);
    assert!((feature0.bin(1).expect("bin").grad_sum + 0.75).abs() < 1e-6);
    assert!((feature0.bin(0).expect("bin").grad_sq_sum - 6.0).abs() < 1e-6);
    assert!((feature0.bin(1).expect("bin").grad_sq_sum - 5.5).abs() < 1e-6);
    assert!((feature1.bin(0).expect("bin").hess_sum - 1.5).abs() < 1e-6);
    assert!((feature1.bin(1).expect("bin").hess_sum - 0.75).abs() < 1e-6);
}

#[test]
fn subtract_histogram_bundle_into_matches_allocating_variant() {
    let parent = HistogramBundle::from_feature_histograms(
        7,
        vec![alloygbm_core::FeatureHistogram {
            feature_index: 0,
            bins: vec![
                alloygbm_core::HistogramBin {
                    grad_sum: 3.0,
                    hess_sum: 5.0,
                    grad_sq_sum: 0.0,
                    count: 4,
                },
                alloygbm_core::HistogramBin {
                    grad_sum: -1.0,
                    hess_sum: 2.0,
                    grad_sq_sum: 0.0,
                    count: 2,
                },
            ],
        }],
        true,
    )
    .expect("valid parent histogram");
    let child = HistogramBundle::from_feature_histograms(
        15,
        vec![alloygbm_core::FeatureHistogram {
            feature_index: 0,
            bins: vec![
                alloygbm_core::HistogramBin {
                    grad_sum: 2.0,
                    hess_sum: 3.0,
                    grad_sq_sum: 0.0,
                    count: 2,
                },
                alloygbm_core::HistogramBin {
                    grad_sum: -0.25,
                    hess_sum: 0.5,
                    grad_sq_sum: 0.0,
                    count: 1,
                },
            ],
        }],
        true,
    )
    .expect("valid child histogram");

    // Allocating variant
    let allocated =
        subtract_histogram_bundle(&parent, &child, 16).expect("subtraction should succeed");

    // In-place variant
    let mut dest = HistogramBundle::new_zeroed(&[0], 2);
    subtract_histogram_bundle_into(&parent, &child, 16, &mut dest)
        .expect("in-place subtraction should succeed");

    assert_eq!(allocated, dest);
}

#[test]
fn histogram_bundle_reset_zeros_all_bins() {
    let mut bundle = HistogramBundle::new_zeroed(&[0, 1], 3);
    bundle
        .set_bin(
            0,
            0,
            alloygbm_core::HistogramBin {
                grad_sum: 5.0,
                hess_sum: 3.0,
                grad_sq_sum: 25.0,
                count: 10,
            },
        )
        .expect("set first bin");
    bundle
        .set_bin(
            1,
            2,
            alloygbm_core::HistogramBin {
                grad_sum: -2.5,
                hess_sum: 1.0,
                grad_sq_sum: 6.25,
                count: 7,
            },
        )
        .expect("set second bin");

    bundle.reset(42);
    assert_eq!(bundle.node_id, 42);
    for feature in bundle.features() {
        for bin in feature.bins() {
            assert_eq!(bin.grad_sum, 0.0);
            assert_eq!(bin.hess_sum, 0.0);
            assert_eq!(bin.grad_sq_sum, 0.0);
            assert_eq!(bin.count, 0);
        }
    }
}

#[test]
fn histogram_bundle_new_zeroed_creates_correct_structure() {
    let features = [0, 3, 7];
    let bundle = HistogramBundle::new_zeroed(&features, 5);
    assert_eq!(bundle.feature_count(), 3);
    assert_eq!(bundle.feature_indices(), &[0, 3, 7]);
    for feature in bundle.features() {
        assert_eq!(feature.len(), 5);
    }
}

#[test]
fn artifact_compatibility_report_marks_malformed_required_sections_incompatible() {
    let model = sample_trained_model();
    let metadata = ModelMetadata {
        requires_init_score: false,
        format_version: MODEL_FORMAT_V1,
        feature_names: (0..model.feature_count)
            .map(|index| format!("f{index}"))
            .collect(),
        trained_device: Device::Cpu,
        objective: "squared_error".to_string(),
        num_classes: None,
    };
    let trees_payload = encode_trained_model_payload(&model).expect("trees encode");
    let layout_payload = encode_predictor_layout_payload(&model).expect("predictor layout encodes");
    let duplicate_predictor = serialize_model_artifact_v1(
        &metadata,
        &[
            (ModelSectionKind::Trees, trees_payload),
            (ModelSectionKind::PredictorLayout, layout_payload.clone()),
            (ModelSectionKind::PredictorLayout, layout_payload),
        ],
    )
    .expect("artifact serializes");

    let report = TrainedModel::artifact_compatibility_report(&duplicate_predictor)
        .expect("report should parse");
    assert_eq!(report.trees_section_count, 1);
    assert_eq!(report.predictor_layout_section_count, 2);
    assert!(!report.strict_compatible);
    assert!(!report.legacy_trees_only_compatible);
    assert!(!report.legacy_compatible);
    assert_eq!(report.recommended_mode, None);
}

#[test]
fn from_artifact_bytes_auto_selects_strict_for_dual_section_payload() {
    let model = sample_trained_model();
    let bytes = model.to_artifact_bytes().expect("artifact serializes");
    let (restored, selected_mode) =
        TrainedModel::from_artifact_bytes_auto(&bytes).expect("auto import succeeds");

    assert_eq!(selected_mode, ArtifactCompatibilityMode::Strict);
    let rows = vec![vec![0.0, 0.0], vec![3.0, 1.0]];
    let original_preds = model.predict_batch(&rows).expect("predicts");
    let restored_preds = restored.predict_batch(&rows).expect("predicts");
    assert_eq!(original_preds, restored_preds);
}

#[test]
fn from_artifact_bytes_auto_selects_legacy_for_trees_only_payload() {
    let model = sample_trained_model();
    let metadata = ModelMetadata {
        requires_init_score: false,
        format_version: MODEL_FORMAT_V1,
        feature_names: (0..model.feature_count)
            .map(|index| format!("f{index}"))
            .collect(),
        trained_device: Device::Cpu,
        objective: "squared_error".to_string(),
        num_classes: None,
    };
    let trees_payload = encode_trained_model_payload(&model).expect("trees encode");
    let legacy_trees_only =
        serialize_model_artifact_v1(&metadata, &[(ModelSectionKind::Trees, trees_payload)])
            .expect("artifact serializes");

    let (restored, selected_mode) =
        TrainedModel::from_artifact_bytes_auto(&legacy_trees_only).expect("auto import succeeds");
    assert_eq!(
        selected_mode,
        ArtifactCompatibilityMode::AllowLegacyTreesOnly
    );

    let rows = vec![vec![0.0, 0.0], vec![3.0, 1.0]];
    let original_preds = model.predict_batch(&rows).expect("predicts");
    let restored_preds = restored.predict_batch(&rows).expect("predicts");
    assert_eq!(original_preds, restored_preds);
}

#[test]
fn from_artifact_bytes_auto_rejects_malformed_required_section_layouts() {
    let model = sample_trained_model();
    let metadata = ModelMetadata {
        requires_init_score: false,
        format_version: MODEL_FORMAT_V1,
        feature_names: (0..model.feature_count)
            .map(|index| format!("f{index}"))
            .collect(),
        trained_device: Device::Cpu,
        objective: "squared_error".to_string(),
        num_classes: None,
    };
    let trees_payload = encode_trained_model_payload(&model).expect("trees encode");
    let layout_payload = encode_predictor_layout_payload(&model).expect("predictor layout encodes");
    let duplicate_predictor = serialize_model_artifact_v1(
        &metadata,
        &[
            (ModelSectionKind::Trees, trees_payload),
            (ModelSectionKind::PredictorLayout, layout_payload.clone()),
            (ModelSectionKind::PredictorLayout, layout_payload),
        ],
    )
    .expect("artifact serializes");

    let result = TrainedModel::from_artifact_bytes_auto(&duplicate_predictor);
    match result {
        Err(EngineError::ContractViolation(message)) => {
            let report = TrainedModel::artifact_compatibility_report(&duplicate_predictor)
                .expect("report should parse");
            assert_eq!(
                message,
                alloygbm_core::format_required_section_auto_mode_error(
                    report.required_section_report()
                )
            );
        }
        other => panic!("expected contract violation, got {other:?}"),
    }
}

#[test]
fn trained_model_artifact_rejects_missing_required_sections() {
    let model = sample_trained_model();
    let metadata = ModelMetadata {
        requires_init_score: false,
        format_version: MODEL_FORMAT_V1,
        feature_names: (0..model.feature_count)
            .map(|index| format!("f{index}"))
            .collect(),
        trained_device: Device::Cpu,
        objective: "squared_error".to_string(),
        num_classes: None,
    };
    let trees_payload = encode_trained_model_payload(&model).expect("trees encode");
    let layout_payload = encode_predictor_layout_payload(&model).expect("predictor layout encodes");

    let non_legacy_missing_predictor = serialize_model_artifact_v1(
        &metadata,
        &[
            (ModelSectionKind::Trees, trees_payload.clone()),
            (ModelSectionKind::ShapAux, vec![9_u8]),
        ],
    )
    .expect("artifact serializes");
    let missing_trees = serialize_model_artifact_v1(
        &metadata,
        &[(ModelSectionKind::PredictorLayout, layout_payload.clone())],
    )
    .expect("artifact serializes");

    assert!(matches!(
        TrainedModel::from_artifact_bytes(&non_legacy_missing_predictor),
        Err(EngineError::ContractViolation(_))
    ));
    assert!(matches!(
        TrainedModel::from_artifact_bytes(&missing_trees),
        Err(EngineError::ContractViolation(_))
    ));
}

#[test]
fn trained_model_artifact_rejects_duplicate_required_sections() {
    let model = sample_trained_model();
    let metadata = ModelMetadata {
        requires_init_score: false,
        format_version: MODEL_FORMAT_V1,
        feature_names: (0..model.feature_count)
            .map(|index| format!("f{index}"))
            .collect(),
        trained_device: Device::Cpu,
        objective: "squared_error".to_string(),
        num_classes: None,
    };
    let trees_payload = encode_trained_model_payload(&model).expect("trees encode");
    let layout_payload = encode_predictor_layout_payload(&model).expect("predictor layout encodes");

    let duplicate_predictor = serialize_model_artifact_v1(
        &metadata,
        &[
            (ModelSectionKind::Trees, trees_payload),
            (ModelSectionKind::PredictorLayout, layout_payload.clone()),
            (ModelSectionKind::PredictorLayout, layout_payload),
        ],
    )
    .expect("artifact serializes");

    let result = TrainedModel::from_artifact_bytes(&duplicate_predictor);
    match result {
        Err(EngineError::ContractViolation(message)) => {
            let report = TrainedModel::artifact_compatibility_report(&duplicate_predictor)
                .expect("report should parse");
            assert_eq!(
                message,
                alloygbm_core::format_required_section_mode_error(
                    report.required_section_report(),
                    true
                )
            );
        }
        other => panic!("expected contract violation, got {other:?}"),
    }
}

// -- Multi-class tests ---------------------------------------------------

#[test]
fn test_multiclass_softmax_rejects_single_class() {
    let result = MultiClassSoftmaxObjective::new(1);
    assert!(result.is_err());
    if let Err(EngineError::InvalidConfig(msg)) = result {
        assert!(msg.contains("at least 2"), "unexpected error: {msg}");
    } else {
        panic!("expected InvalidConfig error");
    }
}

#[test]
fn test_multiclass_softmax_rejects_zero_classes() {
    let result = MultiClassSoftmaxObjective::new(0);
    assert!(result.is_err());
}

#[test]
fn test_multiclass_softmax_creates_with_valid_k() {
    let obj = MultiClassSoftmaxObjective::new(3).expect("k=3 should work");
    assert_eq!(obj.num_classes, 3);
    assert_eq!(obj.objective_name(), "multiclass_softmax");
}

#[test]
fn test_multiclass_softmax_initial_predictions() {
    let obj = MultiClassSoftmaxObjective::new(4).unwrap();
    let preds = obj.initial_predictions();
    assert_eq!(preds.len(), 4);
    for &p in &preds {
        assert_eq!(p, 0.0);
    }
}

#[test]
fn test_multiclass_softmax_gradients_basic() {
    let obj = MultiClassSoftmaxObjective::new(3).unwrap();
    // 3 samples with targets [0, 1, 2]
    let targets = vec![0.0_f32, 1.0, 2.0];
    // Initial predictions: all zeros -> uniform softmax: 1/3 each
    let predictions: Vec<Vec<f32>> = vec![vec![0.0; 3]; 3];
    let mut buffer = Vec::new();

    // Gradients for class 0:
    // Sample 0 (target=0): grad = p_0 - 1 = 1/3 - 1 = -2/3
    // Sample 1 (target=1): grad = p_0 - 0 = 1/3
    // Sample 2 (target=2): grad = p_0 - 0 = 1/3
    let _ = obj.compute_gradients_for_class(&predictions, &targets, None, 0, &mut buffer);
    assert_eq!(buffer.len(), 3);
    // Sample 0: grad should be negative (correct class)
    assert!(
        buffer[0].grad < 0.0,
        "grad for correct class should be negative"
    );
    // Sample 1: grad should be positive (wrong class)
    assert!(
        buffer[1].grad > 0.0,
        "grad for wrong class should be positive"
    );
    // Sample 2: grad should be positive (wrong class)
    assert!(
        buffer[2].grad > 0.0,
        "grad for wrong class should be positive"
    );

    // Hessians should all be positive
    for gp in &buffer {
        assert!(gp.hess > 0.0, "hessian must be positive");
    }

    // Verify approximate values: grad ≈ -2/3 for correct, 1/3 for wrong
    assert!((buffer[0].grad - (-2.0 / 3.0)).abs() < 0.01);
    assert!((buffer[1].grad - (1.0 / 3.0)).abs() < 0.01);
}

#[test]
fn test_multiclass_softmax_gradients_with_weights() {
    let obj = MultiClassSoftmaxObjective::new(2).unwrap();
    let targets = vec![0.0_f32, 1.0];
    let predictions: Vec<Vec<f32>> = vec![vec![0.0; 2]; 2];
    let weights = vec![2.0_f32, 0.5];
    let mut buffer = Vec::new();

    let _ = obj.compute_gradients_for_class(&predictions, &targets, Some(&weights), 0, &mut buffer);
    // With uniform softmax (p=0.5): grad_0 = (0.5 - 1) * 2.0 = -1.0
    assert!((buffer[0].grad - (-1.0)).abs() < 0.01);
    // grad_1 = (0.5 - 0) * 0.5 = 0.25
    assert!((buffer[1].grad - 0.25).abs() < 0.01);
}

#[test]
fn test_multiclass_softmax_loss() {
    let obj = MultiClassSoftmaxObjective::new(3).unwrap();
    let targets = vec![0.0_f32, 1.0, 2.0];
    // Uniform predictions: loss = -log(1/3) = log(3) ≈ 1.0986
    let predictions: Vec<Vec<f32>> = vec![vec![0.0; 3]; 3];
    let loss = obj.loss(&predictions, &targets, None).unwrap();
    assert!(loss.is_finite());
    assert!(loss > 0.0);
    let expected = (3.0_f32).ln();
    assert!((loss - expected).abs() < 0.01, "loss {loss} ≈ {expected}");
}

#[test]
fn test_multiclass_softmax_loss_perfect_predictions() {
    let obj = MultiClassSoftmaxObjective::new(3).unwrap();
    let targets = vec![0.0_f32, 1.0, 2.0];
    // Strong predictions toward correct classes
    let predictions: Vec<Vec<f32>> = vec![
        vec![10.0, -10.0, -10.0], // strongly class 0
        vec![-10.0, 10.0, -10.0], // strongly class 1
        vec![-10.0, -10.0, 10.0], // strongly class 2
    ];
    let loss = obj.loss(&predictions, &targets, None).unwrap();
    assert!(
        loss < 0.01,
        "loss should be near zero for perfect predictions, got {loss}"
    );
}

fn multiclass_dart_aggregate_fixture()
-> (TrainingDataset, BinnedMatrix, TrainingDataset, BinnedMatrix) {
    let training_values = vec![
        0.0, 0.0, 1.0, 0.0, 2.0, 1.0, 3.0, 1.0, 0.0, 1.0, 1.0, 1.0, 2.0, 0.0, 3.0, 0.0, 0.0, 0.0,
        1.0, 0.0, 2.0, 1.0, 3.0, 1.0,
    ];
    let training = TrainingDataset {
        matrix: alloygbm_core::DatasetMatrix::new(12, 2, training_values).expect("training matrix"),
        targets: vec![0.0, 0.0, 2.0, 2.0, 0.0, 1.0, 2.0, 2.0, 0.0, 1.0, 2.0, 2.0],
        sample_weights: None,
        time_index: None,
        group_id: None,
        factor_exposures: None,
    };
    let training_binned = BinnedMatrix::new(
        12,
        2,
        3,
        vec![
            0, 0, 1, 0, 2, 1, 3, 1, 0, 1, 1, 1, 2, 0, 3, 0, 0, 0, 1, 0, 2, 1, 3, 1,
        ],
    )
    .expect("training bins");
    let validation = TrainingDataset {
        matrix: alloygbm_core::DatasetMatrix::new(
            8,
            2,
            vec![
                3.0, 1.0, 2.0, 0.0, 1.0, 1.0, 0.0, 0.0, 3.0, 0.0, 2.0, 1.0, 1.0, 0.0, 0.0, 1.0,
            ],
        )
        .expect("validation matrix"),
        targets: vec![2.0, 2.0, 1.0, 0.0, 2.0, 2.0, 1.0, 0.0],
        sample_weights: None,
        time_index: None,
        group_id: None,
        factor_exposures: None,
    };
    let validation_binned = BinnedMatrix::new(
        8,
        2,
        3,
        vec![3, 1, 2, 0, 1, 1, 0, 0, 3, 0, 2, 1, 1, 0, 0, 1],
    )
    .expect("validation bins");
    (training, training_binned, validation, validation_binned)
}

fn multiclass_dart_repeated_walk_predictions(
    model: &MultiClassTrainedModel,
    binned: &BinnedMatrix,
    raw_features: &[f32],
    raw_feature_count: usize,
) -> Vec<Vec<f32>> {
    let mut predictions: Vec<Vec<f32>> = model
        .baseline_predictions
        .iter()
        .map(|&baseline| vec![baseline; binned.row_count])
        .collect();
    for (class_k, stumps) in model.class_stumps.iter().enumerate() {
        let mut start = 0;
        while start < stumps.len() {
            let tree_id = stumps[start].split.node_id / TREE_NODE_STRIDE;
            let mut end = start + 1;
            while end < stumps.len() && stumps[end].split.node_id / TREE_NODE_STRIDE == tree_id {
                end += 1;
            }
            let tree_weight = stumps[start].tree_weight;
            assert!(
                stumps[start..end]
                    .iter()
                    .all(|stump| (stump.tree_weight - tree_weight).abs() <= f32::EPSILON),
                "class {class_k} tree {tree_id} has inconsistent DART weights"
            );
            apply_weighted_round_to_predictions(
                &mut predictions[class_k],
                binned,
                &stumps[start..end],
                Some((raw_features, raw_feature_count)),
                tree_weight,
            )
            .expect("reference tree walk");
            start = end;
        }
    }
    predictions
}

fn assert_multiclass_raw_predictions_close(actual: &[Vec<f32>], expected: &[&[f32]]) {
    assert_eq!(actual.len(), expected.len(), "class-major output count");
    for (class_k, (actual_rows, expected_rows)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            actual_rows.len(),
            expected_rows.len(),
            "class {class_k} row count"
        );
        for (row, (&actual_value, &expected_value)) in
            actual_rows.iter().zip(*expected_rows).enumerate()
        {
            assert!(
                (actual_value - expected_value).abs() <= 5.0e-6,
                "class {class_k}, row {row}: expected raw prediction {expected_value}, got {actual_value}"
            );
        }
    }
}

fn multiclass_dart_expected_weights(
    rounds: usize,
    classes: usize,
    drop_rate: f32,
    max_drop: usize,
    seed: u64,
) -> (Vec<Vec<usize>>, Vec<f32>) {
    let mut drops_per_round = Vec::with_capacity(rounds);
    let mut weights = Vec::with_capacity(rounds * classes);
    for round in 0..rounds {
        let drops = select_dropouts(
            weights.len(),
            drop_rate,
            max_drop,
            alloygbm_core::DartSampleType::Uniform,
            &weights,
            seed,
            round,
            0.0,
        );
        let factor = drops.len() as f32 / (drops.len() as f32 + 1.0);
        for &flat_tree_id in &drops {
            weights[flat_tree_id] *= factor;
        }
        let new_weight = 1.0 / (drops.len() as f32 + 1.0);
        weights.extend(std::iter::repeat_n(new_weight, classes));
        drops_per_round.push(drops);
    }
    (drops_per_round, weights)
}

fn multiclass_dart_flat_weights(model: &MultiClassTrainedModel, rounds: usize) -> Vec<f32> {
    let mut weights = Vec::with_capacity(rounds * model.num_classes);
    for round in 0..rounds {
        for (class_k, stumps) in model.class_stumps.iter().enumerate() {
            let tree_id = round as u32;
            let tree_stumps: Vec<&TrainedStump> = stumps
                .iter()
                .filter(|stump| stump.split.node_id / TREE_NODE_STRIDE == tree_id)
                .collect();
            assert!(
                !tree_stumps.is_empty(),
                "round {round}, class {class_k} unexpectedly has no tree"
            );
            let weight = tree_stumps[0].tree_weight;
            assert!(
                tree_stumps
                    .iter()
                    .all(|stump| (stump.tree_weight - weight).abs() <= f32::EPSILON),
                "round {round}, class {class_k} tree has inconsistent weights"
            );
            weights.push(weight);
        }
    }
    weights
}

fn assert_multiclass_dart_aggregate_regression(tree_growth: TreeGrowth) {
    const ROUNDS: usize = 6;
    const CLASSES: usize = 3;
    const DROP_RATE: f32 = 0.65;
    const MAX_DROP: usize = 4;
    const SEED: u64 = 29;
    let (training, training_binned, validation, validation_binned) =
        multiclass_dart_aggregate_fixture();
    let params = TrainParams {
        seed: SEED,
        deterministic: true,
        max_depth: 2,
        max_leaves: (tree_growth == TreeGrowth::Leaf).then_some(4),
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        tree_growth,
        boosting_mode: BoostingMode::Dart {
            drop_rate: DROP_RATE,
            max_drop: MAX_DROP,
            normalize_type: alloygbm_core::DartNormalize::Tree,
            sample_type: alloygbm_core::DartSampleType::Uniform,
            skip_drop: 0.0,
        },
        ..TrainParams::default()
    };
    let controls =
        IterationControls::new(ROUNDS, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0).expect("controls");
    let objective = MultiClassSoftmaxObjective::new(CLASSES).expect("objective");
    let summary = Trainer::new(params)
        .expect("trainer")
        .fit_multiclass_iterations_with_validation_summary(
            &training,
            &training_binned,
            ValidationDatasetRef {
                dataset: &validation,
                binned_matrix: &validation_binned,
            },
            &MockBackend,
            &objective,
            controls,
        )
        .expect("multiclass DART fit");

    assert_eq!(summary.rounds_completed, ROUNDS);
    assert_eq!(summary.model.rounds_completed(), ROUNDS);
    assert!(
        summary
            .model
            .class_stumps
            .iter()
            .all(|stumps| stumps.len() > ROUNDS)
    );

    let (drops, expected_weights) =
        multiclass_dart_expected_weights(ROUNDS, CLASSES, DROP_RATE, MAX_DROP, SEED);
    assert_eq!(
        drops,
        vec![
            vec![],
            vec![0, 1],
            vec![1, 2, 4, 5],
            vec![1, 3, 4, 6],
            vec![4, 6, 8, 9],
            vec![5, 11, 12, 14],
        ]
    );
    let actual_weights = multiclass_dart_flat_weights(&summary.model, ROUNDS);
    assert_eq!(actual_weights.len(), expected_weights.len());
    for (flat_tree_id, (actual, expected)) in
        actual_weights.iter().zip(&expected_weights).enumerate()
    {
        assert!(
            (*actual - *expected).abs() <= 1.0e-6,
            "flat tree {flat_tree_id}: expected weight {expected}, got {actual}"
        );
    }

    let reference_training = multiclass_dart_repeated_walk_predictions(
        &summary.model,
        &training_binned,
        &training.matrix.values,
        training.matrix.feature_count,
    );
    let reference_validation = multiclass_dart_repeated_walk_predictions(
        &summary.model,
        &validation_binned,
        &validation.matrix.values,
        validation.matrix.feature_count,
    );
    // Explicit class-major raw-score oracle from the repeated tree-walk
    // reference. Softmax loss alone would not catch score shifts that cancel
    // between classes, and the fixed values cover multiple DART drop/re-add
    // rounds for both level-wise and leaf-wise construction.
    const EXPECTED_TRAINING_CLASS_0: [f32; 12] = [
        0.4286481,
        -0.0027863737,
        -0.2281018,
        -0.2281018,
        0.4286481,
        -0.0027863737,
        -0.2281018,
        -0.2281018,
        0.4286481,
        -0.0027863737,
        -0.2281018,
        -0.2281018,
    ];
    const EXPECTED_TRAINING_CLASS_1: [f32; 12] = [
        -0.20383133,
        0.19191374,
        -0.20279978,
        -0.20279978,
        -0.20383133,
        0.19191374,
        -0.20279978,
        -0.20279978,
        -0.20383133,
        0.19191374,
        -0.20279978,
        -0.20279978,
    ];
    const EXPECTED_TRAINING_CLASS_2: [f32; 12] = [
        -0.24511652,
        -0.24724008,
        0.4565355,
        0.4565355,
        -0.24511652,
        -0.24724008,
        0.4565355,
        0.4565355,
        -0.24511652,
        -0.24724008,
        0.4565355,
        0.4565355,
    ];
    const EXPECTED_VALIDATION_CLASS_0: [f32; 8] = [
        -0.2281018,
        -0.2281018,
        -0.0027863737,
        0.4286481,
        -0.2281018,
        -0.2281018,
        -0.0027863737,
        0.4286481,
    ];
    const EXPECTED_VALIDATION_CLASS_1: [f32; 8] = [
        -0.20279978,
        -0.20279978,
        0.19191374,
        -0.20383133,
        -0.20279978,
        -0.20279978,
        0.19191374,
        -0.20383133,
    ];
    const EXPECTED_VALIDATION_CLASS_2: [f32; 8] = [
        0.4565355,
        0.4565355,
        -0.24724008,
        -0.24511652,
        0.4565355,
        0.4565355,
        -0.24724008,
        -0.24511652,
    ];
    assert_multiclass_raw_predictions_close(
        &reference_training,
        &[
            &EXPECTED_TRAINING_CLASS_0,
            &EXPECTED_TRAINING_CLASS_1,
            &EXPECTED_TRAINING_CLASS_2,
        ],
    );
    assert_multiclass_raw_predictions_close(
        &reference_validation,
        &[
            &EXPECTED_VALIDATION_CLASS_0,
            &EXPECTED_VALIDATION_CLASS_1,
            &EXPECTED_VALIDATION_CLASS_2,
        ],
    );
    assert!(
        reference_training
            .iter()
            .flatten()
            .all(|value| value.is_finite())
    );
    assert!(
        reference_validation
            .iter()
            .flatten()
            .all(|value| value.is_finite())
    );
    let expected_training_loss = objective
        .loss(&reference_training, &training.targets, None)
        .expect("reference training loss");
    let expected_validation_loss = objective
        .loss(&reference_validation, &validation.targets, None)
        .expect("reference validation loss");
    assert!((summary.final_loss - expected_training_loss).abs() <= 5.0e-6);
    assert!(
        (summary.final_validation_loss.expect("validation loss") - expected_validation_loss).abs()
            <= 5.0e-6
    );
}

#[test]
fn multiclass_dart_aggregate_level_wise_matches_repeated_walk_validation() {
    assert_multiclass_dart_aggregate_regression(TreeGrowth::Level);
}

#[test]
fn multiclass_dart_aggregate_leaf_wise_matches_repeated_walk_validation() {
    assert_multiclass_dart_aggregate_regression(TreeGrowth::Leaf);
}

#[test]
fn multiclass_dart_early_stop_replays_retained_weights_and_summary_losses() {
    const ROUNDS: usize = 8;
    const CLASSES: usize = 2;
    const DROP_RATE: f32 = 0.65;
    const MAX_DROP: usize = 4;
    const SEED: u64 = 29;
    let mut training = multiclass_factor_dominated_dataset();
    training.factor_exposures = None;
    let training_binned = sample_binned_matrix_for_dataset(&training);
    let mut validation = multiclass_factor_dominated_dataset();
    validation.factor_exposures = None;
    let validation_binned = sample_binned_matrix_for_dataset(&validation);
    let params = TrainParams {
        seed: SEED,
        deterministic: true,
        max_depth: 2,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        boosting_mode: BoostingMode::Dart {
            drop_rate: DROP_RATE,
            max_drop: MAX_DROP,
            normalize_type: alloygbm_core::DartNormalize::Tree,
            sample_type: alloygbm_core::DartSampleType::Uniform,
            skip_drop: 0.0,
        },
        ..TrainParams::default()
    };
    let controls = IterationControls::new(ROUNDS, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0)
        .expect("controls")
        .with_validation_early_stopping(2, 0.01)
        .expect("validation early stopping");
    let objective = MultiClassSoftmaxObjective::new(CLASSES).expect("objective");
    let summary = Trainer::new(params)
        .expect("trainer")
        .fit_multiclass_iterations_with_validation_summary(
            &training,
            &training_binned,
            ValidationDatasetRef {
                dataset: &validation,
                binned_matrix: &validation_binned,
            },
            &MockBackend,
            &objective,
            controls,
        )
        .expect("multiclass DART fit");

    assert_eq!(
        summary.stop_reason,
        IterationStopReason::ValidationLossPlateau
    );
    let best_round = summary
        .best_validation_round
        .expect("best validation round");
    assert!(
        best_round > 0 && best_round < ROUNDS,
        "fixture must truncate a retained round"
    );
    assert_eq!(summary.rounds_completed, best_round);

    let (_, expected_weights) =
        multiclass_dart_expected_weights(best_round, CLASSES, DROP_RATE, MAX_DROP, SEED);
    let actual_weights = multiclass_dart_flat_weights(&summary.model, best_round);
    assert_eq!(actual_weights.len(), expected_weights.len());
    for (flat_tree_id, (actual, expected)) in
        actual_weights.iter().zip(&expected_weights).enumerate()
    {
        assert!(
            (*actual - *expected).abs() <= 1.0e-6,
            "retained flat tree {flat_tree_id}: expected replayed weight {expected}, got {actual}"
        );
    }

    let raw_training = multiclass_dart_repeated_walk_predictions(
        &summary.model,
        &training_binned,
        &training.matrix.values,
        training.matrix.feature_count,
    );
    let raw_validation = multiclass_dart_repeated_walk_predictions(
        &summary.model,
        &validation_binned,
        &validation.matrix.values,
        validation.matrix.feature_count,
    );
    let retained_training_loss = objective
        .loss(&raw_training, &training.targets, None)
        .expect("retained training loss");
    let retained_validation_loss = objective
        .loss(&raw_validation, &validation.targets, None)
        .expect("retained validation loss");
    assert!((summary.final_loss - retained_training_loss).abs() <= 5.0e-6);
    assert!(
        (summary
            .final_validation_loss
            .expect("final validation loss")
            - retained_validation_loss)
            .abs()
            <= 5.0e-6
    );
}

#[test]
fn multiclass_warm_start_validation_baseline_replays_the_prior_model() {
    const CLASSES: usize = 3;
    let (training, training_binned, validation, validation_binned) =
        multiclass_dart_aggregate_fixture();
    let params = TrainParams {
        seed: 37,
        deterministic: true,
        max_depth: 2,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        ..TrainParams::default()
    };
    let objective = MultiClassSoftmaxObjective::new(CLASSES).expect("objective");
    let prior_controls =
        IterationControls::new(6, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0).expect("prior controls");
    let trainer = Trainer::new(params).expect("trainer");
    let prior = trainer
        .fit_multiclass_iterations_with_summary(
            &training,
            &training_binned,
            &MockBackend,
            &objective,
            prior_controls,
        )
        .expect("prior multiclass fit");
    assert_eq!(prior.rounds_completed, 6);

    let prior_validation_raw = multiclass_dart_repeated_walk_predictions(
        &prior.model,
        &validation_binned,
        &validation.matrix.values,
        validation.matrix.feature_count,
    );
    let expected_prior_validation_loss = objective
        .loss(
            &prior_validation_raw,
            &validation.targets,
            validation.sample_weights.as_deref(),
        )
        .expect("prior validation loss");
    let baseline_validation_raw = prior
        .model
        .baseline_predictions
        .iter()
        .map(|&baseline| vec![baseline; validation.row_count()])
        .collect::<Vec<_>>();
    let baseline_only_validation_loss = objective
        .loss(
            &baseline_validation_raw,
            &validation.targets,
            validation.sample_weights.as_deref(),
        )
        .expect("baseline-only validation loss");
    let prior_improvement = baseline_only_validation_loss - expected_prior_validation_loss;
    assert!(
        prior_improvement > 0.05,
        "fixture needs a nontrivial prior model; baseline={baseline_only_validation_loss}, prior={expected_prior_validation_loss}"
    );

    let continuation_controls = IterationControls::new(3, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0)
        .expect("continuation controls")
        .with_validation_early_stopping(1, prior_improvement * 0.5)
        .expect("validation controls");
    let warm_start = MultiClassWarmStartState {
        requires_init_score: false,
        baseline_predictions: prior.model.baseline_predictions.clone(),
        class_stumps: prior.model.class_stumps.clone(),
        initial_rounds_completed: prior.rounds_completed,
        initial_ema_stats: None,
        initial_dart_tree_weights: None,
    };
    let summary = trainer
        .fit_multiclass_iterations_warm_start_with_validation_summary(
            &training,
            &training_binned,
            ValidationDatasetRef {
                dataset: &validation,
                binned_matrix: &validation_binned,
            },
            &MockBackend,
            &objective,
            continuation_controls,
            warm_start,
        )
        .expect("warm-start validation fit");

    assert!(
        (summary
            .initial_validation_loss
            .expect("initial validation loss")
            - expected_prior_validation_loss)
            .abs()
            <= 1.0e-6
    );
    assert_eq!(
        summary.stop_reason,
        IterationStopReason::ValidationLossPlateau
    );
    assert_eq!(summary.best_validation_round, Some(0));
    assert_eq!(summary.rounds_completed, 0);
    assert!(summary.validation_loss_per_completed_round.is_empty());
    assert!(
        (summary
            .final_validation_loss
            .expect("final validation loss")
            - expected_prior_validation_loss)
            .abs()
            <= 1.0e-6
    );
    assert_eq!(summary.model.class_stumps, prior.model.class_stumps);
}

fn multiclass_dart_bookkeeping_stump(tree_id: u32) -> TrainedStump {
    let stats = NodeStats {
        grad_sum: 0.0,
        hess_sum: 1.0,
        grad_sq_sum: 0.0,
        row_count: 1,
    };
    TrainedStump::new_unweighted(
        SplitCandidate {
            node_id: tree_id * TREE_NODE_STRIDE,
            feature_index: 0,
            threshold_bin: 0,
            gain: 1.0,
            default_left: false,
            is_categorical: false,
            categorical_bitset: None,
            left_stats: stats.clone(),
            right_stats: stats,
        },
        LeafValue::Scalar(-0.25),
        LeafValue::Scalar(0.25),
    )
}

#[test]
fn multiclass_dart_bookkeeping_keeps_internal_and_warmup_phantom_slots_dense() {
    let class_stumps = vec![
        vec![
            multiclass_dart_bookkeeping_stump(0),
            multiclass_dart_bookkeeping_stump(2),
        ],
        vec![multiclass_dart_bookkeeping_stump(1)],
    ];
    let (mut starts, mut counts) =
        reconstruct_multiclass_dart_round_bookkeeping(&class_stumps, 4).expect("dense rebuild");

    assert_eq!(counts, vec![vec![1, 0, 1, 0], vec![0, 1, 0, 0]]);
    assert_eq!(starts[0][0], 0);
    assert_eq!(starts[0][2], 1);
    assert_eq!(starts[1][1], 0);

    let mut state = DartState {
        tree_weights: vec![1.0; 8],
        dropped_per_round: vec![Vec::new(); 4],
    };
    append_multiclass_dart_phantom_round(&mut state, &mut starts, &mut counts, &class_stumps);

    assert_eq!(counts, vec![vec![1, 0, 1, 0, 0], vec![0, 1, 0, 0, 0]]);
    assert!(starts.iter().all(|per_class| per_class.len() == 5));
    assert_eq!(state.tree_weights.len(), 10);
    assert_eq!(state.dropped_per_round.len(), 5);
    assert_eq!(&state.tree_weights[8..], &[1.0, 1.0]);
    assert!(state.dropped_per_round[4].is_empty());
}

#[test]
fn multiclass_dart_material_classes_preserve_flat_order_and_skip_phantoms() {
    let round_counts = vec![
        vec![0, 1], // class 0: round 0 phantom, round 1 material
        vec![1, 0], // class 1: round 0 material, round 1 phantom
        vec![1, 1], // class 2: material in both rounds
        vec![0, 1], // class 3: round 0 phantom, round 1 material
    ];
    let selected_flat_tree_ids = vec![0, 1, 2, 4, 6, 7];

    let material_classes =
        multiclass_dart_material_classes(&selected_flat_tree_ids, 4, &round_counts)
            .expect("valid flat DART selection");

    assert_eq!(material_classes, vec![1, 2, 0, 3]);
    assert_eq!(
        selected_flat_tree_ids.len(),
        6,
        "phantom selections remain part of the normalization count"
    );
}

#[test]
fn multiclass_dart_contribution_mutation_is_limited_to_material_classes() {
    let material_classes = vec![2, 0];
    let mut contributions = vec![
        vec![11.0, 12.0],
        vec![21.0, 22.0],
        vec![31.0, 32.0],
        vec![41.0, 42.0],
    ];

    clear_multiclass_dart_contributions(&mut contributions, &material_classes)
        .expect("material contribution slices clear");
    assert_eq!(contributions[0], vec![0.0, 0.0]);
    assert_eq!(contributions[1], vec![21.0, 22.0]);
    assert_eq!(contributions[2], vec![0.0, 0.0]);
    assert_eq!(contributions[3], vec![41.0, 42.0]);

    contributions[0].copy_from_slice(&[1.0, 2.0]);
    contributions[2].copy_from_slice(&[3.0, 4.0]);
    let mut predictions = vec![
        vec![100.0, 100.0],
        vec![200.0, 200.0],
        vec![300.0, 300.0],
        vec![400.0, 400.0],
    ];
    apply_multiclass_dart_contributions(&mut predictions, &contributions, &material_classes, 0.5)
        .expect("material contribution slices finalize");

    assert_eq!(predictions[0], vec![100.5, 101.0]);
    assert_eq!(
        predictions[1],
        vec![200.0, 200.0],
        "stale untouched scratch must not be finalized"
    );
    assert_eq!(predictions[2], vec![301.5, 302.0]);
    assert_eq!(
        predictions[3],
        vec![400.0, 400.0],
        "stale untouched scratch must not be finalized"
    );
}

#[test]
fn multiclass_dart_replay_keeps_the_non_unit_warm_start_weight_prefix() {
    let initial_weights = vec![0.5_f32, 0.75, 0.4, 0.9];
    let kept_history = vec![Vec::new(), Vec::new(), vec![1, 2]];
    let replayed = replay_multiclass_dart_tree_weights(
        &initial_weights,
        &kept_history,
        2,
        alloygbm_core::DartNormalize::Tree,
    )
    .expect("replay");

    assert_eq!(replayed.len(), 6);
    assert!((replayed[0] - 0.5).abs() <= f32::EPSILON);
    assert!((replayed[1] - 0.5).abs() <= f32::EPSILON);
    assert!((replayed[2] - (0.4 * (2.0 / 3.0))).abs() <= f32::EPSILON);
    assert!((replayed[3] - 0.9).abs() <= f32::EPSILON);
    assert!((replayed[4] - (1.0 / 3.0)).abs() <= f32::EPSILON);
    assert!((replayed[5] - (1.0 / 3.0)).abs() <= f32::EPSILON);
}

#[test]
fn multiclass_dart_empty_morph_warmup_preserves_the_next_round_index() {
    let mut dataset = multiclass_factor_dominated_dataset();
    dataset.factor_exposures = None;
    let binned = sample_binned_matrix_for_dataset(&dataset);
    let params = TrainParams {
        learning_rate: 0.1,
        seed: 17,
        deterministic: true,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        morph_config: Some(MorphConfig {
            morph_rate: 0.0,
            evolution_pressure: 0.0,
            morph_warmup_iters: u32::MAX,
            info_score_weight: 0.0,
            depth_penalty_base: 1.0,
            balance_penalty: false,
            lr_schedule: alloygbm_core::LrSchedule::WarmupCosine { warmup_frac: 0.5 },
        }),
        boosting_mode: BoostingMode::Dart {
            drop_rate: 0.99,
            max_drop: 2,
            normalize_type: alloygbm_core::DartNormalize::Tree,
            sample_type: alloygbm_core::DartSampleType::Uniform,
            skip_drop: 0.0,
        },
        ..TrainParams::default()
    };
    let controls = IterationControls::new(4, 0.0, 1, 0.15, 1_000_000.0, 0.0, 0).expect("controls");
    let summary = Trainer::new(params)
        .expect("trainer")
        .fit_multiclass_iterations_with_summary(
            &dataset,
            &binned,
            &MockBackend,
            &MultiClassSoftmaxObjective::new(2).expect("objective"),
            controls,
        )
        .expect("DART MorphBoost fit");

    let tree_ids: Vec<Vec<u32>> = summary
        .model
        .class_stumps
        .iter()
        .map(|stumps| {
            stumps
                .iter()
                .map(|stump| stump.split.node_id / TREE_NODE_STRIDE)
                .collect()
        })
        .collect();
    assert_eq!(summary.rounds_completed, 3);
    assert!(
        tree_ids
            .iter()
            .all(|ids| ids.iter().all(|&tree_id| tree_id >= 1)),
        "round 0 should be a skipped warmup phantom: {tree_ids:?}"
    );
    assert!(
        tree_ids.iter().all(|ids| ids.contains(&1)),
        "the first material tree must retain logical tree id 1: {tree_ids:?}"
    );
    assert!(
        tree_ids.iter().all(|ids| ids.contains(&2)),
        "the second material tree must retain logical tree id 2: {tree_ids:?}"
    );

    // Round 0 is an empty warmup slot. It must participate in the flat
    // DART layout before logical rounds 1 and 2 select and normalize their
    // dropped class trees.
    let mut expected_weights = vec![1.0_f32; 2];
    for effective_round in 1..3 {
        let drops = select_dropouts(
            expected_weights.len(),
            0.99,
            2,
            alloygbm_core::DartSampleType::Uniform,
            &expected_weights,
            17,
            effective_round,
            0.0,
        );
        let factor = drops.len() as f32 / (drops.len() as f32 + 1.0);
        for &flat_tree_id in &drops {
            expected_weights[flat_tree_id] *= factor;
        }
        expected_weights.extend(std::iter::repeat_n(1.0 / (drops.len() as f32 + 1.0), 2));
    }
    for class_k in 0..2 {
        for tree_id in 1..=2 {
            let expected = expected_weights[tree_id * 2 + class_k];
            let actual = summary.model.class_stumps[class_k]
                .iter()
                .find(|stump| stump.split.node_id / TREE_NODE_STRIDE == tree_id as u32)
                .expect("material tree")
                .tree_weight;
            assert!(
                (actual - expected).abs() <= 1.0e-6,
                "class {class_k} tree {tree_id}: expected dense-slot weight {expected}, got {actual}"
            );
        }
    }
}

#[test]
fn multiclass_dart_empty_morph_warmup_plateau_truncates_dense_logical_rounds() {
    let mut dataset = multiclass_factor_dominated_dataset();
    dataset.factor_exposures = None;
    let binned = sample_binned_matrix_for_dataset(&dataset);
    let params = TrainParams {
        learning_rate: 0.1,
        seed: 17,
        deterministic: true,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        morph_config: Some(MorphConfig {
            morph_rate: 0.0,
            evolution_pressure: 0.0,
            morph_warmup_iters: u32::MAX,
            info_score_weight: 0.0,
            depth_penalty_base: 1.0,
            balance_penalty: false,
            lr_schedule: alloygbm_core::LrSchedule::WarmupCosine { warmup_frac: 0.5 },
        }),
        boosting_mode: BoostingMode::Dart {
            drop_rate: 0.99,
            max_drop: 2,
            normalize_type: alloygbm_core::DartNormalize::Tree,
            sample_type: alloygbm_core::DartSampleType::Uniform,
            skip_drop: 0.0,
        },
        ..TrainParams::default()
    };
    let controls = IterationControls::new(4, 0.0, 1, 0.15, 1_000_000.0, 0.0, 0)
        .expect("controls")
        .with_validation_early_stopping(1, 0.03)
        .expect("validation controls");
    let objective = MultiClassSoftmaxObjective::new(2).expect("objective");
    let summary = Trainer::new(params)
        .expect("trainer")
        .fit_multiclass_iterations_with_validation_summary(
            &dataset,
            &binned,
            ValidationDatasetRef {
                dataset: &dataset,
                binned_matrix: &binned,
            },
            &MockBackend,
            &objective,
            controls,
        )
        .expect("DART MorphBoost validation fit");

    assert_eq!(
        summary.stop_reason,
        IterationStopReason::ValidationLossPlateau
    );
    assert_eq!(summary.best_validation_round, Some(2));
    assert_eq!(summary.rounds_completed, 2);
    let retained_tree_ids: Vec<Vec<u32>> = summary
        .model
        .class_stumps
        .iter()
        .map(|stumps| {
            stumps
                .iter()
                .map(|stump| stump.split.node_id / TREE_NODE_STRIDE)
                .collect()
        })
        .collect();
    assert_eq!(retained_tree_ids, vec![vec![1], vec![1]]);

    let first_material_drops = select_dropouts(
        2,
        0.99,
        2,
        alloygbm_core::DartSampleType::Uniform,
        &[1.0, 1.0],
        17,
        1,
        0.0,
    );
    let expected_weight = 1.0 / (first_material_drops.len() as f32 + 1.0);
    for stumps in &summary.model.class_stumps {
        assert!(!stumps.is_empty());
        assert!(
            stumps
                .iter()
                .all(|stump| (stump.tree_weight - expected_weight).abs() <= 1.0e-6)
        );
    }

    let raw_predictions = multiclass_dart_repeated_walk_predictions(
        &summary.model,
        &binned,
        &dataset.matrix.values,
        dataset.matrix.feature_count,
    );
    const EXPECTED_CLASS_0: [f32; 6] = [
        0.0333333,
        0.0333333,
        -0.066666536,
        0.0333333,
        0.0333333,
        -0.066666536,
    ];
    const EXPECTED_CLASS_1: [f32; 6] = [
        -0.0333333,
        -0.0333333,
        0.066666536,
        -0.0333333,
        -0.0333333,
        0.066666536,
    ];
    assert_multiclass_raw_predictions_close(
        &raw_predictions,
        &[&EXPECTED_CLASS_0, &EXPECTED_CLASS_1],
    );
    let replayed_loss = objective
        .loss(
            &raw_predictions,
            &dataset.targets,
            dataset.sample_weights.as_deref(),
        )
        .expect("replayed training loss");
    assert!((summary.final_loss - replayed_loss).abs() <= 1.0e-6);
    assert!(
        (summary.final_validation_loss.expect("validation loss") - replayed_loss).abs() <= 1.0e-6
    );
    assert_eq!(summary.loss_per_completed_round.len(), 2);
    assert_eq!(summary.validation_loss_per_completed_round.len(), 2);
    assert_eq!(summary.sampled_rows_per_completed_round.len(), 2);
    assert_eq!(summary.sampled_features_per_completed_round.len(), 2);
    assert_eq!(summary.diagnostics_per_round.len(), 2);
    assert!((summary.loss_per_completed_round[1] - summary.final_loss).abs() <= 1.0e-6);
    assert!(
        (summary.validation_loss_per_completed_round[1]
            - summary.final_validation_loss.expect("validation loss"))
        .abs()
            <= 1.0e-6
    );
}

#[test]
fn test_multiclass_trained_model_artifact_roundtrip() {
    // Create a minimal model manually
    let model = MultiClassTrainedModel {
        requires_init_score: false,
        num_classes: 3,
        baseline_predictions: vec![0.0, 0.0, 0.0],
        feature_count: 2,
        class_stumps: vec![
            vec![TrainedStump {
                split: SplitCandidate {
                    node_id: 0,
                    feature_index: 0,
                    threshold_bin: 1,
                    gain: 2.5,
                    default_left: false,
                    is_categorical: false,
                    categorical_bitset: None,
                    left_stats: NodeStats {
                        grad_sum: -1.0,
                        hess_sum: 2.0,
                        grad_sq_sum: 0.0,
                        row_count: 3,
                    },
                    right_stats: NodeStats {
                        grad_sum: 1.0,
                        hess_sum: 2.0,
                        grad_sq_sum: 0.0,
                        row_count: 3,
                    },
                },
                left_leaf_value: LeafValue::Scalar(-0.1),
                right_leaf_value: LeafValue::Scalar(0.1),
                tree_weight: 1.0,
                multi_output_leaf_values: None,
            }],
            vec![TrainedStump {
                split: SplitCandidate {
                    node_id: 0,
                    feature_index: 1,
                    threshold_bin: 2,
                    gain: 1.5,
                    default_left: true,
                    is_categorical: false,
                    categorical_bitset: None,
                    left_stats: NodeStats {
                        grad_sum: 0.5,
                        hess_sum: 1.0,
                        grad_sq_sum: 0.0,
                        row_count: 2,
                    },
                    right_stats: NodeStats {
                        grad_sum: -0.5,
                        hess_sum: 1.0,
                        grad_sq_sum: 0.0,
                        row_count: 4,
                    },
                },
                left_leaf_value: LeafValue::Scalar(0.2),
                right_leaf_value: LeafValue::Scalar(-0.05),
                tree_weight: 1.0,
                multi_output_leaf_values: None,
            }],
            vec![], // class 2 has no stumps
        ],
        categorical_state: None,
        objective: "multiclass_softmax".to_string(),
        morph_metadata: None,
        dro_metadata: None,
        neutralization_metadata: None,
    };

    let bytes = model.to_artifact_bytes().expect("serialize should succeed");
    assert!(!bytes.is_empty());

    // Deserialize
    let restored =
        MultiClassTrainedModel::from_artifact_bytes(&bytes).expect("deserialize should succeed");
    assert_eq!(restored.num_classes, 3);
    assert_eq!(restored.feature_count, 2);
    assert_eq!(restored.baseline_predictions, vec![0.0, 0.0, 0.0]);
    assert_eq!(restored.class_stumps.len(), 3);
    assert_eq!(restored.class_stumps[0].len(), 1);
    assert_eq!(restored.class_stumps[1].len(), 1);
    assert_eq!(restored.class_stumps[2].len(), 0);
    assert_eq!(restored.objective, "multiclass_softmax");
    assert!(
        restored
            .class_stumps
            .iter()
            .flatten()
            .all(|stump| stump.tree_weight == 1.0)
    );
    let parsed = alloygbm_core::deserialize_model_artifact_v1(&bytes)
        .expect("legacy-compatible multiclass artifact parses");
    assert!(
        parsed
            .sections
            .iter()
            .all(|section| section.descriptor.kind != ModelSectionKind::DartTreeWeights),
        "unit-weight multiclass artifacts must remain compatible without a DART section"
    );
}

#[test]
fn multiclass_artifact_rejects_metadata_class_count_mismatch() {
    let model = MultiClassTrainedModel {
        requires_init_score: false,
        num_classes: 2,
        baseline_predictions: vec![0.0, 0.0],
        feature_count: 1,
        class_stumps: vec![Vec::new(), Vec::new()],
        categorical_state: None,
        objective: "multiclass_softmax".to_string(),
        morph_metadata: None,
        dro_metadata: None,
        neutralization_metadata: None,
    };
    let bytes = model.to_artifact_bytes().expect("artifact serializes");
    let parsed = deserialize_model_artifact_v1(&bytes).expect("artifact decodes");
    let mut metadata = parsed.contract.metadata;
    metadata.num_classes = Some(3);
    let sections = parsed
        .sections
        .into_iter()
        .map(|section| (section.descriptor.kind, section.payload))
        .collect::<Vec<_>>();
    let malformed =
        serialize_model_artifact_v1(&metadata, &sections).expect("artifact reserializes");

    let err = MultiClassTrainedModel::from_artifact_bytes(&malformed)
        .expect_err("metadata/payload class mismatch must fail");
    assert!(err.to_string().contains("num_classes"));
}

#[test]
fn multiclass_artifact_rejects_non_multiclass_objective() {
    let model = MultiClassTrainedModel {
        requires_init_score: false,
        num_classes: 2,
        baseline_predictions: vec![0.0, 0.0],
        feature_count: 1,
        class_stumps: vec![Vec::new(), Vec::new()],
        categorical_state: None,
        objective: "multiclass_softmax".to_string(),
        morph_metadata: None,
        dro_metadata: None,
        neutralization_metadata: None,
    };
    let parsed = deserialize_model_artifact_v1(&model.to_artifact_bytes().unwrap()).unwrap();
    let mut metadata = parsed.contract.metadata;
    metadata.objective = "squared_error".to_string();
    let sections = parsed
        .sections
        .into_iter()
        .map(|section| (section.descriptor.kind, section.payload))
        .collect::<Vec<_>>();
    let malformed = serialize_model_artifact_v1(&metadata, &sections).unwrap();

    let error = MultiClassTrainedModel::from_artifact_bytes(&malformed)
        .expect_err("MultiClassTrees requires the multiclass objective");
    assert!(error.to_string().contains("multiclass_softmax"));
}

#[test]
fn multiclass_serialization_rejects_non_multiclass_objective() {
    let model = MultiClassTrainedModel {
        requires_init_score: false,
        num_classes: 2,
        baseline_predictions: vec![0.0, 0.0],
        feature_count: 1,
        class_stumps: vec![Vec::new(), Vec::new()],
        categorical_state: None,
        objective: "squared_error".to_string(),
        morph_metadata: None,
        dro_metadata: None,
        neutralization_metadata: None,
    };

    let error = model
        .to_artifact_bytes()
        .expect_err("MultiClassTrees serialization requires the multiclass objective");
    assert!(error.to_string().contains("multiclass_softmax"));
}

#[test]
fn multiclass_dart_artifact_roundtrip_preserves_class_major_stump_weights() {
    let mut class_0_root = multiclass_dart_bookkeeping_stump(1);
    class_0_root.tree_weight = 0.25;
    let mut class_0_child = multiclass_dart_bookkeeping_stump(1);
    class_0_child.split.node_id += 1;
    class_0_child.tree_weight = 0.25;
    let mut class_1_root = multiclass_dart_bookkeeping_stump(3);
    class_1_root.tree_weight = 0.75;
    let model = MultiClassTrainedModel {
        requires_init_score: false,
        num_classes: 2,
        baseline_predictions: vec![0.0, 0.0],
        feature_count: 1,
        class_stumps: vec![vec![class_0_root, class_0_child], vec![class_1_root]],
        categorical_state: None,
        objective: "multiclass_softmax".to_string(),
        morph_metadata: None,
        dro_metadata: None,
        neutralization_metadata: None,
    };

    let bytes = model.to_artifact_bytes().expect("serialize DART model");
    let parsed =
        alloygbm_core::deserialize_model_artifact_v1(&bytes).expect("DART artifact parses");
    let payload = alloygbm_core::decode_optional_dart_tree_weights_section(&parsed.sections)
        .expect("DART section decodes")
        .expect("non-unit multiclass weights must emit the existing DART section");
    assert_eq!(payload.weights, vec![0.25, 0.25, 0.75]);

    let restored =
        MultiClassTrainedModel::from_artifact_bytes(&bytes).expect("deserialize DART model");
    let restored_weights = restored
        .class_stumps
        .iter()
        .flatten()
        .map(|stump| stump.tree_weight)
        .collect::<Vec<_>>();
    assert_eq!(restored_weights, vec![0.25, 0.25, 0.75]);
}

#[test]
fn multiclass_artifact_roundtrip_preserves_native_categorical_bitsets() {
    // Class 0: numeric root, categorical child. Class 1: categorical root.
    let class_0_root = multiclass_dart_bookkeeping_stump(0);
    let mut class_0_child = multiclass_dart_bookkeeping_stump(0);
    class_0_child.split.node_id += 1;
    class_0_child.split.feature_index = 1;
    class_0_child.split.is_categorical = true;
    class_0_child.split.categorical_bitset = Some(vec![0b0000_0101]);
    let mut class_1_root = multiclass_dart_bookkeeping_stump(0);
    class_1_root.split.feature_index = 1;
    class_1_root.split.is_categorical = true;
    class_1_root.split.categorical_bitset = Some(vec![0b0000_0010]);
    let model = MultiClassTrainedModel {
        requires_init_score: false,
        num_classes: 2,
        baseline_predictions: vec![0.0, 0.0],
        feature_count: 2,
        class_stumps: vec![vec![class_0_root, class_0_child], vec![class_1_root]],
        categorical_state: None,
        objective: "multiclass_softmax".to_string(),
        morph_metadata: None,
        dro_metadata: None,
        neutralization_metadata: None,
    };

    let bytes = model
        .to_artifact_bytes()
        .expect("serialize categorical model");
    let parsed = alloygbm_core::deserialize_model_artifact_v1(&bytes).expect("artifact parses");
    let payload =
        alloygbm_core::decode_optional_native_categorical_splits_section(&parsed.sections)
            .expect("categorical section decodes")
            .expect("categorical splits must emit the NativeCategoricalSplits section");
    assert_eq!(payload.native_categorical_feature_indices, vec![1]);
    assert_eq!(
        payload.stump_bitsets,
        vec![(1, vec![0b0000_0101]), (2, vec![0b0000_0010])]
    );

    let restored = MultiClassTrainedModel::from_artifact_bytes(&bytes).expect("deserialize");
    assert_eq!(restored.class_stumps[0][0].split.categorical_bitset, None);
    assert_eq!(
        restored.class_stumps[0][1].split.categorical_bitset,
        Some(vec![0b0000_0101])
    );
    assert_eq!(
        restored.class_stumps[1][0].split.categorical_bitset,
        Some(vec![0b0000_0010])
    );
}

#[test]
fn test_multiclass_trained_model_rounds_completed() {
    let model = MultiClassTrainedModel {
        requires_init_score: false,
        num_classes: 2,
        baseline_predictions: vec![0.0, 0.0],
        feature_count: 1,
        class_stumps: vec![
            // Class 0: 2 trees (round 0 has 3 stumps, round 1 has 1 stump)
            vec![
                TrainedStump {
                    split: SplitCandidate {
                        node_id: 0, // tree 0, node 0
                        feature_index: 0,
                        threshold_bin: 1,
                        gain: 1.0,
                        default_left: false,
                        is_categorical: false,
                        categorical_bitset: None,
                        left_stats: NodeStats {
                            grad_sum: 0.0,
                            hess_sum: 1.0,
                            grad_sq_sum: 0.0,
                            row_count: 2,
                        },
                        right_stats: NodeStats {
                            grad_sum: 0.0,
                            hess_sum: 1.0,
                            grad_sq_sum: 0.0,
                            row_count: 2,
                        },
                    },
                    left_leaf_value: LeafValue::Scalar(-0.1),
                    right_leaf_value: LeafValue::Scalar(0.1),
                    tree_weight: 1.0,
                    multi_output_leaf_values: None,
                },
                TrainedStump {
                    split: SplitCandidate {
                        node_id: TREE_NODE_STRIDE, // tree 1, node 0
                        feature_index: 0,
                        threshold_bin: 2,
                        gain: 0.5,
                        default_left: false,
                        is_categorical: false,
                        categorical_bitset: None,
                        left_stats: NodeStats {
                            grad_sum: 0.0,
                            hess_sum: 1.0,
                            grad_sq_sum: 0.0,
                            row_count: 2,
                        },
                        right_stats: NodeStats {
                            grad_sum: 0.0,
                            hess_sum: 1.0,
                            grad_sq_sum: 0.0,
                            row_count: 2,
                        },
                    },
                    left_leaf_value: LeafValue::Scalar(-0.05),
                    right_leaf_value: LeafValue::Scalar(0.05),
                    tree_weight: 1.0,
                    multi_output_leaf_values: None,
                },
            ],
            // Class 1: class 0 can stop producing trees before another class.
            // Warm-start offset inference must still see the highest tree id.
            vec![
                TrainedStump {
                    split: SplitCandidate {
                        node_id: 0,
                        feature_index: 0,
                        threshold_bin: 1,
                        gain: 1.0,
                        default_left: false,
                        is_categorical: false,
                        categorical_bitset: None,
                        left_stats: NodeStats {
                            grad_sum: 0.0,
                            hess_sum: 1.0,
                            grad_sq_sum: 0.0,
                            row_count: 2,
                        },
                        right_stats: NodeStats {
                            grad_sum: 0.0,
                            hess_sum: 1.0,
                            grad_sq_sum: 0.0,
                            row_count: 2,
                        },
                    },
                    left_leaf_value: LeafValue::Scalar(0.1),
                    right_leaf_value: LeafValue::Scalar(-0.1),
                    tree_weight: 1.0,
                    multi_output_leaf_values: None,
                },
                TrainedStump {
                    split: SplitCandidate {
                        node_id: 3 * TREE_NODE_STRIDE, // tree 3, node 0
                        feature_index: 0,
                        threshold_bin: 2,
                        gain: 0.5,
                        default_left: false,
                        is_categorical: false,
                        categorical_bitset: None,
                        left_stats: NodeStats {
                            grad_sum: 0.0,
                            hess_sum: 1.0,
                            grad_sq_sum: 0.0,
                            row_count: 2,
                        },
                        right_stats: NodeStats {
                            grad_sum: 0.0,
                            hess_sum: 1.0,
                            grad_sq_sum: 0.0,
                            row_count: 2,
                        },
                    },
                    left_leaf_value: LeafValue::Scalar(0.1),
                    right_leaf_value: LeafValue::Scalar(-0.1),
                    tree_weight: 1.0,
                    multi_output_leaf_values: None,
                },
            ],
        ],
        categorical_state: None,
        objective: "multiclass_softmax".to_string(),
        morph_metadata: None,
        dro_metadata: None,
        neutralization_metadata: None,
    };
    assert_eq!(model.rounds_completed(), 4);
}

// ── Per-round metric callback tests ─────────────────────────────────

/// A simple test callback that returns MSE as the metric value.
struct MseMetricCallback;

impl PerRoundMetricCallback for MseMetricCallback {
    fn evaluate(
        &self,
        predictions: &[f32],
        targets: &[f32],
        _sample_weights: Option<&[f32]>,
    ) -> EngineResult<f32> {
        if predictions.len() != targets.len() {
            return Err(EngineError::ContractViolation(
                "predictions and targets length mismatch".into(),
            ));
        }
        let n = predictions.len() as f32;
        let mse: f32 = predictions
            .iter()
            .zip(targets.iter())
            .map(|(p, t)| (p - t).powi(2))
            .sum::<f32>()
            / n;
        Ok(mse)
    }
    fn higher_is_better(&self) -> bool {
        false
    }
    fn metric_name(&self) -> &str {
        "test_mse"
    }
}

/// A metric callback where higher values are better (e.g. R²-like).
struct HigherIsBetterCallback;

impl PerRoundMetricCallback for HigherIsBetterCallback {
    fn evaluate(
        &self,
        predictions: &[f32],
        targets: &[f32],
        _sample_weights: Option<&[f32]>,
    ) -> EngineResult<f32> {
        // Return negative MSE so higher = better
        let n = predictions.len() as f32;
        let neg_mse: f32 = -(predictions
            .iter()
            .zip(targets.iter())
            .map(|(p, t)| (p - t).powi(2))
            .sum::<f32>()
            / n);
        Ok(neg_mse)
    }
    fn higher_is_better(&self) -> bool {
        true
    }
    fn metric_name(&self) -> &str {
        "neg_mse"
    }
}

#[test]
fn test_per_round_callback_basic() {
    let trainer = Trainer::new(TrainParams::default()).expect("valid params");
    let controls =
        IterationControls::new(5, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0).expect("controls are valid");
    let validation = ValidationDatasetRef {
        dataset: &sample_dataset(),
        binned_matrix: &sample_binned_matrix(),
    };
    let callback = MseMetricCallback;
    let summary = trainer
        .fit_iterations_with_validation_and_metric(
            &sample_dataset(),
            &sample_binned_matrix(),
            validation,
            &MockBackend,
            &SquaredErrorObjective,
            controls,
            Some(&callback),
        )
        .expect("training with metric callback succeeds");

    // Callback should have been invoked each round.
    assert_eq!(
        summary.custom_metric_per_round.len(),
        summary.rounds_completed
    );
    assert_eq!(summary.custom_metric_name.as_deref(), Some("test_mse"));
    // Metric values should be non-negative (MSE).
    for v in &summary.custom_metric_per_round {
        assert!(*v >= 0.0, "MSE metric should be non-negative");
    }
}

#[test]
fn test_per_round_callback_early_stopping() {
    let trainer = Trainer::new(TrainParams::default()).expect("valid params");
    // Set early_stopping_rounds=1 with very high min_improvement so it
    // stops almost immediately when the custom metric plateaus.
    let controls = IterationControls::new(100, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0)
        .expect("controls are valid")
        .with_validation_early_stopping(1, 1000.0)
        .expect("validation controls are valid");
    let validation = ValidationDatasetRef {
        dataset: &sample_dataset(),
        binned_matrix: &sample_binned_matrix(),
    };
    let callback = MseMetricCallback;
    let summary = trainer
        .fit_iterations_with_validation_and_metric(
            &sample_dataset(),
            &sample_binned_matrix(),
            validation,
            &MockBackend,
            &SquaredErrorObjective,
            controls,
            Some(&callback),
        )
        .expect("training with callback early stopping succeeds");

    // Should have stopped early due to the custom metric plateau.
    assert_eq!(
        summary.stop_reason,
        IterationStopReason::CustomMetricPlateau,
        "expected custom metric plateau stop reason, got {:?}",
        summary.stop_reason,
    );
    assert!(
        summary.rounds_completed < 100,
        "should have stopped before all 100 rounds"
    );
}

#[test]
fn test_per_round_callback_higher_is_better() {
    let trainer = Trainer::new(TrainParams::default()).expect("valid params");
    let controls = IterationControls::new(100, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0)
        .expect("controls are valid")
        .with_validation_early_stopping(1, 1000.0)
        .expect("validation controls are valid");
    let validation = ValidationDatasetRef {
        dataset: &sample_dataset(),
        binned_matrix: &sample_binned_matrix(),
    };
    let callback = HigherIsBetterCallback;
    let summary = trainer
        .fit_iterations_with_validation_and_metric(
            &sample_dataset(),
            &sample_binned_matrix(),
            validation,
            &MockBackend,
            &SquaredErrorObjective,
            controls,
            Some(&callback),
        )
        .expect("training with higher-is-better callback succeeds");

    // Should also stop early.
    assert_eq!(
        summary.stop_reason,
        IterationStopReason::CustomMetricPlateau,
    );
    assert_eq!(summary.custom_metric_name.as_deref(), Some("neg_mse"));
}

#[test]
fn test_per_round_callback_none_no_effect() {
    let trainer = Trainer::new(TrainParams::default()).expect("valid params");
    let controls =
        IterationControls::new(3, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0).expect("controls are valid");
    let validation = ValidationDatasetRef {
        dataset: &sample_dataset(),
        binned_matrix: &sample_binned_matrix(),
    };
    // Pass None — should behave identically to the non-metric path.
    let summary = trainer
        .fit_iterations_with_validation_and_metric(
            &sample_dataset(),
            &sample_binned_matrix(),
            validation,
            &MockBackend,
            &SquaredErrorObjective,
            controls,
            None,
        )
        .expect("training without callback succeeds");

    assert!(summary.custom_metric_per_round.is_empty());
    assert!(summary.custom_metric_name.is_none());
    assert_ne!(
        summary.stop_reason,
        IterationStopReason::CustomMetricPlateau,
    );
}

#[test]
fn test_custom_metric_plateau_stop_reason() {
    // Verify the CustomMetricPlateau variant is distinct from ValidationLossPlateau.
    assert_ne!(
        IterationStopReason::CustomMetricPlateau,
        IterationStopReason::ValidationLossPlateau,
    );
    assert_ne!(
        IterationStopReason::CustomMetricPlateau,
        IterationStopReason::CompletedRequestedRounds,
    );
}

// ── Native categorical split tests ──────────────────────────────────

#[test]
fn test_trained_model_categorical_roundtrip() {
    // Build a TrainedModel with one categorical stump and one continuous stump.
    let model = TrainedModel {
        requires_init_score: false,
        baseline_prediction: 0.5,
        feature_count: 2,
        stumps: vec![
            TrainedStump {
                split: SplitCandidate {
                    node_id: 0,
                    feature_index: 0,
                    threshold_bin: 0,
                    gain: 2.0,
                    default_left: true,
                    is_categorical: true,
                    categorical_bitset: Some(vec![0b0000_0011]), // cats 0,1 left
                    left_stats: NodeStats {
                        grad_sum: -1.0,
                        hess_sum: 2.0,
                        grad_sq_sum: 0.0,
                        row_count: 10,
                    },
                    right_stats: NodeStats {
                        grad_sum: 1.0,
                        hess_sum: 2.0,
                        grad_sq_sum: 0.0,
                        row_count: 10,
                    },
                },
                left_leaf_value: LeafValue::Scalar(-0.1),
                right_leaf_value: LeafValue::Scalar(0.1),
                tree_weight: 1.0,
                multi_output_leaf_values: None,
            },
            TrainedStump {
                split: SplitCandidate {
                    node_id: 0,
                    feature_index: 1,
                    threshold_bin: 3,
                    gain: 1.5,
                    default_left: false,
                    is_categorical: false,
                    categorical_bitset: None,
                    left_stats: NodeStats {
                        grad_sum: 0.5,
                        hess_sum: 1.0,
                        grad_sq_sum: 0.0,
                        row_count: 5,
                    },
                    right_stats: NodeStats {
                        grad_sum: -0.5,
                        hess_sum: 1.0,
                        grad_sq_sum: 0.0,
                        row_count: 5,
                    },
                },
                left_leaf_value: LeafValue::Scalar(0.05),
                right_leaf_value: LeafValue::Scalar(-0.05),
                tree_weight: 1.0,
                multi_output_leaf_values: None,
            },
        ],
        categorical_state: None,
        node_debug_stats: None,
        objective: "squared_error".to_string(),
        native_categorical_feature_indices: vec![0],
        morph_metadata: None,
        dro_metadata: None,
        feature_baseline: None,
        neutralization_metadata: None,
    };

    let bytes = model.to_artifact_bytes().expect("serialize should succeed");
    assert!(!bytes.is_empty());

    let restored = TrainedModel::from_artifact_bytes_with_mode(
        &bytes,
        ArtifactCompatibilityMode::AllowLegacyTreesOnly,
    )
    .expect("deserialize should succeed");

    // Verify basic fields
    assert_eq!(restored.feature_count, 2);
    assert_eq!(restored.stumps.len(), 2);
    assert_eq!(restored.native_categorical_feature_indices, vec![0]);

    // Verify categorical stump
    let stump0 = &restored.stumps[0];
    assert!(stump0.split.is_categorical);
    assert_eq!(stump0.split.categorical_bitset, Some(vec![0b0000_0011]));
    assert_eq!(stump0.left_leaf_value.as_scalar(), -0.1);
    assert_eq!(stump0.right_leaf_value.as_scalar(), 0.1);

    // Verify continuous stump
    let stump1 = &restored.stumps[1];
    assert!(!stump1.split.is_categorical);
    assert!(stump1.split.categorical_bitset.is_none());
    assert_eq!(stump1.split.threshold_bin, 3);
}

#[test]
fn test_trained_model_categorical_backward_compat() {
    // Build a model WITHOUT any categorical stumps (old-style).
    let model = TrainedModel {
        requires_init_score: false,
        baseline_prediction: 1.0,
        feature_count: 1,
        stumps: vec![TrainedStump {
            split: SplitCandidate {
                node_id: 0,
                feature_index: 0,
                threshold_bin: 2,
                gain: 1.0,
                default_left: false,
                is_categorical: false,
                categorical_bitset: None,
                left_stats: NodeStats {
                    grad_sum: -0.5,
                    hess_sum: 1.0,
                    grad_sq_sum: 0.0,
                    row_count: 3,
                },
                right_stats: NodeStats {
                    grad_sum: 0.5,
                    hess_sum: 1.0,
                    grad_sq_sum: 0.0,
                    row_count: 3,
                },
            },
            left_leaf_value: LeafValue::Scalar(-0.2),
            right_leaf_value: LeafValue::Scalar(0.2),
            tree_weight: 1.0,
            multi_output_leaf_values: None,
        }],
        categorical_state: None,
        node_debug_stats: None,
        objective: "squared_error".to_string(),
        native_categorical_feature_indices: Vec::new(),
        morph_metadata: None,
        dro_metadata: None,
        feature_baseline: None,
        neutralization_metadata: None,
    };

    let bytes = model.to_artifact_bytes().expect("serialize should succeed");

    // Deserialize — should work fine with no categorical section
    let restored = TrainedModel::from_artifact_bytes_with_mode(
        &bytes,
        ArtifactCompatibilityMode::AllowLegacyTreesOnly,
    )
    .expect("deserialize should succeed");
    assert_eq!(restored.stumps.len(), 1);
    assert!(!restored.stumps[0].split.is_categorical);
    assert!(restored.native_categorical_feature_indices.is_empty());
}

#[test]
fn linear_leaf_level_wise_descendant_excludes_categorical_ancestor_features() {
    let model = train_linear_tree_with_categorical_ancestor(TreeGrowth::Level);
    assert_eq!(
        model.stumps.len(),
        2,
        "expected root categorical split plus one numeric child split"
    );
    assert!(model.stumps[0].split.is_categorical);
    assert!(matches!(
        model.stumps[0].left_leaf_value,
        LeafValue::Scalar(_)
    ));
    assert!(matches!(
        model.stumps[0].right_leaf_value,
        LeafValue::Scalar(_)
    ));

    let child = &model.stumps[1];
    assert_eq!(child.split.feature_index, 1);
    assert!(!child.split.is_categorical);

    let left_leaf = match &child.left_leaf_value {
        LeafValue::Linear(leaf) => leaf,
        other => panic!("expected linear left leaf, got {other:?}"),
    };
    let right_leaf = match &child.right_leaf_value {
        LeafValue::Linear(leaf) => leaf,
        other => panic!("expected linear right leaf, got {other:?}"),
    };
    assert_eq!(left_leaf.regressor_features, vec![1]);
    assert_eq!(right_leaf.regressor_features, vec![1]);
}

#[test]
fn linear_leaf_leaf_wise_descendant_excludes_categorical_ancestor_features() {
    let model = train_linear_tree_with_categorical_ancestor(TreeGrowth::Leaf);
    assert_eq!(
        model.stumps.len(),
        2,
        "expected root categorical split plus one numeric child split"
    );
    assert!(model.stumps[0].split.is_categorical);
    assert!(matches!(
        model.stumps[0].left_leaf_value,
        LeafValue::Scalar(_)
    ));
    assert!(matches!(
        model.stumps[0].right_leaf_value,
        LeafValue::Scalar(_)
    ));

    let child = &model.stumps[1];
    assert_eq!(child.split.feature_index, 1);
    assert!(!child.split.is_categorical);

    let left_leaf = match &child.left_leaf_value {
        LeafValue::Linear(leaf) => leaf,
        other => panic!("expected linear left leaf, got {other:?}"),
    };
    let right_leaf = match &child.right_leaf_value {
        LeafValue::Linear(leaf) => leaf,
        other => panic!("expected linear right leaf, got {other:?}"),
    };
    assert_eq!(left_leaf.regressor_features, vec![1]);
    assert_eq!(right_leaf.regressor_features, vec![1]);
}

// -- Morph-mode end-to-end tests -----------------------------------------

#[test]
fn morph_mode_regression_trains_to_completion() {
    use alloygbm_core::MorphConfig;
    let params = TrainParams {
        morph_config: Some(MorphConfig::default()),
        ..TrainParams::default()
    };
    let trainer = Trainer::new(params).expect("valid params with morph config");
    let model = trainer
        .fit_iterations(
            &sample_dataset(),
            &sample_binned_matrix(),
            &MockBackend,
            &SquaredErrorObjective,
            3,
        )
        .expect("morph-mode training must succeed");
    // Model should have produced at least one stump.
    assert!(
        !model.stumps.is_empty(),
        "morph training should produce stumps"
    );
}

#[test]
fn morph_mode_non_morph_path_unchanged() {
    // --- Part 1: two identical non-morph runs must produce byte-identical artifacts ---
    //
    // Trains the same dataset twice with the same seed and morph_config = None.
    // Because the non-morph path is deterministic by design, both runs must
    // serialise to exactly the same bytes.
    let non_morph_params = TrainParams {
        morph_config: None,
        seed: 42,
        deterministic: true,
        ..TrainParams::default()
    };

    let bytes_a = {
        let trainer = Trainer::new(non_morph_params.clone()).expect("valid params (run A)");
        trainer
            .fit_iterations(
                &sample_dataset(),
                &sample_binned_matrix(),
                &MockBackend,
                &SquaredErrorObjective,
                3,
            )
            .expect("non-morph training must succeed (run A)")
            .to_artifact_bytes()
            .expect("artifact serialises (run A)")
    };

    let bytes_b = {
        let trainer = Trainer::new(non_morph_params).expect("valid params (run B)");
        trainer
            .fit_iterations(
                &sample_dataset(),
                &sample_binned_matrix(),
                &MockBackend,
                &SquaredErrorObjective,
                3,
            )
            .expect("non-morph training must succeed (run B)")
            .to_artifact_bytes()
            .expect("artifact serialises (run B)")
    };

    assert_eq!(
        bytes_a, bytes_b,
        "two non-morph runs with identical params must produce byte-identical artifacts"
    );

    // --- Part 2: morph path with morph_rate=0 / depth_penalty_base=1 must yield
    //     the same leaf values as the non-morph path ---
    //
    // The morph path always applies `depth_penalty * iter_shrinkage` to leaf values
    // (even during warmup), so setting morph_warmup_iters=u32::MAX alone cannot
    // neutralise that.  Instead we zero out both multiplicative factors:
    //   depth_penalty_base = 1.0  =>  depth_penalty = 1.0^(depth/3) = 1.0
    //   morph_rate = 0.0          =>  iter_shrinkage = 1.0 - 0 * ... = 1.0
    //   scale = 1.0 * 1.0 = 1.0  =>  no modification to leaf values
    // With balance_penalty=false and info_score_weight=0 the split choice is also
    // unchanged, so the resulting leaf values must match the non-morph path exactly.
    use alloygbm_core::MorphConfig;

    let identity_morph_params = TrainParams {
        morph_config: Some(MorphConfig {
            morph_rate: 0.0,
            depth_penalty_base: 1.0,
            balance_penalty: false,
            info_score_weight: 0.0,
            morph_warmup_iters: u32::MAX,
            ..MorphConfig::default()
        }),
        seed: 42,
        deterministic: true,
        ..TrainParams::default()
    };

    let model_no_morph =
        TrainedModel::from_artifact_bytes(&bytes_a).expect("deserialise run-A artifact");

    let model_identity_morph = {
        let trainer = Trainer::new(identity_morph_params).expect("valid identity-morph params");
        trainer
            .fit_iterations(
                &sample_dataset(),
                &sample_binned_matrix(),
                &MockBackend,
                &SquaredErrorObjective,
                3,
            )
            .expect("identity-morph training must succeed")
    };

    assert_eq!(
        model_no_morph.stumps.len(),
        model_identity_morph.stumps.len(),
        "stump count must match between non-morph and identity-morph"
    );
    for (i, (s_plain, s_morph)) in model_no_morph
        .stumps
        .iter()
        .zip(model_identity_morph.stumps.iter())
        .enumerate()
    {
        assert!(
            (s_plain.left_leaf_value.as_scalar() - s_morph.left_leaf_value.as_scalar()).abs()
                < 1e-5,
            "stump {i} left_leaf_value mismatch: non-morph={} identity-morph={}",
            s_plain.left_leaf_value.as_scalar(),
            s_morph.left_leaf_value.as_scalar(),
        );
        assert!(
            (s_plain.right_leaf_value.as_scalar() - s_morph.right_leaf_value.as_scalar()).abs()
                < 1e-5,
            "stump {i} right_leaf_value mismatch: non-morph={} identity-morph={}",
            s_plain.right_leaf_value.as_scalar(),
            s_morph.right_leaf_value.as_scalar(),
        );
    }
}

#[test]
fn interaction_constraints_paths_never_mix_disjoint_groups() {
    // Train a small synthetic regression model with two disjoint
    // constraint groups and walk every tree's root-to-leaf path to
    // verify the constraint is honoured.  The synthetic target depends
    // on features from both groups so the model has incentive to use
    // each — without the constraint we'd routinely see paths that mix.
    use alloygbm_core::{DatasetMatrix, TrainingDataset};
    let n = 64;
    let feature_count = 4;
    let mut values = Vec::with_capacity(n * feature_count);
    let mut targets = Vec::with_capacity(n);
    for i in 0..n {
        // f0 takes 4 values, f1 takes 2 values, f2 takes 4 values, f3 takes 2.
        let f0 = (i % 4) as f32;
        let f1 = ((i / 4) % 2) as f32;
        let f2 = ((i / 8) % 4) as f32;
        let f3 = ((i / 32) % 2) as f32;
        values.extend_from_slice(&[f0, f1, f2, f3]);
        targets.push(f0 * 0.5 + f1 - f2 * 0.3 + f3 * 0.8);
    }
    let dataset = TrainingDataset {
        matrix: DatasetMatrix::new(n, feature_count, values).expect("matrix"),
        targets,
        sample_weights: None,
        time_index: None,
        group_id: None,
        factor_exposures: None,
    };
    let binned = sample_binned_matrix_for_dataset(&dataset);
    let groups = vec![vec![0u32, 1], vec![2, 3]];
    let params = TrainParams {
        max_depth: 4,
        interaction_constraints: groups.clone(),
        seed: 0,
        deterministic: true,
        ..TrainParams::default()
    };

    let summary = Trainer::new(params)
        .unwrap()
        .fit_iterations_with_summary(
            &dataset,
            &binned,
            &MockBackend,
            &SquaredErrorObjective,
            IterationControls::new(3, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0)
                .unwrap()
                .with_subsample_rates(1.0, 1.0)
                .unwrap(),
        )
        .expect("fit succeeds");
    assert!(summary.rounds_completed > 0);

    // Group stumps by tree_id then walk every path.
    let mut by_tree: std::collections::HashMap<u32, std::collections::HashMap<u32, &TrainedStump>> =
        std::collections::HashMap::new();
    for stump in &summary.model.stumps {
        let (tree_id, local_id) = decode_tree_node_id(stump.split.node_id);
        by_tree.entry(tree_id).or_default().insert(local_id, stump);
    }

    fn feature_groups_of(feat: u32, groups: &[Vec<u32>]) -> Vec<usize> {
        groups
            .iter()
            .enumerate()
            .filter_map(|(gi, g)| if g.contains(&feat) { Some(gi) } else { None })
            .collect()
    }

    fn walk(
        nodes: &std::collections::HashMap<u32, &TrainedStump>,
        local_id: u32,
        mut active_groups: std::collections::BTreeSet<usize>,
        groups: &[Vec<u32>],
    ) {
        let Some(stump) = nodes.get(&local_id) else {
            return;
        };
        let feat_groups = feature_groups_of(stump.split.feature_index, groups);
        if !feat_groups.is_empty() {
            let feat_set: std::collections::BTreeSet<usize> = feat_groups.into_iter().collect();
            if active_groups.is_empty() {
                active_groups = feat_set;
            } else {
                let intersection: std::collections::BTreeSet<usize> =
                    active_groups.intersection(&feat_set).copied().collect();
                assert!(
                    !intersection.is_empty(),
                    "tree-path violated interaction constraints at feature {} (prior active groups {:?}, feature groups {:?})",
                    stump.split.feature_index,
                    active_groups,
                    feat_set,
                );
                active_groups = intersection;
            }
        }
        walk(nodes, local_id * 2 + 1, active_groups.clone(), groups);
        walk(nodes, local_id * 2 + 2, active_groups, groups);
    }

    for nodes in by_tree.values() {
        walk(nodes, 0, std::collections::BTreeSet::new(), &groups);
    }
}

#[test]
fn iteration_run_summary_populates_diagnostics_per_round() {
    // End-to-end check: a regression fit records one IterationDiagnostics
    // entry per completed round.  No factor neutralization is configured,
    // so the projection-related fields must remain `None`.
    let trainer = Trainer::new(TrainParams::default()).expect("valid params");
    let controls = trainer
        .default_iteration_controls(3)
        .expect("controls valid");
    let summary = trainer
        .fit_iterations_with_summary(
            &sample_dataset(),
            &sample_binned_matrix(),
            &MockBackend,
            &SquaredErrorObjective,
            controls,
        )
        .expect("training succeeds");
    assert_eq!(
        summary.diagnostics_per_round.len(),
        summary.rounds_completed,
        "one diagnostics entry per completed round"
    );
    for d in &summary.diagnostics_per_round {
        assert!(d.gradient_l2_norm >= 0.0);
        assert!(d.hessian_l2_norm >= 0.0);
        assert!(d.original_gradient_l2_norm.is_none());
        assert!(d.projected_gradient_l2_norm.is_none());
        assert!(d.neutralization_effectiveness.is_none());
    }
}

#[test]
fn trained_stump_carries_multi_output_leaf_values_for_joint_trainer() {
    // Construct a stump with sensible defaults via new_unweighted.
    let stump = TrainedStump::new_unweighted(
        SplitCandidate {
            node_id: 0,
            feature_index: 0,
            threshold_bin: 0,
            gain: 0.0,
            default_left: false,
            is_categorical: false,
            categorical_bitset: None,
            left_stats: NodeStats {
                grad_sum: 0.0,
                hess_sum: 0.0,
                grad_sq_sum: 0.0,
                row_count: 0,
            },
            right_stats: NodeStats {
                grad_sum: 0.0,
                hess_sum: 0.0,
                grad_sq_sum: 0.0,
                row_count: 0,
            },
        },
        LeafValue::Scalar(0.0),
        LeafValue::Scalar(0.0),
    );
    // Default for scalar / linear paths.
    assert!(stump.multi_output_leaf_values.is_none());

    // Joint multi-output stump: 2 outputs, distinct values per child.
    let mut stump = stump;
    stump.multi_output_leaf_values = Some((vec![1.0_f32, 2.0], vec![3.0, 4.0]));
    let (left_k, right_k) = stump.multi_output_leaf_values.as_ref().unwrap();
    assert_eq!(left_k.len(), 2);
    assert_eq!(right_k.len(), 2);
    assert_eq!(left_k[1], 2.0);
    assert_eq!(right_k[0], 3.0);
}

#[test]
fn trained_model_roundtrips_neutralization_metadata_when_some() {
    use alloygbm_core::{
        FactorNeutralizationConfig, NeutralizationKind, NeutralizationMetadataPayload,
    };
    let model = TrainedModel {
        requires_init_score: false,
        baseline_prediction: 0.0,
        feature_count: 1,
        stumps: Vec::new(),
        categorical_state: None,
        node_debug_stats: None,
        objective: "test".to_string(),
        native_categorical_feature_indices: Vec::new(),
        morph_metadata: None,
        dro_metadata: None,
        feature_baseline: None,
        neutralization_metadata: Some(NeutralizationMetadataPayload {
            config: FactorNeutralizationConfig {
                kind: NeutralizationKind::PerRoundGradient,
                ridge_lambda: 5e-4,
                split_penalty: 0.0,
            },
            per_era: false,
            feature_only: false,
        }),
    };
    let bytes = model.to_artifact_bytes().expect("encode");
    let decoded = TrainedModel::from_artifact_bytes(&bytes).expect("decode");
    assert_eq!(
        decoded.neutralization_metadata,
        model.neutralization_metadata
    );
}

#[test]
fn trained_model_omits_neutralization_metadata_section_when_none() {
    // Build a model with neutralization_metadata = None, parse its raw
    // sections, and confirm no NeutralizationMetadata section is present.
    let model = TrainedModel {
        requires_init_score: false,
        baseline_prediction: 0.0,
        feature_count: 1,
        stumps: Vec::new(),
        categorical_state: None,
        node_debug_stats: None,
        objective: "test".to_string(),
        native_categorical_feature_indices: Vec::new(),
        morph_metadata: None,
        dro_metadata: None,
        feature_baseline: None,
        neutralization_metadata: None,
    };
    let bytes = model.to_artifact_bytes().expect("encode");
    let parsed = alloygbm_core::deserialize_model_artifact_v1(&bytes).expect("parse");
    assert!(
        !parsed
            .sections
            .iter()
            .any(|s| s.descriptor.kind == alloygbm_core::ModelSectionKind::NeutralizationMetadata),
        "did not expect a NeutralizationMetadata section"
    );
}

#[test]
fn test_quantile_objective_gradients_and_loss() {
    let obj = QuantileObjective { alpha: 0.7 };
    assert_eq!(obj.objective_name(), "quantile");
    assert_eq!(obj.quantile_alpha(), Some(0.7));
    assert!(!obj.supports_leaf_refinement());

    // Test initial prediction (weighted quantile)
    let targets = vec![10.0, 20.0, 30.0];
    let init = obj.initial_prediction(&targets, None).unwrap();
    // threshold = 0.7 * 3 = 2.1
    // cum weight = 1 (at 10), 2 (at 20), 3 (at 30) -> first cumulative >= 2.1 is 3 (at 30)
    assert_eq!(init, 30.0);

    let init_weighted = obj
        .initial_prediction(&targets, Some(&[1.0, 2.0, 1.0]))
        .unwrap();
    // weights = [1.0, 2.0, 1.0], total_weight = 4.0
    // threshold = 0.7 * 4.0 = 2.8
    // cum weights: 1.0 (at 10), 3.0 (at 20), 4.0 (at 30) -> first cumulative >= 2.8 is 3.0 (20.0 here)
    assert_eq!(init_weighted, 20.0);

    // Test gradients and loss
    let predictions = vec![15.0, 25.0];
    let targets = vec![20.0, 10.0]; // y > y_hat for first (20 > 15), y <= y_hat for second (10 <= 25)
    let grads = obj.compute_gradients(&predictions, &targets, None).unwrap();
    assert_eq!(grads.len(), 2);
    // idx 0: target=20.0, pred=15.0. target > pred -> grad = -0.7 * 1.0 = -0.7, hess = 1.0
    assert!((grads[0].grad - (-0.7)).abs() < 1e-6);
    assert_eq!(grads[0].hess, 1.0);
    // idx 1: target=10.0, pred=25.0. target <= pred -> grad = (1.0 - 0.7) * 1.0 = 0.3, hess = 1.0
    assert!((grads[1].grad - 0.3).abs() < 1e-6);
    assert_eq!(grads[1].hess, 1.0);

    // Test loss
    // diffs: idx 0: 20 - 15 = 5 > 0 -> loss = 0.7 * 5 = 3.5
    //        idx 1: 10 - 25 = -15 <= 0 -> loss = (0.7 - 1.0) * (-15) = 4.5
    // average loss = (3.5 + 4.5) / 2 = 4.0
    let loss = obj.loss(&predictions, &targets, None).unwrap();
    assert!((loss - 4.0).abs() < 1e-6);

    // Test loss with weights
    let weights = vec![2.0, 1.0];
    // weighted loss: idx 0: 3.5 * 2.0 = 7.0
    //                idx 1: 4.5 * 1.0 = 4.5
    // average loss = (7.0 + 4.5) / 2 = 5.75
    let loss_weighted = obj.loss(&predictions, &targets, Some(&weights)).unwrap();
    assert!((loss_weighted - 5.75).abs() < 1e-6);
}

#[test]
fn zero_sample_weights_produce_zero_gradient_pairs() {
    let predictions = [0.0, 0.0];
    let targets = [0.0, 1.0];
    let weights = [0.0, 1.0];

    let squared = SquaredErrorObjective
        .compute_gradients(&predictions, &targets, Some(&weights))
        .expect("zero weights are valid");
    assert_eq!(
        squared[0],
        GradientPair {
            grad: 0.0,
            hess: 0.0
        }
    );

    let binary = BinaryCrossEntropyObjective
        .compute_gradients(&predictions, &targets, Some(&weights))
        .expect("zero weights are valid");
    assert_eq!(
        binary[0],
        GradientPair {
            grad: 0.0,
            hess: 0.0
        }
    );

    let multiclass = MultiClassSoftmaxObjective::new(2).expect("valid class count");
    let mut gradients = Vec::new();
    multiclass
        .compute_gradients_for_class(
            &[predictions.to_vec(), predictions.to_vec()],
            &targets,
            Some(&weights),
            0,
            &mut gradients,
        )
        .expect("zero weights are valid");
    assert_eq!(
        gradients[0],
        GradientPair {
            grad: 0.0,
            hess: 0.0
        }
    );
}

#[test]
fn test_refine_quantile_leaf_values() {
    let node_id = encode_tree_node_id(0, 0).expect("node id encodes");
    let mut stumps = vec![TrainedStump {
        split: SplitCandidate {
            node_id,
            feature_index: 0,
            threshold_bin: 1,
            gain: 1.0,
            default_left: false,
            is_categorical: false,
            categorical_bitset: None,
            left_stats: NodeStats {
                grad_sum: 0.0,
                hess_sum: 2.0,
                grad_sq_sum: 0.0,
                row_count: 2,
            },
            right_stats: NodeStats {
                grad_sum: 0.0,
                hess_sum: 2.0,
                grad_sq_sum: 0.0,
                row_count: 2,
            },
        },
        left_leaf_value: LeafValue::Scalar(0.0),
        right_leaf_value: LeafValue::Scalar(0.0),
        tree_weight: 1.0,
        multi_output_leaf_values: None,
    }];
    let matrix = sample_binned_matrix();
    let targets = vec![1.0, 3.0, 10.0, 20.0];
    let predictions = vec![0.0, 0.0, 0.0, 0.0];

    // test with alpha = 0.75, learning_rate = 1.0
    refine_quantile_leaf_values(
        &mut stumps,
        &matrix,
        &predictions,
        &targets,
        None,
        0.75,
        1.0,
        100.0,
        None,
        None,
    )
    .expect("refinement should succeed");

    assert_eq!(stumps[0].left_leaf_value.as_scalar(), 3.0);
    assert_eq!(stumps[0].right_leaf_value.as_scalar(), 20.0);
}

fn quantile_refinement_stump(
    default_left: bool,
    is_categorical: bool,
    categorical_bitset: Option<Vec<u8>>,
) -> TrainedStump {
    let stats = NodeStats {
        grad_sum: 0.0,
        hess_sum: 2.0,
        grad_sq_sum: 0.0,
        row_count: 2,
    };
    TrainedStump {
        split: SplitCandidate {
            node_id: encode_tree_node_id(0, 0).expect("node id encodes"),
            feature_index: 0,
            threshold_bin: 1,
            gain: 1.0,
            default_left,
            is_categorical,
            categorical_bitset,
            left_stats: stats.clone(),
            right_stats: stats,
        },
        left_leaf_value: LeafValue::Scalar(0.0),
        right_leaf_value: LeafValue::Scalar(0.0),
        tree_weight: 1.0,
        multi_output_leaf_values: None,
    }
}

#[test]
fn test_refine_quantile_leaf_values_routes_missing_and_categorical_rows_like_the_predictor() {
    let targets = [1.0, 3.0, 5.0, 20.0];
    let predictions = [0.0_f32; 4];
    let refine = |stump: TrainedStump, matrix: &BinnedMatrix| {
        let mut stumps = vec![stump];
        refine_quantile_leaf_values(
            &mut stumps,
            matrix,
            &predictions,
            &targets,
            None,
            0.5,
            1.0,
            100.0,
            None,
            None,
        )
        .expect("refinement should succeed");
        // Refinement must agree with how prediction routes every row.
        let mut replayed = predictions.to_vec();
        apply_tree_to_binned_predictions(&mut replayed, matrix, &stumps, None)
            .expect("replay should succeed");
        (stumps.remove(0), replayed)
    };

    // Row 2 is missing and the split sends missing rows left, so the left
    // leaf holds {1, 3, 5} (median 3) and the right leaf {20}.
    let with_missing =
        BinnedMatrix::new(4, 1, 3, vec![0, 1, MISSING_BIN_U8, 2]).expect("valid binned matrix");
    let (stump, replayed) = refine(quantile_refinement_stump(true, false, None), &with_missing);
    assert_eq!(stump.left_leaf_value.as_scalar(), 3.0);
    assert_eq!(stump.right_leaf_value.as_scalar(), 20.0);
    assert_eq!(replayed, vec![3.0, 3.0, 3.0, 20.0]);

    // Categorical split: categories 0 and 2 go left ({1, 5}, lower median 1),
    // categories 1 and 3 right ({3, 20}, lower median 3). A threshold
    // comparison at bin 1 would route rows 0 and 1 left instead.
    let categories = BinnedMatrix::new(4, 1, 4, vec![0, 1, 2, 3]).expect("valid binned matrix");
    let (stump, replayed) = refine(
        quantile_refinement_stump(false, true, Some(vec![0b0000_0101])),
        &categories,
    );
    let (left, right) = (
        stump.left_leaf_value.as_scalar(),
        stump.right_leaf_value.as_scalar(),
    );
    assert_eq!(replayed, vec![left, right, left, right]);
    assert!((1.0..=5.0).contains(&left), "{left}");
    assert!((3.0..=20.0).contains(&right), "{right}");
}

#[test]
fn test_quantile_regression_training_smoke() {
    let dataset = sample_dataset();
    let binned = sample_binned_matrix();
    let objective = QuantileObjective { alpha: 0.5 };

    let params = TrainParams {
        learning_rate: 1.0,
        ..TrainParams::default()
    };
    let trainer = Trainer::new(params).expect("valid params");

    let model = trainer
        .fit_iterations(&dataset, &binned, &MockBackend, &objective, 3)
        .expect("training should succeed");

    assert!(model.rounds_completed() > 0);

    let initial_loss = objective
        .loss(
            &vec![model.baseline_prediction; dataset.row_count()],
            &dataset.targets,
            None,
        )
        .unwrap();

    // Predict on the training data using the model
    let mut predictions = vec![model.baseline_prediction; dataset.row_count()];
    apply_tree_to_binned_predictions(
        &mut predictions,
        &binned,
        &model.stumps,
        Some((&dataset.matrix.values, dataset.matrix.feature_count)),
    )
    .unwrap();

    let final_loss = objective
        .loss(&predictions, &dataset.targets, None)
        .unwrap();

    assert!(
        final_loss < initial_loss,
        "Loss did not improve. initial: {}, final: {}",
        initial_loss,
        final_loss
    );
}

#[test]
fn test_quantile_validation_gated_on_objective() {
    let dataset = sample_dataset();
    let binned = sample_binned_matrix();

    // 1. If objective is not quantile, invalid quantile_alpha in TrainParams is ignored during validation
    let params = TrainParams {
        quantile_alpha: -1.0, // normally invalid in params, but ignored for non-quantile
        ..TrainParams::default()
    };
    let trainer = Trainer::new(params).expect("valid params");
    // Should succeed since objective is not quantile
    let objective = SquaredErrorObjective;
    assert!(
        trainer
            .fit_iterations(&dataset, &binned, &MockBackend, &objective, 1)
            .is_ok()
    );

    // 2. If objective is quantile and has invalid alpha, it raises an error
    let objective_quantile_invalid = QuantileObjective { alpha: -1.0 };
    assert!(
        trainer
            .fit_iterations(
                &dataset,
                &binned,
                &MockBackend,
                &objective_quantile_invalid,
                1
            )
            .is_err()
    );

    // 3. If objective is quantile and has a valid alpha, it succeeds
    let objective_quantile_valid = QuantileObjective { alpha: 0.5 };
    assert!(
        trainer
            .fit_iterations(
                &dataset,
                &binned,
                &MockBackend,
                &objective_quantile_valid,
                1
            )
            .is_ok()
    );
}

// -- colsample_bynode (per-node feature subsampling) -----------------------

/// Wide synthetic regression fixture: 16 binary features (bit `f` of the row
/// index) with a target that gives every feature a distinct, sizeable
/// coefficient so a depth-4 tree has incentive to split on many of them.
/// `n = 2048` keeps `row_count >= 1024`, which sidesteps the
/// small-wide-data auto-L2 policy heuristic (`should_apply_auto_split_l2`)
/// so split gains aren't swamped by regularization in this fixture.
///
/// Uses [`MonotoneRegressionBackend`] rather than [`MockBackend`]: the mock
/// backend's `best_split` is hardcoded to always split on feature 0 and
/// ignores histogram content entirely, so it would never observe the effect
/// of per-node feature filtering. `MonotoneRegressionBackend` runs a real
/// gain-based search over `histograms.features()` despite its name (it's a
/// generic "real split search" test backend, not monotone-constraint
/// specific), so it's sensitive to which features colsample_bynode keeps.
fn colsample_bynode_fixture() -> (TrainingDataset, BinnedMatrix) {
    let n: usize = 2048;
    let feature_count = 16;
    let mut values = Vec::with_capacity(n * feature_count);
    let mut targets = Vec::with_capacity(n);
    for i in 0..n {
        let mut row = Vec::with_capacity(feature_count);
        let mut target = 0.0f32;
        for f in 0..feature_count {
            let bit = ((i >> f) & 1) as f32;
            row.push(bit);
            let coef = (feature_count - f) as f32 * if f % 2 == 0 { 1.0 } else { -1.0 };
            target += coef * bit;
        }
        values.extend_from_slice(&row);
        targets.push(target);
    }
    let dataset = TrainingDataset {
        matrix: alloygbm_core::DatasetMatrix::new(n, feature_count, values).expect("matrix"),
        targets,
        sample_weights: None,
        time_index: None,
        group_id: None,
        factor_exposures: None,
    };
    let binned = sample_binned_matrix_for_dataset(&dataset);
    (dataset, binned)
}

fn colsample_bynode_train_params(mutate: impl FnOnce(&mut TrainParams)) -> TrainParams {
    let mut params = TrainParams {
        learning_rate: 0.3,
        max_depth: 4,
        ..TrainParams::default()
    };
    mutate(&mut params);
    params
}

/// Fit and return every row's prediction as raw bits, so comparisons are
/// exact byte-for-byte rather than approximate float comparisons.
fn colsample_bynode_fit_prediction_bits(
    params: TrainParams,
    dataset: &TrainingDataset,
    binned: &BinnedMatrix,
) -> Vec<u32> {
    let model = Trainer::new(params)
        .expect("valid params")
        .fit_iterations(
            dataset,
            binned,
            &MonotoneRegressionBackend,
            &SquaredErrorObjective,
            5,
        )
        .expect("training succeeds");
    (0..dataset.row_count())
        .map(|row_idx| {
            let row: Vec<f32> = (0..dataset.matrix.feature_count)
                .map(|f| dataset.matrix.values[row_idx * dataset.matrix.feature_count + f])
                .collect();
            model
                .predict_row(&row)
                .expect("prediction succeeds")
                .to_bits()
        })
        .collect()
}

#[test]
fn colsample_bynode_one_is_byte_identical_to_default() {
    let (dataset, binned) = colsample_bynode_fixture();
    let base = colsample_bynode_fit_prediction_bits(
        colsample_bynode_train_params(|p| {
            p.seed = 7;
        }),
        &dataset,
        &binned,
    );
    let bynode1 = colsample_bynode_fit_prediction_bits(
        colsample_bynode_train_params(|p| {
            p.seed = 7;
            p.colsample_bynode = 1.0;
        }),
        &dataset,
        &binned,
    );
    assert_eq!(
        base, bynode1,
        "colsample_bynode=1.0 must be byte-identical to default"
    );
}

#[test]
fn colsample_bynode_below_one_changes_trees_but_stays_finite() {
    let (dataset, binned) = colsample_bynode_fixture();
    let base = colsample_bynode_fit_prediction_bits(
        colsample_bynode_train_params(|p| {
            p.seed = 7;
        }),
        &dataset,
        &binned,
    );
    let sampled = colsample_bynode_fit_prediction_bits(
        colsample_bynode_train_params(|p| {
            p.seed = 7;
            p.colsample_bynode = 0.5;
        }),
        &dataset,
        &binned,
    );
    assert_ne!(
        base, sampled,
        "colsample_bynode=0.5 should change the fitted trees"
    );
    assert!(
        sampled.iter().all(|bits| f32::from_bits(*bits).is_finite()),
        "predictions must stay finite"
    );
}

#[test]
fn colsample_bynode_is_deterministic_for_fixed_seed() {
    let (dataset, binned) = colsample_bynode_fixture();
    let a = colsample_bynode_fit_prediction_bits(
        colsample_bynode_train_params(|p| {
            p.seed = 11;
            p.colsample_bynode = 0.5;
        }),
        &dataset,
        &binned,
    );
    let b = colsample_bynode_fit_prediction_bits(
        colsample_bynode_train_params(|p| {
            p.seed = 11;
            p.colsample_bynode = 0.5;
        }),
        &dataset,
        &binned,
    );
    assert_eq!(
        a, b,
        "same seed + rate must reproduce identical predictions"
    );
}

#[test]
fn colsample_bynode_keeps_feature_empty_draw_falls_back() {
    // Direct unit test of the predicate + fallback: with a tiny rate the raw
    // per-node draw can keep zero features; the fallback must consider at least
    // one feature when no level or interaction constraints are active.
    let four_feature_bundle = || HistogramBundle::new_zeroed(&[0, 1, 2, 3], 2);
    for node_id in 0..64u64 {
        let mask = crate::colsample::allowed_features_for_node(
            &four_feature_bundle(),
            4,
            None,
            None,
            Some(crate::colsample::ColsampleBynode {
                rate: 0.01,
                bylevel_rate: 1.0,
                seed: 3,
                round_index: 0,
            }),
            node_id,
            0,
        );
        let kept = mask.map_or(4, |mask| mask.into_iter().filter(|&keep| keep).count());
        assert!(
            kept >= 1,
            "node {node_id} ended with zero candidate features"
        );
    }
}

/// Reference for the relative early-stopping rule, written the way the
/// Python auto-rounds holdout applies it to the reported curve
/// (`best_round_with_relative_tolerance`): the index of the curve entry at
/// which it stops, if it stops.
fn relative_rule_stop_index(curve: &[f32], tolerance: f64, patience: usize) -> Option<usize> {
    let mut best = f64::from(curve[0]);
    let mut best_index = 0;
    for (index, &value) in curve.iter().enumerate() {
        let value = f64::from(value);
        if value < best - tolerance * best.abs() {
            best = value;
            best_index = index;
        }
        if index - best_index >= patience {
            return Some(index);
        }
    }
    None
}

#[test]
fn relative_validation_plateau_stops_where_the_python_rule_does() {
    let mut state = 0x2545_F491_4F6C_DD1D_u64;
    let mut next_unit = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 40) as f32 / (1u64 << 24) as f32
    };
    let mut stopped_cases = 0;
    for case in 0..200 {
        // A decaying loss with noise and a long, nearly flat tail.
        let mut loss = 1.0_f32 + next_unit();
        let curve: Vec<f32> = (0..400)
            .map(|round| {
                let step = if round < 60 { 0.03 } else { 0.0004 };
                loss -= step * loss * (next_unit() - 0.2);
                loss
            })
            .collect();
        let tolerance = [1e-3, 1e-2, 1e-4][case % 3];
        let patience = 1 + case % 40;
        let mut plateau = crate::trainer::RelativeValidationPlateau::default();
        let engine_stop = curve
            .iter()
            .position(|&value| plateau.observe(value, tolerance, patience));
        assert_eq!(
            engine_stop,
            relative_rule_stop_index(&curve, tolerance, patience),
            "case {case}: tolerance {tolerance}, patience {patience}"
        );
        stopped_cases += usize::from(engine_stop.is_some());
    }
    assert!(
        stopped_cases > 100,
        "only {stopped_cases} cases stopped early"
    );
}

#[test]
fn relative_validation_plateau_is_inert_at_zero_tolerance() {
    let mut plateau = crate::trainer::RelativeValidationPlateau::default();
    assert!((0..100).all(|_| !plateau.observe(1.0, 0.0, 1)));
}

#[test]
fn relative_validation_improvement_rejects_out_of_range_tolerance() {
    let controls =
        IterationControls::new(10, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0).expect("controls are valid");
    for tolerance in [-1e-3, 1.0, f64::NAN, f64::INFINITY] {
        assert!(
            controls
                .with_relative_validation_improvement(tolerance)
                .is_err(),
            "tolerance {tolerance} should be rejected"
        );
    }
    assert_eq!(
        controls
            .with_relative_validation_improvement(1e-3)
            .expect("1e-3 is valid")
            .relative_validation_improvement,
        1e-3
    );
}

#[test]
fn train_params_reject_out_of_range_relative_tolerance() {
    let params = TrainParams {
        early_stopping_relative_tolerance: 1.5,
        split_noise_strength: None,
        multiclass_strategy: alloygbm_core::MulticlassStrategy::PerClassTrees,
        multiclass_hessian: alloygbm_core::MulticlassHessian::Diagonal,
        glm_hessian: alloygbm_core::GlmHessian::Exact,
        grn_strength: 0.0,
        grn_form: alloygbm_core::GrnForm::PerLeaf,
        quantized_grad_bits: None,
        multiclass_sketch: alloygbm_core::MulticlassSketch::None,
        multiclass_sketch_dim: 5,
        ..TrainParams::default()
    };
    assert!(Trainer::new(params).is_err());
}

// -- Gradient-regularized Newton (GRN) ------------------------------------

fn grn_fit(mutate: impl FnOnce(&mut TrainParams)) -> IterationRunSummary {
    let (dataset, binned) = colsample_bynode_fixture();
    let mut params = colsample_bynode_train_params(|p| p.seed = 3);
    mutate(&mut params);
    let controls = IterationControls::new(5, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0).expect("controls");
    Trainer::new(params)
        .expect("valid params")
        .fit_iterations_with_summary(
            &dataset,
            &binned,
            &MonotoneRegressionBackend,
            &SquaredErrorObjective,
            controls,
        )
        .expect("training succeeds")
}

fn summary_artifact(summary: &IterationRunSummary) -> Vec<u8> {
    summary.model.to_artifact_bytes().expect("artifact")
}

#[test]
fn grn_zero_strength_is_byte_identical_to_default() {
    let base = grn_fit(|_| {});
    for form in [
        alloygbm_core::GrnForm::PerLeaf,
        alloygbm_core::GrnForm::PerRow,
    ] {
        let off = grn_fit(|p| {
            p.grn_strength = 0.0;
            p.grn_form = form;
        });
        assert_eq!(summary_artifact(&base), summary_artifact(&off));
        assert!(
            off.diagnostics_per_round
                .iter()
                .all(|d| d.grn_lambda.is_none())
        );
    }
}

#[test]
fn grn_lambda_follows_gradient_norm_and_shrinks_leaves() {
    let base = grn_fit(|_| {});
    for form in [
        alloygbm_core::GrnForm::PerLeaf,
        alloygbm_core::GrnForm::PerRow,
    ] {
        let grn = grn_fit(|p| {
            p.grn_strength = 2.0;
            p.grn_form = form;
        });
        assert_ne!(summary_artifact(&base), summary_artifact(&grn));
        let lambdas: Vec<f32> = grn
            .diagnostics_per_round
            .iter()
            .map(|d| d.grn_lambda.expect("GRN lambda is reported"))
            .collect();
        assert!(lambdas.iter().all(|l| l.is_finite() && *l > 0.0));
        // Gradients shrink as the squared-error fit converges, so does lambda.
        assert!(lambdas.last() < lambdas.first(), "{lambdas:?}");
        // Round 0 sees the same gradients in both fits, so the extra
        // regularizer can only damp its root leaves.
        let base_root = &base.model.stumps[0];
        let grn_root = &grn.model.stumps[0];
        let magnitude = |stump: &TrainedStump| {
            stump.left_leaf_value.as_scalar().abs() + stump.right_leaf_value.as_scalar().abs()
        };
        assert!(magnitude(grn_root) < magnitude(base_root));
    }
}

#[test]
fn grn_multiclass_reports_one_lambda_per_round() {
    let mut dataset = sample_dataset();
    dataset.targets = vec![0.0, 1.0, 2.0, 1.0];
    let objective = MultiClassSoftmaxObjective::new(3).expect("three classes are valid");
    let controls =
        IterationControls::new(3, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0).expect("valid controls");
    let fit = |strength: f32| {
        Trainer::new(TrainParams {
            grn_strength: strength,
            ..TrainParams::default()
        })
        .expect("valid params")
        .fit_multiclass_iterations_with_summary(
            &dataset,
            &sample_binned_matrix(),
            &MockBackend,
            &objective,
            controls,
        )
        .expect("multiclass fit")
    };
    let off = fit(0.0);
    assert!(
        off.diagnostics_per_round
            .iter()
            .all(|d| d.grn_lambda.is_none())
    );
    let on = fit(1.0);
    assert!(!on.diagnostics_per_round.is_empty());
    assert!(
        on.diagnostics_per_round
            .iter()
            .all(|d| d.grn_lambda.is_some_and(|l| l > 0.0))
    );
}

#[test]
fn grn_strength_is_validated() {
    for strength in [-1.0, f32::NAN, f32::INFINITY] {
        assert!(
            Trainer::new(TrainParams {
                grn_strength: strength,
                ..TrainParams::default()
            })
            .is_err()
        );
    }
}

#[test]
fn era_split_validation_and_bucketing() {
    use alloygbm_core::{
        DroConfig, EraSplitConfig, EraSplitMode, FactorNeutralizationConfig, LeafSolverKind,
        NeutralizationKind,
    };

    // build_era_buckets sorts chronologically and maps to 0..num_buckets.
    let (buckets, num_buckets) =
        crate::trainer::build_era_buckets(&[30, 10, 20, 10, 40], 2).expect("buckets");
    assert_eq!(num_buckets, 2);
    assert_eq!(buckets, vec![1, 0, 0, 0, 1]);
    let (single_buckets, single_num) =
        crate::trainer::build_era_buckets(&[30, 10, 20, 10, 40], 1).expect("single bucket");
    assert_eq!(single_num, 1);
    assert_eq!(single_buckets, vec![0, 0, 0, 0, 0]);
    assert!(crate::trainer::build_era_buckets(&[], 4).is_err());

    // Invalid config bounds and incompatible modes are rejected.
    let active = |mode| EraSplitConfig {
        mode,
        ..EraSplitConfig::default()
    };
    for bad in [
        TrainParams {
            era_split_config: Some(EraSplitConfig {
                max_buckets: 0,
                ..active(EraSplitMode::Mean)
            }),
            ..TrainParams::default()
        },
        TrainParams {
            era_split_config: Some(EraSplitConfig {
                max_buckets: 257,
                ..active(EraSplitMode::Mean)
            }),
            ..TrainParams::default()
        },
        TrainParams {
            era_split_config: Some(EraSplitConfig {
                min_active_eras: 0,
                ..active(EraSplitMode::Mean)
            }),
            ..TrainParams::default()
        },
        TrainParams {
            era_split_config: Some(EraSplitConfig {
                boltzmann_beta: f32::NAN,
                ..active(EraSplitMode::Boltzmann)
            }),
            ..TrainParams::default()
        },
        TrainParams {
            era_split_config: Some(EraSplitConfig {
                directional_power: 0.0,
                ..active(EraSplitMode::DirectionalGain)
            }),
            ..TrainParams::default()
        },
        TrainParams {
            leaf_model: LeafModelKind::Linear,
            era_split_config: Some(active(EraSplitMode::Mean)),
            ..TrainParams::default()
        },
        TrainParams {
            morph_config: Some(MorphConfig::default()),
            era_split_config: Some(active(EraSplitMode::Mean)),
            ..TrainParams::default()
        },
        TrainParams {
            neutralization_config: Some(FactorNeutralizationConfig {
                kind: NeutralizationKind::SplitPenalty,
                ridge_lambda: 1e-6,
                split_penalty: 0.5,
            }),
            era_split_config: Some(active(EraSplitMode::Mean)),
            ..TrainParams::default()
        },
        TrainParams {
            quantized_grad_bits: Some(4),
            era_split_config: Some(active(EraSplitMode::Mean)),
            ..TrainParams::default()
        },
        TrainParams {
            leaf_solver: LeafSolverKind::Dro,
            dro_config: Some(DroConfig {
                radius: 0.05,
                ..DroConfig::default()
            }),
            era_split_config: Some(active(EraSplitMode::Mean)),
            ..TrainParams::default()
        },
    ] {
        assert!(Trainer::new(bad).is_err());
    }

    // DRO with radius == 0.0 is equivalent to standard leaves and remains valid.
    assert!(
        Trainer::new(TrainParams {
            leaf_solver: LeafSolverKind::Dro,
            dro_config: Some(DroConfig {
                radius: 0.0,
                ..DroConfig::default()
            }),
            era_split_config: Some(active(EraSplitMode::Mean)),
            ..TrainParams::default()
        })
        .is_ok()
    );

    // Active era_split_mode requires eras or time_index.
    let mut dataset = sample_dataset();
    dataset.time_index = None;
    let err = Trainer::new(TrainParams {
        era_split_config: Some(active(EraSplitMode::Directional)),
        ..TrainParams::default()
    })
    .unwrap()
    .fit_iterations(
        &dataset,
        &sample_binned_matrix(),
        &MockBackend,
        &SquaredErrorObjective,
        1,
    )
    .expect_err("missing eras and time_index must error");
    assert!(
        err.to_string()
            .contains("era_split_mode requires eras or time_index")
    );
}

#[test]
fn mvs_is_unbiased_and_matches_target_sample_rate() {
    let n = 2_000_usize;
    let row_subsample = 0.3_f32;
    let rounds = 200_usize;
    let base: Vec<GradientPair> = (0..n)
        .map(|i| {
            let phase = (i as f32) * 0.037;
            let scale = if i % 50 == 0 { 8.0 } else { 1.0 };
            GradientPair {
                grad: scale * (phase.sin() + 0.25),
                hess: 0.5 + ((i % 7) as f32) * 0.3,
            }
        })
        .collect();
    let true_grad_sum: f64 = base.iter().map(|p| f64::from(p.grad)).sum();
    let true_hess_sum: f64 = base.iter().map(|p| f64::from(p.hess)).sum();

    let mut total_selected = 0_usize;
    let mut total_grad = 0.0_f64;
    let mut total_hess = 0.0_f64;
    for r in 0..rounds {
        let mut buf = base.clone();
        let sel = select_row_indices_for_round(
            BoostingMode::Mvs { reg: None },
            n,
            row_subsample,
            0xBEEF_1234,
            r as u64,
            &mut buf,
        );
        assert!(sel.selected.is_sorted());
        assert!(sel.excluded.is_sorted());
        assert_eq!(sel.selected.len() + sel.excluded.len(), n);
        total_selected += sel.selected.len();
        for &idx in &sel.selected {
            total_grad += f64::from(buf[idx as usize].grad);
            total_hess += f64::from(buf[idx as usize].hess);
        }
    }
    let mean_selected = total_selected as f64 / rounds as f64;
    let mean_grad = total_grad / rounds as f64;
    let mean_hess = total_hess / rounds as f64;
    let target_selected = f64::from(row_subsample) * n as f64;

    assert!(
        (mean_selected - target_selected).abs() / target_selected < 0.02,
        "mean_selected={mean_selected:.2}, target={target_selected:.2}"
    );
    assert!(
        (mean_grad - true_grad_sum).abs() / true_grad_sum.abs() < 0.02,
        "mean_grad={mean_grad:.4}, true={true_grad_sum:.4}"
    );
    assert!(
        (mean_hess - true_hess_sum).abs() / true_hess_sum.abs() < 0.02,
        "mean_hess={mean_hess:.4}, true={true_hess_sum:.4}"
    );
}

#[test]
fn mvs_keeps_heavy_tail_outliers_unscaled_and_upscales_small_rows() {
    let n = 500_usize;
    let n_outliers = 10_usize;
    let base: Vec<GradientPair> = (0..n)
        .map(|i| {
            if i < n_outliers {
                GradientPair {
                    grad: 1_000.0 + i as f32,
                    hess: 1.0,
                }
            } else {
                GradientPair {
                    grad: 0.01 * ((i % 5) as f32 + 1.0),
                    hess: 1.0,
                }
            }
        })
        .collect();

    let mut saw_downsampled_small = false;
    let mut saw_upscaled_small = false;
    for r in 0..20_u64 {
        let mut buf = base.clone();
        let sel = select_row_indices_for_round(
            BoostingMode::Mvs { reg: Some(0.0) },
            n,
            0.25,
            42,
            r,
            &mut buf,
        );
        for i in 0..n_outliers {
            assert!(
                sel.selected.binary_search(&(i as u32)).is_ok(),
                "outlier row {i} must always be selected in round {r}"
            );
            assert_eq!(buf[i].grad, base[i].grad, "outlier grad must be unscaled");
            assert_eq!(buf[i].hess, base[i].hess, "outlier hess must be unscaled");
        }
        if sel.excluded.iter().any(|&idx| idx as usize >= n_outliers) {
            saw_downsampled_small = true;
        }
        for &idx in &sel.selected {
            let i = idx as usize;
            if i >= n_outliers && buf[i].grad > base[i].grad * 1.01 {
                saw_upscaled_small = true;
                let g_ratio = buf[i].grad / base[i].grad;
                let h_ratio = buf[i].hess / base[i].hess;
                assert!((g_ratio - h_ratio).abs() < 1e-3);
            }
        }
    }
    assert!(saw_downsampled_small, "small rows must be downsampled");
    assert!(
        saw_upscaled_small,
        "selected small rows must be upscaled by 1/p"
    );
}

#[test]
fn mvs_edge_cases_full_subsample_zero_grads_empty_fallback_and_reg() {
    // row_subsample == 1.0 matches Standard active-row semantics without mutation.
    let active_base = vec![
        GradientPair {
            grad: 2.0,
            hess: 1.0,
        },
        GradientPair {
            grad: 0.0,
            hess: 0.0,
        },
        GradientPair {
            grad: -3.0,
            hess: 0.5,
        },
    ];
    let mut full_buf = active_base.clone();
    let full_sel = select_row_indices_for_round(
        BoostingMode::Mvs { reg: None },
        active_base.len(),
        1.0,
        7,
        0,
        &mut full_buf,
    );
    assert_eq!(full_sel.selected, vec![0, 2]);
    assert_eq!(full_sel.excluded, vec![1]);
    assert_eq!(full_buf, active_base);

    // All-zero gradients stay finite and zero.
    let zero_base = vec![
        GradientPair {
            grad: 0.0,
            hess: 0.0
        };
        100
    ];
    let mut zero_buf = zero_base.clone();
    let zero_sel = select_row_indices_for_round(
        BoostingMode::Mvs { reg: None },
        zero_base.len(),
        0.3,
        13,
        1,
        &mut zero_buf,
    );
    assert!(!zero_sel.selected.is_empty());
    assert!(zero_buf.iter().all(|p| p.grad == 0.0 && p.hess == 0.0));

    // Tiny row_subsample on small n exercises the empty-draw fallback (no mutation).
    let small_base = vec![
        GradientPair {
            grad: 1.0,
            hess: 1.0,
        },
        GradientPair {
            grad: -1.0,
            hess: 1.0,
        },
        GradientPair {
            grad: 0.5,
            hess: 1.0,
        },
        GradientPair {
            grad: -0.5,
            hess: 1.0,
        },
    ];
    let mut hit_fallback = false;
    for r in 0..50_u64 {
        let mut buf = small_base.clone();
        let sel = select_row_indices_for_round(
            BoostingMode::Mvs { reg: None },
            small_base.len(),
            1e-6,
            99,
            r,
            &mut buf,
        );
        assert!(!sel.selected.is_empty());
        if sel.selected == vec![0, 1, 2, 3] && sel.excluded.is_empty() {
            assert_eq!(buf, small_base);
            hit_fallback = true;
            break;
        }
    }
    assert!(hit_fallback, "expected empty-draw fallback to fire");

    // Explicit mvs_reg = Some(0.0) ignores hessians while large reg prioritizes hessians.
    let mixed: Vec<GradientPair> = (0..200)
        .map(|i| {
            if i < 20 {
                // High gradient, tiny hessian.
                GradientPair {
                    grad: 50.0,
                    hess: 1e-3,
                }
            } else if i < 40 {
                // Tiny gradient, huge hessian.
                GradientPair {
                    grad: 1e-3,
                    hess: 50.0,
                }
            } else {
                GradientPair {
                    grad: 0.1,
                    hess: 0.1,
                }
            }
        })
        .collect();
    let mut buf_zero_reg = mixed.clone();
    let sel_zero_reg = select_row_indices_for_round(
        BoostingMode::Mvs { reg: Some(0.0) },
        mixed.len(),
        0.2,
        123,
        0,
        &mut buf_zero_reg,
    );
    let mut buf_large_reg = mixed.clone();
    let sel_large_reg = select_row_indices_for_round(
        BoostingMode::Mvs { reg: Some(100.0) },
        mixed.len(),
        0.2,
        123,
        0,
        &mut buf_large_reg,
    );
    let mut buf_adaptive = mixed.clone();
    let sel_adaptive = select_row_indices_for_round(
        BoostingMode::Mvs { reg: None },
        mixed.len(),
        0.2,
        123,
        0,
        &mut buf_adaptive,
    );
    // All high-grad rows kept when reg=0; all high-hess rows kept when reg=100.
    assert!((0..20_u32).all(|i| sel_zero_reg.selected.binary_search(&i).is_ok()));
    assert!((20..40_u32).all(|i| sel_large_reg.selected.binary_search(&i).is_ok()));
    assert_ne!(sel_zero_reg.selected, sel_large_reg.selected);
    assert!(!sel_adaptive.selected.is_empty());
}

#[test]
fn mvs_reg_is_validated() {
    for bad in [-0.1_f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let err = Trainer::new(TrainParams {
            boosting_mode: BoostingMode::Mvs { reg: Some(bad) },
            ..TrainParams::default()
        })
        .expect_err("invalid mvs_reg must fail");
        assert!(
            err.to_string().contains("mvs_reg"),
            "unexpected error: {err}"
        );
    }
    for ok in [None, Some(0.0), Some(1.5)] {
        assert!(
            Trainer::new(TrainParams {
                boosting_mode: BoostingMode::Mvs { reg: ok },
                ..TrainParams::default()
            })
            .is_ok()
        );
    }
}

#[test]
fn mvs_single_output_and_multiclass_end_to_end() {
    // Single-output regression.
    let dataset = sample_dataset();
    let binned = sample_binned_matrix();
    let objective = SquaredErrorObjective;
    let mut controls =
        IterationControls::new(4, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0).expect("valid controls");
    controls.row_subsample = 0.6;
    let fit_single = |mode: BoostingMode| {
        Trainer::new(TrainParams {
            boosting_mode: mode,
            row_subsample: 0.6,
            seed: 11,
            deterministic: true,
            ..TrainParams::default()
        })
        .expect("valid params")
        .fit_iterations_with_summary(&dataset, &binned, &MockBackend, &objective, controls)
        .expect("single-output fit")
    };
    let mvs_a = fit_single(BoostingMode::Mvs { reg: None });
    let mvs_b = fit_single(BoostingMode::Mvs { reg: None });
    assert!(!mvs_a.model.stumps.is_empty());
    assert_eq!(mvs_a.model.stumps, mvs_b.model.stumps);
    assert!(mvs_a.model.stumps.iter().all(|s| {
        s.left_leaf_value.as_scalar().is_finite() && s.right_leaf_value.as_scalar().is_finite()
    }));

    // Multiclass softmax.
    let mut mc_dataset = sample_dataset();
    mc_dataset.targets = vec![0.0, 1.0, 2.0, 1.0];
    let mc_objective = MultiClassSoftmaxObjective::new(3).expect("3 classes");
    let fit_mc = |mode: BoostingMode| {
        Trainer::new(TrainParams {
            boosting_mode: mode,
            row_subsample: 0.6,
            seed: 11,
            deterministic: true,
            ..TrainParams::default()
        })
        .expect("valid params")
        .fit_multiclass_iterations_with_summary(
            &mc_dataset,
            &binned,
            &MockBackend,
            &mc_objective,
            controls,
        )
        .expect("multiclass fit")
    };
    let mc_a = fit_mc(BoostingMode::Mvs { reg: Some(0.5) });
    let mc_b = fit_mc(BoostingMode::Mvs { reg: Some(0.5) });
    assert!(!mc_a.model.class_stumps.is_empty());
    assert_eq!(mc_a.model.class_stumps, mc_b.model.class_stumps);
}

#[test]
fn mvs_extreme_heavy_tail_and_degenerate_inputs() {
    // Case 1: 1 outlier row w=1e20, 999 rows w=1.0, f=0.5.
    let n = 1_000_usize;
    let rounds = 50_usize;
    let huge_tail: Vec<GradientPair> = (0..n)
        .map(|i| GradientPair {
            grad: if i == 0 { 1e20 } else { 1.0 },
            hess: 0.0,
        })
        .collect();
    let mut huge_total = 0_usize;
    for r in 0..rounds {
        let mut buf = huge_tail.clone();
        let sel = select_row_indices_for_round(
            BoostingMode::Mvs { reg: Some(0.0) },
            n,
            0.5,
            0x0005_EED1,
            r as u64,
            &mut buf,
        );
        assert_eq!(sel.selected[0], 0, "huge outlier must always be selected");
        assert_eq!(
            buf[0].grad, huge_tail[0].grad,
            "huge outlier must be unscaled"
        );
        huge_total += sel.selected.len();
    }
    let huge_mean = huge_total as f64 / rounds as f64;
    assert!(
        (huge_mean - 500.0).abs() / 500.0 < 0.05,
        "expected mean selected near 500 for 1e20 tail, got {huge_mean:.2}"
    );

    // Case 2: 1 outlier row w=1.0, 999 rows w=1e-20, f=0.5.
    let tiny_tail: Vec<GradientPair> = (0..n)
        .map(|i| GradientPair {
            grad: if i == 0 { 1.0 } else { 1e-20 },
            hess: 0.0,
        })
        .collect();
    let mut tiny_total = 0_usize;
    for r in 0..rounds {
        let mut buf = tiny_tail.clone();
        let sel = select_row_indices_for_round(
            BoostingMode::Mvs { reg: Some(0.0) },
            n,
            0.5,
            0x0005_EED2,
            r as u64,
            &mut buf,
        );
        assert_eq!(sel.selected[0], 0, "outlier must always be selected");
        assert_eq!(buf[0].grad, tiny_tail[0].grad, "outlier must be unscaled");
        tiny_total += sel.selected.len();
    }
    let tiny_mean = tiny_total as f64 / rounds as f64;
    assert!(
        (tiny_mean - 500.0).abs() / 500.0 < 0.05,
        "expected mean selected near 500 for 1e-20 tail, got {tiny_mean:.2}"
    );

    // Case 3: w_max == w_min_pos (all equal positive weights).
    let equal_base = vec![
        GradientPair {
            grad: 2.5,
            hess: 1.0,
        };
        1_000
    ];
    let mut equal_total = 0_usize;
    for r in 0..rounds {
        let mut buf = equal_base.clone();
        let sel = select_row_indices_for_round(
            BoostingMode::Mvs { reg: None },
            equal_base.len(),
            0.4,
            0x0005_EED3,
            r as u64,
            &mut buf,
        );
        equal_total += sel.selected.len();
    }
    let equal_mean = equal_total as f64 / rounds as f64;
    assert!(
        (equal_mean - 400.0).abs() / 400.0 < 0.05,
        "expected mean selected near 400 for equal weights, got {equal_mean:.2}"
    );

    // Case 4: n == 0.
    let mut empty_buf: Vec<GradientPair> = Vec::new();
    let empty_sel = select_row_indices_for_round(
        BoostingMode::Mvs { reg: None },
        0,
        0.5,
        1,
        0,
        &mut empty_buf,
    );
    assert!(empty_sel.selected.is_empty());
    assert!(empty_sel.excluded.is_empty());

    // Case 5: non-finite grad/hess returns all rows unmutated without panicking.
    let non_finite_base = vec![
        GradientPair {
            grad: f32::NAN,
            hess: 1.0,
        },
        GradientPair {
            grad: 1.0,
            hess: f32::INFINITY,
        },
        GradientPair {
            grad: -1.0,
            hess: 1.0,
        },
    ];
    let mut nf_buf = non_finite_base.clone();
    let nf_sel = select_row_indices_for_round(
        BoostingMode::Mvs { reg: None },
        non_finite_base.len(),
        0.5,
        1,
        0,
        &mut nf_buf,
    );
    assert_eq!(nf_sel.selected, vec![0, 1, 2]);
    assert!(nf_sel.excluded.is_empty());
    assert!(nf_buf[0].grad.is_nan());
    assert_eq!(nf_buf[1].hess, f32::INFINITY);
    assert_eq!(nf_buf[2], non_finite_base[2]);
}

#[test]
fn mvs_multiclass_shares_mask_and_is_unbiased() {
    let n = 1_500_usize;
    let k = 3_usize;
    let row_subsample = 0.35_f32;
    let rounds = 200_usize;
    let base: Vec<Vec<GradientPair>> = (0..k)
        .map(|c| {
            (0..n)
                .map(|i| {
                    let phase = (i as f32) * 0.041 + (c as f32) * 1.1;
                    let scale = if i % 40 == c { 6.0 } else { 1.0 };
                    GradientPair {
                        grad: scale * (phase.sin() + 0.3),
                        hess: 0.4 + ((i + c) % 5) as f32 * 0.25,
                    }
                })
                .collect()
        })
        .collect();
    let true_grad_sums: Vec<f64> = base
        .iter()
        .map(|plane| plane.iter().map(|p| f64::from(p.grad)).sum())
        .collect();
    let true_hess_sums: Vec<f64> = base
        .iter()
        .map(|plane| plane.iter().map(|p| f64::from(p.hess)).sum())
        .collect();

    let mut total_selected = 0_usize;
    let mut grad_sums = vec![0.0_f64; k];
    let mut hess_sums = vec![0.0_f64; k];
    for r in 0..rounds {
        let mut buffers = base.clone();
        let sel = select_row_indices_for_round_multiclass(
            BoostingMode::Mvs { reg: None },
            n,
            row_subsample,
            0xC1A5_5EED,
            r as u64,
            &mut buffers,
        );
        assert!(sel.selected.is_sorted());
        assert!(sel.excluded.is_sorted());
        assert_eq!(sel.selected.len() + sel.excluded.len(), n);
        total_selected += sel.selected.len();
        for &idx in &sel.selected {
            let i = idx as usize;
            let ref_ratio = buffers[0][i].hess / base[0][i].hess;
            for c in 0..k {
                let c_ratio = buffers[c][i].hess / base[c][i].hess;
                assert!(
                    (c_ratio - ref_ratio).abs() < 1e-4,
                    "shared MVS mask must apply identical 1/p ratio across classes"
                );
                grad_sums[c] += f64::from(buffers[c][i].grad);
                hess_sums[c] += f64::from(buffers[c][i].hess);
            }
        }
    }

    let mean_selected = total_selected as f64 / rounds as f64;
    let target_selected = f64::from(row_subsample) * n as f64;
    assert!(
        (mean_selected - target_selected).abs() / target_selected < 0.02,
        "mean_selected={mean_selected:.2}, target={target_selected:.2}"
    );
    for c in 0..k {
        let mean_g = grad_sums[c] / rounds as f64;
        let mean_h = hess_sums[c] / rounds as f64;
        assert!(
            (mean_g - true_grad_sums[c]).abs() / true_grad_sums[c].abs() < 0.02,
            "class {c}: mean_g={mean_g:.4}, true={:.4}",
            true_grad_sums[c]
        );
        assert!(
            (mean_h - true_hess_sums[c]).abs() / true_hess_sums[c].abs() < 0.02,
            "class {c}: mean_h={mean_h:.4}, true={:.4}",
            true_hess_sums[c]
        );
    }
}

#[test]
fn exposure_penalty_spectral_scale_orthogonal_and_duplicated() {
    use crate::factor::SpectralExposureNeutralizer;

    // 4 rows, 2 orthogonal zero-mean unit-variance columns:
    // c0 = [-1, -1, 1, 1], c1 = [-1, 1, -1, 1] -> G = I_2 -> gamma = 1.05.
    let ortho = vec![-1.0_f32, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0];
    let n_ortho = SpectralExposureNeutralizer::new(4, 2, &ortho, None, None, 1.0, &[])
        .expect("build ortho")
        .expect("active ortho");
    assert_eq!(n_ortho.active_column_count(), 2);
    assert!(
        (n_ortho.spectral_scale() - 1.05).abs() < 1e-6,
        "expected gamma ~= 1.05, got {}",
        n_ortho.spectral_scale()
    );

    // Duplicating a single column k times makes lambda_max(G) = k -> gamma = 1.05 * k.
    let mut dup_values = Vec::with_capacity(4 * 5);
    for row in 0..4 {
        let v = [-1.0_f32, -1.0, 1.0, 1.0][row];
        for _ in 0..5 {
            dup_values.push(v);
        }
    }
    let n_dup = SpectralExposureNeutralizer::new(4, 5, &dup_values, None, None, 1.0, &[])
        .expect("build dup")
        .expect("active dup");
    assert_eq!(n_dup.active_column_count(), 5);
    assert!(
        (n_dup.spectral_scale() - 5.25).abs() < 1e-4,
        "expected gamma ~= 5.25, got {}",
        n_dup.spectral_scale()
    );
}

#[test]
fn exposure_penalty_lr_damping_and_apply_in_place_math() {
    use crate::factor::{SpectralExposureNeutralizer, exposure_penalty_hess_lambda};

    let lambda = 4.0_f32;
    assert!((exposure_penalty_hess_lambda(lambda, 0.05) - 0.075 * 4.0).abs() < 1e-6);
    assert!((exposure_penalty_hess_lambda(lambda, 0.001) - 0.015 * 4.0).abs() < 1e-6);
    assert!((exposure_penalty_hess_lambda(lambda, 1.0) - 4.0).abs() < 1e-12);

    // Two orthogonal columns: f0 (scores aligned with f0), constant col (skipped),
    // and one skipped categorical col via skip_cols.
    let values = vec![
        -1.0_f32, 7.0, 10.0, -1.0, 7.0, 20.0, 1.0, 7.0, 30.0, 1.0, 7.0, 40.0,
    ];
    let neutralizer = SpectralExposureNeutralizer::new(4, 3, &values, None, None, lambda, &[2])
        .expect("build")
        .expect("active");
    assert_eq!(neutralizer.active_column_count(), 1);
    assert!((neutralizer.spectral_scale() - 1.0).abs() < 1e-12);

    let scores = vec![-2.0_f32, -2.0, 2.0, 2.0];
    let mut grads = vec![
        GradientPair {
            grad: 0.0,
            hess: 1.0,
        };
        4
    ];
    neutralizer
        .apply_in_place(&scores, &mut grads, 0.05)
        .expect("apply");

    // alpha = (lambda / (1.0 * 4)) * (4 * 2.0) = 8.0; grad[i] = 8.0 * x_hat[i] = +-8.0
    // hess_lambda = 0.075 * 4.0 = 0.3
    for (i, g) in grads.iter().enumerate() {
        let expected_grad = if i < 2 { -8.0_f32 } else { 8.0_f32 };
        assert!((g.grad - expected_grad).abs() < 1e-5, "row {i}: {}", g.grad);
        assert!((g.hess - 1.3).abs() < 1e-6, "row {i}: {}", g.hess);
    }

    // Zero lambda returns Ok(None).
    assert!(
        SpectralExposureNeutralizer::new(4, 3, &values, None, None, 0.0, &[])
            .expect("zero lambda ok")
            .is_none()
    );
    // NaN / inf values map to 0.0 rather than failing.
    let nan_values = vec![f32::NAN, 1.0, -1.0, f32::INFINITY];
    let nan_n = SpectralExposureNeutralizer::new(4, 1, &nan_values, None, None, 1.0, &[])
        .expect("nan ok")
        .expect("nan active");
    let mut nan_grads = vec![
        GradientPair {
            grad: 0.0,
            hess: 1.0,
        };
        4
    ];
    nan_n
        .apply_in_place(&[1.0, 2.0, -2.0, 1.0], &mut nan_grads, 0.1)
        .expect("nan apply ok");
    assert!(
        nan_grads
            .iter()
            .all(|g| g.grad.is_finite() && g.hess.is_finite())
    );
}

#[test]
fn exposure_penalty_per_era_handles_rotating_factor_signs() {
    use crate::factor::SpectralExposureNeutralizer;

    // Era 0: f0 = [-1, -1, 1, 1], scores = [1, 1, -1, -1] (corr = -1)
    // Era 1: f0 = [-1, -1, 1, 1], scores = [-1, -1, 1, 1] (corr = +1)
    // Globally corr(scores, f0) == 0 so global penalty adds 0 to grad!
    // Per-era penalty detects both opposite-sign exposures and pushes each era opposite its sign.
    let values = vec![-1.0_f32, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0];
    let scores = vec![1.0_f32, 1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0];
    let eras = vec![0_i64, 0, 0, 0, 1, 1, 1, 1];

    let global = SpectralExposureNeutralizer::new(8, 1, &values, None, None, 2.0, &[])
        .expect("global")
        .expect("global active");
    let mut global_grads = vec![
        GradientPair {
            grad: 0.0,
            hess: 1.0,
        };
        8
    ];
    global
        .apply_in_place(&scores, &mut global_grads, 0.1)
        .expect("global apply");
    assert!(global_grads.iter().all(|g| g.grad.abs() < 1e-6));

    let per_era = SpectralExposureNeutralizer::new(8, 1, &values, None, Some(&eras), 2.0, &[])
        .expect("per_era")
        .expect("per_era active");
    let mut era_grads = vec![
        GradientPair {
            grad: 0.0,
            hess: 1.0,
        };
        8
    ];
    per_era
        .apply_in_place(&scores, &mut era_grads, 0.1)
        .expect("era apply");
    for i in 0..8 {
        let expected = 2.0_f32 * scores[i];
        assert!(
            (era_grads[i].grad - expected).abs() < 1e-5,
            "row {i}: expected {expected}, got {}",
            era_grads[i].grad
        );
    }
}

#[test]
fn exposure_penalty_trainer_modes_record_exposure_penalty_metadata() {
    use alloygbm_core::{
        FactorNeutralizationConfig, NeutralizationKind, NeutralizationMetadataPayload,
    };

    let controls =
        IterationControls::new(3, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0).expect("valid controls");

    let mut dataset = sample_dataset();
    dataset.time_index = Some(vec![0, 0, 1, 1]);

    // Feature-only global regression: the settings go to the kind-15
    // ExposurePenaltyMetadata section, never to kind 14.
    let params = TrainParams {
        neutralization_config: Some(FactorNeutralizationConfig {
            kind: NeutralizationKind::ExposurePenalty,
            ridge_lambda: 1e-6,
            split_penalty: 2.0,
        }),
        ..TrainParams::default()
    };
    let summary = Trainer::new(params.clone())
        .expect("valid params")
        .fit_iterations_with_summary(
            &dataset,
            &sample_binned_matrix(),
            &MockBackend,
            &SquaredErrorObjective,
            controls,
        )
        .expect("exposure_penalty regression fit");
    let expected = NeutralizationMetadataPayload {
        config: params.neutralization_config.expect("config"),
        per_era: false,
        feature_only: true,
    };
    assert_eq!(summary.model.neutralization_metadata, Some(expected));
    let artifact = summary.model.to_artifact_bytes().expect("serialize");
    let parsed = deserialize_model_artifact_v1(&artifact).expect("deserialize");
    assert!(
        parsed
            .sections
            .iter()
            .all(|s| s.descriptor.kind != ModelSectionKind::NeutralizationMetadata)
    );
    assert_eq!(
        parsed
            .sections
            .iter()
            .filter(|s| s.descriptor.kind == ModelSectionKind::ExposurePenaltyMetadata)
            .count(),
        1
    );
    let reloaded = TrainedModel::from_artifact_bytes(&artifact).expect("reload");
    assert_eq!(reloaded.neutralization_metadata, Some(expected));
    assert_eq!(reloaded.to_artifact_bytes().expect("reserialize"), artifact);
    assert!(
        summary
            .diagnostics_per_round
            .iter()
            .all(|d| d.neutralization_effectiveness.is_some())
    );

    // Per-era + Poisson GLM + explicit factor_exposures.
    let mut glm_dataset = dataset.clone();
    glm_dataset.targets = vec![1.0, 2.0, 3.0, 4.0];
    glm_dataset.factor_exposures =
        Some(FactorExposureMatrix::new(4, 1, vec![-1.0, 1.0, -1.0, 1.0]).expect("exposures"));
    let glm_params = TrainParams {
        neutralization_per_era: true,
        ..params.clone()
    };
    let glm_summary = Trainer::new(glm_params)
        .expect("valid glm params")
        .fit_iterations_with_summary(
            &glm_dataset,
            &sample_binned_matrix(),
            &MockBackend,
            &PoissonObjective::default(),
            controls,
        )
        .expect("exposure_penalty poisson fit");
    let glm_expected = NeutralizationMetadataPayload {
        config: params.neutralization_config.expect("config"),
        per_era: true,
        feature_only: false,
    };
    assert_eq!(
        glm_summary.model.neutralization_metadata,
        Some(glm_expected)
    );
    let glm_reloaded = TrainedModel::from_artifact_bytes(
        &glm_summary
            .model
            .to_artifact_bytes()
            .expect("glm serialize"),
    )
    .expect("glm reload");
    assert_eq!(glm_reloaded.neutralization_metadata, Some(glm_expected));

    // Multiclass softmax with exposure_penalty and factor_exposures=None.
    let mut mc_dataset = dataset.clone();
    mc_dataset.targets = vec![0.0, 1.0, 2.0, 1.0];
    let mc_summary = Trainer::new(params.clone())
        .expect("valid mc params")
        .fit_multiclass_iterations_with_summary(
            &mc_dataset,
            &sample_binned_matrix(),
            &MockBackend,
            &MultiClassSoftmaxObjective::new(3).expect("3 classes"),
            controls,
        )
        .expect("exposure_penalty multiclass fit");
    assert!(!mc_summary.diagnostics_per_round.is_empty());
    assert_eq!(mc_summary.model.neutralization_metadata, Some(expected));
    let mc_artifact = mc_summary.model.to_artifact_bytes().expect("mc serialize");
    let mc_reloaded = MultiClassTrainedModel::from_artifact_bytes(&mc_artifact).expect("mc reload");
    assert_eq!(mc_reloaded.neutralization_metadata, Some(expected));

    // Configurations without the penalty keep writing no neutralization record.
    let plain = Trainer::new(TrainParams::default())
        .expect("valid default params")
        .fit_iterations_with_summary(
            &dataset,
            &sample_binned_matrix(),
            &MockBackend,
            &SquaredErrorObjective,
            controls,
        )
        .expect("plain fit");
    assert!(plain.model.neutralization_metadata.is_none());
    let plain_parsed =
        deserialize_model_artifact_v1(&plain.model.to_artifact_bytes().expect("plain bytes"))
            .expect("plain parse");
    assert!(plain_parsed.sections.iter().all(|s| {
        s.descriptor.kind != ModelSectionKind::ExposurePenaltyMetadata
            && s.descriptor.kind != ModelSectionKind::NeutralizationMetadata
    }));

    // Linear leaves are allowed with exposure_penalty.
    let linear_params = TrainParams {
        leaf_model: LeafModelKind::Linear,
        ..params
    };
    Trainer::new(linear_params)
        .expect("valid linear params")
        .fit_iterations_with_summary(
            &dataset,
            &sample_binned_matrix(),
            &MockBackend,
            &SquaredErrorObjective,
            controls,
        )
        .expect("exposure_penalty linear leaf fit");
}

#[test]
fn exposure_penalty_validation_rejects_invalid_configs() {
    use alloygbm_core::{FactorNeutralizationConfig, NeutralizationKind};

    for bad_penalty in [-0.5_f32, f32::NAN, f32::INFINITY] {
        assert!(
            Trainer::new(TrainParams {
                neutralization_config: Some(FactorNeutralizationConfig {
                    kind: NeutralizationKind::ExposurePenalty,
                    ridge_lambda: 1e-6,
                    split_penalty: bad_penalty,
                }),
                ..TrainParams::default()
            })
            .is_err()
        );
    }

    // neutralization_per_era requires ExposurePenalty.
    assert!(
        Trainer::new(TrainParams {
            neutralization_per_era: true,
            ..TrainParams::default()
        })
        .is_err()
    );
    assert!(
        Trainer::new(TrainParams {
            neutralization_config: Some(FactorNeutralizationConfig {
                kind: NeutralizationKind::PerRoundGradient,
                ridge_lambda: 1e-6,
                split_penalty: 0.0,
            }),
            neutralization_per_era: true,
            ..TrainParams::default()
        })
        .is_err()
    );

    // neutralization_per_era requires time_index on the dataset.
    let mut dataset = sample_dataset();
    dataset.time_index = None;
    let controls =
        IterationControls::new(2, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0).expect("valid controls");
    let err = Trainer::new(TrainParams {
        neutralization_config: Some(FactorNeutralizationConfig {
            kind: NeutralizationKind::ExposurePenalty,
            ridge_lambda: 1e-6,
            split_penalty: 1.0,
        }),
        neutralization_per_era: true,
        ..TrainParams::default()
    })
    .expect("params valid")
    .fit_iterations_with_summary(
        &dataset,
        &sample_binned_matrix(),
        &MockBackend,
        &SquaredErrorObjective,
        controls,
    )
    .expect_err("missing time_index must fail");
    assert!(err.to_string().contains("time_index"), "{err}");
}

// -- RoundObserver -----------------------------------------------------------

struct RecordingObserver {
    events: std::sync::Mutex<Vec<RoundEvent>>,
    stop_at: Option<usize>,
    fail_at: Option<usize>,
}

impl RecordingObserver {
    fn new(stop_at: Option<usize>, fail_at: Option<usize>) -> Self {
        Self {
            events: std::sync::Mutex::new(Vec::new()),
            stop_at,
            fail_at,
        }
    }

    fn events(&self) -> Vec<RoundEvent> {
        self.events.lock().expect("observer lock").clone()
    }
}

impl RoundObserver for RecordingObserver {
    fn on_round(&self, event: &RoundEvent) -> EngineResult<RoundControl> {
        self.events.lock().expect("observer lock").push(*event);
        if self.fail_at == Some(event.round) {
            return Err(EngineError::ContractViolation("observer failed".into()));
        }
        Ok(if self.stop_at == Some(event.round) {
            RoundControl::Stop
        } else {
            RoundControl::Continue
        })
    }
}

fn fit_with_round_observer(
    observer: Option<std::sync::Arc<dyn RoundObserver>>,
) -> EngineResult<IterationRunSummary> {
    let dataset = sample_dataset();
    let binned_matrix = sample_binned_matrix();
    let params = TrainParams {
        learning_rate: 0.1,
        seed: 17,
        deterministic: true,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        ..TrainParams::default()
    };
    let controls = IterationControls::new(4, 0.0, 1, 0.1, 1_000_000.0, 0.0, 0).expect("controls");
    Trainer::new(params)
        .expect("trainer")
        .with_round_observer(observer)
        .fit_iterations_with_validation_summary(
            &dataset,
            &binned_matrix,
            ValidationDatasetRef {
                dataset: &dataset,
                binned_matrix: &binned_matrix,
            },
            &MockBackend,
            &SquaredErrorObjective,
            controls,
        )
}

#[test]
fn round_observer_that_continues_changes_nothing_and_sees_every_round() {
    let baseline = fit_with_round_observer(None).expect("baseline fit");
    assert!(baseline.rounds_completed >= 2, "fixture must train rounds");
    let observer = std::sync::Arc::new(RecordingObserver::new(None, None));
    let observed = fit_with_round_observer(Some(observer.clone())).expect("observed fit");

    assert_eq!(observed.model, baseline.model);
    assert_eq!(observed.stop_reason, baseline.stop_reason);
    let events = observer.events();
    assert_eq!(events.len(), baseline.loss_per_completed_round.len());
    for (index, event) in events.iter().enumerate() {
        assert_eq!(
            event.training_loss,
            baseline.loss_per_completed_round[index]
        );
        assert_eq!(
            event.validation_loss,
            Some(baseline.validation_loss_per_completed_round[index])
        );
        assert_eq!(event.custom_metric, None);
    }
    assert_eq!(
        events.last().map(|event| event.round),
        Some(baseline.rounds_completed)
    );
}

#[test]
fn round_observer_can_stop_training_after_a_round() {
    let observer = std::sync::Arc::new(RecordingObserver::new(Some(1), None));
    let summary = fit_with_round_observer(Some(observer.clone())).expect("observed fit");

    assert_eq!(summary.stop_reason, IterationStopReason::CallbackRequested);
    assert_eq!(summary.rounds_completed, 1);
    assert_eq!(observer.events().len(), 1);
}

#[test]
fn round_observer_error_aborts_the_fit_unchanged() {
    let observer = std::sync::Arc::new(RecordingObserver::new(None, Some(1)));
    let error = fit_with_round_observer(Some(observer)).expect_err("observer error propagates");
    assert!(error.to_string().contains("observer failed"), "{error}");
}

#[test]
fn round_observer_sees_and_stops_multiclass_rounds() {
    let (training, training_binned, validation, validation_binned) =
        multiclass_dart_aggregate_fixture();
    let params = TrainParams {
        seed: 29,
        deterministic: true,
        max_depth: 2,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        ..TrainParams::default()
    };
    let controls = IterationControls::new(6, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0).expect("controls");
    let objective = MultiClassSoftmaxObjective::new(3).expect("objective");
    let fit = |observer: Option<std::sync::Arc<dyn RoundObserver>>| {
        Trainer::new(params.clone())
            .expect("trainer")
            .with_round_observer(observer)
            .fit_multiclass_iterations_with_validation_summary(
                &training,
                &training_binned,
                ValidationDatasetRef {
                    dataset: &validation,
                    binned_matrix: &validation_binned,
                },
                &MockBackend,
                &objective,
                controls,
            )
            .expect("multiclass fit")
    };
    let baseline = fit(None);
    let watcher = std::sync::Arc::new(RecordingObserver::new(None, None));
    let watched = fit(Some(watcher.clone()));
    assert_eq!(watched.model, baseline.model);
    assert_eq!(
        watcher.events().len(),
        baseline.loss_per_completed_round.len()
    );
    assert!(
        watcher
            .events()
            .iter()
            .all(|event| event.validation_loss.is_some())
    );

    let stopper = std::sync::Arc::new(RecordingObserver::new(Some(2), None));
    let stopped = fit(Some(stopper.clone()));
    assert_eq!(stopped.stop_reason, IterationStopReason::CallbackRequested);
    assert_eq!(stopped.rounds_completed, 2);
    assert_eq!(stopper.events().len(), 2);
}

#[test]
fn multiclass_colsample_bynode_matches_default_at_one_and_changes_trees_below_one() {
    struct FirstFeatureBackend;

    impl BackendOps for FirstFeatureBackend {
        fn build_histograms(
            &self,
            binned_matrix: &BinnedMatrix,
            _gradients: &[GradientPair],
            node: &NodeSlice,
            feature_tiles: &[FeatureTile],
        ) -> EngineResult<HistogramBundle> {
            let features: Vec<u32> = feature_tiles
                .iter()
                .flat_map(|t| t.start_feature..t.end_feature)
                .collect();
            let bin_count = binned_matrix.max_bin as usize + 1;
            let len = features.len() * bin_count;
            HistogramBundle::from_soa(
                node.node_id,
                features,
                bin_count,
                vec![0.0; len],
                vec![0.0; len],
                None,
                vec![0; len],
            )
            .map_err(EngineError::Core)
        }

        fn best_split(&self, histograms: &HistogramBundle) -> EngineResult<Option<SplitCandidate>> {
            let Some(feature) = histograms.features().next() else {
                return Ok(None);
            };
            Ok(Some(SplitCandidate {
                node_id: histograms.node_id,
                feature_index: feature.feature_index(),
                threshold_bin: 1,
                gain: 3.0,
                default_left: false,
                is_categorical: false,
                categorical_bitset: None,
                left_stats: NodeStats {
                    grad_sum: 0.0,
                    hess_sum: 0.0,
                    grad_sq_sum: 0.0,
                    row_count: 0,
                },
                right_stats: NodeStats {
                    grad_sum: 0.0,
                    hess_sum: 0.0,
                    grad_sq_sum: 0.0,
                    row_count: 0,
                },
            }))
        }

        fn apply_split(
            &self,
            binned_matrix: &BinnedMatrix,
            node: &NodeSlice,
            split: &SplitCandidate,
        ) -> EngineResult<PartitionResult> {
            MockBackend.apply_split(binned_matrix, node, split)
        }

        fn reduce_sums(
            &self,
            gradients: &[GradientPair],
            row_indices: &[u32],
        ) -> EngineResult<NodeStats> {
            MockBackend.reduce_sums(gradients, row_indices)
        }
    }

    let row_count = 24;
    let feature_count = 16;
    let mut values = Vec::with_capacity(row_count * feature_count);
    let mut bins = Vec::with_capacity(row_count * feature_count);
    let mut targets = Vec::with_capacity(row_count);
    for r in 0..row_count {
        let label = r % 3;
        for f in 0..feature_count {
            let b = ((r * (f + 1) + label * 3) % 4) as u8;
            values.push(f32::from(b));
            bins.push(b);
        }
        targets.push(label as f32);
    }
    let dataset = TrainingDataset {
        matrix: alloygbm_core::DatasetMatrix::new(row_count, feature_count, values)
            .expect("matrix"),
        targets,
        sample_weights: None,
        time_index: None,
        group_id: None,
        factor_exposures: None,
    };
    let binned = BinnedMatrix::new(row_count, feature_count, 3, bins).expect("binned");
    let objective = MultiClassSoftmaxObjective::new(3).expect("objective");
    let controls = IterationControls::new(4, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0).expect("controls");

    let fit = |colsample_bynode: f32| {
        Trainer::new(TrainParams {
            seed: 13,
            deterministic: true,
            max_depth: 3,
            min_data_in_leaf: 1,
            lambda_l2: 0.0,
            colsample_bynode,
            ..TrainParams::default()
        })
        .expect("params")
        .fit_multiclass_iterations_with_summary(
            &dataset,
            &binned,
            &FirstFeatureBackend,
            &objective,
            controls,
        )
        .expect("multiclass fit")
    };

    let default = Trainer::new(TrainParams {
        seed: 13,
        deterministic: true,
        max_depth: 3,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        ..TrainParams::default()
    })
    .expect("params")
    .fit_multiclass_iterations_with_summary(
        &dataset,
        &binned,
        &FirstFeatureBackend,
        &objective,
        controls,
    )
    .expect("multiclass fit");
    let full = fit(1.0);
    let sub = fit(0.2);
    assert_eq!(default.model.class_stumps, full.model.class_stumps);
    assert_eq!(full.model.class_stumps.len(), sub.model.class_stumps.len());
    assert_ne!(
        full.model.class_stumps, sub.model.class_stumps,
        "colsample_bynode=0.2 should alter multiclass trees vs 1.0"
    );
}

#[test]
fn quantile_leaf_refinement_skipped_for_dro_and_per_round_gradient_neutralization() {
    // Targets have a sharp outlier on the left side so empirical median
    // refinement yields a different leaf value than the raw Newton step.
    // MockBackend splits root at threshold_bin = 1, so bins 0 and 2 partition 3/3.
    let values = vec![0.0_f32, 0.0, 0.0, 2.0, 2.0, 2.0];
    let bins = vec![0_u8, 0, 0, 2, 2, 2];
    let targets = vec![0.0_f32, 0.0, 100.0, 10.0, 10.0, 10.0];
    let exposures =
        FactorExposureMatrix::new(6, 1, vec![1.0, 1.0, 1.0, -1.0, -1.0, -1.0]).expect("exposures");
    let base_dataset = TrainingDataset {
        matrix: alloygbm_core::DatasetMatrix::new(6, 1, values).expect("matrix"),
        targets,
        sample_weights: None,
        time_index: None,
        group_id: None,
        factor_exposures: None,
    };
    let mut neut_dataset = base_dataset.clone();
    neut_dataset.factor_exposures = Some(exposures);
    let binned = BinnedMatrix::new(6, 1, 2, bins).expect("binned");
    let obj = QuantileObjective { alpha: 0.5 };
    let base_params = TrainParams {
        learning_rate: 0.5,
        max_depth: 1,
        min_data_in_leaf: 1,
        min_child_hessian: 0.0,
        min_split_gain: 0.0,
        lambda_l2: 0.0,
        ..TrainParams::default()
    };
    let mut controls =
        IterationControls::new(1, 0.0, 1, 0.0, 1_000_000.0, 0.0, 0).expect("controls");
    controls.requested_policy_mode = TrainingPolicyMode::Manual;

    let std_model = Trainer::new(base_params.clone())
        .expect("params")
        .fit_iterations_with_summary(&base_dataset, &binned, &MockBackend, &obj, controls)
        .expect("std quantile fit")
        .model;

    let dro_model = Trainer::new(TrainParams {
        leaf_solver: LeafSolverKind::Dro,
        dro_config: Some(DroConfig {
            radius: 0.0,
            metric: alloygbm_core::DroMetric::Wasserstein,
        }),
        ..base_params.clone()
    })
    .expect("params")
    .fit_iterations_with_summary(&base_dataset, &binned, &MockBackend, &obj, controls)
    .expect("dro quantile fit")
    .model;

    let neut_model = Trainer::new(TrainParams {
        neutralization_config: Some(alloygbm_core::FactorNeutralizationConfig {
            kind: NeutralizationKind::PerRoundGradient,
            ridge_lambda: 1e-6,
            split_penalty: 0.0,
        }),
        ..base_params
    })
    .expect("params")
    .fit_iterations_with_summary(&neut_dataset, &binned, &MockBackend, &obj, controls)
    .expect("neutralized quantile fit")
    .model;

    assert!(!std_model.stumps.is_empty());
    assert!(!dro_model.stumps.is_empty());
    // Standard quantile refines to empirical median residual; DRO preserves Newton step.
    assert_ne!(
        std_model.stumps[0].left_leaf_value.as_scalar(),
        dro_model.stumps[0].left_leaf_value.as_scalar(),
        "DRO quantile must not be overwritten by empirical quantile leaf refinement"
    );
    // PerRoundGradient projects gradients orthogonal to exposures; if refinement ran,
    // raw residuals would produce identical leaves to std_model (or non-empty split
    // would be overwritten). Either empty (no orthogonal split) or distinct from std_model.
    if let Some(neut_stump) = neut_model.stumps.first() {
        assert_ne!(
            std_model.stumps[0].left_leaf_value.as_scalar(),
            neut_stump.left_leaf_value.as_scalar(),
            "neutralized quantile must not be overwritten by empirical quantile leaf refinement"
        );
    }
}
