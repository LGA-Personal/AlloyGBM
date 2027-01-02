use alloygbm_engine::{IterationDiagnostics, ResolvedTrainingPolicy, TrainingPolicyMode};
use pyo3::prelude::*;

#[pyclass(skip_from_py_object)]
#[derive(Debug, Clone)]
pub(crate) struct NativeRuntimeInfo {
    #[pyo3(get)]
    name: String,
    #[pyo3(get)]
    version: String,
    #[pyo3(get)]
    compiled_simd: String,
    #[pyo3(get)]
    runtime_avx2: bool,
}

fn compiled_simd_label() -> &'static str {
    if cfg!(target_feature = "avx2") {
        "avx2"
    } else if cfg!(target_feature = "sse2") {
        "sse2"
    } else if cfg!(target_feature = "neon") {
        "neon"
    } else {
        "scalar"
    }
}

fn runtime_avx2_detected() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[pymethods]
impl NativeRuntimeInfo {
    #[new]
    fn new() -> Self {
        Self {
            name: "alloygbm".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            compiled_simd: compiled_simd_label().to_string(),
            runtime_avx2: runtime_avx2_detected(),
        }
    }
}

#[pyfunction]
pub(crate) fn native_runtime_info() -> NativeRuntimeInfo {
    NativeRuntimeInfo::new()
}

#[derive(Debug, Clone)]
pub(crate) struct ContinuousBinningMetadataInternal {
    pub(crate) uses_continuous_binning: bool,
    pub(crate) feature_mins: Option<Vec<f32>>,
    pub(crate) feature_maxs: Option<Vec<f32>>,
    pub(crate) feature_sorted_values: Option<Vec<Vec<f32>>>,
    pub(crate) feature_quantile_cuts: Option<Vec<Vec<f32>>>,
    pub(crate) feature_quantile_cut_methods: Option<Vec<String>>,
    pub(crate) feature_linear_rank_flags: Option<Vec<bool>>,
}

impl ContinuousBinningMetadataInternal {
    pub(crate) fn pre_binned() -> Self {
        Self {
            uses_continuous_binning: false,
            feature_mins: None,
            feature_maxs: None,
            feature_sorted_values: None,
            feature_quantile_cuts: None,
            feature_quantile_cut_methods: None,
            feature_linear_rank_flags: None,
        }
    }
}

#[pyclass(skip_from_py_object)]
#[derive(Debug, Clone)]
pub(crate) struct NativeContinuousBinningMetadata {
    #[pyo3(get)]
    uses_continuous_binning: bool,
    #[pyo3(get)]
    feature_mins: Option<Vec<f32>>,
    #[pyo3(get)]
    feature_maxs: Option<Vec<f32>>,
    #[pyo3(get)]
    feature_sorted_values: Option<Vec<Vec<f32>>>,
    #[pyo3(get)]
    feature_quantile_cuts: Option<Vec<Vec<f32>>>,
    #[pyo3(get)]
    feature_quantile_cut_methods: Option<Vec<String>>,
    #[pyo3(get)]
    feature_linear_rank_flags: Option<Vec<bool>>,
}

impl From<ContinuousBinningMetadataInternal> for NativeContinuousBinningMetadata {
    fn from(value: ContinuousBinningMetadataInternal) -> Self {
        Self {
            uses_continuous_binning: value.uses_continuous_binning,
            feature_mins: value.feature_mins,
            feature_maxs: value.feature_maxs,
            feature_sorted_values: value.feature_sorted_values,
            feature_quantile_cuts: value.feature_quantile_cuts,
            feature_quantile_cut_methods: value.feature_quantile_cut_methods,
            feature_linear_rank_flags: value.feature_linear_rank_flags,
        }
    }
}

#[pyclass(skip_from_py_object)]
#[derive(Debug, Clone)]
pub(crate) struct NativeResolvedTrainingPolicy {
    #[pyo3(get)]
    requested_mode: String,
    #[pyo3(get)]
    requested_rounds: usize,
    #[pyo3(get)]
    effective_round_cap: usize,
    #[pyo3(get)]
    min_rows_per_leaf: usize,
    #[pyo3(get)]
    min_split_gain: f32,
    #[pyo3(get)]
    row_subsample: f32,
    #[pyo3(get)]
    col_subsample: f32,
    #[pyo3(get)]
    auto_split_l2_applied: bool,
    #[pyo3(get)]
    effective_split_l2: f32,
    #[pyo3(get)]
    split_noise_strength: f32,
}

impl From<&ResolvedTrainingPolicy> for NativeResolvedTrainingPolicy {
    fn from(value: &ResolvedTrainingPolicy) -> Self {
        Self {
            requested_mode: match value.requested_mode {
                TrainingPolicyMode::Auto => "auto".to_string(),
                TrainingPolicyMode::Manual => "manual".to_string(),
            },
            requested_rounds: value.requested_rounds,
            effective_round_cap: value.effective_round_cap,
            min_rows_per_leaf: value.min_rows_per_leaf,
            min_split_gain: value.min_split_gain,
            row_subsample: value.row_subsample,
            col_subsample: value.col_subsample,
            auto_split_l2_applied: value.auto_split_l2_applied,
            effective_split_l2: value.effective_split_l2,
            split_noise_strength: value.split_noise_strength,
        }
    }
}

#[pyclass(skip_from_py_object)]
#[derive(Debug, Clone)]
pub(crate) struct NativeTrainingSummary {
    #[pyo3(get)]
    pub(crate) rounds_requested: usize,
    #[pyo3(get)]
    pub(crate) rounds_completed: usize,
    #[pyo3(get)]
    pub(crate) best_validation_round: Option<usize>,
    #[pyo3(get)]
    pub(crate) best_validation_loss: Option<f32>,
    #[pyo3(get)]
    pub(crate) train_rmse: Vec<f32>,
    #[pyo3(get)]
    pub(crate) validation_rmse: Vec<f32>,
    /// Raw objective loss per completed round (no sqrt transform).
    #[pyo3(get)]
    pub(crate) train_loss: Vec<f32>,
    /// Raw validation objective loss per completed round (no sqrt transform).
    #[pyo3(get)]
    pub(crate) validation_loss: Vec<f32>,
    /// Objective name (e.g. "squared_error", "binary_crossentropy").
    #[pyo3(get)]
    pub(crate) objective: String,
    #[pyo3(get)]
    pub(crate) stop_reason: String,
    #[pyo3(get)]
    pub(crate) bridge_prepare_seconds: f64,
    #[pyo3(get)]
    pub(crate) native_train_seconds: f64,
    /// Custom eval metric values per completed round (empty when no custom metric).
    #[pyo3(get)]
    pub(crate) custom_metric_values: Vec<f32>,
    /// Custom eval metric name (None when no custom metric).
    #[pyo3(get)]
    pub(crate) custom_metric_name: Option<String>,
    /// Per-round diagnostic snapshot.  Each entry is a `NativeIterationDiagnostics`
    /// pyclass exposing the fields of `engine::IterationDiagnostics`.  Length
    /// equals `rounds_completed` after a successful fit.
    #[pyo3(get)]
    pub(crate) diagnostics_per_round: Vec<NativeIterationDiagnostics>,
    #[pyo3(get)]
    pub(crate) resolved_training_policy: NativeResolvedTrainingPolicy,
}

/// Python-visible view of an `engine::IterationDiagnostics` snapshot.  Field
/// names mirror the Rust struct one-to-one.  Projection-related fields are
/// `None` when factor neutralization isn't active for the fit.
#[pyclass(skip_from_py_object)]
#[derive(Debug, Clone)]
pub(crate) struct NativeIterationDiagnostics {
    #[pyo3(get)]
    gradient_l2_norm: f32,
    #[pyo3(get)]
    gradient_variance: f32,
    #[pyo3(get)]
    hessian_l2_norm: f32,
    #[pyo3(get)]
    original_gradient_l2_norm: Option<f32>,
    #[pyo3(get)]
    projected_gradient_l2_norm: Option<f32>,
    /// `1 - projected_l2 / original_l2`, clamped to `[0, 1]`.  Higher means
    /// more gradient signal was projected away.
    #[pyo3(get)]
    neutralization_effectiveness: Option<f32>,
    #[pyo3(get)]
    n_active_rows: usize,
    #[pyo3(get)]
    n_active_features: usize,
    #[pyo3(get)]
    grn_lambda: Option<f32>,
}

impl From<&IterationDiagnostics> for NativeIterationDiagnostics {
    fn from(value: &IterationDiagnostics) -> Self {
        Self {
            gradient_l2_norm: value.gradient_l2_norm,
            gradient_variance: value.gradient_variance,
            hessian_l2_norm: value.hessian_l2_norm,
            original_gradient_l2_norm: value.original_gradient_l2_norm,
            projected_gradient_l2_norm: value.projected_gradient_l2_norm,
            neutralization_effectiveness: value.neutralization_effectiveness,
            n_active_rows: value.n_active_rows,
            n_active_features: value.n_active_features,
            grn_lambda: value.grn_lambda,
        }
    }
}

/// Convert a slice of engine diagnostics into the Python-visible pyclass
/// vector.  Used by both `build_native_training_summary` variants.
pub(crate) fn diagnostics_to_native(
    entries: &[IterationDiagnostics],
) -> Vec<NativeIterationDiagnostics> {
    entries
        .iter()
        .map(NativeIterationDiagnostics::from)
        .collect()
}

#[pyclass(skip_from_py_object)]
#[derive(Debug, Clone)]
pub(crate) struct NativeFeatureBundlingDiagnostics {
    #[pyo3(get)]
    pub(crate) active: bool,
    #[pyo3(get)]
    pub(crate) original_feature_count: usize,
    #[pyo3(get)]
    pub(crate) effective_feature_count: usize,
    #[pyo3(get)]
    pub(crate) bundle_count: usize,
    #[pyo3(get)]
    pub(crate) bundled_feature_count: usize,
    #[pyo3(get)]
    pub(crate) skipped_feature_count: usize,
    #[pyo3(get)]
    pub(crate) observed_conflict_count: usize,
}

impl NativeFeatureBundlingDiagnostics {
    pub(crate) fn inactive(feature_count: usize) -> Self {
        Self {
            active: false,
            original_feature_count: feature_count,
            effective_feature_count: feature_count,
            bundle_count: 0,
            bundled_feature_count: 0,
            skipped_feature_count: 0,
            observed_conflict_count: 0,
        }
    }
}

#[pyclass(skip_from_py_object)]
#[derive(Debug, Clone)]
pub(crate) struct NativeTrainingResult {
    #[pyo3(get)]
    pub(crate) artifact_bytes: Vec<u8>,
    #[pyo3(get)]
    pub(crate) summary: NativeTrainingSummary,
    #[pyo3(get)]
    pub(crate) continuous_binning_metadata: NativeContinuousBinningMetadata,
    #[pyo3(get)]
    pub(crate) feature_bundling_diagnostics: NativeFeatureBundlingDiagnostics,
    /// Per-feature category→ID mappings for native categorical splits.
    /// Keys are feature indices, values are dicts {category_name: integer_id}.
    #[pyo3(get)]
    pub(crate) native_cat_mappings:
        std::collections::HashMap<usize, std::collections::HashMap<String, u32>>,
    /// Per-feature category→bin mappings for target-encoded categorical
    /// features. Prediction feeds the bin index (as a float) in place of the
    /// category; the binning metadata maps it back to the same bin.
    #[pyo3(get)]
    pub(crate) target_encoding_bins:
        std::collections::HashMap<usize, std::collections::HashMap<String, u32>>,
    /// Per-feature bin for categories not seen in training.
    #[pyo3(get)]
    pub(crate) target_encoding_unknown_bins: std::collections::HashMap<usize, u32>,
}
