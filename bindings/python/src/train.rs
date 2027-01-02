use crate::callbacks::{CustomPythonMetricCallback, CustomPythonObjective, PythonRoundObserver};
use crate::categorical_bridge::{
    TargetEncodedFeatureBins, apply_bridge_pre_target_neutralization,
    apply_categorical_encoding_to_training_matrices_multi,
    apply_categorical_encoding_to_validation_matrices_multi, flatten_rows,
    resolve_categorical_spec, resolve_categorical_specs_from_params,
    validate_bridge_pre_target_neutralization_support,
};
use crate::errors::engine_error_to_pyerr;
use crate::params::{
    build_train_params, parse_boosting_mode, parse_dro_config, parse_era_split_config,
    parse_factor_exposure_matrix, parse_leaf_model, parse_leaf_solver,
    parse_morph_config_from_pydict, parse_multiclass_hessian, parse_multiclass_sketch,
    parse_multiclass_strategy, parse_neutralization_config, parse_training_policy,
    parse_tree_growth, validate_neutralization_leaf_model,
};
use crate::pyclasses::{
    NativeFeatureBundlingDiagnostics, NativeResolvedTrainingPolicy, NativeTrainingResult,
    NativeTrainingSummary, diagnostics_to_native,
};
use crate::quantization::{
    ContinuousBinningStrategy, parse_continuous_binning_strategy,
    prepare_training_matrices_from_dense_values, prepare_validation_matrices_from_dense_values,
};
use crate::threading::{FitThreadCount, install_in_fit_pool};
use crate::{DEFAULT_TRAIN_ROUNDS, MAX_SUPPORTED_TRAIN_ROUNDS};

use alloygbm_backend_cpu::CpuBackend;
use alloygbm_core::{
    BinnedLayout, BinnedMatrix, DatasetMatrix, FactorExposureMatrix, FeatureBundleMap,
    NeutralizationKind, TrainParams, TreeGrowth, count_exact_feature_bundle_conflicts,
    discover_exact_feature_bundles,
};
use alloygbm_engine::{
    AbsoluteErrorObjective, BinaryCrossEntropyObjective, CategoricalFeatureInfo,
    CategoricalTargetEncodingSpec, EngineError, GammaObjective, HuberObjective,
    IterationRunSummary, LambdaMARTObjective, MultiClassIterationRunSummary,
    MultiClassSoftmaxObjective, MultiClassTrainedModel, MultiClassWarmStartState, ObjectiveFamily,
    PairwiseRankingObjective, PerRoundMetricCallback, PoissonObjective, PseudoHuberObjective,
    QuantileObjective, QueryRMSEObjective, SmoothedNdcgObjective, SquaredErrorObjective,
    TrainedModel, Trainer, TrainingPolicyMode, TweedieObjective, WarmStartState, XeNDCGObjective,
    YETIRANK_DEFAULT_PERMUTATIONS, YetiRankObjective,
};
use numpy::{PyArray2, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::time::Instant;

fn replace_with_exact_feature_bundles(
    matrix: &mut BinnedMatrix,
    map: FeatureBundleMap,
) -> Result<(), EngineError> {
    let placeholder = BinnedMatrix::new_from_column_major(1, 1, 1, vec![0])?;
    let unbundled = std::mem::replace(matrix, placeholder);
    *matrix = unbundled.with_exact_feature_bundles(map)?;
    Ok(())
}

fn build_native_training_summary_from_multiclass(
    summary: &MultiClassIterationRunSummary,
    bridge_prepare_seconds: f64,
    native_train_seconds: f64,
    objective: &str,
) -> NativeTrainingSummary {
    NativeTrainingSummary {
        rounds_requested: summary.rounds_requested,
        rounds_completed: summary.rounds_completed,
        best_validation_round: summary
            .best_validation_round
            .and_then(|round| round.checked_sub(1)),
        best_validation_loss: summary.best_validation_loss,
        train_rmse: summary
            .loss_per_completed_round
            .iter()
            .map(|loss| loss.max(0.0).sqrt())
            .collect(),
        validation_rmse: summary
            .validation_loss_per_completed_round
            .iter()
            .map(|loss| loss.max(0.0).sqrt())
            .collect(),
        train_loss: summary.loss_per_completed_round.clone(),
        validation_loss: summary.validation_loss_per_completed_round.clone(),
        objective: objective.to_string(),
        stop_reason: format!("{:?}", summary.stop_reason),
        bridge_prepare_seconds,
        native_train_seconds,
        custom_metric_values: summary.custom_metric_per_round.clone(),
        custom_metric_name: summary.custom_metric_name.clone(),
        diagnostics_per_round: diagnostics_to_native(&summary.diagnostics_per_round),
        resolved_training_policy: NativeResolvedTrainingPolicy::from(
            &summary.resolved_training_policy,
        ),
    }
}

fn build_native_training_summary(
    summary: &IterationRunSummary,
    bridge_prepare_seconds: f64,
    native_train_seconds: f64,
    objective: &str,
) -> NativeTrainingSummary {
    NativeTrainingSummary {
        rounds_requested: summary.rounds_requested,
        rounds_completed: summary.rounds_completed,
        best_validation_round: summary
            .best_validation_round
            .and_then(|round| round.checked_sub(1)),
        best_validation_loss: summary.best_validation_loss,
        train_rmse: summary
            .loss_per_completed_round
            .iter()
            .map(|loss| loss.max(0.0).sqrt())
            .collect(),
        validation_rmse: summary
            .validation_loss_per_completed_round
            .iter()
            .map(|loss| loss.max(0.0).sqrt())
            .collect(),
        train_loss: summary.loss_per_completed_round.clone(),
        validation_loss: summary.validation_loss_per_completed_round.clone(),
        objective: objective.to_string(),
        stop_reason: format!("{:?}", summary.stop_reason),
        bridge_prepare_seconds,
        native_train_seconds,
        custom_metric_values: summary.custom_metric_per_round.clone(),
        custom_metric_name: summary.custom_metric_name.clone(),
        diagnostics_per_round: diagnostics_to_native(&summary.diagnostics_per_round),
        resolved_training_policy: NativeResolvedTrainingPolicy::from(
            &summary.resolved_training_policy,
        ),
    }
}

fn multiclass_warm_start_dart_weights(
    model: &MultiClassTrainedModel,
) -> Result<Option<Vec<f32>>, EngineError> {
    if !model
        .class_stumps
        .iter()
        .flatten()
        .any(|stump| (stump.tree_weight - 1.0).abs() > f32::EPSILON)
    {
        return Ok(None);
    }

    let round_count = model.rounds_completed();
    let class_count = model.num_classes;
    let mut weights = vec![1.0_f32; round_count * class_count];
    const TREE_NODE_STRIDE: u32 = 1 << 20;

    for (class_k, stumps) in model.class_stumps.iter().enumerate() {
        let mut start = 0_usize;
        let mut previous_tree_id = None;
        while start < stumps.len() {
            let tree_id = (stumps[start].split.node_id / TREE_NODE_STRIDE) as usize;
            if tree_id >= round_count {
                return Err(EngineError::ContractViolation(format!(
                    "multiclass warm-start class {class_k} tree_id {tree_id} is outside round count {round_count}"
                )));
            }
            if previous_tree_id.is_some_and(|previous| tree_id <= previous) {
                return Err(EngineError::ContractViolation(format!(
                    "multiclass warm-start class {class_k} tree ids must be strictly increasing"
                )));
            }
            let tree_weight = stumps[start].tree_weight;
            let mut end = start + 1;
            while end < stumps.len()
                && (stumps[end].split.node_id / TREE_NODE_STRIDE) as usize == tree_id
            {
                if (stumps[end].tree_weight - tree_weight).abs() > f32::EPSILON {
                    return Err(EngineError::ContractViolation(format!(
                        "multiclass warm-start class {class_k} tree {tree_id} has inconsistent stump weights"
                    )));
                }
                end += 1;
            }
            weights[tree_id * class_count + class_k] = tree_weight;
            previous_tree_id = Some(tree_id);
            start = end;
        }
    }

    Ok(Some(weights))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn train_regression_artifact_with_summary_dense_impl(
    values: &[f32],
    row_count: usize,
    feature_count: usize,
    targets: &[f32],
    sample_weights: Option<Vec<f32>>,
    group_id: Option<Vec<u32>>,
    factor_exposures: Option<FactorExposureMatrix>,
    validation_values: Option<&[f32]>,
    validation_row_count: Option<usize>,
    validation_targets: Option<&[f32]>,
    validation_sample_weights: Option<Vec<f32>>,
    validation_group_id: Option<Vec<u32>>,
    mut params: TrainParams,
    rounds: usize,
    time_index: Option<Vec<i64>>,
    validation_time_index: Option<Vec<i64>>,
    categorical_specs: Vec<CategoricalTargetEncodingSpec>,
    validation_categorical_values_list: Vec<Vec<String>>,
    training_policy: TrainingPolicyMode,
    store_node_debug_stats: bool,
    continuous_binning_strategy: ContinuousBinningStrategy,
    continuous_binning_max_bins: usize,
    quantile_sketch_max_rows: Option<usize>,
    tail_bin_fraction: f32,
    feature_bundling: &str,
    objective: &str,
    ranking_sigma: f32,
    lambdarank_truncation_level: Option<usize>,
    lambdarank_normalize: bool,
    init_artifact_bytes: Option<&[u8]>,
    num_classes: Option<usize>,
    custom_objective_fn: Option<Py<PyAny>>,
    custom_loss_fn: Option<Py<PyAny>>,
    custom_metric_fn: Option<Py<PyAny>>,
    max_cat_threshold: usize,
    init_continuous_feature_quantile_cuts: Option<&[Vec<f32>]>,
    max_fit_seconds: Option<f64>,
    eras: Option<Vec<i64>>,
    benchmark: Option<alloygbm_engine::BenchmarkOrthogonalConfig>,
    round_observer: Option<std::sync::Arc<dyn alloygbm_engine::RoundObserver>>,
    init_score: Option<Vec<f32>>,
    eval_init_score: Option<Vec<f32>>,
) -> Result<NativeTrainingResult, EngineError> {
    if !matches!(feature_bundling, "off" | "exact") {
        return Err(EngineError::InvalidConfig(format!(
            "feature_bundling must be 'off' or 'exact', got '{feature_bundling}'"
        )));
    }
    if let Some(ref era_values) = eras
        && era_values.len() != row_count
    {
        return Err(EngineError::InvalidConfig(format!(
            "eras length {} does not match row_count {row_count}",
            era_values.len()
        )));
    }
    let mut feature_bundling_diagnostics =
        NativeFeatureBundlingDiagnostics::inactive(feature_count);
    let bridge_start = Instant::now();
    // Warm-start with neutralization is supported as of v0.7.1.  The Python
    // wrapper enforces that callers supply the same `factor_exposures`
    // matrix used for the initial fit, and the engine re-checks via
    // `validate_warm_start_neutralization_contract` that the dataset carries
    // exposures.  `pre_target` is handled below by residualizing the
    // (already-original) targets again — idempotent against the same
    // exposures — so resumed training sees the same residualized target
    // stream as a fresh fit of `N + M` rounds.
    let is_linear_leaf = params.leaf_model == alloygbm_core::LeafModelKind::Linear;
    let is_exposure_feature_only = params.neutralization_config.is_some_and(|config| {
        config.kind == NeutralizationKind::ExposurePenalty && config.split_penalty > 0.0
    }) && factor_exposures.is_none();
    // Dense float values are needed for categorical target encoding.  For linear-leaf
    // and feature-only exposure_penalty training we need the raw feature values
    // separately (see post-processing below).
    let need_dense_values = !categorical_specs.is_empty();
    let mut prepared = prepare_training_matrices_from_dense_values(
        values,
        row_count,
        feature_count,
        targets,
        time_index,
        sample_weights,
        group_id,
        continuous_binning_strategy,
        continuous_binning_max_bins,
        quantile_sketch_max_rows,
        tail_bin_fraction,
        need_dense_values,
        BinnedLayout::ColumnMajor,
        init_continuous_feature_quantile_cuts,
    )?;
    prepared.dataset.factor_exposures = factor_exposures;

    // For linear-leaf and feature-only exposure_penalty training the engine reads
    // `dataset.matrix.values` as raw (float) feature values.  The preparation step
    // above stores *bin indices* as f32 when `need_dense_values=true` (for
    // categorical encoding), so we must replace the DatasetMatrix with the original
    // floats here.  Categorical encoding runs afterwards and will overwrite its own
    // columns.
    if is_linear_leaf || is_exposure_feature_only {
        prepared.dataset.matrix = DatasetMatrix::new(row_count, feature_count, values.to_vec())?;
    }

    if let Some(config) = params.neutralization_config
        && config.kind == NeutralizationKind::PreTarget
    {
        validate_bridge_pre_target_neutralization_support(
            &params,
            objective,
            custom_objective_fn.as_ref(),
            validation_targets.is_some(),
        )?;
        apply_bridge_pre_target_neutralization(&mut prepared, config)?;
        params.neutralization_config = None;
    }

    // Split categorical features into native (low cardinality) and target-encoded (high cardinality).
    let mut native_cat_mappings: std::collections::HashMap<
        usize,
        std::collections::HashMap<String, u32>,
    > = std::collections::HashMap::new();
    let mut native_cat_infos: Vec<CategoricalFeatureInfo> = Vec::new();
    let mut target_encoding_specs: Vec<CategoricalTargetEncodingSpec> = Vec::new();

    if !categorical_specs.is_empty() && max_cat_threshold > 0 {
        for spec in &categorical_specs {
            // Count unique categories for this feature.
            let mut unique_cats: Vec<String> = spec.values.to_vec();
            unique_cats.sort();
            unique_cats.dedup();
            let num_unique = unique_cats.len();

            if num_unique <= max_cat_threshold && num_unique >= 2 {
                // Native categorical split: map categories to integer IDs.
                let cat_to_id: std::collections::HashMap<String, u32> = unique_cats
                    .iter()
                    .enumerate()
                    .map(|(i, cat)| (cat.clone(), i as u32))
                    .collect();

                // Re-bin the column in the binned matrix: category name → integer bin ID.
                let fi = spec.feature_index;
                let missing_bin = prepared.binned_matrix.missing_bin();
                // Guard: category IDs must not collide with the missing-value sentinel.
                if (num_unique as u16) > missing_bin {
                    return Err(EngineError::ContractViolation(format!(
                        "Native categorical feature {} has {} categories which would collide with the missing-value sentinel (bin {}). Reduce max_cat_threshold or increase continuous_binning_max_bins.",
                        fi, num_unique, missing_bin
                    )));
                }
                for (row_idx, cat_name) in spec.values.iter().enumerate() {
                    let bin_val = cat_to_id
                        .get(cat_name)
                        .map(|&id| id as u16)
                        .unwrap_or(missing_bin);
                    prepared.binned_matrix.set_bin(row_idx, fi, bin_val);
                }
                // Update max_bin if categories exceed current max.
                let cat_max_bin = (num_unique - 1) as u16;
                if cat_max_bin > prepared.binned_matrix.max_bin {
                    prepared.binned_matrix.set_max_bin(cat_max_bin);
                }

                native_cat_infos.push(CategoricalFeatureInfo {
                    feature_index: fi,
                    num_categories: num_unique,
                });
                native_cat_mappings.insert(fi, cat_to_id);
            } else {
                // Falls back to target encoding.
                target_encoding_specs.push(spec.clone());
            }
        }
    } else {
        target_encoding_specs = categorical_specs.clone();
    }

    let mut categorical_state = None;
    let mut target_encoded_bins = Vec::new();
    if !target_encoding_specs.is_empty() {
        let (encoded_prepared, state, feature_bins) =
            apply_categorical_encoding_to_training_matrices_multi(
                prepared,
                &target_encoding_specs,
            )?;
        prepared = encoded_prepared;
        categorical_state = Some(state);
        target_encoded_bins = feature_bins;
    }

    let mut validation_prepared = match (
        validation_values,
        validation_row_count,
        validation_targets,
    ) {
        (Some(values), Some(row_count), Some(targets)) => {
            if feature_count == 0 {
                return Err(EngineError::ContractViolation(
                    "validation feature_count must be greater than 0".to_string(),
                ));
            }
            let mut prepared_validation = prepare_validation_matrices_from_dense_values(
                values,
                row_count,
                feature_count,
                targets,
                validation_time_index,
                validation_sample_weights,
                validation_group_id,
                continuous_binning_strategy,
                &prepared.metadata,
                need_dense_values,
                continuous_binning_max_bins,
            )?;
            // Mirror the training matrix: linear leaves evaluate raw feature values,
            // but with `need_dense_values` the prepared matrix holds bin indices.
            // Without this the in-training validation curve (and so early stopping
            // and the auto-rounds holdout) scores linear leaves on bin indices.
            if is_linear_leaf {
                prepared_validation.dataset.matrix =
                    DatasetMatrix::new(row_count, feature_count, values.to_vec())?;
            }

            if !categorical_specs.is_empty() {
                if validation_categorical_values_list.len() != categorical_specs.len() {
                    return Err(EngineError::ContractViolation(format!(
                        "validation categorical values list length {} does not match categorical specs count {}",
                        validation_categorical_values_list.len(),
                        categorical_specs.len()
                    )));
                }

                // Apply native categorical binning to validation for native-split features.
                let val_row_count = prepared_validation.dataset.matrix.row_count;
                for (spec, val_cats) in categorical_specs
                    .iter()
                    .zip(&validation_categorical_values_list)
                {
                    if let Some(cat_to_id) = native_cat_mappings.get(&spec.feature_index) {
                        let fi = spec.feature_index;
                        let missing_bin = prepared_validation.binned_matrix.missing_bin();
                        // Update max_bin to match training matrix for this native categorical feature.
                        // (The sentinel collision was already validated on the training path.)
                        let num_unique = cat_to_id.len();
                        let cat_max_bin = (num_unique - 1) as u16;
                        if cat_max_bin > prepared_validation.binned_matrix.max_bin {
                            prepared_validation.binned_matrix.set_max_bin(cat_max_bin);
                        }
                        for (row_idx, cat_name) in val_cats.iter().enumerate() {
                            if row_idx < val_row_count {
                                let bin_val = cat_to_id
                                    .get(cat_name)
                                    .map(|&id| id as u16)
                                    .unwrap_or(missing_bin);
                                prepared_validation
                                    .binned_matrix
                                    .set_bin(row_idx, fi, bin_val);
                            }
                        }
                    }
                }

                // Apply target encoding only for features that weren't native-split.
                if !target_encoding_specs.is_empty() {
                    let validation_te_specs: Vec<CategoricalTargetEncodingSpec> =
                        target_encoding_specs
                            .iter()
                            .map(|te_spec| {
                                // Find the matching validation categorical values for this feature.
                                let orig_idx = categorical_specs
                                    .iter()
                                    .position(|s| s.feature_index == te_spec.feature_index)
                                    .expect(
                                        "target encoding spec must correspond to an original spec",
                                    );
                                CategoricalTargetEncodingSpec {
                                    feature_index: te_spec.feature_index,
                                    values: validation_categorical_values_list[orig_idx].clone(),
                                    config: te_spec.config.clone(),
                                }
                            })
                            .collect();
                    prepared_validation = apply_categorical_encoding_to_validation_matrices_multi(
                        prepared_validation,
                        &target_encoded_bins,
                        &validation_te_specs,
                    )?;
                }
            }
            Some(prepared_validation)
        }
        (None, None, None) => None,
        _ => {
            return Err(EngineError::ContractViolation(
                "validation rows, targets, and row_count must be provided together".to_string(),
            ));
        }
    };

    if feature_bundling == "exact" {
        let mut excluded_features = vec![false; feature_count];
        for spec in &categorical_specs {
            excluded_features[spec.feature_index] = true;
        }
        for (feature, &constraint) in params.monotone_constraints.iter().enumerate() {
            if constraint != 0 && feature < feature_count {
                excluded_features[feature] = true;
            }
        }
        for group in &params.interaction_constraints {
            for &feature in group {
                let feature = feature as usize;
                if feature < feature_count {
                    excluded_features[feature] = true;
                }
            }
        }

        let map = discover_exact_feature_bundles(&prepared.binned_matrix, &excluded_features)?;
        let validation_conflicts = validation_prepared
            .as_ref()
            .map(|validation| count_exact_feature_bundle_conflicts(&validation.binned_matrix, &map))
            .transpose()?
            .unwrap_or(0);
        let active = map.bundle_count() > 0 && validation_conflicts == 0;
        feature_bundling_diagnostics = NativeFeatureBundlingDiagnostics {
            active,
            original_feature_count: feature_count,
            effective_feature_count: if active {
                map.effective_feature_count()
            } else {
                feature_count
            },
            bundle_count: if active { map.bundle_count() } else { 0 },
            bundled_feature_count: if active {
                map.bundled_feature_count()
            } else {
                0
            },
            skipped_feature_count: map.skipped_feature_count(),
            observed_conflict_count: map.observed_conflict_count() + validation_conflicts,
        };
        if active {
            if let Some(validation) = validation_prepared.as_mut() {
                replace_with_exact_feature_bundles(&mut validation.binned_matrix, map.clone())?;
            }
            replace_with_exact_feature_bundles(&mut prepared.binned_matrix, map)?;
        }
    }

    // Warm-start: load existing single-output model if init_artifact_bytes is provided.
    // Multiclass warm-start is handled separately in the multiclass_softmax branch
    // because multiclass artifacts have a different format (MultiClassTrees section).
    let warm_start_state = if objective != "multiclass_softmax" {
        if let Some(init_bytes) = init_artifact_bytes {
            let init_model = TrainedModel::from_artifact_bytes(init_bytes)?;
            if init_model.feature_count != feature_count {
                return Err(EngineError::ContractViolation(format!(
                    "init_model feature_count {} does not match training data feature_count {}",
                    init_model.feature_count, feature_count,
                )));
            }
            let initial_rounds = init_model.rounds_completed();
            // v0.7.3: pull the persisted EMA snapshot (if any) so a
            // MorphBoost warm-start resumes from the previous fit's
            // EMA state rather than restarting it cold.  v1 artifacts
            // (pre-v0.7.3) decode with empty `ema_stats`; we keep
            // `initial_ema_stats = None` for that case so the engine
            // falls back to a cold EMA (preserving prior behaviour).
            let initial_ema_stats = init_model
                .morph_metadata
                .as_ref()
                .filter(|m| !m.ema_stats.is_empty())
                .map(|m| m.ema_stats.clone());
            // v0.10.0+: when the prior fit used DART, capture per-stump
            // tree_weight so the continuation can seed dart_state.tree_weights.
            // Detected by any stump carrying a non-default weight.
            let initial_dart_tree_weights = if init_model
                .stumps
                .iter()
                .any(|s| (s.tree_weight - 1.0).abs() > f32::EPSILON)
            {
                Some(init_model.stumps.iter().map(|s| s.tree_weight).collect())
            } else {
                None
            };
            Some(WarmStartState {
                requires_init_score: init_model.requires_init_score,
                baseline_prediction: init_model.baseline_prediction,
                stumps: init_model.stumps,
                initial_rounds_completed: initial_rounds,
                initial_ema_stats,
                initial_dart_tree_weights,
            })
        } else {
            None
        }
    } else {
        None
    };

    let bridge_prepare_seconds = bridge_start.elapsed().as_secs_f64();
    let user_seed = params.seed;
    let tweedie_variance_power = params.tweedie_variance_power;
    let poisson_max_delta_step = params.poisson_max_delta_step;
    let glm_hessian = params.glm_hessian;
    let quantile_alpha = params.quantile_alpha;
    let huber_delta = params.huber_delta;
    let remaining = max_fit_seconds.map(|limit| limit - bridge_start.elapsed().as_secs_f64());
    if remaining.is_some_and(|limit| limit <= 0.0) {
        return Err(EngineError::TimeLimitExceeded);
    }
    let mut neutralization_skip_cols: Vec<usize> = categorical_specs
        .iter()
        .map(|spec| spec.feature_index)
        .collect();
    for cat in &native_cat_infos {
        if !neutralization_skip_cols.contains(&cat.feature_index) {
            neutralization_skip_cols.push(cat.feature_index);
        }
    }
    let mut trainer = Trainer::new(params)?
        .with_categorical_features(native_cat_infos.clone())
        .with_neutralization_skip_cols(neutralization_skip_cols)
        .with_fit_time_limit_seconds(remaining)?
        .with_round_observer(round_observer)
        .with_init_scores(init_score, eval_init_score)?;
    if let Some(era_values) = eras {
        trainer = trainer.with_era_ids(era_values);
    }
    if benchmark.is_some() && num_classes.is_some_and(|k| k > 2) {
        return Err(EngineError::NotImplemented(
            "benchmark-orthogonal boosting is not supported for multiclass models".to_string(),
        ));
    }
    trainer = trainer.with_benchmark_orthogonal(benchmark);
    let backend = CpuBackend;
    let native_start = Instant::now();

    // Build the custom metric callback if provided
    let custom_metric_cb = if let Some(metric_fn) = custom_metric_fn {
        Some(CustomPythonMetricCallback::new(metric_fn)?)
    } else {
        None
    };
    let custom_metric_ref: Option<&dyn PerRoundMetricCallback> = custom_metric_cb
        .as_ref()
        .map(|cb| cb as &dyn PerRoundMetricCallback);

    let objective_family = match objective {
        "binary_crossentropy" => ObjectiveFamily::BinaryClassification,
        "multiclass_softmax" => ObjectiveFamily::MulticlassClassification,
        "queryrmse" | "rank_pairwise" | "rank_ndcg" | "rank_xendcg" | "rank_ndcg_smoothed"
        | "yetirank" => ObjectiveFamily::Ranking,
        _ => ObjectiveFamily::Regression,
    };

    macro_rules! run_training {
        ($obj:expr) => {{
            let controls = trainer.iteration_controls_for_objective_family(
                &prepared.dataset,
                &prepared.binned_matrix,
                rounds,
                training_policy,
                objective_family,
            )?;
            if let Some(warm_start) = warm_start_state.clone() {
                if let Some(validation_prepared) = validation_prepared.as_ref() {
                    trainer.fit_iterations_warm_start_with_validation_and_metric(
                        &prepared.dataset,
                        &prepared.binned_matrix,
                        alloygbm_engine::ValidationDatasetRef {
                            dataset: &validation_prepared.dataset,
                            binned_matrix: &validation_prepared.binned_matrix,
                        },
                        &backend,
                        $obj,
                        controls,
                        warm_start,
                        custom_metric_ref,
                    )?
                } else {
                    trainer.fit_iterations_warm_start(
                        &prepared.dataset,
                        &prepared.binned_matrix,
                        &backend,
                        $obj,
                        controls,
                        warm_start,
                    )?
                }
            } else if let Some(validation_prepared) = validation_prepared.as_ref() {
                trainer.fit_iterations_with_validation_and_metric(
                    &prepared.dataset,
                    &prepared.binned_matrix,
                    alloygbm_engine::ValidationDatasetRef {
                        dataset: &validation_prepared.dataset,
                        binned_matrix: &validation_prepared.binned_matrix,
                    },
                    &backend,
                    $obj,
                    controls,
                    custom_metric_ref,
                )?
            } else {
                trainer.fit_iterations_with_summary(
                    &prepared.dataset,
                    &prepared.binned_matrix,
                    &backend,
                    $obj,
                    controls,
                )?
            }
        }};
    }

    let mut summary = match objective {
        "squared_error" => run_training!(&SquaredErrorObjective),
        "binary_crossentropy" => run_training!(&BinaryCrossEntropyObjective),
        "poisson" => {
            let obj = PoissonObjective::new(poisson_max_delta_step).with_glm_hessian(glm_hessian);
            run_training!(&obj)
        }
        "gamma" => run_training!(&GammaObjective::default().with_glm_hessian(glm_hessian)),
        "quantile" => {
            let obj = QuantileObjective {
                alpha: quantile_alpha,
            };
            run_training!(&obj)
        }
        "tweedie" => {
            let obj = TweedieObjective::new(tweedie_variance_power)?.with_glm_hessian(glm_hessian);
            run_training!(&obj)
        }
        "huber" => {
            let obj = HuberObjective::new(huber_delta)?;
            run_training!(&obj)
        }
        "pseudo_huber" => {
            let obj = PseudoHuberObjective::new(huber_delta)?;
            run_training!(&obj)
        }
        "absolute_error" | "l1" | "mae" => run_training!(&AbsoluteErrorObjective),
        "queryrmse" | "rank_pairwise" | "rank_ndcg" | "rank_xendcg" | "rank_ndcg_smoothed"
        | "yetirank" => {
            let group_id = prepared.dataset.group_id.as_ref().ok_or_else(|| {
                EngineError::ContractViolation(format!(
                    "objective '{objective}' requires group_id to be provided"
                ))
            })?;
            let val_group_id = validation_prepared
                .as_ref()
                .and_then(|vp| vp.dataset.group_id.as_ref());
            match objective {
                "queryrmse" => {
                    let mut obj = QueryRMSEObjective::new(group_id);
                    if let Some(vg) = val_group_id {
                        obj = obj.with_validation_group(vg);
                    }
                    run_training!(&obj)
                }
                "rank_pairwise" => {
                    let mut obj =
                        PairwiseRankingObjective::new_with_sigma(group_id, ranking_sigma)?;
                    if let Some(vg) = val_group_id {
                        obj = obj.with_validation_group(vg);
                    }
                    run_training!(&obj)
                }
                "rank_ndcg" => {
                    let mut obj = LambdaMARTObjective::new_with_options(
                        group_id,
                        ranking_sigma,
                        lambdarank_truncation_level,
                        lambdarank_normalize,
                    )?;
                    if let Some(vg) = val_group_id {
                        obj = obj.with_validation_group(vg);
                    }
                    run_training!(&obj)
                }
                "rank_xendcg" => {
                    let mut obj = XeNDCGObjective::new(group_id);
                    if let Some(vg) = val_group_id {
                        obj = obj.with_validation_group(vg);
                    }
                    run_training!(&obj)
                }
                "rank_ndcg_smoothed" => {
                    let mut obj = SmoothedNdcgObjective::new_with_sigma(
                        group_id,
                        10,
                        user_seed,
                        ranking_sigma,
                    )?;
                    if let Some(vg) = val_group_id {
                        obj = obj.with_validation_group(vg);
                    }
                    run_training!(&obj)
                }
                "yetirank" => {
                    let mut obj = YetiRankObjective::new_with_sigma(
                        group_id,
                        YETIRANK_DEFAULT_PERMUTATIONS,
                        user_seed,
                        ranking_sigma,
                    )?;
                    if let Some(vg) = val_group_id {
                        obj = obj.with_validation_group(vg);
                    }
                    run_training!(&obj)
                }
                _ => unreachable!(),
            }
        }
        "multiclass_softmax" => {
            let k = num_classes.ok_or_else(|| {
                EngineError::InvalidConfig(
                    "multiclass_softmax objective requires num_classes to be specified".to_string(),
                )
            })?;
            if k < 2 {
                return Err(EngineError::InvalidConfig(format!(
                    "multiclass_softmax requires num_classes >= 2, got {k}"
                )));
            }
            let mc_obj = MultiClassSoftmaxObjective::new(k)?;
            let controls = trainer.iteration_controls_for_objective_family(
                &prepared.dataset,
                &prepared.binned_matrix,
                rounds,
                training_policy,
                ObjectiveFamily::MulticlassClassification,
            )?;

            // Build multiclass warm-start state from init_artifact_bytes if available
            let mc_warm_start = if let Some(init_bytes) = init_artifact_bytes {
                let init_mc_model = MultiClassTrainedModel::from_artifact_bytes(init_bytes)?;
                if init_mc_model.has_categorical_splits_without_bitsets() {
                    return Err(EngineError::ContractViolation(
                        alloygbm_engine::LEGACY_MULTICLASS_CATEGORICAL_MESSAGE.to_string(),
                    ));
                }
                if init_mc_model.feature_count != feature_count {
                    return Err(EngineError::ContractViolation(format!(
                        "init_model feature_count {} does not match training data feature_count {}",
                        init_mc_model.feature_count, feature_count,
                    )));
                }
                if init_mc_model.num_classes != k {
                    return Err(EngineError::ContractViolation(format!(
                        "init_model num_classes {} does not match training num_classes {}",
                        init_mc_model.num_classes, k,
                    )));
                }
                let initial_rounds = init_mc_model.rounds_completed();
                // v0.7.3: pull the persisted EMA snapshot (one entry
                // per class) so MorphBoost warm-start resumes from
                // the previous fit's EMA.  v1 artifacts decode with
                // empty `ema_stats`; treat that as "no snapshot" so
                // the engine falls back to a cold EMA.
                let initial_ema_stats = init_mc_model
                    .morph_metadata
                    .as_ref()
                    .filter(|m| !m.ema_stats.is_empty())
                    .map(|m| m.ema_stats.clone());
                // Build the round-major × class-k warm-start prefix from
                // encoded tree ids. Missing leading or internal ids are
                // phantom logical rounds and retain the neutral 1.0 weight.
                let initial_dart_tree_weights = multiclass_warm_start_dart_weights(&init_mc_model)?;
                Some(MultiClassWarmStartState {
                    requires_init_score: init_mc_model.requires_init_score,
                    baseline_predictions: init_mc_model.baseline_predictions,
                    class_stumps: init_mc_model.class_stumps,
                    initial_rounds_completed: initial_rounds,
                    initial_ema_stats,
                    initial_dart_tree_weights,
                })
            } else {
                None
            };

            let mc_summary = if let Some(ws) = mc_warm_start {
                if let Some(validation_prepared) = validation_prepared.as_ref() {
                    trainer.fit_multiclass_iterations_warm_start_with_validation_summary(
                        &prepared.dataset,
                        &prepared.binned_matrix,
                        alloygbm_engine::ValidationDatasetRef {
                            dataset: &validation_prepared.dataset,
                            binned_matrix: &validation_prepared.binned_matrix,
                        },
                        &backend,
                        &mc_obj,
                        controls,
                        ws,
                    )?
                } else {
                    trainer.fit_multiclass_iterations_warm_start_with_summary(
                        &prepared.dataset,
                        &prepared.binned_matrix,
                        &backend,
                        &mc_obj,
                        controls,
                        ws,
                    )?
                }
            } else if let Some(validation_prepared) = validation_prepared.as_ref() {
                trainer.fit_multiclass_iterations_with_validation_summary(
                    &prepared.dataset,
                    &prepared.binned_matrix,
                    alloygbm_engine::ValidationDatasetRef {
                        dataset: &validation_prepared.dataset,
                        binned_matrix: &validation_prepared.binned_matrix,
                    },
                    &backend,
                    &mc_obj,
                    controls,
                )?
            } else {
                trainer.fit_multiclass_iterations_with_summary(
                    &prepared.dataset,
                    &prepared.binned_matrix,
                    &backend,
                    &mc_obj,
                    controls,
                )?
            };
            let native_train_seconds = native_start.elapsed().as_secs_f64();
            let native_summary = build_native_training_summary_from_multiclass(
                &mc_summary,
                bridge_prepare_seconds,
                native_train_seconds,
                objective,
            );
            let mut mc_model = mc_summary.model;
            if let Some(state) = categorical_state {
                mc_model = mc_model.with_categorical_state(Some(state))?;
            }
            let artifact_bytes = mc_model.to_artifact_bytes()?;
            return Ok(NativeTrainingResult {
                artifact_bytes,
                summary: native_summary,
                continuous_binning_metadata: prepared.metadata.into(),
                feature_bundling_diagnostics,
                native_cat_mappings: native_cat_mappings.clone(),
                target_encoding_bins: target_encoding_bins_for_python(&target_encoded_bins),
                target_encoding_unknown_bins: target_encoding_unknown_bins_for_python(
                    &target_encoded_bins,
                ),
            });
        }
        "custom" => {
            let grad_fn = custom_objective_fn.ok_or_else(|| {
                EngineError::ContractViolation(
                    "objective 'custom' requires a custom_objective_fn to be provided".to_string(),
                )
            })?;
            let obj = CustomPythonObjective::new(grad_fn, custom_loss_fn);
            run_training!(&obj)
        }
        other => {
            return Err(EngineError::InvalidConfig(format!(
                "unknown objective '{other}', expected one of: squared_error, \
                 binary_crossentropy, multiclass_softmax, custom, queryrmse, rank_pairwise, \
                 rank_ndcg, rank_xendcg, rank_ndcg_smoothed, yetirank, poisson, gamma, tweedie"
            )));
        }
    };
    let native_train_seconds = native_start.elapsed().as_secs_f64();

    let mut model = summary.model;
    if store_node_debug_stats {
        model = model.with_node_debug_stats_from_stumps()?;
    }
    if let Some(state) = categorical_state {
        model = model.with_categorical_state(Some(state))?;
    }
    // Store native categorical feature indices in the model for artifact serialization.
    model.native_categorical_feature_indices = native_cat_infos
        .iter()
        .map(|c| c.feature_index as u32)
        .collect();
    let artifact_bytes = model.to_artifact_bytes()?;
    summary.model = model;

    Ok(NativeTrainingResult {
        artifact_bytes,
        summary: build_native_training_summary(
            &summary,
            bridge_prepare_seconds,
            native_train_seconds,
            objective,
        ),
        continuous_binning_metadata: prepared.metadata.into(),
        feature_bundling_diagnostics,
        native_cat_mappings,
        target_encoding_bins: target_encoding_bins_for_python(&target_encoded_bins),
        target_encoding_unknown_bins: target_encoding_unknown_bins_for_python(&target_encoded_bins),
    })
}

fn target_encoding_bins_for_python(
    feature_bins: &[TargetEncodedFeatureBins],
) -> std::collections::HashMap<usize, std::collections::HashMap<String, u32>> {
    feature_bins
        .iter()
        .map(|bins| {
            let mapping = bins
                .category_bins
                .iter()
                .map(|(category, &bin)| (category.clone(), u32::from(bin)))
                .collect();
            (bins.feature_index, mapping)
        })
        .collect()
}

fn target_encoding_unknown_bins_for_python(
    feature_bins: &[TargetEncodedFeatureBins],
) -> std::collections::HashMap<usize, u32> {
    feature_bins
        .iter()
        .map(|bins| (bins.feature_index, u32::from(bins.unknown_bin)))
        .collect()
}

#[pyfunction(signature = (
    rows,
    targets,
    learning_rate,
    max_depth,
    row_subsample,
    col_subsample,
    min_validation_improvement,
    seed,
    deterministic,
    rounds=DEFAULT_TRAIN_ROUNDS,
    early_stopping_rounds=None,
    categorical_feature_index=None,
    categorical_feature_values=None,
    training_policy="auto",
    store_node_stats=false,
    categorical_smoothing=20.0,
    categorical_min_samples_leaf=1,
    categorical_time_aware=false,
    categorical_encoding_folds=0,
    time_index=None,
    continuous_binning_strategy="linear",
    continuous_binning_max_bins=255,
    quantile_sketch_max_rows=None,
    tail_bin_fraction=0.0,
    objective="squared_error",
    morph_config=None,
    leaf_model="constant",
    pl_split_candidates=0,
    colsample_bynode=1.0,
    leaf_solver="standard",
    dro_radius=0.05,
    dro_metric="wasserstein",
    neutralization="none",
    factor_neutralization_lambda=1e-6,
    factor_penalty=0.0,
    neutralization_per_era=false,
    factor_exposure_values=None,
    factor_exposure_row_count=None,
    factor_exposure_factor_count=None,
    boosting_mode="standard",
    goss_top_rate=None,
    goss_other_rate=None,
    dart_drop_rate=None,
    dart_max_drop=None,
    dart_normalize_type=None,
    dart_sample_type=None,
    dart_skip_drop=None,
    mvs_reg=None,
    tweedie_variance_power=None,
    poisson_max_delta_step=None,
    quantile_alpha=None,
    ranking_sigma=1.0,
    lambdarank_truncation_level=None::<usize>,
    lambdarank_normalize=false,
    n_jobs=None::<FitThreadCount>,
    era_split_mode="none",
    era_split_buckets=64,
    era_split_min_eras=2,
    era_split_beta=0.0,
    era_split_directional_power=1.0,
    era_screen_top_q=None,
    era_max_depth=None,
    eras=None::<Vec<i64>>
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn train_regression_artifact(
    py: Python<'_>,
    rows: Vec<Vec<f32>>,
    targets: Vec<f32>,
    learning_rate: f32,
    max_depth: u16,
    row_subsample: f32,
    col_subsample: f32,
    min_validation_improvement: f32,
    seed: u64,
    deterministic: bool,
    rounds: usize,
    early_stopping_rounds: Option<u16>,
    categorical_feature_index: Option<usize>,
    categorical_feature_values: Option<Vec<String>>,
    training_policy: &str,
    store_node_stats: bool,
    categorical_smoothing: f64,
    categorical_min_samples_leaf: u32,
    categorical_time_aware: bool,
    categorical_encoding_folds: u32,
    time_index: Option<Vec<i64>>,
    continuous_binning_strategy: &str,
    continuous_binning_max_bins: usize,
    quantile_sketch_max_rows: Option<usize>,
    tail_bin_fraction: f32,
    objective: &str,
    morph_config: Option<pyo3::Bound<'_, pyo3::types::PyDict>>,
    leaf_model: &str,
    pl_split_candidates: usize,
    colsample_bynode: f32,
    leaf_solver: &str,
    dro_radius: f32,
    dro_metric: &str,
    neutralization: &str,
    factor_neutralization_lambda: f32,
    factor_penalty: f32,
    neutralization_per_era: bool,
    factor_exposure_values: Option<Vec<f32>>,
    factor_exposure_row_count: Option<usize>,
    factor_exposure_factor_count: Option<usize>,
    boosting_mode: &str,
    goss_top_rate: Option<f32>,
    goss_other_rate: Option<f32>,
    dart_drop_rate: Option<f32>,
    dart_max_drop: Option<usize>,
    dart_normalize_type: Option<&str>,
    dart_sample_type: Option<&str>,
    dart_skip_drop: Option<f32>,
    mvs_reg: Option<f32>,
    tweedie_variance_power: Option<f32>,
    poisson_max_delta_step: Option<f32>,
    quantile_alpha: Option<f32>,
    ranking_sigma: f32,
    lambdarank_truncation_level: Option<usize>,
    lambdarank_normalize: bool,
    n_jobs: Option<FitThreadCount>,
    era_split_mode: &str,
    era_split_buckets: usize,
    era_split_min_eras: usize,
    era_split_beta: f32,
    era_split_directional_power: f32,
    era_screen_top_q: Option<usize>,
    era_max_depth: Option<usize>,
    eras: Option<Vec<i64>>,
) -> PyResult<Vec<u8>> {
    let n_jobs = n_jobs.map(FitThreadCount::into_inner);
    let parsed_morph_config = morph_config
        .map(|d| parse_morph_config_from_pydict(&d))
        .transpose()?;
    let parsed_leaf_model = parse_leaf_model(leaf_model)?;
    let parsed_leaf_solver = parse_leaf_solver(leaf_solver)?;
    let parsed_dro_config = parse_dro_config(parsed_leaf_solver, dro_radius, dro_metric)?;
    let parsed_neutralization_config =
        parse_neutralization_config(neutralization, factor_neutralization_lambda, factor_penalty)?;
    validate_neutralization_leaf_model(parsed_neutralization_config, parsed_leaf_model)?;
    let factor_exposures = parse_factor_exposure_matrix(
        factor_exposure_values,
        factor_exposure_row_count,
        factor_exposure_factor_count,
    )?;
    if rounds == 0 {
        return Err(PyValueError::new_err("rounds must be greater than 0"));
    }
    let effective_rounds = rounds.min(MAX_SUPPORTED_TRAIN_ROUNDS);
    let training_policy = parse_training_policy(training_policy).map_err(engine_error_to_pyerr)?;
    let continuous_binning_strategy =
        parse_continuous_binning_strategy(continuous_binning_strategy)
            .map_err(engine_error_to_pyerr)?;
    let parsed_boosting_mode = parse_boosting_mode(
        boosting_mode,
        goss_top_rate,
        goss_other_rate,
        dart_drop_rate,
        dart_max_drop,
        dart_normalize_type,
        dart_sample_type,
        dart_skip_drop,
        mvs_reg,
        None,
    )?;
    let mut params = build_train_params(
        learning_rate,
        max_depth,
        row_subsample,
        col_subsample,
        min_validation_improvement,
        seed,
        deterministic,
        early_stopping_rounds,
        1,
        0.0,
        0.0,
        0.0,
        0.0, // min_split_gain
        Vec::new(),
        Vec::new(),
        Vec::new(),
        None,
        TreeGrowth::Level,
        parsed_morph_config,
        parsed_leaf_model,
        parsed_leaf_solver,
        parsed_dro_config,
        parsed_neutralization_config,
        neutralization_per_era,
        parsed_boosting_mode,
        tweedie_variance_power.unwrap_or(1.5),
        poisson_max_delta_step.unwrap_or(0.7),
        quantile_alpha.unwrap_or(0.5),
        pl_split_candidates,
        colsample_bynode,
    );
    apply_era_split_params(
        &mut params,
        era_split_mode,
        era_split_buckets,
        era_split_min_eras,
        era_split_beta,
        era_split_directional_power,
        era_screen_top_q,
        era_max_depth,
    )?;

    let categorical_spec = resolve_categorical_spec(
        categorical_feature_index,
        categorical_feature_values,
        categorical_smoothing,
        categorical_min_samples_leaf,
        categorical_time_aware,
        categorical_encoding_folds,
        params.seed,
        rows.len(),
    )
    .map_err(engine_error_to_pyerr)?;

    let (dense_values, row_count, feature_count) =
        flatten_rows(&rows).map_err(engine_error_to_pyerr)?;
    let objective_name = objective.to_string();
    py.detach(|| {
        install_in_fit_pool(n_jobs, || {
            train_regression_artifact_with_summary_dense_impl(
                &dense_values,
                row_count,
                feature_count,
                &targets,
                None, // sample_weights
                None, // group_id
                factor_exposures,
                None,
                None,
                None,
                None, // validation_sample_weights
                None, // validation_group_id
                params,
                effective_rounds,
                time_index,
                None,
                categorical_spec.into_iter().collect(),
                Vec::new(),
                training_policy,
                store_node_stats,
                continuous_binning_strategy,
                continuous_binning_max_bins,
                quantile_sketch_max_rows,
                tail_bin_fraction,
                "off",
                objective_name.as_str(),
                ranking_sigma,
                lambdarank_truncation_level,
                lambdarank_normalize,
                None, // init_artifact_bytes
                None, // num_classes
                None, // custom_objective_fn
                None, // custom_loss_fn
                None, // custom_metric_fn
                0,    // max_cat_threshold (disabled for non-summary paths)
                None, // init_continuous_feature_quantile_cuts
                None, // max_fit_seconds
                eras,
                None, // benchmark
                None, // round_observer
                None, // init_score
                None, // eval_init_score
            )
            .map_err(engine_error_to_pyerr)
        })
    })
    .map(|result| result.artifact_bytes)
}

#[pyfunction(signature = (
    values,
    row_count,
    feature_count,
    targets,
    learning_rate,
    max_depth,
    row_subsample,
    col_subsample,
    min_validation_improvement,
    seed,
    deterministic,
    rounds=DEFAULT_TRAIN_ROUNDS,
    early_stopping_rounds=None,
    categorical_feature_index=None,
    categorical_feature_values=None,
    training_policy="auto",
    store_node_stats=false,
    categorical_smoothing=20.0,
    categorical_min_samples_leaf=1,
    categorical_time_aware=false,
    categorical_encoding_folds=0,
    time_index=None,
    continuous_binning_strategy="linear",
    continuous_binning_max_bins=255,
    quantile_sketch_max_rows=None,
    tail_bin_fraction=0.0,
    objective="squared_error",
    morph_config=None,
    leaf_model="constant",
    pl_split_candidates=0,
    colsample_bynode=1.0,
    leaf_solver="standard",
    dro_radius=0.05,
    dro_metric="wasserstein",
    neutralization="none",
    factor_neutralization_lambda=1e-6,
    factor_penalty=0.0,
    neutralization_per_era=false,
    factor_exposure_values=None,
    factor_exposure_row_count=None,
    factor_exposure_factor_count=None,
    boosting_mode="standard",
    goss_top_rate=None,
    goss_other_rate=None,
    dart_drop_rate=None,
    dart_max_drop=None,
    dart_normalize_type=None,
    dart_sample_type=None,
    dart_skip_drop=None,
    mvs_reg=None,
    tweedie_variance_power=None,
    poisson_max_delta_step=None,
    quantile_alpha=None,
    ranking_sigma=1.0,
    lambdarank_truncation_level=None::<usize>,
    lambdarank_normalize=false,
    n_jobs=None::<FitThreadCount>,
    era_split_mode="none",
    era_split_buckets=64,
    era_split_min_eras=2,
    era_split_beta=0.0,
    era_split_directional_power=1.0,
    era_screen_top_q=None,
    era_max_depth=None,
    eras=None::<Vec<i64>>
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn train_regression_artifact_dense(
    py: Python<'_>,
    values: Vec<f32>,
    row_count: usize,
    feature_count: usize,
    targets: Vec<f32>,
    learning_rate: f32,
    max_depth: u16,
    row_subsample: f32,
    col_subsample: f32,
    min_validation_improvement: f32,
    seed: u64,
    deterministic: bool,
    rounds: usize,
    early_stopping_rounds: Option<u16>,
    categorical_feature_index: Option<usize>,
    categorical_feature_values: Option<Vec<String>>,
    training_policy: &str,
    store_node_stats: bool,
    categorical_smoothing: f64,
    categorical_min_samples_leaf: u32,
    categorical_time_aware: bool,
    categorical_encoding_folds: u32,
    time_index: Option<Vec<i64>>,
    continuous_binning_strategy: &str,
    continuous_binning_max_bins: usize,
    quantile_sketch_max_rows: Option<usize>,
    tail_bin_fraction: f32,
    objective: &str,
    morph_config: Option<pyo3::Bound<'_, pyo3::types::PyDict>>,
    leaf_model: &str,
    pl_split_candidates: usize,
    colsample_bynode: f32,
    leaf_solver: &str,
    dro_radius: f32,
    dro_metric: &str,
    neutralization: &str,
    factor_neutralization_lambda: f32,
    factor_penalty: f32,
    neutralization_per_era: bool,
    factor_exposure_values: Option<Vec<f32>>,
    factor_exposure_row_count: Option<usize>,
    factor_exposure_factor_count: Option<usize>,
    boosting_mode: &str,
    goss_top_rate: Option<f32>,
    goss_other_rate: Option<f32>,
    dart_drop_rate: Option<f32>,
    dart_max_drop: Option<usize>,
    dart_normalize_type: Option<&str>,
    dart_sample_type: Option<&str>,
    dart_skip_drop: Option<f32>,
    mvs_reg: Option<f32>,
    tweedie_variance_power: Option<f32>,
    poisson_max_delta_step: Option<f32>,
    quantile_alpha: Option<f32>,
    ranking_sigma: f32,
    lambdarank_truncation_level: Option<usize>,
    lambdarank_normalize: bool,
    n_jobs: Option<FitThreadCount>,
    era_split_mode: &str,
    era_split_buckets: usize,
    era_split_min_eras: usize,
    era_split_beta: f32,
    era_split_directional_power: f32,
    era_screen_top_q: Option<usize>,
    era_max_depth: Option<usize>,
    eras: Option<Vec<i64>>,
) -> PyResult<Vec<u8>> {
    let n_jobs = n_jobs.map(FitThreadCount::into_inner);
    let parsed_morph_config = morph_config
        .map(|d| parse_morph_config_from_pydict(&d))
        .transpose()?;
    let parsed_leaf_model = parse_leaf_model(leaf_model)?;
    let parsed_leaf_solver = parse_leaf_solver(leaf_solver)?;
    let parsed_dro_config = parse_dro_config(parsed_leaf_solver, dro_radius, dro_metric)?;
    let parsed_neutralization_config =
        parse_neutralization_config(neutralization, factor_neutralization_lambda, factor_penalty)?;
    validate_neutralization_leaf_model(parsed_neutralization_config, parsed_leaf_model)?;
    let factor_exposures = parse_factor_exposure_matrix(
        factor_exposure_values,
        factor_exposure_row_count,
        factor_exposure_factor_count,
    )?;
    if rounds == 0 {
        return Err(PyValueError::new_err("rounds must be greater than 0"));
    }
    let effective_rounds = rounds.min(MAX_SUPPORTED_TRAIN_ROUNDS);
    let training_policy = parse_training_policy(training_policy).map_err(engine_error_to_pyerr)?;
    let continuous_binning_strategy =
        parse_continuous_binning_strategy(continuous_binning_strategy)
            .map_err(engine_error_to_pyerr)?;
    let parsed_boosting_mode = parse_boosting_mode(
        boosting_mode,
        goss_top_rate,
        goss_other_rate,
        dart_drop_rate,
        dart_max_drop,
        dart_normalize_type,
        dart_sample_type,
        dart_skip_drop,
        mvs_reg,
        None,
    )?;
    let mut params = build_train_params(
        learning_rate,
        max_depth,
        row_subsample,
        col_subsample,
        min_validation_improvement,
        seed,
        deterministic,
        early_stopping_rounds,
        1,
        0.0,
        0.0,
        0.0,
        0.0, // min_split_gain
        Vec::new(),
        Vec::new(),
        Vec::new(),
        None,
        TreeGrowth::Level,
        parsed_morph_config,
        parsed_leaf_model,
        parsed_leaf_solver,
        parsed_dro_config,
        parsed_neutralization_config,
        neutralization_per_era,
        parsed_boosting_mode,
        tweedie_variance_power.unwrap_or(1.5),
        poisson_max_delta_step.unwrap_or(0.7),
        quantile_alpha.unwrap_or(0.5),
        pl_split_candidates,
        colsample_bynode,
    );
    apply_era_split_params(
        &mut params,
        era_split_mode,
        era_split_buckets,
        era_split_min_eras,
        era_split_beta,
        era_split_directional_power,
        era_screen_top_q,
        era_max_depth,
    )?;
    let categorical_spec = resolve_categorical_spec(
        categorical_feature_index,
        categorical_feature_values,
        categorical_smoothing,
        categorical_min_samples_leaf,
        categorical_time_aware,
        categorical_encoding_folds,
        params.seed,
        row_count,
    )
    .map_err(engine_error_to_pyerr)?;
    let objective_name = objective.to_string();
    py.detach(|| {
        install_in_fit_pool(n_jobs, || {
            train_regression_artifact_with_summary_dense_impl(
                &values,
                row_count,
                feature_count,
                &targets,
                None, // sample_weights
                None, // group_id
                factor_exposures,
                None,
                None,
                None,
                None, // validation_sample_weights
                None, // validation_group_id
                params,
                effective_rounds,
                time_index,
                None,
                categorical_spec.into_iter().collect(),
                Vec::new(),
                training_policy,
                store_node_stats,
                continuous_binning_strategy,
                continuous_binning_max_bins,
                quantile_sketch_max_rows,
                tail_bin_fraction,
                "off",
                objective_name.as_str(),
                ranking_sigma,
                lambdarank_truncation_level,
                lambdarank_normalize,
                None, // init_artifact_bytes
                None, // num_classes
                None, // custom_objective_fn
                None, // custom_loss_fn
                None, // custom_metric_fn
                0,    // max_cat_threshold (disabled for non-summary paths)
                None, // init_continuous_feature_quantile_cuts
                None, // max_fit_seconds
                eras,
                None, // benchmark
                None, // round_observer
                None, // init_score
                None, // eval_init_score
            )
            .map_err(engine_error_to_pyerr)
        })
    })
    .map(|result| result.artifact_bytes)
}

#[pyfunction(signature = (
    rows,
    targets,
    learning_rate,
    max_depth,
    row_subsample,
    col_subsample,
    min_validation_improvement,
    seed,
    deterministic,
    rounds=DEFAULT_TRAIN_ROUNDS,
    early_stopping_rounds=None,
    min_data_in_leaf=1,
    lambda_l1=0.0,
    lambda_l2=0.0,
    min_child_hessian=0.0,
    sample_weights=None,
    group_id=None,
    min_split_gain=0.0,
    validation_rows=None,
    validation_targets=None,
    validation_sample_weights=None,
    validation_group_id=None,
    validation_time_index=None,
    categorical_feature_index=None,
    categorical_feature_values=None,
    validation_categorical_feature_values=None,
    training_policy="auto",
    store_node_stats=false,
    categorical_smoothing=20.0,
    categorical_min_samples_leaf=1,
    categorical_time_aware=false,
    categorical_encoding_folds=0,
    time_index=None,
    continuous_binning_strategy="linear",
    continuous_binning_max_bins=255,
    quantile_sketch_max_rows=None,
    tail_bin_fraction=0.0,
    feature_bundling="off",
    objective="squared_error",
    monotone_constraints=Vec::new(),
    feature_weights=Vec::new(),
    interaction_constraints=Vec::new(),
    max_leaves=None,
    tree_growth="level",
    categorical_feature_indices=None,
    categorical_feature_values_list=None,
    validation_categorical_feature_values_list=None,
    init_artifact_bytes=None,
    init_continuous_feature_quantile_cuts=None,
    num_classes=None,
    custom_objective_fn=None,
    custom_loss_fn=None,
    custom_metric_fn=None,
    max_cat_threshold=0,
    morph_config=None,
    leaf_model="constant",
    pl_split_candidates=0,
    colsample_bynode=1.0,
    leaf_solver="standard",
    dro_radius=0.05,
    dro_metric="wasserstein",
    neutralization="none",
    factor_neutralization_lambda=1e-6,
    factor_penalty=0.0,
    neutralization_per_era=false,
    factor_exposure_values=None,
    factor_exposure_row_count=None,
    factor_exposure_factor_count=None,
    boosting_mode="standard",
    goss_top_rate=None,
    goss_other_rate=None,
    dart_drop_rate=None,
    dart_max_drop=None,
    dart_normalize_type=None,
    dart_sample_type=None,
    dart_skip_drop=None,
    mvs_reg=None,
    bagging_temperature=None,
    tweedie_variance_power=None,
    poisson_max_delta_step=None,
    quantile_alpha=None,
    huber_delta=None,
    path_smooth=0.0,
    ranking_sigma=1.0,
    lambdarank_truncation_level=None::<usize>,
    lambdarank_normalize=false,
    n_jobs=None::<FitThreadCount>,
    early_stopping_relative_tolerance=0.0,
    split_noise_strength=None::<f32>,
    multiclass_strategy="per_class_trees",
    multiclass_hessian="diagonal",
    glm_hessian="exact",
    grn_strength=0.0,
    grn_form="per_leaf",
    quantized_grad_bits=None::<u8>,
    multiclass_sketch="none",
    multiclass_sketch_dim=5,
    max_fit_seconds=None::<f64>,
    era_split_mode="none",
    era_split_buckets=64,
    era_split_min_eras=2,
    era_split_beta=0.0,
    era_split_directional_power=1.0,
    era_screen_top_q=None,
    era_max_depth=None,
    eras=None::<Vec<i64>>,
    benchmark_values=None::<Vec<f32>>,
    benchmark_column_count=0,
    benchmark_eras=None::<Vec<i64>>,
    benchmark_mode="none",
    benchmark_budget=None::<Vec<f32>>,
    benchmark_target_corr=None::<f32>,
    benchmark_split_penalty=None::<Vec<f32>>,
    round_callback=None::<Py<PyAny>>,
    colsample_bylevel=1.0,
    extra_trees=false,
    cat_l2=0.0,
    cat_smooth=0.0,
    min_data_per_group=1,
    max_cat_to_onehot=0,
    init_score=None::<Vec<f32>>,
    eval_init_score=None::<Vec<f32>>
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn train_regression_artifact_with_summary(
    py: Python<'_>,
    rows: Vec<Vec<f32>>,
    targets: Vec<f32>,
    learning_rate: f32,
    max_depth: u16,
    row_subsample: f32,
    col_subsample: f32,
    min_validation_improvement: f32,
    seed: u64,
    deterministic: bool,
    rounds: usize,
    early_stopping_rounds: Option<u16>,
    min_data_in_leaf: u32,
    lambda_l1: f32,
    lambda_l2: f32,
    min_child_hessian: f32,
    sample_weights: Option<Vec<f32>>,
    group_id: Option<Vec<u32>>,
    min_split_gain: f32,
    validation_rows: Option<Vec<Vec<f32>>>,
    validation_targets: Option<Vec<f32>>,
    validation_sample_weights: Option<Vec<f32>>,
    validation_group_id: Option<Vec<u32>>,
    validation_time_index: Option<Vec<i64>>,
    categorical_feature_index: Option<usize>,
    categorical_feature_values: Option<Vec<String>>,
    validation_categorical_feature_values: Option<Vec<String>>,
    training_policy: &str,
    store_node_stats: bool,
    categorical_smoothing: f64,
    categorical_min_samples_leaf: u32,
    categorical_time_aware: bool,
    categorical_encoding_folds: u32,
    time_index: Option<Vec<i64>>,
    continuous_binning_strategy: &str,
    continuous_binning_max_bins: usize,
    quantile_sketch_max_rows: Option<usize>,
    tail_bin_fraction: f32,
    feature_bundling: &str,
    objective: &str,
    monotone_constraints: Vec<i8>,
    feature_weights: Vec<f32>,
    interaction_constraints: Vec<Vec<u32>>,
    max_leaves: Option<usize>,
    tree_growth: &str,
    categorical_feature_indices: Option<Vec<usize>>,
    categorical_feature_values_list: Option<Vec<Vec<String>>>,
    validation_categorical_feature_values_list: Option<Vec<Vec<String>>>,
    init_artifact_bytes: Option<Vec<u8>>,
    init_continuous_feature_quantile_cuts: Option<Vec<Vec<f32>>>,
    num_classes: Option<usize>,
    custom_objective_fn: Option<Py<PyAny>>,
    custom_loss_fn: Option<Py<PyAny>>,
    custom_metric_fn: Option<Py<PyAny>>,
    max_cat_threshold: usize,
    morph_config: Option<pyo3::Bound<'_, pyo3::types::PyDict>>,
    leaf_model: &str,
    pl_split_candidates: usize,
    colsample_bynode: f32,
    leaf_solver: &str,
    dro_radius: f32,
    dro_metric: &str,
    neutralization: &str,
    factor_neutralization_lambda: f32,
    factor_penalty: f32,
    neutralization_per_era: bool,
    factor_exposure_values: Option<Vec<f32>>,
    factor_exposure_row_count: Option<usize>,
    factor_exposure_factor_count: Option<usize>,
    boosting_mode: &str,
    goss_top_rate: Option<f32>,
    goss_other_rate: Option<f32>,
    dart_drop_rate: Option<f32>,
    dart_max_drop: Option<usize>,
    dart_normalize_type: Option<&str>,
    dart_sample_type: Option<&str>,
    dart_skip_drop: Option<f32>,
    mvs_reg: Option<f32>,
    bagging_temperature: Option<f32>,
    tweedie_variance_power: Option<f32>,
    poisson_max_delta_step: Option<f32>,
    quantile_alpha: Option<f32>,
    huber_delta: Option<f32>,
    path_smooth: f32,
    ranking_sigma: f32,
    lambdarank_truncation_level: Option<usize>,
    lambdarank_normalize: bool,
    n_jobs: Option<FitThreadCount>,
    early_stopping_relative_tolerance: f64,
    split_noise_strength: Option<f32>,
    multiclass_strategy: &str,
    multiclass_hessian: &str,
    glm_hessian: &str,
    grn_strength: f32,
    grn_form: &str,
    quantized_grad_bits: Option<u8>,
    multiclass_sketch: &str,
    multiclass_sketch_dim: usize,
    max_fit_seconds: Option<f64>,
    era_split_mode: &str,
    era_split_buckets: usize,
    era_split_min_eras: usize,
    era_split_beta: f32,
    era_split_directional_power: f32,
    era_screen_top_q: Option<usize>,
    era_max_depth: Option<usize>,
    eras: Option<Vec<i64>>,
    benchmark_values: Option<Vec<f32>>,
    benchmark_column_count: usize,
    benchmark_eras: Option<Vec<i64>>,
    benchmark_mode: &str,
    benchmark_budget: Option<Vec<f32>>,
    benchmark_target_corr: Option<f32>,
    benchmark_split_penalty: Option<Vec<f32>>,
    round_callback: Option<Py<PyAny>>,
    colsample_bylevel: f32,
    extra_trees: bool,
    cat_l2: f32,
    cat_smooth: f32,
    min_data_per_group: usize,
    max_cat_to_onehot: usize,
    init_score: Option<Vec<f32>>,
    eval_init_score: Option<Vec<f32>>,
) -> PyResult<NativeTrainingResult> {
    let fit_entry = Instant::now();
    let benchmark_config = parse_benchmark_config(
        benchmark_values,
        benchmark_column_count,
        benchmark_eras,
        benchmark_mode,
        benchmark_budget,
        benchmark_target_corr,
        benchmark_split_penalty,
    )?;
    let round_observer = round_callback.map(PythonRoundObserver::new);
    let engine_round_observer = PythonRoundObserver::as_engine_observer(&round_observer);
    let n_jobs = n_jobs.map(FitThreadCount::into_inner);
    if rounds == 0 {
        return Err(PyValueError::new_err("rounds must be greater than 0"));
    }
    let effective_rounds = rounds.min(MAX_SUPPORTED_TRAIN_ROUNDS);
    let training_policy = parse_training_policy(training_policy).map_err(engine_error_to_pyerr)?;
    let continuous_binning_strategy =
        parse_continuous_binning_strategy(continuous_binning_strategy)
            .map_err(engine_error_to_pyerr)?;
    let tree_growth = parse_tree_growth(tree_growth).map_err(engine_error_to_pyerr)?;
    let parsed_morph_config = morph_config
        .map(|d| parse_morph_config_from_pydict(&d))
        .transpose()?;
    let parsed_leaf_model = parse_leaf_model(leaf_model)?;
    let parsed_leaf_solver = parse_leaf_solver(leaf_solver)?;
    let parsed_dro_config = parse_dro_config(parsed_leaf_solver, dro_radius, dro_metric)?;
    let parsed_neutralization_config =
        parse_neutralization_config(neutralization, factor_neutralization_lambda, factor_penalty)?;
    validate_neutralization_leaf_model(parsed_neutralization_config, parsed_leaf_model)?;
    let factor_exposures = parse_factor_exposure_matrix(
        factor_exposure_values,
        factor_exposure_row_count,
        factor_exposure_factor_count,
    )?;
    let parsed_boosting_mode = parse_boosting_mode(
        boosting_mode,
        goss_top_rate,
        goss_other_rate,
        dart_drop_rate,
        dart_max_drop,
        dart_normalize_type,
        dart_sample_type,
        dart_skip_drop,
        mvs_reg,
        bagging_temperature,
    )?;
    let mut params = build_train_params(
        learning_rate,
        max_depth,
        row_subsample,
        col_subsample,
        min_validation_improvement,
        seed,
        deterministic,
        early_stopping_rounds,
        min_data_in_leaf,
        lambda_l1,
        lambda_l2,
        min_child_hessian,
        min_split_gain,
        monotone_constraints,
        feature_weights,
        interaction_constraints,
        max_leaves,
        tree_growth,
        parsed_morph_config,
        parsed_leaf_model,
        parsed_leaf_solver,
        parsed_dro_config,
        parsed_neutralization_config,
        neutralization_per_era,
        parsed_boosting_mode,
        tweedie_variance_power.unwrap_or(1.5),
        poisson_max_delta_step.unwrap_or(0.7),
        quantile_alpha.unwrap_or(0.5),
        pl_split_candidates,
        colsample_bynode,
    );
    params.early_stopping_relative_tolerance = early_stopping_relative_tolerance;
    params.huber_delta = huber_delta.unwrap_or(1.0);
    params.path_smooth = path_smooth;
    params.split_noise_strength = split_noise_strength;
    params.multiclass_strategy =
        parse_multiclass_strategy(multiclass_strategy).map_err(engine_error_to_pyerr)?;
    params.multiclass_hessian =
        parse_multiclass_hessian(multiclass_hessian).map_err(engine_error_to_pyerr)?;
    apply_leaf_math_params(
        &mut params,
        glm_hessian,
        grn_strength,
        grn_form,
        quantized_grad_bits,
    )?;
    params.multiclass_sketch =
        parse_multiclass_sketch(multiclass_sketch).map_err(engine_error_to_pyerr)?;
    params.multiclass_sketch_dim = multiclass_sketch_dim;
    apply_era_split_params(
        &mut params,
        era_split_mode,
        era_split_buckets,
        era_split_min_eras,
        era_split_beta,
        era_split_directional_power,
        era_screen_top_q,
        era_max_depth,
    )?;
    params.colsample_bylevel = colsample_bylevel;
    params.extra_trees = extra_trees;
    params.cat_l2 = cat_l2;
    params.cat_smooth = cat_smooth;
    params.min_data_per_group = min_data_per_group;
    params.max_cat_to_onehot = max_cat_to_onehot;
    let (categorical_specs, validation_categorical_values_list) =
        resolve_categorical_specs_from_params(
            categorical_feature_index,
            categorical_feature_values,
            categorical_feature_indices,
            categorical_feature_values_list,
            validation_categorical_feature_values,
            validation_categorical_feature_values_list,
            categorical_smoothing,
            categorical_min_samples_leaf,
            categorical_time_aware,
            categorical_encoding_folds,
            params.seed,
            rows.len(),
        )
        .map_err(engine_error_to_pyerr)?;
    let (dense_values, row_count, feature_count) =
        flatten_rows(&rows).map_err(engine_error_to_pyerr)?;
    let validation_payload = if let Some(validation_rows) = validation_rows.as_ref() {
        Some(flatten_rows(validation_rows).map_err(engine_error_to_pyerr)?)
    } else {
        None
    };
    let validation_row_count = validation_payload.as_ref().map(|(_, rows, _)| *rows);
    let validation_feature_count = validation_payload
        .as_ref()
        .map(|(_, _, feature_count)| *feature_count);
    if validation_feature_count.is_some_and(|count| count != feature_count) {
        return Err(PyValueError::new_err(
            "validation feature_count must match training feature_count",
        ));
    }

    let objective_name = objective.to_string();
    py.detach(|| {
        install_in_fit_pool(n_jobs, || {
            train_regression_artifact_with_summary_dense_impl(
                &dense_values,
                row_count,
                feature_count,
                &targets,
                sample_weights,
                group_id,
                factor_exposures,
                validation_payload
                    .as_ref()
                    .map(|(values, _, _)| values.as_slice()),
                validation_row_count,
                validation_targets.as_deref(),
                validation_sample_weights,
                validation_group_id,
                params,
                effective_rounds,
                time_index,
                validation_time_index,
                categorical_specs,
                validation_categorical_values_list,
                training_policy,
                store_node_stats,
                continuous_binning_strategy,
                continuous_binning_max_bins,
                quantile_sketch_max_rows,
                tail_bin_fraction,
                feature_bundling,
                objective_name.as_str(),
                ranking_sigma,
                lambdarank_truncation_level,
                lambdarank_normalize,
                init_artifact_bytes.as_deref(),
                num_classes,
                custom_objective_fn,
                custom_loss_fn,
                custom_metric_fn,
                max_cat_threshold,
                init_continuous_feature_quantile_cuts.as_deref(),
                max_fit_seconds.map(|limit| limit - fit_entry.elapsed().as_secs_f64()),
                eras,
                benchmark_config,
                engine_round_observer,
                init_score,
                eval_init_score,
            )
            .map_err(|err| PythonRoundObserver::resolve_error(round_observer.as_ref(), err))
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloygbm_core::{LeafValue, NodeStats, SplitCandidate};
    use alloygbm_engine::TrainedStump;

    fn weighted_stump(tree_id: u32, local_node_id: u32, tree_weight: f32) -> TrainedStump {
        let stats = NodeStats {
            grad_sum: 0.0,
            hess_sum: 1.0,
            grad_sq_sum: 0.0,
            row_count: 1,
        };
        TrainedStump {
            split: SplitCandidate {
                node_id: tree_id * (1 << 20) + local_node_id,
                feature_index: 0,
                threshold_bin: 0,
                gain: 1.0,
                default_left: false,
                is_categorical: false,
                categorical_bitset: None,
                left_stats: stats.clone(),
                right_stats: stats,
            },
            left_leaf_value: LeafValue::Scalar(-0.25),
            right_leaf_value: LeafValue::Scalar(0.25),
            tree_weight,
            multi_output_leaf_values: None,
        }
    }

    #[test]
    fn multiclass_warm_start_weights_follow_encoded_tree_ids_with_phantom_gaps() {
        let model = MultiClassTrainedModel {
            requires_init_score: false,
            num_classes: 2,
            baseline_predictions: vec![0.0, 0.0],
            feature_count: 1,
            class_stumps: vec![
                vec![
                    weighted_stump(1, 0, 0.25),
                    weighted_stump(1, 1, 0.25),
                    weighted_stump(3, 0, 0.5),
                ],
                vec![weighted_stump(3, 0, 0.75)],
            ],
            categorical_state: None,
            objective: "multiclass_softmax".to_string(),
            morph_metadata: None,
            dro_metadata: None,
            neutralization_metadata: None,
        };

        let weights = multiclass_warm_start_dart_weights(&model)
            .expect("valid multiclass DART layout")
            .expect("non-unit weights");

        assert_eq!(
            weights,
            vec![
                1.0, 1.0, // leading phantom round 0
                0.25, 1.0, // material class 0 only in round 1
                1.0, 1.0, // internal phantom round 2
                0.5, 0.75, // both classes material in round 3
            ]
        );
    }
}

#[pyfunction(signature = (
    values,
    row_count,
    feature_count,
    targets,
    learning_rate,
    max_depth,
    row_subsample,
    col_subsample,
    min_validation_improvement,
    seed,
    deterministic,
    rounds=DEFAULT_TRAIN_ROUNDS,
    early_stopping_rounds=None,
    min_data_in_leaf=1,
    lambda_l1=0.0,
    lambda_l2=0.0,
    min_child_hessian=0.0,
    sample_weights=None,
    group_id=None,
    min_split_gain=0.0,
    validation_values=None,
    validation_row_count=None,
    validation_targets=None,
    validation_sample_weights=None,
    validation_group_id=None,
    validation_time_index=None,
    categorical_feature_index=None,
    categorical_feature_values=None,
    validation_categorical_feature_values=None,
    training_policy="auto",
    store_node_stats=false,
    categorical_smoothing=20.0,
    categorical_min_samples_leaf=1,
    categorical_time_aware=false,
    categorical_encoding_folds=0,
    time_index=None,
    continuous_binning_strategy="linear",
    continuous_binning_max_bins=255,
    quantile_sketch_max_rows=None,
    tail_bin_fraction=0.0,
    feature_bundling="off",
    objective="squared_error",
    monotone_constraints=Vec::new(),
    feature_weights=Vec::new(),
    interaction_constraints=Vec::new(),
    max_leaves=None,
    tree_growth="level",
    categorical_feature_indices=None,
    categorical_feature_values_list=None,
    validation_categorical_feature_values_list=None,
    init_artifact_bytes=None,
    init_continuous_feature_quantile_cuts=None,
    num_classes=None,
    custom_objective_fn=None,
    custom_loss_fn=None,
    custom_metric_fn=None,
    max_cat_threshold=0,
    morph_config=None,
    leaf_model="constant",
    pl_split_candidates=0,
    colsample_bynode=1.0,
    leaf_solver="standard",
    dro_radius=0.05,
    dro_metric="wasserstein",
    neutralization="none",
    factor_neutralization_lambda=1e-6,
    factor_penalty=0.0,
    neutralization_per_era=false,
    factor_exposure_values=None,
    factor_exposure_row_count=None,
    factor_exposure_factor_count=None,
    boosting_mode="standard",
    goss_top_rate=None,
    goss_other_rate=None,
    dart_drop_rate=None,
    dart_max_drop=None,
    dart_normalize_type=None,
    dart_sample_type=None,
    dart_skip_drop=None,
    mvs_reg=None,
    bagging_temperature=None,
    tweedie_variance_power=None,
    poisson_max_delta_step=None,
    quantile_alpha=None,
    huber_delta=None,
    path_smooth=0.0,
    ranking_sigma=1.0,
    lambdarank_truncation_level=None::<usize>,
    lambdarank_normalize=false,
    n_jobs=None::<FitThreadCount>,
    early_stopping_relative_tolerance=0.0,
    split_noise_strength=None::<f32>,
    multiclass_strategy="per_class_trees",
    multiclass_hessian="diagonal",
    glm_hessian="exact",
    grn_strength=0.0,
    grn_form="per_leaf",
    quantized_grad_bits=None::<u8>,
    multiclass_sketch="none",
    multiclass_sketch_dim=5,
    max_fit_seconds=None::<f64>,
    era_split_mode="none",
    era_split_buckets=64,
    era_split_min_eras=2,
    era_split_beta=0.0,
    era_split_directional_power=1.0,
    era_screen_top_q=None,
    era_max_depth=None,
    eras=None::<Vec<i64>>,
    benchmark_values=None::<Vec<f32>>,
    benchmark_column_count=0,
    benchmark_eras=None::<Vec<i64>>,
    benchmark_mode="none",
    benchmark_budget=None::<Vec<f32>>,
    benchmark_target_corr=None::<f32>,
    benchmark_split_penalty=None::<Vec<f32>>,
    round_callback=None::<Py<PyAny>>,
    colsample_bylevel=1.0,
    extra_trees=false,
    cat_l2=0.0,
    cat_smooth=0.0,
    min_data_per_group=1,
    max_cat_to_onehot=0,
    init_score=None::<Vec<f32>>,
    eval_init_score=None::<Vec<f32>>
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn train_regression_artifact_dense_with_summary(
    py: Python<'_>,
    values: Vec<f32>,
    row_count: usize,
    feature_count: usize,
    targets: Vec<f32>,
    learning_rate: f32,
    max_depth: u16,
    row_subsample: f32,
    col_subsample: f32,
    min_validation_improvement: f32,
    seed: u64,
    deterministic: bool,
    rounds: usize,
    early_stopping_rounds: Option<u16>,
    min_data_in_leaf: u32,
    lambda_l1: f32,
    lambda_l2: f32,
    min_child_hessian: f32,
    sample_weights: Option<Vec<f32>>,
    group_id: Option<Vec<u32>>,
    min_split_gain: f32,
    validation_values: Option<Vec<f32>>,
    validation_row_count: Option<usize>,
    validation_targets: Option<Vec<f32>>,
    validation_sample_weights: Option<Vec<f32>>,
    validation_group_id: Option<Vec<u32>>,
    validation_time_index: Option<Vec<i64>>,
    categorical_feature_index: Option<usize>,
    categorical_feature_values: Option<Vec<String>>,
    validation_categorical_feature_values: Option<Vec<String>>,
    training_policy: &str,
    store_node_stats: bool,
    categorical_smoothing: f64,
    categorical_min_samples_leaf: u32,
    categorical_time_aware: bool,
    categorical_encoding_folds: u32,
    time_index: Option<Vec<i64>>,
    continuous_binning_strategy: &str,
    continuous_binning_max_bins: usize,
    quantile_sketch_max_rows: Option<usize>,
    tail_bin_fraction: f32,
    feature_bundling: &str,
    objective: &str,
    monotone_constraints: Vec<i8>,
    feature_weights: Vec<f32>,
    interaction_constraints: Vec<Vec<u32>>,
    max_leaves: Option<usize>,
    tree_growth: &str,
    categorical_feature_indices: Option<Vec<usize>>,
    categorical_feature_values_list: Option<Vec<Vec<String>>>,
    validation_categorical_feature_values_list: Option<Vec<Vec<String>>>,
    init_artifact_bytes: Option<Vec<u8>>,
    init_continuous_feature_quantile_cuts: Option<Vec<Vec<f32>>>,
    num_classes: Option<usize>,
    custom_objective_fn: Option<Py<PyAny>>,
    custom_loss_fn: Option<Py<PyAny>>,
    custom_metric_fn: Option<Py<PyAny>>,
    max_cat_threshold: usize,
    morph_config: Option<pyo3::Bound<'_, pyo3::types::PyDict>>,
    leaf_model: &str,
    pl_split_candidates: usize,
    colsample_bynode: f32,
    leaf_solver: &str,
    dro_radius: f32,
    dro_metric: &str,
    neutralization: &str,
    factor_neutralization_lambda: f32,
    factor_penalty: f32,
    neutralization_per_era: bool,
    factor_exposure_values: Option<Vec<f32>>,
    factor_exposure_row_count: Option<usize>,
    factor_exposure_factor_count: Option<usize>,
    boosting_mode: &str,
    goss_top_rate: Option<f32>,
    goss_other_rate: Option<f32>,
    dart_drop_rate: Option<f32>,
    dart_max_drop: Option<usize>,
    dart_normalize_type: Option<&str>,
    dart_sample_type: Option<&str>,
    dart_skip_drop: Option<f32>,
    mvs_reg: Option<f32>,
    bagging_temperature: Option<f32>,
    tweedie_variance_power: Option<f32>,
    poisson_max_delta_step: Option<f32>,
    quantile_alpha: Option<f32>,
    huber_delta: Option<f32>,
    path_smooth: f32,
    ranking_sigma: f32,
    lambdarank_truncation_level: Option<usize>,
    lambdarank_normalize: bool,
    n_jobs: Option<FitThreadCount>,
    early_stopping_relative_tolerance: f64,
    split_noise_strength: Option<f32>,
    multiclass_strategy: &str,
    multiclass_hessian: &str,
    glm_hessian: &str,
    grn_strength: f32,
    grn_form: &str,
    quantized_grad_bits: Option<u8>,
    multiclass_sketch: &str,
    multiclass_sketch_dim: usize,
    max_fit_seconds: Option<f64>,
    era_split_mode: &str,
    era_split_buckets: usize,
    era_split_min_eras: usize,
    era_split_beta: f32,
    era_split_directional_power: f32,
    era_screen_top_q: Option<usize>,
    era_max_depth: Option<usize>,
    eras: Option<Vec<i64>>,
    benchmark_values: Option<Vec<f32>>,
    benchmark_column_count: usize,
    benchmark_eras: Option<Vec<i64>>,
    benchmark_mode: &str,
    benchmark_budget: Option<Vec<f32>>,
    benchmark_target_corr: Option<f32>,
    benchmark_split_penalty: Option<Vec<f32>>,
    round_callback: Option<Py<PyAny>>,
    colsample_bylevel: f32,
    extra_trees: bool,
    cat_l2: f32,
    cat_smooth: f32,
    min_data_per_group: usize,
    max_cat_to_onehot: usize,
    init_score: Option<Vec<f32>>,
    eval_init_score: Option<Vec<f32>>,
) -> PyResult<NativeTrainingResult> {
    let fit_entry = Instant::now();
    let benchmark_config = parse_benchmark_config(
        benchmark_values,
        benchmark_column_count,
        benchmark_eras,
        benchmark_mode,
        benchmark_budget,
        benchmark_target_corr,
        benchmark_split_penalty,
    )?;
    let round_observer = round_callback.map(PythonRoundObserver::new);
    let engine_round_observer = PythonRoundObserver::as_engine_observer(&round_observer);
    let n_jobs = n_jobs.map(FitThreadCount::into_inner);
    if rounds == 0 {
        return Err(PyValueError::new_err("rounds must be greater than 0"));
    }
    let effective_rounds = rounds.min(MAX_SUPPORTED_TRAIN_ROUNDS);
    let training_policy = parse_training_policy(training_policy).map_err(engine_error_to_pyerr)?;
    let continuous_binning_strategy =
        parse_continuous_binning_strategy(continuous_binning_strategy)
            .map_err(engine_error_to_pyerr)?;
    let tree_growth = parse_tree_growth(tree_growth).map_err(engine_error_to_pyerr)?;
    let parsed_morph_config = morph_config
        .map(|d| parse_morph_config_from_pydict(&d))
        .transpose()?;
    let parsed_leaf_model = parse_leaf_model(leaf_model)?;
    let parsed_leaf_solver = parse_leaf_solver(leaf_solver)?;
    let parsed_dro_config = parse_dro_config(parsed_leaf_solver, dro_radius, dro_metric)?;
    let parsed_neutralization_config =
        parse_neutralization_config(neutralization, factor_neutralization_lambda, factor_penalty)?;
    validate_neutralization_leaf_model(parsed_neutralization_config, parsed_leaf_model)?;
    let factor_exposures = parse_factor_exposure_matrix(
        factor_exposure_values,
        factor_exposure_row_count,
        factor_exposure_factor_count,
    )?;
    let parsed_boosting_mode = parse_boosting_mode(
        boosting_mode,
        goss_top_rate,
        goss_other_rate,
        dart_drop_rate,
        dart_max_drop,
        dart_normalize_type,
        dart_sample_type,
        dart_skip_drop,
        mvs_reg,
        bagging_temperature,
    )?;
    let mut params = build_train_params(
        learning_rate,
        max_depth,
        row_subsample,
        col_subsample,
        min_validation_improvement,
        seed,
        deterministic,
        early_stopping_rounds,
        min_data_in_leaf,
        lambda_l1,
        lambda_l2,
        min_child_hessian,
        min_split_gain,
        monotone_constraints,
        feature_weights,
        interaction_constraints,
        max_leaves,
        tree_growth,
        parsed_morph_config,
        parsed_leaf_model,
        parsed_leaf_solver,
        parsed_dro_config,
        parsed_neutralization_config,
        neutralization_per_era,
        parsed_boosting_mode,
        tweedie_variance_power.unwrap_or(1.5),
        poisson_max_delta_step.unwrap_or(0.7),
        quantile_alpha.unwrap_or(0.5),
        pl_split_candidates,
        colsample_bynode,
    );
    params.early_stopping_relative_tolerance = early_stopping_relative_tolerance;
    params.huber_delta = huber_delta.unwrap_or(1.0);
    params.path_smooth = path_smooth;
    params.split_noise_strength = split_noise_strength;
    params.multiclass_strategy =
        parse_multiclass_strategy(multiclass_strategy).map_err(engine_error_to_pyerr)?;
    params.multiclass_hessian =
        parse_multiclass_hessian(multiclass_hessian).map_err(engine_error_to_pyerr)?;
    apply_leaf_math_params(
        &mut params,
        glm_hessian,
        grn_strength,
        grn_form,
        quantized_grad_bits,
    )?;
    params.multiclass_sketch =
        parse_multiclass_sketch(multiclass_sketch).map_err(engine_error_to_pyerr)?;
    params.multiclass_sketch_dim = multiclass_sketch_dim;
    apply_era_split_params(
        &mut params,
        era_split_mode,
        era_split_buckets,
        era_split_min_eras,
        era_split_beta,
        era_split_directional_power,
        era_screen_top_q,
        era_max_depth,
    )?;
    params.colsample_bylevel = colsample_bylevel;
    params.extra_trees = extra_trees;
    params.cat_l2 = cat_l2;
    params.cat_smooth = cat_smooth;
    params.min_data_per_group = min_data_per_group;
    params.max_cat_to_onehot = max_cat_to_onehot;
    let (categorical_specs, validation_categorical_values_list) =
        resolve_categorical_specs_from_params(
            categorical_feature_index,
            categorical_feature_values,
            categorical_feature_indices,
            categorical_feature_values_list,
            validation_categorical_feature_values,
            validation_categorical_feature_values_list,
            categorical_smoothing,
            categorical_min_samples_leaf,
            categorical_time_aware,
            categorical_encoding_folds,
            params.seed,
            row_count,
        )
        .map_err(engine_error_to_pyerr)?;
    let objective_name = objective.to_string();
    py.detach(|| {
        install_in_fit_pool(n_jobs, || {
            train_regression_artifact_with_summary_dense_impl(
                &values,
                row_count,
                feature_count,
                &targets,
                sample_weights,
                group_id,
                factor_exposures,
                validation_values.as_deref(),
                validation_row_count,
                validation_targets.as_deref(),
                validation_sample_weights,
                validation_group_id,
                params,
                effective_rounds,
                time_index,
                validation_time_index,
                categorical_specs,
                validation_categorical_values_list,
                training_policy,
                store_node_stats,
                continuous_binning_strategy,
                continuous_binning_max_bins,
                quantile_sketch_max_rows,
                tail_bin_fraction,
                feature_bundling,
                objective_name.as_str(),
                ranking_sigma,
                lambdarank_truncation_level,
                lambdarank_normalize,
                init_artifact_bytes.as_deref(),
                num_classes,
                custom_objective_fn,
                custom_loss_fn,
                custom_metric_fn,
                max_cat_threshold,
                init_continuous_feature_quantile_cuts.as_deref(),
                max_fit_seconds.map(|limit| limit - fit_entry.elapsed().as_secs_f64()),
                eras,
                benchmark_config,
                engine_round_observer,
                init_score,
                eval_init_score,
            )
            .map_err(|err| PythonRoundObserver::resolve_error(round_observer.as_ref(), err))
        })
    })
}

/// Reinterpret raw bytes as f32 slice (safe, no allocation).
fn bytes_to_f32_vec(bytes: &[u8]) -> PyResult<Vec<f32>> {
    if !bytes.len().is_multiple_of(4) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "values_bytes length must be a multiple of 4 (f32)",
        ));
    }
    let count = bytes.len() / 4;
    let mut result = vec![0.0_f32; count];
    for (i, chunk) in bytes.chunks_exact(4).enumerate() {
        result[i] = f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    Ok(result)
}

fn dense_input_to_f32_vec(input: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
    if let Ok(array) = input.cast::<PyArray2<f32>>() {
        let readonly = array.readonly();
        let values = readonly
            .as_slice()
            .map_err(|_| PyValueError::new_err("values array must be C-contiguous float32"))?;
        return Ok(values.to_vec());
    }
    let bytes = input.cast::<PyBytes>().map_err(|_| {
        PyValueError::new_err("values_bytes must be bytes or a C-contiguous float32 array")
    })?;
    bytes_to_f32_vec(bytes.as_bytes())
}

#[pyfunction(signature = (
    values_bytes,
    row_count,
    feature_count,
    targets_bytes,
    learning_rate,
    max_depth,
    row_subsample,
    col_subsample,
    min_validation_improvement,
    seed,
    deterministic,
    rounds=DEFAULT_TRAIN_ROUNDS,
    early_stopping_rounds=None,
    min_data_in_leaf=1,
    lambda_l1=0.0,
    lambda_l2=0.0,
    min_child_hessian=0.0,
    sample_weights=None,
    group_id=None,
    min_split_gain=0.0,
    validation_values_bytes=None,
    validation_row_count=None,
    validation_targets_bytes=None,
    validation_sample_weights=None,
    validation_group_id=None,
    validation_time_index=None,
    categorical_feature_index=None,
    categorical_feature_values=None,
    validation_categorical_feature_values=None,
    training_policy="auto",
    store_node_stats=false,
    categorical_smoothing=20.0,
    categorical_min_samples_leaf=1,
    categorical_time_aware=false,
    categorical_encoding_folds=0,
    time_index=None,
    continuous_binning_strategy="linear",
    continuous_binning_max_bins=255,
    quantile_sketch_max_rows=None,
    tail_bin_fraction=0.0,
    feature_bundling="off",
    objective="squared_error",
    monotone_constraints=Vec::new(),
    feature_weights=Vec::new(),
    interaction_constraints=Vec::new(),
    max_leaves=None,
    tree_growth="level",
    categorical_feature_indices=None,
    categorical_feature_values_list=None,
    validation_categorical_feature_values_list=None,
    init_artifact_bytes=None,
    init_continuous_feature_quantile_cuts=None,
    num_classes=None,
    custom_objective_fn=None,
    custom_loss_fn=None,
    custom_metric_fn=None,
    max_cat_threshold=0,
    morph_config=None,
    leaf_model="constant",
    pl_split_candidates=0,
    colsample_bynode=1.0,
    leaf_solver="standard",
    dro_radius=0.05,
    dro_metric="wasserstein",
    neutralization="none",
    factor_neutralization_lambda=1e-6,
    factor_penalty=0.0,
    neutralization_per_era=false,
    factor_exposure_values=None,
    factor_exposure_row_count=None,
    factor_exposure_factor_count=None,
    boosting_mode="standard",
    goss_top_rate=None,
    goss_other_rate=None,
    dart_drop_rate=None,
    dart_max_drop=None,
    dart_normalize_type=None,
    dart_sample_type=None,
    dart_skip_drop=None,
    mvs_reg=None,
    bagging_temperature=None,
    tweedie_variance_power=None,
    poisson_max_delta_step=None,
    quantile_alpha=None,
    huber_delta=None,
    path_smooth=0.0,
    ranking_sigma=1.0,
    lambdarank_truncation_level=None::<usize>,
    lambdarank_normalize=false,
    n_jobs=None::<FitThreadCount>,
    early_stopping_relative_tolerance=0.0,
    split_noise_strength=None::<f32>,
    multiclass_strategy="per_class_trees",
    multiclass_hessian="diagonal",
    glm_hessian="exact",
    grn_strength=0.0,
    grn_form="per_leaf",
    quantized_grad_bits=None::<u8>,
    multiclass_sketch="none",
    multiclass_sketch_dim=5,
    max_fit_seconds=None::<f64>,
    era_split_mode="none",
    era_split_buckets=64,
    era_split_min_eras=2,
    era_split_beta=0.0,
    era_split_directional_power=1.0,
    era_screen_top_q=None,
    era_max_depth=None,
    eras=None::<Vec<i64>>,
    benchmark_values=None::<Vec<f32>>,
    benchmark_column_count=0,
    benchmark_eras=None::<Vec<i64>>,
    benchmark_mode="none",
    benchmark_budget=None::<Vec<f32>>,
    benchmark_target_corr=None::<f32>,
    benchmark_split_penalty=None::<Vec<f32>>,
    round_callback=None::<Py<PyAny>>,
    colsample_bylevel=1.0,
    extra_trees=false,
    cat_l2=0.0,
    cat_smooth=0.0,
    min_data_per_group=1,
    max_cat_to_onehot=0,
    init_score=None::<Vec<f32>>,
    eval_init_score=None::<Vec<f32>>
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn train_regression_artifact_dense_with_summary_bytes(
    py: Python<'_>,
    values_bytes: &Bound<'_, PyAny>,
    row_count: usize,
    feature_count: usize,
    targets_bytes: &[u8],
    learning_rate: f32,
    max_depth: u16,
    row_subsample: f32,
    col_subsample: f32,
    min_validation_improvement: f32,
    seed: u64,
    deterministic: bool,
    rounds: usize,
    early_stopping_rounds: Option<u16>,
    min_data_in_leaf: u32,
    lambda_l1: f32,
    lambda_l2: f32,
    min_child_hessian: f32,
    sample_weights: Option<Vec<f32>>,
    group_id: Option<Vec<u32>>,
    min_split_gain: f32,
    validation_values_bytes: Option<&Bound<'_, PyAny>>,
    validation_row_count: Option<usize>,
    validation_targets_bytes: Option<&[u8]>,
    validation_sample_weights: Option<Vec<f32>>,
    validation_group_id: Option<Vec<u32>>,
    validation_time_index: Option<Vec<i64>>,
    categorical_feature_index: Option<usize>,
    categorical_feature_values: Option<Vec<String>>,
    validation_categorical_feature_values: Option<Vec<String>>,
    training_policy: &str,
    store_node_stats: bool,
    categorical_smoothing: f64,
    categorical_min_samples_leaf: u32,
    categorical_time_aware: bool,
    categorical_encoding_folds: u32,
    time_index: Option<Vec<i64>>,
    continuous_binning_strategy: &str,
    continuous_binning_max_bins: usize,
    quantile_sketch_max_rows: Option<usize>,
    tail_bin_fraction: f32,
    feature_bundling: &str,
    objective: &str,
    monotone_constraints: Vec<i8>,
    feature_weights: Vec<f32>,
    interaction_constraints: Vec<Vec<u32>>,
    max_leaves: Option<usize>,
    tree_growth: &str,
    categorical_feature_indices: Option<Vec<usize>>,
    categorical_feature_values_list: Option<Vec<Vec<String>>>,
    validation_categorical_feature_values_list: Option<Vec<Vec<String>>>,
    init_artifact_bytes: Option<Vec<u8>>,
    init_continuous_feature_quantile_cuts: Option<Vec<Vec<f32>>>,
    num_classes: Option<usize>,
    custom_objective_fn: Option<Py<PyAny>>,
    custom_loss_fn: Option<Py<PyAny>>,
    custom_metric_fn: Option<Py<PyAny>>,
    max_cat_threshold: usize,
    morph_config: Option<pyo3::Bound<'_, pyo3::types::PyDict>>,
    leaf_model: &str,
    pl_split_candidates: usize,
    colsample_bynode: f32,
    leaf_solver: &str,
    dro_radius: f32,
    dro_metric: &str,
    neutralization: &str,
    factor_neutralization_lambda: f32,
    factor_penalty: f32,
    neutralization_per_era: bool,
    factor_exposure_values: Option<Vec<f32>>,
    factor_exposure_row_count: Option<usize>,
    factor_exposure_factor_count: Option<usize>,
    boosting_mode: &str,
    goss_top_rate: Option<f32>,
    goss_other_rate: Option<f32>,
    dart_drop_rate: Option<f32>,
    dart_max_drop: Option<usize>,
    dart_normalize_type: Option<&str>,
    dart_sample_type: Option<&str>,
    dart_skip_drop: Option<f32>,
    mvs_reg: Option<f32>,
    bagging_temperature: Option<f32>,
    tweedie_variance_power: Option<f32>,
    poisson_max_delta_step: Option<f32>,
    quantile_alpha: Option<f32>,
    huber_delta: Option<f32>,
    path_smooth: f32,
    ranking_sigma: f32,
    lambdarank_truncation_level: Option<usize>,
    lambdarank_normalize: bool,
    n_jobs: Option<FitThreadCount>,
    early_stopping_relative_tolerance: f64,
    split_noise_strength: Option<f32>,
    multiclass_strategy: &str,
    multiclass_hessian: &str,
    glm_hessian: &str,
    grn_strength: f32,
    grn_form: &str,
    quantized_grad_bits: Option<u8>,
    multiclass_sketch: &str,
    multiclass_sketch_dim: usize,
    max_fit_seconds: Option<f64>,
    era_split_mode: &str,
    era_split_buckets: usize,
    era_split_min_eras: usize,
    era_split_beta: f32,
    era_split_directional_power: f32,
    era_screen_top_q: Option<usize>,
    era_max_depth: Option<usize>,
    eras: Option<Vec<i64>>,
    benchmark_values: Option<Vec<f32>>,
    benchmark_column_count: usize,
    benchmark_eras: Option<Vec<i64>>,
    benchmark_mode: &str,
    benchmark_budget: Option<Vec<f32>>,
    benchmark_target_corr: Option<f32>,
    benchmark_split_penalty: Option<Vec<f32>>,
    round_callback: Option<Py<PyAny>>,
    colsample_bylevel: f32,
    extra_trees: bool,
    cat_l2: f32,
    cat_smooth: f32,
    min_data_per_group: usize,
    max_cat_to_onehot: usize,
    init_score: Option<Vec<f32>>,
    eval_init_score: Option<Vec<f32>>,
) -> PyResult<NativeTrainingResult> {
    let fit_entry = Instant::now();
    let benchmark_config = parse_benchmark_config(
        benchmark_values,
        benchmark_column_count,
        benchmark_eras,
        benchmark_mode,
        benchmark_budget,
        benchmark_target_corr,
        benchmark_split_penalty,
    )?;
    let round_observer = round_callback.map(PythonRoundObserver::new);
    let engine_round_observer = PythonRoundObserver::as_engine_observer(&round_observer);
    let n_jobs = n_jobs.map(FitThreadCount::into_inner);
    let values = dense_input_to_f32_vec(values_bytes)?;
    let targets = bytes_to_f32_vec(targets_bytes)?;
    let validation_values = validation_values_bytes
        .map(dense_input_to_f32_vec)
        .transpose()?;
    let validation_targets = validation_targets_bytes.map(bytes_to_f32_vec).transpose()?;
    if rounds == 0 {
        return Err(PyValueError::new_err("rounds must be greater than 0"));
    }
    let effective_rounds = rounds.min(MAX_SUPPORTED_TRAIN_ROUNDS);
    let training_policy = parse_training_policy(training_policy).map_err(engine_error_to_pyerr)?;
    let continuous_binning_strategy =
        parse_continuous_binning_strategy(continuous_binning_strategy)
            .map_err(engine_error_to_pyerr)?;
    let tree_growth = parse_tree_growth(tree_growth).map_err(engine_error_to_pyerr)?;
    let parsed_morph_config = morph_config
        .map(|d| parse_morph_config_from_pydict(&d))
        .transpose()?;
    let parsed_leaf_model = parse_leaf_model(leaf_model)?;
    let parsed_leaf_solver = parse_leaf_solver(leaf_solver)?;
    let parsed_dro_config = parse_dro_config(parsed_leaf_solver, dro_radius, dro_metric)?;
    let parsed_neutralization_config =
        parse_neutralization_config(neutralization, factor_neutralization_lambda, factor_penalty)?;
    validate_neutralization_leaf_model(parsed_neutralization_config, parsed_leaf_model)?;
    let factor_exposures = parse_factor_exposure_matrix(
        factor_exposure_values,
        factor_exposure_row_count,
        factor_exposure_factor_count,
    )?;
    let parsed_boosting_mode = parse_boosting_mode(
        boosting_mode,
        goss_top_rate,
        goss_other_rate,
        dart_drop_rate,
        dart_max_drop,
        dart_normalize_type,
        dart_sample_type,
        dart_skip_drop,
        mvs_reg,
        bagging_temperature,
    )?;
    let mut params = build_train_params(
        learning_rate,
        max_depth,
        row_subsample,
        col_subsample,
        min_validation_improvement,
        seed,
        deterministic,
        early_stopping_rounds,
        min_data_in_leaf,
        lambda_l1,
        lambda_l2,
        min_child_hessian,
        min_split_gain,
        monotone_constraints,
        feature_weights,
        interaction_constraints,
        max_leaves,
        tree_growth,
        parsed_morph_config,
        parsed_leaf_model,
        parsed_leaf_solver,
        parsed_dro_config,
        parsed_neutralization_config,
        neutralization_per_era,
        parsed_boosting_mode,
        tweedie_variance_power.unwrap_or(1.5),
        poisson_max_delta_step.unwrap_or(0.7),
        quantile_alpha.unwrap_or(0.5),
        pl_split_candidates,
        colsample_bynode,
    );
    params.early_stopping_relative_tolerance = early_stopping_relative_tolerance;
    params.huber_delta = huber_delta.unwrap_or(1.0);
    params.path_smooth = path_smooth;
    params.split_noise_strength = split_noise_strength;
    params.multiclass_strategy =
        parse_multiclass_strategy(multiclass_strategy).map_err(engine_error_to_pyerr)?;
    params.multiclass_hessian =
        parse_multiclass_hessian(multiclass_hessian).map_err(engine_error_to_pyerr)?;
    apply_leaf_math_params(
        &mut params,
        glm_hessian,
        grn_strength,
        grn_form,
        quantized_grad_bits,
    )?;
    params.multiclass_sketch =
        parse_multiclass_sketch(multiclass_sketch).map_err(engine_error_to_pyerr)?;
    params.multiclass_sketch_dim = multiclass_sketch_dim;
    apply_era_split_params(
        &mut params,
        era_split_mode,
        era_split_buckets,
        era_split_min_eras,
        era_split_beta,
        era_split_directional_power,
        era_screen_top_q,
        era_max_depth,
    )?;
    params.colsample_bylevel = colsample_bylevel;
    params.extra_trees = extra_trees;
    params.cat_l2 = cat_l2;
    params.cat_smooth = cat_smooth;
    params.min_data_per_group = min_data_per_group;
    params.max_cat_to_onehot = max_cat_to_onehot;
    let (categorical_specs, validation_categorical_values_list) =
        resolve_categorical_specs_from_params(
            categorical_feature_index,
            categorical_feature_values,
            categorical_feature_indices,
            categorical_feature_values_list,
            validation_categorical_feature_values,
            validation_categorical_feature_values_list,
            categorical_smoothing,
            categorical_min_samples_leaf,
            categorical_time_aware,
            categorical_encoding_folds,
            params.seed,
            row_count,
        )
        .map_err(engine_error_to_pyerr)?;
    let objective_name = objective.to_string();
    py.detach(|| {
        install_in_fit_pool(n_jobs, || {
            train_regression_artifact_with_summary_dense_impl(
                &values,
                row_count,
                feature_count,
                &targets,
                sample_weights,
                group_id,
                factor_exposures,
                validation_values.as_deref(),
                validation_row_count,
                validation_targets.as_deref(),
                validation_sample_weights,
                validation_group_id,
                params,
                effective_rounds,
                time_index,
                validation_time_index,
                categorical_specs,
                validation_categorical_values_list,
                training_policy,
                store_node_stats,
                continuous_binning_strategy,
                continuous_binning_max_bins,
                quantile_sketch_max_rows,
                tail_bin_fraction,
                feature_bundling,
                objective_name.as_str(),
                ranking_sigma,
                lambdarank_truncation_level,
                lambdarank_normalize,
                init_artifact_bytes.as_deref(),
                num_classes,
                custom_objective_fn,
                custom_loss_fn,
                custom_metric_fn,
                max_cat_threshold,
                init_continuous_feature_quantile_cuts.as_deref(),
                max_fit_seconds.map(|limit| limit - fit_entry.elapsed().as_secs_f64()),
                eras,
                benchmark_config,
                engine_round_observer,
                init_score,
                eval_init_score,
            )
            .map_err(|err| PythonRoundObserver::resolve_error(round_observer.as_ref(), err))
        })
    })
}

/// Parse the opt-in leaf-math kwargs (`glm_hessian`, `grn_strength`,
/// `grn_form`, `quantized_grad_bits`) onto `params`. Defaults leave `params`
/// unchanged.
fn apply_leaf_math_params(
    params: &mut TrainParams,
    glm_hessian: &str,
    grn_strength: f32,
    grn_form: &str,
    quantized_grad_bits: Option<u8>,
) -> PyResult<()> {
    params.glm_hessian = alloygbm_core::GlmHessian::parse(glm_hessian)
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    params.grn_form = alloygbm_core::GrnForm::parse(grn_form)
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    params.grn_strength = grn_strength;
    params.quantized_grad_bits = quantized_grad_bits;
    Ok(())
}

/// Parse the opt-in era-splitting kwargs onto `params`. Default `"none"` leaves
/// `params.era_split_config` as `None`.
fn apply_era_split_params(
    params: &mut TrainParams,
    era_split_mode: &str,
    era_split_buckets: usize,
    era_split_min_eras: usize,
    era_split_beta: f32,
    era_split_directional_power: f32,
    era_screen_top_q: Option<usize>,
    era_max_depth: Option<usize>,
) -> PyResult<()> {
    params.era_split_config = parse_era_split_config(
        era_split_mode,
        era_split_buckets,
        era_split_min_eras,
        era_split_beta,
        era_split_directional_power,
        era_screen_top_q,
        era_max_depth,
    )?;
    Ok(())
}

/// Parse the opt-in benchmark-orthogonal boosting kwargs. `"none"` returns
/// `None` so default fits are unchanged.
fn parse_benchmark_config(
    values: Option<Vec<f32>>,
    column_count: usize,
    eras: Option<Vec<i64>>,
    mode: &str,
    budget: Option<Vec<f32>>,
    target_corr: Option<f32>,
    split_penalty: Option<Vec<f32>>,
) -> PyResult<Option<alloygbm_engine::BenchmarkOrthogonalConfig>> {
    // "split" steers the split search (gradient steering plus the optional
    // gain penalty); "both" adds the exact leaf projection.
    let (leaf_projection, steers_splits) = match mode {
        "none" => return Ok(None),
        "leaf" => (true, false),
        "split" => (false, true),
        "both" => (true, true),
        other => {
            return Err(PyValueError::new_err(format!(
                "benchmark_mode must be 'none', 'leaf', 'split' or 'both', got '{other}'"
            )));
        }
    };
    let split_penalty = if steers_splits {
        split_penalty.unwrap_or_default()
    } else {
        Vec::new()
    };
    let values =
        values.ok_or_else(|| PyValueError::new_err("benchmark_mode requires benchmark values"))?;
    let budget = match (budget, target_corr) {
        (Some(_), Some(_)) => {
            return Err(PyValueError::new_err(
                "pass either a benchmark budget schedule or a target correlation, not both",
            ));
        }
        (Some(schedule), None) => alloygbm_engine::BenchmarkBudget::Schedule(schedule),
        (None, Some(target_corr)) => alloygbm_engine::BenchmarkBudget::Adaptive { target_corr },
        (None, None) => alloygbm_engine::BenchmarkBudget::Schedule(vec![0.0]),
    };
    Ok(Some(alloygbm_engine::BenchmarkOrthogonalConfig {
        values,
        column_count,
        eras,
        leaf_projection,
        budget,
        steer_gradients: steers_splits,
        split_penalty,
    }))
}
