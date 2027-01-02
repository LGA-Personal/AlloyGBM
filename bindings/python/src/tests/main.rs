use crate::categorical_bridge::{
    encoded_value_bin, flatten_rows, resolve_categorical_spec, target_encoding_cuts,
};
use crate::predict::{
    checked_dense_prediction_bytes, checked_dense_prediction_elements,
    predictor_predict_batch_canonical_impl, predictor_predict_batch_impl,
};
use crate::quantization::{ContinuousBinningStrategy, prepare_training_matrices_from_dense_values};
use crate::shap_bridge::{shap_explain_rows_impl, shap_global_importance_impl};
use crate::train::train_regression_artifact_with_summary_dense_impl;
use crate::{DEFAULT_TRAIN_ROUNDS, MAX_CONTINUOUS_QUANTIZED_BIN_U8};
use alloygbm_backend_cpu::CpuBackend;
use alloygbm_categorical::TargetEncoderConfig;
use alloygbm_core::{
    BinnedLayout, BinnedMatrix, DatasetMatrix, FactorExposureMatrix, FactorNeutralizationConfig,
    LeafModelKind, ModelSectionKind, NeutralizationKind, TrainParams, TrainingDataset, TreeGrowth,
    deserialize_model_artifact_v1, serialize_model_artifact_v1,
};
use alloygbm_engine::{
    CategoricalTargetEncodingSpec, EngineError, SquaredErrorObjective, Trainer, TrainingPolicyMode,
};

fn train_regression_artifact_impl(
    rows: &[Vec<f32>],
    targets: &[f32],
    params: TrainParams,
    rounds: usize,
    time_index: Option<Vec<i64>>,
    categorical_spec: Option<CategoricalTargetEncodingSpec>,
    training_policy: TrainingPolicyMode,
    store_node_debug_stats: bool,
) -> Result<Vec<u8>, EngineError> {
    let (dense_values, row_count, feature_count) = flatten_rows(rows)?;
    train_regression_artifact_with_summary_dense_impl(
        &dense_values,
        row_count,
        feature_count,
        targets,
        None, // sample_weights
        None, // group_id
        None, // factor_exposures
        None,
        None,
        None,
        None, // validation_sample_weights
        None, // validation_group_id
        params,
        rounds,
        time_index,
        None,
        categorical_spec.into_iter().collect(),
        Vec::new(),
        training_policy,
        store_node_debug_stats,
        ContinuousBinningStrategy::Linear,
        MAX_CONTINUOUS_QUANTIZED_BIN_U8 as usize + 1,
        None,
        0.0,
        "off",
        "squared_error",
        1.0,   // ranking_sigma
        None,  // lambdarank_truncation_level
        false, // lambdarank_normalize
        None,  // init_artifact_bytes
        None,  // num_classes
        None,  // custom_objective_fn
        None,  // custom_loss_fn
        None,  // custom_metric_fn
        0,     // max_cat_threshold
        None,  // init_continuous_feature_quantile_cuts
        None,  // no fit deadline
        None,  // eras
        None,  // benchmark
        None,  // round_observer
        None,  // init_score
        None,  // eval_init_score
    )
    .map(|result| result.artifact_bytes)
}

#[test]
fn quantized_prediction_shape_rejects_overflow_and_length_mismatch() {
    let overflow = checked_dense_prediction_elements(0, usize::MAX, 2)
        .expect_err("overflowing dimensions must fail");
    assert!(overflow.to_string().contains("row_count * feature_count"));

    let mismatch =
        checked_dense_prediction_elements(3, 2, 2).expect_err("mismatched input length must fail");
    assert!(mismatch.to_string().contains("values length 3"));

    let byte_mismatch = checked_dense_prediction_bytes(4, 1, 2)
        .expect_err("dimensionally inconsistent f32 bytes must fail");
    assert!(byte_mismatch.contains("values_bytes length 4"));
}

fn quality_fixture_dataset() -> TrainingDataset {
    TrainingDataset {
        matrix: DatasetMatrix::new(
            8,
            2,
            vec![
                0.0, 0.0, //
                1.0, 0.0, //
                2.0, 0.0, //
                3.0, 0.0, //
                4.0, 0.0, //
                5.0, 0.0, //
                6.0, 0.0, //
                7.0, 0.0, //
            ],
        )
        .expect("matrix is valid"),
        targets: vec![-3.0, -2.0, -1.0, 0.0, 0.0, 1.0, 2.0, 3.0],
        sample_weights: None,
        time_index: None,
        group_id: None,
        factor_exposures: None,
    }
}

fn quality_fixture_binned_matrix() -> BinnedMatrix {
    BinnedMatrix::new(
        8,
        2,
        7,
        vec![
            0, 0, //
            1, 0, //
            2, 0, //
            3, 0, //
            4, 0, //
            5, 0, //
            6, 0, //
            7, 0, //
        ],
    )
    .expect("binned matrix is valid")
}

fn binned_matrix_from_fixture_dataset(dataset: &TrainingDataset) -> BinnedMatrix {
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

#[test]
fn dense_training_preparation_uses_column_major_u8_bins() {
    let prepared = prepare_training_matrices_from_dense_values(
        &[0.1, 1.2, 0.3, 1.4],
        2,
        2,
        &[0.0, 1.0],
        None,
        None,
        None,
        ContinuousBinningStrategy::Quantile,
        64,
        None,
        0.0,
        false,
        BinnedLayout::ColumnMajor,
        None,
    )
    .expect("u8 training matrices should prepare");

    assert!(!prepared.binned_matrix.has_row_major());
    assert_eq!(prepared.binned_matrix.storage_bytes(), 4);
}

#[test]
fn dense_training_preparation_uses_column_major_u16_bins() {
    let prepared = prepare_training_matrices_from_dense_values(
        &[0.1, 1.2, 0.3, 1.4],
        2,
        2,
        &[0.0, 1.0],
        None,
        None,
        None,
        ContinuousBinningStrategy::Quantile,
        512,
        None,
        0.0,
        false,
        BinnedLayout::ColumnMajor,
        None,
    )
    .expect("u16 training matrices should prepare");

    assert!(!prepared.binned_matrix.has_row_major());
    assert_eq!(prepared.binned_matrix.storage_bytes(), 8);
}

#[test]
fn direct_column_major_quantization_matches_dual_layout() {
    let values = [
        0.1,
        4.0,
        f32::NAN,
        -2.0,
        0.5,
        3.0,
        7.0,
        -1.0,
        0.9,
        2.0,
        8.0,
        0.0,
    ];
    for max_bins in [64, 512] {
        let prepare = |layout| {
            prepare_training_matrices_from_dense_values(
                &values,
                3,
                4,
                &[0.0, 1.0, 2.0],
                None,
                None,
                None,
                ContinuousBinningStrategy::Quantile,
                max_bins,
                None,
                0.0,
                false,
                layout,
                None,
            )
            .expect("training matrices should prepare")
        };
        let column_major = prepare(BinnedLayout::ColumnMajor);
        let dual = prepare(BinnedLayout::Dual);

        assert_eq!(
            column_major.binned_matrix.max_bin,
            dual.binned_matrix.max_bin
        );
        assert_eq!(
            (0..values.len())
                .map(|index| column_major.binned_matrix.row_bin(index))
                .collect::<Vec<_>>(),
            (0..values.len())
                .map(|index| dual.binned_matrix.row_bin(index))
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn quantile_upper_tail_does_not_collide_with_missing_bin() {
    let row_count = 513;
    let values = (0..512)
        .map(|value| value as f32 + 0.25)
        .chain(std::iter::once(f32::NAN))
        .collect::<Vec<_>>();
    let targets = vec![0.0; row_count];

    for layout in [BinnedLayout::ColumnMajor, BinnedLayout::Dual] {
        let prepared = prepare_training_matrices_from_dense_values(
            &values,
            row_count,
            1,
            &targets,
            None,
            None,
            None,
            ContinuousBinningStrategy::Quantile,
            256,
            None,
            0.0,
            false,
            layout,
            None,
        )
        .expect("quantile training matrices should prepare");

        assert_eq!(prepared.binned_matrix.row_bin(511), 254);
        assert_eq!(prepared.binned_matrix.row_bin(512), 255);
    }
}

fn prepare_quantile_fixture(
    values: &[f32],
    row_count: usize,
    feature_count: usize,
    sketch_max_rows: Option<usize>,
) -> crate::quantization::PreparedTrainingMatrices {
    prepare_training_matrices_from_dense_values(
        values,
        row_count,
        feature_count,
        &vec![0.0; row_count],
        None,
        None,
        None,
        ContinuousBinningStrategy::Quantile,
        256,
        sketch_max_rows,
        0.0,
        false,
        BinnedLayout::ColumnMajor,
        None,
    )
    .expect("quantile training matrices should prepare")
}

#[test]
fn quantile_sketch_uses_exact_fallback_and_even_row_coverage() {
    let values = (0..20).map(|row| row as f32 + 0.25).collect::<Vec<_>>();

    let exact = prepare_quantile_fixture(&values, 20, 1, None);
    let below_cap = prepare_quantile_fixture(&values, 20, 1, Some(20));
    let sampled = prepare_quantile_fixture(&values, 20, 1, Some(5));

    assert_eq!(
        exact.metadata.feature_quantile_cuts,
        below_cap.metadata.feature_quantile_cuts
    );
    assert_eq!(
        below_cap.metadata.feature_quantile_cut_methods,
        Some(vec!["exact".to_string()])
    );
    assert_eq!(
        sampled.metadata.feature_quantile_cut_methods,
        Some(vec!["sketch".to_string()])
    );
    // The sketch keeps rows 0, 4, 9, 14 and 19 (values 0.25 .. 19.25). Their
    // five distinct values fit the budget, so greedy borders cut halfway
    // between each neighbouring pair.
    assert_eq!(
        sampled.metadata.feature_quantile_cuts,
        Some(vec![vec![2.25, 6.75, 11.75, 16.75]])
    );
}

#[test]
fn integer_sample_weights_match_repeated_row_quantile_cuts() {
    let values = vec![0.1, 0.4, 0.8, 1.2];
    let weights = vec![3.0, 0.0, 2.0, 1.0];
    let repeated_values = vec![0.1, 0.1, 0.1, 0.8, 0.8, 1.2];

    let weighted = prepare_training_matrices_from_dense_values(
        &values,
        values.len(),
        1,
        &vec![0.0; values.len()],
        None,
        Some(weights),
        None,
        ContinuousBinningStrategy::Quantile,
        256,
        None,
        0.0,
        false,
        BinnedLayout::ColumnMajor,
        None,
    )
    .expect("weighted quantile preparation succeeds");
    let repeated = prepare_quantile_fixture(&repeated_values, repeated_values.len(), 1, None);

    assert_eq!(
        weighted.metadata.feature_quantile_cuts,
        repeated.metadata.feature_quantile_cuts
    );
}

#[test]
fn quantile_sketch_is_identical_across_rayon_thread_counts() {
    let values = (0..4096)
        .flat_map(|row| {
            [
                (row as f32 * 0.013).sin(),
                ((row * 37) % 997) as f32 + 0.125,
                if row % 11 == 0 {
                    f32::NAN
                } else {
                    (row % 23) as f32 + 0.5
                },
            ]
        })
        .collect::<Vec<_>>();
    let derive = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("thread pool builds")
            .install(|| {
                prepare_quantile_fixture(&values, 4096, 3, Some(257))
                    .metadata
                    .feature_quantile_cuts
            })
    };

    assert_eq!(derive(1), derive(4));
}

#[test]
fn quantile_sketch_preserves_rank_accuracy_and_pathological_columns() {
    let row_count = 10_000;
    let values = (0..row_count)
        .flat_map(|row| {
            let unit = row as f32 / (row_count - 1) as f32;
            [
                unit.powi(5) + 0.001,
                if row % 7 == 0 { f32::NAN } else { 3.25 },
                (row % 17) as f32 + 0.125,
            ]
        })
        .collect::<Vec<_>>();
    let prepared = prepare_quantile_fixture(&values, row_count, 3, Some(1_024));
    let cuts = prepared
        .metadata
        .feature_quantile_cuts
        .expect("quantile cuts exist");

    for feature_cuts in &cuts {
        assert!(feature_cuts.iter().all(|cut| cut.is_finite()));
        assert!(feature_cuts.windows(2).all(|pair| pair[0] < pair[1]));
    }
    assert!(cuts[1].len() <= 1);
    assert!(cuts[2].len() <= 17);

    let sorted = (0..row_count)
        .map(|row| (row as f32 / (row_count - 1) as f32).powi(5) + 0.001)
        .collect::<Vec<_>>();
    let bin_count = cuts[0].len() + 1;
    let max_rank_error = cuts[0]
        .iter()
        .enumerate()
        .map(|(index, cut)| {
            let observed = sorted.partition_point(|probe| probe <= cut) as f64 / row_count as f64;
            let expected = (index + 1) as f64 / bin_count as f64;
            (observed - expected).abs()
        })
        .fold(0.0_f64, f64::max);
    assert!(
        max_rank_error <= 0.01,
        "max rank error was {max_rank_error}"
    );
}

fn fixture_rows(dataset: &TrainingDataset) -> Vec<Vec<f32>> {
    dataset
        .matrix
        .values
        .chunks(dataset.matrix.feature_count)
        .map(|row| row.to_vec())
        .collect()
}

fn fixture_params() -> TrainParams {
    TrainParams {
        seed: 7,
        deterministic: true,
        learning_rate: 0.3,
        max_depth: 2,
        row_subsample: 1.0,
        col_subsample: 1.0,
        early_stopping_rounds: None,
        min_validation_improvement: 0.0,
        min_data_in_leaf: 1,
        lambda_l1: 0.0,
        lambda_l2: 0.0,
        min_child_hessian: 0.0,
        min_split_gain: 0.0,
        monotone_constraints: Vec::new(),
        feature_weights: Vec::new(),
        interaction_constraints: Vec::new(),
        max_leaves: None,
        tree_growth: TreeGrowth::Level,
        morph_config: None,
        leaf_model: LeafModelKind::Constant,
        leaf_solver: alloygbm_core::LeafSolverKind::Standard,
        dro_config: None,
        neutralization_config: None,
        neutralization_per_era: false,
        boosting_mode: alloygbm_core::BoostingMode::Standard,
        tweedie_variance_power: 1.5,
        poisson_max_delta_step: 0.7,
        quantile_alpha: 0.5,
        pl_split_candidates: 0,
        colsample_bynode: 1.0,
        joint_dro_robust_split_gain: false,
        early_stopping_relative_tolerance: 0.0,
        split_noise_strength: None,
        multiclass_strategy: alloygbm_core::MulticlassStrategy::PerClassTrees,
        multiclass_hessian: alloygbm_core::MulticlassHessian::Diagonal,
        glm_hessian: alloygbm_core::GlmHessian::Exact,
        grn_strength: 0.0,
        grn_form: alloygbm_core::GrnForm::PerLeaf,
        quantized_grad_bits: None,
        multiclass_sketch: alloygbm_core::MulticlassSketch::None,
        multiclass_sketch_dim: 5,
        era_split_config: None,
        ..TrainParams::default()
    }
}

fn fixture_categorical_values() -> Vec<String> {
    vec![
        "A".to_string(),
        "A".to_string(),
        "A".to_string(),
        "A".to_string(),
        "B".to_string(),
        "B".to_string(),
        "B".to_string(),
        "B".to_string(),
    ]
}

fn train_fixture_model() -> (alloygbm_engine::TrainedModel, TrainingDataset) {
    let dataset = quality_fixture_dataset();
    let binned = quality_fixture_binned_matrix();
    let trainer = Trainer::new(fixture_params()).expect("params are valid");
    let backend = CpuBackend;
    let model = trainer
        .fit_iterations(
            &dataset,
            &binned,
            &backend,
            &SquaredErrorObjective,
            DEFAULT_TRAIN_ROUNDS,
        )
        .expect("training succeeds");
    (model, dataset)
}

fn legacy_trees_only_artifact_bytes() -> (Vec<u8>, Vec<Vec<f32>>) {
    let (model, dataset) = train_fixture_model();
    let rows = fixture_rows(&dataset);
    let strict_artifact = model.to_artifact_bytes().expect("artifact serializes");
    let parsed = deserialize_model_artifact_v1(&strict_artifact).expect("artifact parses");
    let trees_payload = parsed
        .sections
        .iter()
        .find(|section| section.descriptor.kind == ModelSectionKind::Trees)
        .map(|section| section.payload.clone())
        .expect("trees payload exists");
    let legacy_artifact = serialize_model_artifact_v1(
        &parsed.contract.metadata,
        &[(ModelSectionKind::Trees, trees_payload)],
    )
    .expect("legacy artifact serializes");
    (legacy_artifact, rows)
}

fn assert_predictions_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - e).abs() <= 1e-6,
            "prediction {idx} differs: actual={a}, expected={e}"
        );
    }
}

#[test]
fn binding_bridge_predictions_match_engine_predictions() {
    let dataset = quality_fixture_dataset();
    let binned = quality_fixture_binned_matrix();
    let rows = fixture_rows(&dataset);
    let trainer = Trainer::new(fixture_params()).expect("params are valid");
    let backend = CpuBackend;
    let model = trainer
        .fit_iterations(&dataset, &binned, &backend, &SquaredErrorObjective, 2)
        .expect("training succeeds");

    let artifact = model.to_artifact_bytes().expect("artifact serializes");
    let engine_predictions = model.predict_batch(&rows).expect("engine predicts");
    let bridge_predictions =
        predictor_predict_batch_impl(&artifact, &rows).expect("bridge predicts");

    assert_predictions_close(&bridge_predictions, &engine_predictions);
}

#[test]
fn train_bridge_artifact_predictions_match_engine_predictions() {
    let (model, dataset) = train_fixture_model();
    let rows = fixture_rows(&dataset);

    let artifact = train_regression_artifact_impl(
        &rows,
        &dataset.targets,
        fixture_params(),
        DEFAULT_TRAIN_ROUNDS,
        None,
        None,
        TrainingPolicyMode::Manual,
        false,
    )
    .expect("bridge training succeeds");
    let engine_predictions = model.predict_batch(&rows).expect("engine predicts");
    let bridge_predictions =
        predictor_predict_batch_impl(&artifact, &rows).expect("bridge predicts");

    assert_predictions_close(&bridge_predictions, &engine_predictions);
}

#[test]
fn canonical_bridge_predictions_match_engine_for_strict_artifacts() {
    let (model, dataset) = train_fixture_model();
    let rows = fixture_rows(&dataset);
    let strict_artifact = model.to_artifact_bytes().expect("artifact serializes");

    let engine_predictions = model.predict_batch(&rows).expect("engine predicts");
    let canonical_predictions = predictor_predict_batch_canonical_impl(&strict_artifact, &rows)
        .expect("canonical bridge predicts");

    assert_predictions_close(&canonical_predictions, &engine_predictions);
}

#[test]
fn canonical_bridge_rejects_legacy_trees_only_artifacts() {
    let (legacy_artifact, rows) = legacy_trees_only_artifact_bytes();
    let result = predictor_predict_batch_canonical_impl(&legacy_artifact, &rows);
    assert!(matches!(
        result,
        Err(alloygbm_predictor::PredictorError::ContractViolation(_))
    ));
}

#[test]
fn train_bridge_categorical_path_matches_engine_predictions() {
    let dataset = quality_fixture_dataset();
    let binned = quality_fixture_binned_matrix();
    let rows = fixture_rows(&dataset);
    let categorical_spec = CategoricalTargetEncodingSpec {
        feature_index: 1,
        values: fixture_categorical_values(),
        config: TargetEncoderConfig {
            smoothing: 0.0,
            min_samples_leaf: 1,
            time_aware: false,
            oof_folds: 0,
            oof_seed: 0,
        },
    };

    let trainer = Trainer::new(fixture_params()).expect("params are valid");
    let backend = CpuBackend;
    let engine_model = trainer
        .fit_iterations_with_single_target_encoded_feature(
            &dataset,
            &binned,
            &categorical_spec,
            &backend,
            &SquaredErrorObjective,
            DEFAULT_TRAIN_ROUNDS,
        )
        .expect("categorical engine training succeeds");
    let bridge_artifact = train_regression_artifact_impl(
        &rows,
        &dataset.targets,
        fixture_params(),
        DEFAULT_TRAIN_ROUNDS,
        None,
        Some(categorical_spec.clone()),
        TrainingPolicyMode::Manual,
        false,
    )
    .expect("categorical bridge training succeeds");

    let bridge_model =
        alloygbm_engine::TrainedModel::from_artifact_bytes(&bridge_artifact).expect("parses");
    assert!(bridge_model.categorical_state.is_some());

    let engine_predictions = engine_model.predict_batch(&rows).expect("engine predicts");
    let bridge_predictions =
        predictor_predict_batch_impl(&bridge_artifact, &rows).expect("bridge predicts");
    assert_predictions_close(&bridge_predictions, &engine_predictions);
}

fn target_encoding_factor_loaded_dataset() -> TrainingDataset {
    TrainingDataset {
        matrix: DatasetMatrix::new(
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

#[test]
fn train_bridge_pre_target_categorical_encoding_matches_engine_residualized_targets() {
    let dataset = target_encoding_factor_loaded_dataset();
    let binned = binned_matrix_from_fixture_dataset(&dataset);
    let rows = fixture_rows(&dataset);
    let categorical_spec = CategoricalTargetEncodingSpec {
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
    let params = TrainParams {
        neutralization_config: Some(FactorNeutralizationConfig {
            kind: NeutralizationKind::PreTarget,
            ridge_lambda: 1e-6,
            split_penalty: 0.0,
        }),
        ..fixture_params()
    };

    let engine_model = Trainer::new(params.clone())
        .expect("params are valid")
        .fit_iterations_with_single_target_encoded_feature(
            &dataset,
            &binned,
            &categorical_spec,
            &CpuBackend,
            &SquaredErrorObjective,
            DEFAULT_TRAIN_ROUNDS,
        )
        .expect("engine training succeeds");
    let bridge_artifact = train_regression_artifact_with_summary_dense_impl(
        &dataset.matrix.values,
        dataset.row_count(),
        dataset.matrix.feature_count,
        &dataset.targets,
        None,
        None,
        dataset.factor_exposures.clone(),
        None,
        None,
        None,
        None,
        None,
        params,
        DEFAULT_TRAIN_ROUNDS,
        None,
        None,
        vec![categorical_spec],
        Vec::new(),
        TrainingPolicyMode::Manual,
        false,
        ContinuousBinningStrategy::Linear,
        MAX_CONTINUOUS_QUANTIZED_BIN_U8 as usize + 1,
        None,
        0.0,
        "off",
        "squared_error",
        1.0,
        None,
        false,
        None,
        None,
        None,
        None,
        None,
        0,
        None,
        None, // no fit deadline
        None, // eras
        None, // benchmark
        None, // round_observer
        None, // init_score
        None, // eval_init_score
    )
    .expect("bridge training succeeds")
    .artifact_bytes;

    let engine_predictions = engine_model.predict_batch(&rows).expect("engine predicts");
    let bridge_predictions =
        predictor_predict_batch_impl(&bridge_artifact, &rows).expect("bridge predicts");
    assert_predictions_close(&bridge_predictions, &engine_predictions);
}

#[test]
fn train_bridge_rejects_partial_categorical_arguments() {
    let rows = fixture_rows(&quality_fixture_dataset());

    let missing_values = resolve_categorical_spec(Some(1), None, 20.0, 1, false, 0, 0, 8);
    assert!(matches!(
        missing_values,
        Err(alloygbm_engine::EngineError::ContractViolation(_))
    ));

    let missing_index = resolve_categorical_spec(
        None,
        Some(fixture_categorical_values()),
        20.0,
        1,
        false,
        0,
        0,
        rows.len(),
    );
    assert!(matches!(
        missing_index,
        Err(alloygbm_engine::EngineError::ContractViolation(_))
    ));
}

#[test]
fn shap_bridge_explain_rows_matches_model_additivity() {
    let (model, dataset) = train_fixture_model();
    let rows = fixture_rows(&dataset);
    let artifact = model.to_artifact_bytes().expect("artifact serializes");

    let (expected_value, values) =
        shap_explain_rows_impl(&artifact, &rows).expect("shap bridge explains");
    assert_eq!(values.len(), rows.len());
    assert_eq!(values[0].len(), dataset.matrix.feature_count);

    let predictions = predictor_predict_batch_impl(&artifact, &rows).expect("predicts");
    for (row_values, prediction) in values.iter().zip(predictions.iter()) {
        let reconstructed = expected_value + row_values.iter().sum::<f32>();
        assert!((reconstructed - prediction).abs() <= 1e-5);
    }
}

#[test]
fn shap_bridge_global_importance_is_sorted_descending() {
    let (_model, dataset) = train_fixture_model();
    let rows = fixture_rows(&dataset);
    let artifact = train_regression_artifact_impl(
        &rows,
        &dataset.targets,
        fixture_params(),
        DEFAULT_TRAIN_ROUNDS,
        None,
        None,
        TrainingPolicyMode::Manual,
        false,
    )
    .expect("bridge training succeeds");

    let global = shap_global_importance_impl(&artifact, &rows).expect("global importance computes");
    assert_eq!(global.len(), dataset.matrix.feature_count);
    for (name, value) in &global {
        assert!(name.starts_with('f'));
        assert!(*value >= 0.0);
    }
    for pair in global.windows(2) {
        assert!(pair[0].1 >= pair[1].1);
    }
}

#[test]
fn train_bridge_accepts_continuous_float_rows() {
    let rows = vec![
        vec![-2.7, 0.10],
        vec![0.20, 1.90],
        vec![3.60, 2.20],
        vec![8.40, 5.50],
        vec![15.25, 9.10],
        vec![30.75, 12.80],
    ];
    let targets = vec![-2.0, -0.5, 0.5, 1.5, 3.0, 6.0];

    let artifact = train_regression_artifact_impl(
        &rows,
        &targets,
        fixture_params(),
        DEFAULT_TRAIN_ROUNDS,
        None,
        None,
        TrainingPolicyMode::Manual,
        false,
    )
    .expect("continuous rows should train");

    let predictions =
        predictor_predict_batch_impl(&artifact, &rows).expect("continuous rows should predict");
    assert_eq!(predictions.len(), rows.len());
}

#[test]
fn train_bridge_quantization_is_deterministic_for_continuous_rows() {
    let rows = vec![
        vec![-1.5, 0.25],
        vec![-0.6, 0.75],
        vec![0.4, 1.20],
        vec![1.4, 1.80],
        vec![2.6, 3.40],
        vec![5.9, 8.10],
    ];
    let targets = vec![-1.0, -0.5, 0.0, 0.5, 1.0, 2.0];

    let artifact_a = train_regression_artifact_impl(
        &rows,
        &targets,
        fixture_params(),
        DEFAULT_TRAIN_ROUNDS,
        None,
        None,
        TrainingPolicyMode::Manual,
        false,
    )
    .expect("first deterministic training succeeds");
    let artifact_b = train_regression_artifact_impl(
        &rows,
        &targets,
        fixture_params(),
        DEFAULT_TRAIN_ROUNDS,
        None,
        None,
        TrainingPolicyMode::Manual,
        false,
    )
    .expect("second deterministic training succeeds");

    assert_eq!(artifact_a, artifact_b);
}

#[test]
fn train_bridge_large_integer_features_use_continuous_binning() {
    // Integer-valued raw features beyond the bin range (prices, counts) must
    // not be mistaken for pre-binned data and rejected.
    let rows = vec![vec![70000.0, 0.0], vec![1.0, 0.0], vec![35000.0, 1.0]];
    let targets = vec![0.0, 1.0, 0.5];
    let artifact = train_regression_artifact_impl(
        &rows,
        &targets,
        fixture_params(),
        1,
        None,
        None,
        TrainingPolicyMode::Manual,
        false,
    )
    .expect("integer features above the bin range train via continuous binning");
    assert!(!artifact.is_empty());
}

#[test]
fn train_bridge_large_round_counts_remain_supported_via_round_cap() {
    let dataset = quality_fixture_dataset();
    let rows = fixture_rows(&dataset);
    let artifact = train_regression_artifact_impl(
        &rows,
        &dataset.targets,
        fixture_params(),
        4096,
        None,
        None,
        TrainingPolicyMode::Manual,
        false,
    )
    .expect("max supported round count should train");
    assert!(!artifact.is_empty());
}

#[test]
fn train_bridge_can_store_node_debug_stats_section() {
    let dataset = quality_fixture_dataset();
    let rows = fixture_rows(&dataset);
    let artifact = train_regression_artifact_impl(
        &rows,
        &dataset.targets,
        fixture_params(),
        DEFAULT_TRAIN_ROUNDS,
        None,
        None,
        TrainingPolicyMode::Manual,
        true,
    )
    .expect("bridge training succeeds");
    let parsed = deserialize_model_artifact_v1(&artifact).expect("artifact parses");
    assert!(
        parsed
            .sections
            .iter()
            .any(|section| section.descriptor.kind == ModelSectionKind::NodeDebugStats)
    );
}

#[test]
fn quantile_cuts_reserve_the_missing_bin_slot() {
    // 255 data bins need 254 cuts. Asking for 255 data bins must not emit
    // 255 cuts, which would address 256 intervals and force the caller to
    // clamp the top one into its neighbour.
    let values: Vec<f32> = (1..=100_000).map(|value| value as f32).collect();
    let cuts = crate::quantization::quantile_cuts_from_sorted_values(&values, 255);
    assert_eq!(cuts.len(), 254, "255 data bins are delimited by 254 cuts");

    let weighted: Vec<(f32, f32)> = values.iter().map(|value| (*value, 1.0)).collect();
    let weighted_cuts = crate::quantization::quantile_cuts_from_weighted_values(&weighted, 255);
    assert_eq!(weighted_cuts.len(), 254);
}

#[test]
fn quantile_binning_spreads_rows_evenly_across_the_top_bins() {
    // The defect's signature: with the budget off by one, the highest data
    // bin absorbs two quantile intervals and holds roughly twice its share.
    // Assert the top bin is close to its neighbours instead.
    let values: Vec<f32> = (1..=100_000).map(|value| value as f32).collect();
    let max_data_bin: u16 = 254;
    let cuts = crate::quantization::quantile_cuts_from_sorted_values(&values, 255);

    let mut counts = vec![0usize; usize::from(max_data_bin) + 1];
    for value in &values {
        let bin = cuts
            .partition_point(|probe| *probe <= *value)
            .min(usize::from(max_data_bin));
        counts[bin] += 1;
    }

    let top = counts[usize::from(max_data_bin)];
    let neighbour = counts[usize::from(max_data_bin) - 1];
    assert!(
        top <= neighbour * 3 / 2,
        "top bin holds {top} rows against {neighbour} in its neighbour, which \
         means two quantile intervals collapsed into it"
    );
    assert!(
        counts.iter().all(|count| *count > 0),
        "every data bin must be reachable"
    );
}

#[test]
fn quantize_quantile_value_still_clamps_for_models_trained_before_the_fix() {
    // Models trained before this change persist 255 cuts. The clamp must stay
    // so those models keep mapping their top interval to `max_data_bin`
    // instead of overflowing into the missing-value sentinel.
    let legacy_cuts: Vec<f32> = (1..=255).map(|value| value as f32).collect();
    let bin = crate::quantization::quantize_quantile_value(1_000.0, &legacy_cuts, 254);
    assert_eq!(
        bin, 254,
        "legacy 255-cut models must clamp, not reach the NaN bin"
    );
}

#[test]
fn derived_cuts_leave_a_free_slot_for_the_missing_bin() {
    // End-to-end through the real derivation path: with max_bins = 256 the
    // caller must ask for 255 data bins, so no feature may produce more than
    // 254 cuts. Before the fix this produced 255 and the top interval was
    // clamped away.
    let row_count = 20_000usize;
    let feature_count = 2usize;
    let mut values = Vec::with_capacity(row_count * feature_count);
    for row in 0..row_count {
        values.push(row as f32);
        values.push((row_count - row) as f32);
    }
    let (cuts, _names) = crate::quantization::derive_dense_feature_quantile_cuts(
        &values,
        row_count,
        feature_count,
        256,
        None,
        None,
        0.0,
    );
    for (feature_index, feature_cuts) in cuts.iter().enumerate() {
        assert!(
            feature_cuts.len() <= 254,
            "feature {feature_index} produced {} cuts; 256 total bins leave room \
             for only 254 once the missing slot is reserved",
            feature_cuts.len()
        );
    }
}

fn bin_counts_for_cuts(values: &[f32], cuts: &[f32], max_data_bin: u16) -> Vec<usize> {
    let mut counts = vec![0usize; usize::from(max_data_bin) + 1];
    for value in values {
        let bin = crate::quantization::quantize_quantile_value(*value, cuts, max_data_bin);
        counts[usize::from(bin)] += 1;
    }
    counts
}

#[test]
fn greedy_cuts_give_every_distinct_value_its_own_bin_when_they_fit() {
    // 40 distinct integers, heavily skewed: equal-frequency cuts land on the
    // common values repeatedly and drop the duplicates, so rare values share
    // bins. Greedy borders must separate all 40.
    let mut values = Vec::new();
    for value in 1..=40u32 {
        let repeats = 4_000 / (value * value) + 1;
        values.extend(std::iter::repeat_n(value as f32, repeats as usize));
    }
    let cuts = crate::quantization::greedy_cuts_from_sorted_values(&values, 255);
    assert_eq!(cuts.len(), 39);
    for (index, cut) in cuts.iter().enumerate() {
        let expected = index as f32 + 1.5;
        assert_eq!(
            *cut, expected,
            "cut {index} sits halfway between neighbours"
        );
    }
    let counts = bin_counts_for_cuts(&values, &cuts, 254);
    assert_eq!(counts.iter().filter(|count| **count > 0).count(), 40);

    let legacy = crate::quantization::quantile_cuts_from_sorted_values(&values, 255);
    assert!(
        legacy.len() < 39,
        "the skewed fixture must actually defeat equal-frequency cuts"
    );
}

#[test]
fn greedy_cuts_spend_the_budget_dropped_by_equal_frequency_on_a_zipf_feature() {
    // Zipf-like integer feature with more distinct values than bins. Heavy
    // values get their own bins and the remaining budget covers the tail.
    let mut values = Vec::new();
    for value in 1..=2_000u32 {
        let repeats = (200_000.0 / f64::from(value).powf(1.6)).ceil() as usize;
        values.extend(std::iter::repeat_n(value as f32, repeats));
    }
    let greedy = crate::quantization::greedy_cuts_from_sorted_values(&values, 255);
    let legacy = crate::quantization::quantile_cuts_from_sorted_values(&values, 255);
    assert!(
        greedy.len() <= 254,
        "greedy cuts respect the data-bin budget"
    );
    assert!(
        greedy.len() >= 240,
        "greedy keeps nearly the whole budget, got {} cuts",
        greedy.len()
    );
    assert!(
        legacy.len() < greedy.len() / 2,
        "equal-frequency drops duplicate cuts: {} vs {}",
        legacy.len(),
        greedy.len()
    );
    // The heaviest values are isolated.
    let counts = bin_counts_for_cuts(&values, &greedy, 254);
    assert_eq!(counts[0], values.iter().filter(|v| **v == 1.0).count());
    assert_eq!(counts[1], values.iter().filter(|v| **v == 2.0).count());
    assert!(greedy.windows(2).all(|pair| pair[0] < pair[1]));
}

#[test]
fn greedy_cuts_stay_near_equal_frequency_on_continuous_data() {
    let values: Vec<f32> = (1..=100_000).map(|value| value as f32).collect();
    let cuts = crate::quantization::greedy_cuts_from_sorted_values(&values, 255);
    assert_eq!(cuts.len(), 254, "255 data bins are delimited by 254 cuts");
    let counts = bin_counts_for_cuts(&values, &cuts, 254);
    let max = *counts.iter().max().expect("bins");
    let min = *counts.iter().min().expect("bins");
    assert!(min > 0, "every data bin is reachable");
    assert!(
        max <= min * 3 / 2,
        "bins stay balanced: min {min}, max {max}"
    );
}

#[test]
fn greedy_midpoint_cut_never_collapses_onto_the_lower_value() {
    // Adjacent f32 values: the rounded midpoint equals one of them, and the
    // cut must still separate them (lower < cut <= upper).
    let lower = 1.0_f32;
    let upper = f32::from_bits(lower.to_bits() + 1);
    let values = vec![lower, lower, upper, upper];
    let cuts = crate::quantization::greedy_cuts_from_sorted_values(&values, 255);
    assert_eq!(cuts.len(), 1);
    assert!(cuts[0] > lower && cuts[0] <= upper);
    let counts = bin_counts_for_cuts(&values, &cuts, 254);
    assert_eq!(&counts[..2], &[2, 2]);
}

#[test]
fn greedy_cuts_handle_degenerate_columns() {
    assert!(crate::quantization::greedy_cuts_from_sorted_values(&[], 255).is_empty());
    assert!(crate::quantization::greedy_cuts_from_sorted_values(&[3.0], 255).is_empty());
    assert!(crate::quantization::greedy_cuts_from_sorted_values(&[3.0, 3.0, 3.0], 255).is_empty());
    // Two data bins: exactly one cut, even with many distinct values.
    let values: Vec<f32> = (0..100).map(|value| value as f32).collect();
    assert_eq!(
        crate::quantization::greedy_cuts_from_sorted_values(&values, 2).len(),
        1
    );
    assert!(crate::quantization::greedy_cuts_from_weighted_values(&[], 255).is_empty());
}

#[test]
fn weighted_greedy_cuts_match_unweighted_for_unit_and_uniform_weights() {
    let mut values = Vec::new();
    for value in 1..=1_000u32 {
        let repeats = (50_000.0 / f64::from(value).powf(1.3)).ceil() as usize;
        values.extend(std::iter::repeat_n(value as f32, repeats));
    }
    let unweighted = crate::quantization::greedy_cuts_from_sorted_values(&values, 255);
    for weight in [1.0_f32, 0.25, 2.0] {
        let weighted: Vec<(f32, f32)> = values.iter().map(|value| (*value, weight)).collect();
        assert_eq!(
            crate::quantization::greedy_cuts_from_weighted_values(&weighted, 255),
            unweighted,
            "uniform weight {weight} must not change the borders"
        );
    }
}

#[test]
fn weighted_greedy_cuts_match_row_repetition_and_ignore_weight_scale() {
    // Integer weights must match repeating the rows; rescaling the weights
    // must not move the cuts (the case that broke with a one-row floor).
    let values = [1.0_f32, 2.0, 3.0, 4.0];
    let weights = [1.0_f32, 1.0, 5.0, 2.0];
    let mut repeated = Vec::new();
    for (value, weight) in values.iter().zip(weights) {
        repeated.extend(std::iter::repeat_n(*value, weight as usize));
    }
    let expected = crate::quantization::greedy_cuts_from_sorted_values(&repeated, 2);
    assert_eq!(expected, vec![2.5]);
    for scale in [1.0_f32, 0.1, 0.25, 1_000.0] {
        let weighted: Vec<(f32, f32)> = values
            .iter()
            .zip(weights)
            .map(|(value, weight)| (*value, weight * scale))
            .collect();
        assert_eq!(
            crate::quantization::greedy_cuts_from_weighted_values(&weighted, 2),
            expected,
            "weight scale {scale}"
        );
    }
}

#[test]
fn weighted_greedy_cuts_isolate_a_value_that_is_heavy_by_weight() {
    // Value 0 is rare by count but carries most of the weight.
    let mut weighted: Vec<(f32, f32)> = vec![(0.0, 10_000.0)];
    weighted.extend((1..=5_000).map(|value| (value as f32, 1.0)));
    let cuts = crate::quantization::greedy_cuts_from_weighted_values(&weighted, 255);
    assert_eq!(cuts[0], 0.5, "the heavy value closes its own bin");
}

#[test]
fn greedy_log_sum_cuts_give_every_distinct_value_its_own_bin_when_they_fit() {
    let mut values = Vec::new();
    for value in 1..=40u32 {
        let repeats = 4_000 / (value * value) + 1;
        values.extend(std::iter::repeat_n(value as f32, repeats as usize));
    }
    assert_eq!(
        crate::quantization::greedy_log_sum_cuts_from_sorted_values(&values, 255),
        crate::quantization::greedy_cuts_from_sorted_values(&values, 255),
    );
}

#[test]
fn greedy_log_sum_cuts_bisect_continuous_data_at_medians() {
    // 8 equal-weight values into 4 bins: two rounds of median splits.
    let values: Vec<f32> = (0..8).map(|value| value as f32).collect();
    let cuts = crate::quantization::greedy_log_sum_cuts_from_sorted_values(&values, 4);
    assert_eq!(cuts, vec![1.5, 3.5, 5.5]);

    let values: Vec<f32> = (1..=100_000).map(|value| value as f32).collect();
    let cuts = crate::quantization::greedy_log_sum_cuts_from_sorted_values(&values, 255);
    assert_eq!(cuts.len(), 254);
    let counts = bin_counts_for_cuts(&values, &cuts, 254);
    let max = *counts.iter().max().expect("bins");
    let min = *counts.iter().min().expect("bins");
    assert!(min > 0, "every data bin is reachable");
    // Bisection yields bins of two sizes, one roughly double the other.
    assert!(max <= min * 2 + 2, "min {min}, max {max}");
}

#[test]
fn greedy_log_sum_cuts_use_the_whole_budget_and_isolate_heavy_values() {
    let mut values = Vec::new();
    for value in 1..=2_000u32 {
        let repeats = (200_000.0 / f64::from(value).powf(1.6)).ceil() as usize;
        values.extend(std::iter::repeat_n(value as f32, repeats));
    }
    let cuts = crate::quantization::greedy_log_sum_cuts_from_sorted_values(&values, 255);
    assert_eq!(cuts.len(), 254);
    assert!(cuts.windows(2).all(|pair| pair[0] < pair[1]));
    let counts = bin_counts_for_cuts(&values, &cuts, 254);
    assert_eq!(counts[0], values.iter().filter(|v| **v == 1.0).count());
    assert_eq!(counts[1], values.iter().filter(|v| **v == 2.0).count());
}

#[test]
fn greedy_log_sum_cuts_handle_degenerate_columns() {
    use crate::quantization::{
        greedy_log_sum_cuts_from_sorted_values as cuts_of,
        greedy_log_sum_cuts_from_weighted_values as weighted_cuts_of,
    };
    assert!(cuts_of(&[], 255).is_empty());
    assert!(cuts_of(&[3.0], 255).is_empty());
    assert!(cuts_of(&[3.0, 3.0, 3.0], 255).is_empty());
    let values: Vec<f32> = (0..100).map(|value| value as f32).collect();
    assert_eq!(cuts_of(&values, 2), vec![49.5]);
    assert!(weighted_cuts_of(&[], 255).is_empty());
    // One dominant value with a single row on either side still splits.
    let mut values = vec![0.0_f32];
    values.extend(std::iter::repeat_n(1.0, 1_000));
    values.push(2.0);
    assert_eq!(cuts_of(&values, 3), vec![0.5, 1.5]);
}

#[test]
fn weighted_greedy_log_sum_cuts_match_row_repetition_and_ignore_weight_scale() {
    let mut values = Vec::new();
    for value in 1..=1_000u32 {
        let repeats = (50_000.0 / f64::from(value).powf(1.3)).ceil() as usize;
        values.extend(std::iter::repeat_n(value as f32, repeats));
    }
    let unweighted = crate::quantization::greedy_log_sum_cuts_from_sorted_values(&values, 255);
    for weight in [1.0_f32, 0.25, 2.0, 1_000.0] {
        let weighted: Vec<(f32, f32)> = values.iter().map(|value| (*value, weight)).collect();
        assert_eq!(
            crate::quantization::greedy_log_sum_cuts_from_weighted_values(&weighted, 255),
            unweighted,
            "uniform weight {weight} must not change the borders"
        );
    }
}

#[test]
fn target_encoding_cuts_give_one_bin_per_value_when_they_fit() {
    let encoded = [0.7_f32, -1.0, 0.7, 2.5, -1.0];
    let cuts = target_encoding_cuts(&encoded, 255);
    assert_eq!(cuts, vec![-0.15, 1.6]);
    let bins: Vec<u16> = encoded
        .iter()
        .map(|&value| encoded_value_bin(value, &cuts))
        .collect();
    assert_eq!(bins, vec![1, 0, 1, 2, 0]);
}

#[test]
fn target_encoding_cuts_group_values_beyond_the_bin_budget() {
    let encoded: Vec<f32> = (0..600).map(|value| value as f32).collect();
    let cuts = target_encoding_cuts(&encoded, 255);
    assert_eq!(cuts.len(), 254);
    assert!(cuts.windows(2).all(|pair| pair[0] < pair[1]));
    let top = encoded
        .iter()
        .map(|&value| encoded_value_bin(value, &cuts))
        .max()
        .unwrap();
    assert_eq!(top, 254);
}

#[test]
fn legacy_multiclass_categorical_artifact_predicts_but_refuses_resave() {
    use alloygbm_core::{
        LeafValue, ModelSectionKind, NodeStats, SplitCandidate, deserialize_model_artifact_v1,
        serialize_model_artifact_v1,
    };
    use alloygbm_engine::{MultiClassTrainedModel, TrainedStump};

    let stats = NodeStats {
        grad_sum: 0.0,
        hess_sum: 1.0,
        grad_sq_sum: 0.0,
        row_count: 1,
    };
    let categorical_stump = |leaf: f32| {
        TrainedStump::new_unweighted(
            SplitCandidate {
                node_id: 0,
                feature_index: 0,
                threshold_bin: 0,
                gain: 1.0,
                default_left: false,
                is_categorical: true,
                categorical_bitset: Some(vec![0b0000_0101]),
                left_stats: stats.clone(),
                right_stats: stats.clone(),
            },
            LeafValue::Scalar(-leaf),
            LeafValue::Scalar(leaf),
        )
    };
    let model = MultiClassTrainedModel {
        requires_init_score: false,
        num_classes: 3,
        baseline_predictions: vec![0.0, 0.0, 0.0],
        feature_count: 1,
        class_stumps: vec![
            vec![categorical_stump(0.5)],
            vec![categorical_stump(-0.25)],
            vec![categorical_stump(0.1)],
        ],
        categorical_state: None,
        objective: "multiclass_softmax".to_string(),
        morph_metadata: None,
        dro_metadata: None,
        neutralization_metadata: None,
    };
    let bytes = model
        .to_artifact_bytes()
        .expect("current artifact serializes");

    // A pre-fix artifact: the same model without the NativeCategoricalSplits section.
    let parsed = deserialize_model_artifact_v1(&bytes).expect("artifact parses");
    let sections = parsed
        .sections
        .iter()
        .filter(|section| section.descriptor.kind != ModelSectionKind::NativeCategoricalSplits)
        .map(|section| (section.descriptor.kind, section.payload.clone()))
        .collect::<Vec<_>>();
    assert_eq!(sections.len() + 1, parsed.sections.len());
    let legacy = serialize_model_artifact_v1(&parsed.contract.metadata, &sections)
        .expect("legacy artifact serializes");

    let predictor =
        alloygbm_predictor::Predictor::from_artifact_bytes(&legacy).expect("legacy loads");
    let probabilities = predictor
        .predict_batch_multiclass(&[vec![0.0], vec![1.0], vec![2.0]])
        .expect("legacy predicts");
    assert_eq!(probabilities.len(), 9);
    assert!(probabilities.iter().all(|p| p.is_finite()));

    let decoded = MultiClassTrainedModel::from_artifact_bytes(&legacy).expect("legacy decodes");
    assert!(decoded.has_categorical_splits_without_bitsets());
    let error = decoded
        .to_artifact_bytes()
        .expect_err("re-saving a legacy categorical model needs a retrain");
    assert!(error.to_string().contains("retrain"), "{error}");

    let current = MultiClassTrainedModel::from_artifact_bytes(&bytes).expect("current decodes");
    assert!(!current.has_categorical_splits_without_bitsets());
    assert_eq!(current.to_artifact_bytes().expect("re-saves"), bytes);
}

#[test]
fn tail_bin_fraction_zero_matches_standard_greedy_cuts_bit_for_bit() {
    let values: Vec<f32> = (0..10_000)
        .map(|i| ((i as f64 / 2_000.0).exp() - 1.0) as f32)
        .collect();
    let baseline = crate::quantization::greedy_cuts_from_sorted_values(&values, 255);
    let with_zero =
        crate::quantization::greedy_cuts_from_sorted_values_with_tail(&values, 255, 0.0);
    assert_eq!(with_zero.len(), baseline.len());
    for (a, b) in with_zero.iter().zip(&baseline) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

#[test]
fn tail_bin_fraction_concentrates_cuts_in_extreme_tails() {
    // Smooth monotone heavy-tailed curve (Pareto-like quantile function).
    let n = 10_000usize;
    let values: Vec<f32> = (1..=n)
        .map(|i| {
            let p = i as f64 / (n as f64 + 1.0);
            if p < 0.5 {
                -((0.5 / p).powf(0.8) - 1.0) as f32
            } else {
                ((0.5 / (1.0 - p)).powf(0.8) - 1.0) as f32
            }
        })
        .collect();

    let lo_thresh = values[n / 50]; // ~2nd percentile
    let hi_thresh = values[n - 1 - n / 50]; // ~98th percentile

    let base = crate::quantization::greedy_cuts_from_sorted_values(&values, 255);
    let tail = crate::quantization::greedy_cuts_from_sorted_values_with_tail(&values, 255, 0.2);

    assert!(tail.len() <= 254, "got {} cuts", tail.len());
    assert!(tail.windows(2).all(|pair| pair[0] < pair[1]));

    let base_lo = base.iter().filter(|&&c| c <= lo_thresh).count();
    let base_hi = base.iter().filter(|&&c| c >= hi_thresh).count();
    let tail_lo = tail.iter().filter(|&&c| c <= lo_thresh).count();
    let tail_hi = tail.iter().filter(|&&c| c >= hi_thresh).count();

    assert!(
        tail_lo >= base_lo + 15,
        "expected substantially more lower-tail cuts: base={base_lo}, tail={tail_lo}"
    );
    assert!(
        tail_hi >= base_hi + 15,
        "expected substantially more upper-tail cuts: base={base_hi}, tail={tail_hi}"
    );
}

#[test]
fn tail_bin_fraction_handles_zero_inflated_one_sided_tail() {
    let mut values = vec![0.0_f32; 6_000];
    values.extend((1..=4_000).map(|i| (i as f32).powi(2) * 1e-4));

    let hi_thresh = values[values.len() - 1 - values.len() / 50];
    let base = crate::quantization::greedy_cuts_from_sorted_values(&values, 255);
    let tail = crate::quantization::greedy_cuts_from_sorted_values_with_tail(&values, 255, 0.2);

    assert!(tail.len() <= 254);
    assert!(tail.windows(2).all(|pair| pair[0] < pair[1]));
    // Heavy zero mass makes lo_end == 1, so left tail is skipped cleanly
    // while upper tail still receives extra resolution.
    let base_hi = base.iter().filter(|&&c| c >= hi_thresh).count();
    let tail_hi = tail.iter().filter(|&&c| c >= hi_thresh).count();
    assert!(
        tail_hi > base_hi + 10,
        "expected more upper-tail cuts: base={base_hi}, tail={tail_hi}"
    );
    assert_eq!(tail[0], 0.00005_f32);
}

#[test]
fn tail_bin_fraction_skips_degenerate_inputs() {
    let small: Vec<f32> = (0..99).map(|i| i as f32).collect();
    assert_eq!(
        crate::quantization::greedy_cuts_from_sorted_values_with_tail(&small, 255, 0.2),
        crate::quantization::greedy_cuts_from_sorted_values(&small, 255)
    );

    let many: Vec<f32> = (0..500).map(|i| i as f32).collect();
    assert_eq!(
        crate::quantization::greedy_cuts_from_sorted_values_with_tail(&many, 15, 0.2),
        crate::quantization::greedy_cuts_from_sorted_values(&many, 15)
    );

    let few_distinct: Vec<f32> = (0..500).map(|i| (i % 20) as f32).collect();
    let mut few_distinct_sorted = few_distinct;
    few_distinct_sorted.sort_by(f32::total_cmp);
    assert_eq!(
        crate::quantization::greedy_cuts_from_sorted_values_with_tail(
            &few_distinct_sorted,
            255,
            0.2
        ),
        crate::quantization::greedy_cuts_from_sorted_values(&few_distinct_sorted, 255)
    );

    let constant = vec![7.0_f32; 500];
    assert!(
        crate::quantization::greedy_cuts_from_sorted_values_with_tail(&constant, 255, 0.2)
            .is_empty()
    );
}

#[test]
fn tail_bin_fraction_weighted_cuts_are_scale_invariant() {
    let values: Vec<f32> = (0..2_000)
        .map(|i| ((i as f64 / 400.0).exp() - 1.0) as f32)
        .collect();
    let weights_f32: Vec<f32> = (0..2_000).map(|i| 1.0 + (i % 7) as f32 * 0.5).collect();
    let weights_f64: Vec<f64> = weights_f32.iter().map(|&w| f64::from(w)).collect();
    let base: Vec<(f32, f32)> = values
        .iter()
        .copied()
        .zip(weights_f32.iter().copied())
        .collect();

    let expected = crate::quantization::greedy_cuts_from_weighted_values_with_tail(&base, 255, 0.2);
    assert!(expected.len() <= 254);
    assert!(expected.windows(2).all(|pair| pair[0] < pair[1]));

    // Direct f64-count invariance at 100.0 and 0.001 (avoids f32 multiplication
    // perturbing relative weight ratios by ~1 ULP before the cutter sees them).
    for scale in [100.0_f64, 0.001_f64] {
        let scaled_counts: Vec<f64> = weights_f64.iter().map(|&w| w * scale).collect();
        let got = crate::quantization::greedy_cuts_from_distinct_values_with_tail(
            &values,
            &scaled_counts,
            255,
            values.len(),
            0.2,
        );
        assert_eq!(got, expected, "f64 scale {scale} changed tail-aware cuts");
    }

    // f32 API invariance for scales that preserve f32 weight ratios.
    for scale in [100.0_f32, 1.0_f32 / 1024.0_f32] {
        let scaled: Vec<(f32, f32)> = base.iter().map(|&(x, w)| (x, w * scale)).collect();
        let got =
            crate::quantization::greedy_cuts_from_weighted_values_with_tail(&scaled, 255, 0.2);
        assert_eq!(got, expected, "f32 scale {scale} changed tail-aware cuts");
    }

    // Uniform weight 0.001_f32 is also exact across all rows.
    let uniform_base: Vec<(f32, f32)> = values.iter().map(|&x| (x, 1.0_f32)).collect();
    let uniform_expected =
        crate::quantization::greedy_cuts_from_weighted_values_with_tail(&uniform_base, 255, 0.2);
    let uniform_scaled: Vec<(f32, f32)> = values.iter().map(|&x| (x, 0.001_f32)).collect();
    assert_eq!(
        crate::quantization::greedy_cuts_from_weighted_values_with_tail(&uniform_scaled, 255, 0.2),
        uniform_expected,
        "uniform 0.001_f32 scale changed tail-aware cuts"
    );
}

#[test]
fn validate_tail_bin_fraction_rejects_out_of_range_and_non_finite() {
    for valid in [0.0_f32, 0.1, 0.2, 0.5] {
        assert!(crate::quantization::validate_tail_bin_fraction(valid).is_ok());
    }
    for invalid in [-0.01_f32, 0.51, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(
            crate::quantization::validate_tail_bin_fraction(invalid).is_err(),
            "expected {invalid} to be rejected"
        );
    }
    let err = prepare_training_matrices_from_dense_values(
        &[0.1, 0.2, 0.3, 0.4],
        4,
        1,
        &[0.0, 1.0, 0.0, 1.0],
        None,
        None,
        None,
        ContinuousBinningStrategy::Quantile,
        256,
        None,
        0.6,
        false,
        BinnedLayout::ColumnMajor,
        None,
    )
    .expect_err("invalid tail_bin_fraction must fail before binning");
    assert!(err.to_string().contains("tail_bin_fraction"), "{err}");
}

#[test]
fn tail_bin_fraction_preserves_full_budget_on_99_percent_min_and_max_spikes() {
    // 99% zeros at min + 500 distinct positive values (total 50_000 rows, 501 distinct).
    let mut min_spike = vec![0.0_f32; 49_500];
    min_spike.extend((1..=500).map(|i| i as f32));
    // Mirror: 500 distinct negative values + 99% zeros at max.
    let mut max_spike: Vec<f32> = (-500..=-1).map(|i| i as f32).collect();
    max_spike.extend(std::iter::repeat_n(0.0_f32, 49_500));

    let cuts_min =
        crate::quantization::greedy_cuts_from_sorted_values_with_tail(&min_spike, 255, 0.2);
    let cuts_max =
        crate::quantization::greedy_cuts_from_sorted_values_with_tail(&max_spike, 255, 0.2);

    assert_eq!(cuts_min.len(), 254, "min spike collapsed bin budget");
    assert_eq!(cuts_max.len(), 254, "max spike collapsed bin budget");
    assert!(cuts_min.windows(2).all(|pair| pair[0] < pair[1]));
    assert!(cuts_max.windows(2).all(|pair| pair[0] < pair[1]));
    assert_eq!(cuts_min[0], 0.5_f32);
    assert_eq!(cuts_max[cuts_max.len() - 1], -0.5_f32);
}

#[test]
fn tail_bin_fraction_reclaims_surplus_on_two_sided_spike_and_skips_overlap() {
    // Single central zero spike with 200 distinct negatives and 200 distinct positives.
    let mut center_spike: Vec<f32> = (-200..=-1).map(|i| i as f32).collect();
    center_spike.extend(std::iter::repeat_n(0.0_f32, 49_600));
    center_spike.extend((1..=200).map(|i| i as f32));
    let cuts =
        crate::quantization::greedy_cuts_from_sorted_values_with_tail(&center_spike, 255, 0.2);
    assert_eq!(cuts.len(), 254);
    assert!(cuts.windows(2).all(|pair| pair[0] < pair[1]));

    // Overlapping tails: massive spike at index 150 causes lo_end >= hi_start.
    let distinct: Vec<f32> = (0..301).map(|i| i as f32).collect();
    let mut counts = vec![1.0_f64; 301];
    counts[150] = 10_000.0;
    let overlap_tail = crate::quantization::greedy_cuts_from_distinct_values_with_tail(
        &distinct, &counts, 255, 10_300, 0.2,
    );
    let overlap_base = crate::quantization::greedy_cuts_from_distinct_values_with_tail(
        &distinct, &counts, 255, 10_300, 0.0,
    );
    assert_eq!(overlap_tail, overlap_base);
}

#[test]
fn tail_bin_fraction_boundary_cases_and_nan_row_threshold() {
    // max_bins=17 (data_bin_count=16) with tail_bin_fraction=0.5 -> tail_bins=4.
    let values_100: Vec<f32> = (0..100).map(|i| (i as f32).powi(2) * 0.1 + 0.125).collect();
    let cuts_16_tail =
        crate::quantization::greedy_cuts_from_sorted_values_with_tail(&values_100, 16, 0.5);
    assert!(cuts_16_tail.len() <= 15);
    assert!(cuts_16_tail.windows(2).all(|pair| pair[0] < pair[1]));

    // Exact row_count=100 boundary activates tail mode (whereas 99 skips it).
    let values_100_base =
        crate::quantization::greedy_cuts_from_sorted_values_with_tail(&values_100, 16, 0.0);
    assert_ne!(
        cuts_16_tail, values_100_base,
        "row_count=100 and data_bin_count=16 should activate tail refinement"
    );

    // tail_bins=1 clamp with tiny positive tail_bin_fraction (1e-6).
    let values_1k: Vec<f32> = (0..1_000).map(|i| i as f32 + 0.25).collect();
    let cuts_tiny =
        crate::quantization::greedy_cuts_from_sorted_values_with_tail(&values_1k, 255, 1e-6);
    assert!(cuts_tiny.len() <= 254);
    assert!(cuts_tiny.windows(2).all(|pair| pair[0] < pair[1]));

    // 120 total rows with 21 NaNs leaves 99 non-NaN rows -> tail refinement skipped.
    let mut with_nans: Vec<f32> = (0..99).map(|i| i as f32 + 0.25).collect();
    with_nans.extend(std::iter::repeat_n(f32::NAN, 21));
    let (nan_tail, _) = crate::quantization::derive_dense_feature_quantile_cuts(
        &with_nans,
        with_nans.len(),
        1,
        17,
        None,
        None,
        0.5,
    );
    let (nan_base, _) = crate::quantization::derive_dense_feature_quantile_cuts(
        &with_nans,
        with_nans.len(),
        1,
        17,
        None,
        None,
        0.0,
    );
    assert_eq!(nan_tail, nan_base);
}
