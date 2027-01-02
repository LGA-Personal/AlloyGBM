use crate::factor_split::factor_split_penalty;
use crate::split_helpers::goes_left_for_split;
use crate::*;
use alloygbm_core::{
    DatasetMatrix, FactorExposureMatrix, FeatureHistogram, FeatureTile, HistogramBin,
    LeafModelKind, LinearFeatureScaler, MISSING_BIN_U8, MorphConfig, MorphPrecomputed, TrainParams,
    TrainingDataset, TreeGrowth, discover_exact_feature_bundles,
};
use alloygbm_engine::{
    BackendOps, FactorSplitContext, HistogramExecution, LinearContext, MorphContext,
    SquaredErrorObjective, Trainer, TrainingPolicyMode,
};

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

fn node_parallelism_fixture() -> (TrainingDataset, BinnedMatrix) {
    const ROW_COUNT: usize = 8_192;
    const FEATURE_COUNT: usize = 8;
    let mut values = Vec::with_capacity(ROW_COUNT * FEATURE_COUNT);
    let mut bins = Vec::with_capacity(ROW_COUNT * FEATURE_COUNT);
    let mut targets = Vec::with_capacity(ROW_COUNT);
    for row in 0..ROW_COUNT {
        let bin = (row % 256) as u8;
        for _ in 0..FEATURE_COUNT {
            values.push(bin as f32);
            bins.push(bin);
        }
        let centered = bin as f32 - 127.5;
        targets.push(centered.signum() * centered.abs().sqrt());
    }
    (
        TrainingDataset {
            matrix: DatasetMatrix::new(ROW_COUNT, FEATURE_COUNT, values)
                .expect("parallel fixture matrix is valid"),
            targets,
            sample_weights: None,
            time_index: None,
            group_id: None,
            factor_exposures: None,
        },
        BinnedMatrix::new(ROW_COUNT, FEATURE_COUNT, 255, bins)
            .expect("parallel fixture bins are valid"),
    )
}

fn train_node_parallelism_fixture(thread_count: usize) -> alloygbm_engine::TrainedModel {
    let (dataset, binned) = node_parallelism_fixture();
    let mut params = fixture_params();
    params.max_depth = 8;
    rayon::ThreadPoolBuilder::new()
        .num_threads(thread_count)
        .build()
        .expect("test pool should build")
        .install(|| {
            Trainer::new(params)
                .expect("parallel fixture params are valid")
                .fit_iterations(&dataset, &binned, &CpuBackend, &SquaredErrorObjective, 1)
                .expect("parallel fixture should train")
        })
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

fn fixture_rows(dataset: &TrainingDataset) -> Vec<Vec<f32>> {
    dataset
        .matrix
        .values
        .chunks(dataset.matrix.feature_count)
        .map(|row| row.to_vec())
        .collect()
}

fn mean_squared_error(predictions: &[f32], targets: &[f32]) -> f32 {
    let error_sum = predictions
        .iter()
        .zip(targets)
        .map(|(prediction, target)| {
            let error = prediction - target;
            error * error
        })
        .sum::<f32>();
    error_sum / predictions.len() as f32
}

fn fixture_params() -> TrainParams {
    TrainParams {
        seed: 7,
        deterministic: true,
        learning_rate: 0.3,
        max_depth: 6,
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

fn sample_gradients() -> Vec<GradientPair> {
    vec![
        GradientPair {
            grad: 2.0,
            hess: 1.0,
        },
        GradientPair {
            grad: 1.0,
            hess: 1.0,
        },
        GradientPair {
            grad: -1.0,
            hess: 1.0,
        },
        GradientPair {
            grad: -2.0,
            hess: 1.0,
        },
    ]
}

fn sample_node() -> NodeSlice {
    NodeSlice::new(0, vec![0, 1, 2, 3]).expect("node is valid")
}

fn split_candidate(
    feature_index: u32,
    threshold_bin: u16,
    default_left: bool,
    is_categorical: bool,
    categorical_bitset: Option<Vec<u8>>,
) -> SplitCandidate {
    SplitCandidate {
        node_id: 0,
        feature_index,
        threshold_bin,
        gain: 0.0,
        default_left,
        is_categorical,
        categorical_bitset,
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
    }
}

fn shortlist_standard_fixture(feature_count: usize) -> HistogramBundle {
    let features = (0..feature_count)
        .map(|feature_index| {
            let scale = (feature_index + 1) as f32;
            FeatureHistogram {
                feature_index: feature_index as u32,
                bins: vec![
                    HistogramBin {
                        grad_sum: 2.0 * scale,
                        hess_sum: 2.0,
                        grad_sq_sum: 0.0,
                        count: 2,
                    },
                    HistogramBin {
                        grad_sum: -2.0 * scale,
                        hess_sum: 2.0,
                        grad_sq_sum: 0.0,
                        count: 2,
                    },
                    HistogramBin {
                        grad_sum: 0.0,
                        hess_sum: 0.0,
                        grad_sq_sum: 0.0,
                        count: 0,
                    },
                ],
            }
        })
        .collect();
    HistogramBundle::from_feature_histograms(17, features, false)
        .expect("shortlist fixture is valid")
}

#[test]
fn shortlist_standard_respects_k_weighting_and_production_winner() {
    let backend = CpuBackend;
    let histograms = shortlist_standard_fixture(5);
    let options = SplitSelectionOptions {
        missing_bin_index: 2,
        ..SplitSelectionOptions::default()
    };
    let weights = [1.0, 100.0, 1.0, 1.0, 1.0];

    let shortlist = backend
        .shortlist_standard_splits(&histograms, options, &weights, &[], 2)
        .expect("shortlist succeeds");
    let production = backend
        .best_split_with_options(&histograms, options, &weights, &[])
        .expect("production selection succeeds");

    assert_eq!(shortlist.best_overall, production);
    assert_eq!(
        shortlist
            .numeric_candidates
            .iter()
            .map(|candidate| candidate.feature_index)
            .collect::<Vec<_>>(),
        vec![1, 4]
    );
}

#[test]
fn shortlist_standard_handles_zero_exhaustive_ties_and_parallel_features() {
    let backend = CpuBackend;
    for feature_count in [4, 32] {
        let histograms = shortlist_standard_fixture(feature_count);
        let options = SplitSelectionOptions {
            missing_bin_index: 2,
            ..SplitSelectionOptions::default()
        };
        let empty = backend
            .shortlist_standard_splits(&histograms, options, &[], &[], 0)
            .expect("zero shortlist succeeds");
        assert!(empty.numeric_candidates.is_empty());

        let exhaustive = backend
            .shortlist_standard_splits(&histograms, options, &[], &[], usize::MAX)
            .expect("exhaustive shortlist succeeds");
        assert_eq!(exhaustive.numeric_candidates.len(), feature_count);
        assert_eq!(
            exhaustive.numeric_candidates[0].feature_index,
            (feature_count - 1) as u32
        );
        assert_eq!(
            exhaustive.numeric_candidates.last().unwrap().feature_index,
            0
        );
        // A tiny positive weight shrinks every weighted gain below the tie
        // tolerance. (A zero weight would exclude the feature outright.)
        for _ in 0..8 {
            assert_eq!(
                backend
                    .shortlist_standard_splits(
                        &histograms,
                        options,
                        &vec![1e-30; feature_count],
                        &[],
                        feature_count,
                    )
                    .expect("tied shortlist succeeds")
                    .numeric_candidates
                    .iter()
                    .map(|candidate| candidate.feature_index)
                    .collect::<Vec<_>>(),
                (0..feature_count as u32).collect::<Vec<_>>()
            );
        }
    }
}

#[test]
fn shortlist_standard_keeps_categorical_overall_out_of_numeric_candidates() {
    let backend = CpuBackend;
    let mut features = shortlist_standard_fixture(2)
        .features()
        .map(|view| {
            let mut bins = view
                .grad_sums()
                .iter()
                .zip(view.hess_sums())
                .zip(view.counts())
                .map(|((&grad_sum, &hess_sum), &count)| HistogramBin {
                    grad_sum,
                    hess_sum,
                    grad_sq_sum: 0.0,
                    count,
                })
                .collect::<Vec<_>>();
            bins.push(HistogramBin {
                grad_sum: 0.0,
                hess_sum: 0.0,
                grad_sq_sum: 0.0,
                count: 0,
            });
            FeatureHistogram {
                feature_index: view.feature_index(),
                bins,
            }
        })
        .collect::<Vec<_>>();
    let mut categorical_bins = vec![
        HistogramBin {
            grad_sum: 0.0,
            hess_sum: 0.0,
            grad_sq_sum: 0.0,
            count: 0,
        };
        4
    ];
    categorical_bins[0] = HistogramBin {
        grad_sum: 50.0,
        hess_sum: 2.0,
        grad_sq_sum: 0.0,
        count: 2,
    };
    categorical_bins[1] = HistogramBin {
        grad_sum: -50.0,
        hess_sum: 2.0,
        grad_sq_sum: 0.0,
        count: 2,
    };
    features.push(FeatureHistogram {
        feature_index: 2,
        bins: categorical_bins,
    });
    let histograms = HistogramBundle::from_feature_histograms(17, features, false)
        .expect("mixed shortlist fixture is valid");
    let options = SplitSelectionOptions {
        missing_bin_index: 3,
        ..SplitSelectionOptions::default()
    };
    let categorical = [CategoricalFeatureInfo {
        feature_index: 2,
        num_categories: 2,
    }];

    let shortlist = backend
        .shortlist_standard_splits(&histograms, options, &[], &categorical, 8)
        .expect("mixed shortlist succeeds");

    assert!(shortlist.best_overall.as_ref().unwrap().is_categorical);
    assert_eq!(shortlist.numeric_candidates.len(), 2);
    assert!(
        shortlist
            .numeric_candidates
            .iter()
            .all(|candidate| !candidate.is_categorical)
    );
}

#[test]
fn shortlisted_linear_feature_matches_owned_histogram_and_leaf_oracle() {
    let backend = CpuBackend;
    let binned =
        BinnedMatrix::new(4, 1, 1, vec![0_u8, 0, 1, 1]).expect("shortlisted PL matrix is valid");
    let gradients = vec![
        GradientPair {
            grad: 2.0,
            hess: 1.0,
        },
        GradientPair {
            grad: 2.0,
            hess: 1.0,
        },
        GradientPair {
            grad: -2.0,
            hess: 1.0,
        },
        GradientPair {
            grad: -2.0,
            hess: 1.0,
        },
    ];
    let node = sample_node();
    let raw = vec![1.0; 4];
    let scaler = LinearFeatureScaler::identity(1);
    let regressors = vec![0];
    let context = LinearContext {
        regressor_features: regressors.clone(),
        l2_lambda: 1.0,
        max_abs_leaf_value: f32::INFINITY,
    };
    let options = SplitSelectionOptions {
        l2_lambda: 1.0,
        missing_bin_index: binned.missing_bin() as usize,
        ..SplitSelectionOptions::default()
    };
    let owned = backend
        .build_linear_histograms(
            &binned,
            &gradients,
            &node,
            &[FeatureTile::new(0, 1).expect("single feature tile")],
            &regressors,
            &scaler,
            &raw,
            4,
            1,
        )
        .expect("owned linear histogram builds");
    let oracle_split = backend
        .best_split_linear(&owned, options, &[], &[], &context)
        .expect("owned split search succeeds")
        .expect("owned split exists");
    let oracle_leaves = backend
        .compute_linear_leaf_pair(
            &owned,
            oracle_split.feature_index,
            oracle_split.threshold_bin as usize,
            oracle_split.default_left,
            options.missing_bin_index,
            0.1,
            context.l2_lambda,
            &scaler,
            f32::INFINITY,
        )
        .expect("owned leaves solve");
    // This histogram-only API has no raw rows for an exact output check. A
    // finite cap must therefore conservatively fall back; infinity remains
    // available for this histogram oracle path.
    assert!(
        backend
            .compute_linear_leaf_pair(
                &owned,
                oracle_split.feature_index,
                oracle_split.threshold_bin as usize,
                oracle_split.default_left,
                options.missing_bin_index,
                0.1,
                context.l2_lambda,
                &scaler,
                0.5,
            )
            .is_none(),
        "histogram-only PL solving must reject finite caps without row data"
    );

    let prepared = backend
        .evaluate_shortlisted_linear_feature(
            &binned, &gradients, &node, 0, &context, &scaler, &raw, 4, 1, options, 0.1, 0.0, None,
        )
        .expect("shortlisted evaluation succeeds")
        .expect("shortlisted split exists");

    assert_eq!(prepared.split.feature_index, oracle_split.feature_index);
    assert_eq!(prepared.split.threshold_bin, oracle_split.threshold_bin);
    assert_eq!(prepared.split.default_left, oracle_split.default_left);
    assert_eq!(prepared.split.threshold_bin, 0);
    assert!(prepared.split.default_left);
    // The constant regressor duplicates the intercept column. Per child the
    // ridge system is A = [[2 + 1 + c·H, 2], [2, 2 + 1]] with the slope prior
    // c·H = 1·2, b = [4, 4], so the coefficients are -A⁻¹b = [-4/11, -12/11]
    // (update -16/11 per row). The split's realized gain under the unprimed
    // ridge A₀ is Σ children (-bᵀα - ½ αᵀA₀α) = 2 x (64/11 - 336/121).
    let expected_gain = 2.0 * (64.0 / 11.0 - 336.0 / 121.0);
    assert!(
        (prepared.split.gain - expected_gain).abs() < 1e-4,
        "gain {}",
        prepared.split.gain
    );
    assert_eq!(prepared.left_leaf.regressor_features, regressors);
    assert_eq!((prepared.left_leaf, prepared.right_leaf), oracle_leaves);
}

#[test]
fn shortlisted_linear_feature_rejects_row_over_output_ceiling() {
    let backend = CpuBackend;
    let binned = BinnedMatrix::new(3, 1, 1, vec![0_u8, 0, 1]).expect("valid bins");
    let gradients = vec![
        GradientPair {
            grad: 1.0e-6,
            hess: 1.0e-6,
        },
        GradientPair {
            grad: -1.0e-6,
            hess: 1.0,
        },
        GradientPair {
            grad: 0.0,
            hess: 1.0,
        },
    ];
    let node = NodeSlice::new(0, vec![0, 1, 2]).expect("valid node");
    let raw = vec![10_000.0_f32, 0.0, 0.0];
    let options = SplitSelectionOptions {
        l2_lambda: 0.0,
        min_child_hessian: 0.0,
        min_rows_per_leaf: 1,
        missing_bin_index: binned.missing_bin() as usize,
        ..SplitSelectionOptions::default()
    };
    let context = LinearContext {
        regressor_features: vec![0],
        l2_lambda: 0.0,
        max_abs_leaf_value: 0.5,
    };

    let prepared = backend
        .evaluate_shortlisted_linear_feature(
            &binned,
            &gradients,
            &node,
            0,
            &context,
            &LinearFeatureScaler::identity(1),
            &raw,
            3,
            1,
            options,
            1.0,
            0.0,
            None,
        )
        .expect("shortlisted evaluation succeeds");

    assert!(
        prepared.is_none(),
        "shortlisted PL candidates must reject an actual row output above the cap"
    );
}

fn legacy_parallel_partition_with_stats(
    binned_matrix: &BinnedMatrix,
    gradients: &[GradientPair],
    node: &NodeSlice,
    split: &SplitCandidate,
) -> (PartitionResult, NodeStats, NodeStats) {
    type ChunkResult = (Vec<u32>, Vec<u32>, f32, f32, f32, f32, f32, f32);

    let chunk_size = crate::PARTITION_STATS_CHUNK_ROWS;
    let chunk_results: Vec<ChunkResult> = node
        .row_indices
        .par_chunks(chunk_size)
        .map(|chunk| {
            let mut left = Vec::new();
            let mut right = Vec::new();
            let mut left_grad = 0.0_f32;
            let mut left_hess = 0.0_f32;
            let mut left_grad_sq = 0.0_f32;
            let mut right_grad = 0.0_f32;
            let mut right_hess = 0.0_f32;
            let mut right_grad_sq = 0.0_f32;
            let feature_index = split.feature_index as usize;
            let use_col_major = binned_matrix.has_col_major();
            let column_base = feature_index * binned_matrix.row_count;
            let missing_bin = binned_matrix.missing_bin();

            for &row in chunk {
                let row_index = row as usize;
                let bin = if use_col_major {
                    binned_matrix.col_bin(column_base + row_index)
                } else {
                    binned_matrix.row_bin(row_index * binned_matrix.feature_count + feature_index)
                };
                let gradient = gradients[row_index];
                if goes_left_for_split(bin, missing_bin, split) {
                    left.push(row);
                    left_grad += gradient.grad;
                    left_hess += gradient.hess;
                    left_grad_sq += gradient.grad * gradient.grad;
                } else {
                    right.push(row);
                    right_grad += gradient.grad;
                    right_hess += gradient.hess;
                    right_grad_sq += gradient.grad * gradient.grad;
                }
            }

            (
                left,
                right,
                left_grad,
                left_hess,
                left_grad_sq,
                right_grad,
                right_hess,
                right_grad_sq,
            )
        })
        .collect();

    let mut left_row_indices = Vec::with_capacity(node.row_indices.len() / 2);
    let mut right_row_indices = Vec::with_capacity(node.row_indices.len() / 2);
    let mut left_grad = 0.0_f32;
    let mut left_hess = 0.0_f32;
    let mut left_grad_sq = 0.0_f32;
    let mut right_grad = 0.0_f32;
    let mut right_hess = 0.0_f32;
    let mut right_grad_sq = 0.0_f32;

    for (left, right, chunk_lg, chunk_lh, chunk_lq, chunk_rg, chunk_rh, chunk_rq) in chunk_results {
        left_row_indices.extend(left);
        right_row_indices.extend(right);
        left_grad += chunk_lg;
        left_hess += chunk_lh;
        left_grad_sq += chunk_lq;
        right_grad += chunk_rg;
        right_hess += chunk_rh;
        right_grad_sq += chunk_rq;
    }

    let left_count = left_row_indices.len() as u32;
    let right_count = right_row_indices.len() as u32;
    (
        PartitionResult {
            left_row_indices,
            right_row_indices,
        },
        NodeStats {
            grad_sum: left_grad,
            hess_sum: left_hess,
            grad_sq_sum: left_grad_sq,
            row_count: left_count,
        },
        NodeStats {
            grad_sum: right_grad,
            hess_sum: right_hess,
            grad_sq_sum: right_grad_sq,
            row_count: right_count,
        },
    )
}

fn with_histogram_feature<R>(
    feature: &FeatureHistogram,
    f: impl FnOnce(HistogramFeatureView<'_>) -> R,
) -> R {
    let bundle = HistogramBundle::from_feature_histograms(0, vec![feature.clone()], true)
        .expect("valid histogram fixture");
    f(bundle.feature(0).expect("fixture feature"))
}

#[test]
fn build_histograms_aggregates_bins() {
    let backend = CpuBackend;
    let histograms = backend
        .build_histograms(
            &sample_binned_matrix(),
            &sample_gradients(),
            &sample_node(),
            &[FeatureTile::new(0, 2).expect("feature tile is valid")],
        )
        .expect("histograms should build");

    assert_eq!(histograms.feature_count(), 2);
    assert!(!histograms.has_grad_sq_sums());
    let feature0 = histograms.feature(0).expect("first feature");
    assert_eq!(feature0.feature_index(), 0);
    // Four data bins plus the compact layout's (empty) missing slot.
    assert_eq!(feature0.len(), 5);
    assert_eq!(feature0.bin(4).expect("missing slot").count, 0);
    assert_eq!(feature0.bin(0).expect("bin").count, 1);
    assert_eq!(feature0.bin(1).expect("bin").count, 1);
    assert_eq!(feature0.bin(2).expect("bin").count, 1);
    assert_eq!(feature0.bin(3).expect("bin").count, 1);
    assert!((feature0.bin(0).expect("bin").grad_sum - 2.0).abs() < 1e-6);
    assert!((feature0.bin(3).expect("bin").grad_sum + 2.0).abs() < 1e-6);
}

#[test]
fn bundled_histogram_kernel_matches_unbundled_feature_histograms() {
    let matrix = BinnedMatrix::new(
        6,
        4,
        1,
        vec![
            1, 0, 0, 0, //
            0, 1, 0, 0, //
            0, 0, 1, 0, //
            0, 0, 0, 1, //
            1, 0, 0, 0, //
            0, 1, 0, 0,
        ],
    )
    .expect("fixture");
    let map = discover_exact_feature_bundles(&matrix, &[false; 4]).expect("bundle map");
    let bundled = matrix
        .clone()
        .with_exact_feature_bundles(map)
        .expect("bundled matrix");
    let gradients = vec![
        GradientPair::new(1.0, 1.0).expect("gradient"),
        GradientPair::new(-0.5, 1.5).expect("gradient"),
        GradientPair::new(2.0, 0.75).expect("gradient"),
        GradientPair::new(-1.0, 2.0).expect("gradient"),
        GradientPair::new(0.25, 1.25).expect("gradient"),
        GradientPair::new(-2.0, 0.5).expect("gradient"),
    ];
    let node = NodeSlice::new(7, (0..6).collect()).expect("node");
    let tile = FeatureTile::new(0, 4).expect("tile");

    let expected = CpuBackend::build_feature_histograms_for_tile(
        &matrix, &gradients, &node, &tile, 2, true, None,
    )
    .expect("unbundled histograms");
    let actual = CpuBackend::build_feature_histograms_for_bundled_tile(
        &bundled, &gradients, &node, &tile, 2, true,
    )
    .expect("bundled histograms");

    assert_eq!(actual, expected);
}

#[test]
fn bundled_histograms_preserve_logical_missing_bins_on_unbundled_features() {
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
        .clone()
        .with_exact_feature_bundles(map)
        .expect("bundled matrix");
    let gradients = vec![GradientPair::new(1.0, 1.0).expect("gradient"); 8];
    let node = NodeSlice::new(8, (0..8).collect()).expect("node");
    let tile = FeatureTile::new(0, 3).expect("tile");

    let expected = CpuBackend::build_feature_histograms_for_tile(
        &matrix, &gradients, &node, &tile, 256, false, None,
    )
    .expect("unbundled histograms");
    let actual = CpuBackend::build_feature_histograms_for_bundled_tile(
        &bundled, &gradients, &node, &tile, 256, false,
    )
    .expect("bundled histograms");

    // The unbundled matrix uses the compact layout and the bundled one the
    // uniform layout, so compare bin contents rather than storage.
    assert!(expected.is_compact());
    assert!(!actual.is_compact());
    assert_same_histogram_contents(&expected, &actual, usize::from(MISSING_BIN_U8));
}

/// Assert two bundles hold the same per-feature bins, whatever their layouts:
/// every data bin and the missing bin match, and bins one layout omits are
/// zero in the other.
fn assert_same_histogram_contents(
    left: &HistogramBundle,
    right: &HistogramBundle,
    uniform_missing_bin: usize,
) {
    assert_eq!(left.feature_indices(), right.feature_indices());
    assert_eq!(left.has_grad_sq_sums(), right.has_grad_sq_sums());
    for (left, right) in left.features().zip(right.features()) {
        let left_missing = left.missing_index(uniform_missing_bin);
        let right_missing = right.missing_index(uniform_missing_bin);
        let zero = HistogramBin {
            grad_sum: 0.0,
            hess_sum: 0.0,
            grad_sq_sum: 0.0,
            count: 0,
        };
        // A missing bin past the histogram's end reads as empty.
        assert_eq!(
            left.bin(left_missing).unwrap_or_else(|| zero.clone()),
            right.bin(right_missing).unwrap_or_else(|| zero.clone())
        );
        let data_bins = left_missing
            .min(left.len())
            .max(right_missing.min(right.len()));
        for bin in 0..data_bins {
            let read = |view: HistogramFeatureView<'_>, missing: usize| {
                if bin < missing.min(view.len()) {
                    view.bin(bin).expect("bounded bin")
                } else {
                    zero.clone()
                }
            };
            assert_eq!(
                read(left, left_missing),
                read(right, right_missing),
                "feature {} bin {bin}",
                left.feature_index()
            );
        }
    }
}

/// A uniform-layout copy of a bundle: every feature padded to `bin_count`
/// bins with its missing bin at `missing_bin`. A missing bin past
/// `bin_count` is not stored, so the compact missing slot must be empty.
fn uniform_copy(bundle: &HistogramBundle, bin_count: usize, missing_bin: usize) -> HistogramBundle {
    let mut uniform = HistogramBundle::new_zeroed_with_grad_sq(
        bundle.feature_indices(),
        bin_count,
        bundle.has_grad_sq_sums(),
    );
    uniform.node_id = bundle.node_id;
    for (index, view) in bundle.features().enumerate() {
        let missing = view.missing_index(missing_bin);
        for bin in 0..view.len() {
            let target = if bin == missing { missing_bin } else { bin };
            if target >= bin_count {
                assert_eq!(view.bin(bin).expect("bounded bin").count, 0);
                continue;
            }
            uniform
                .set_bin(index, target, view.bin(bin).expect("bounded bin"))
                .expect("uniform bin in range");
        }
    }
    uniform
}

#[test]
fn compact_layout_sizes_each_feature_to_its_bins() {
    // Feature 0 uses bins 0..=2 plus missing, feature 1 a single bin, and
    // feature 2 spans the full u8 range.
    let rows = 300;
    let mut bins = Vec::with_capacity(rows * 3);
    for row in 0..rows {
        bins.push(if row % 7 == 0 {
            MISSING_BIN_U8
        } else {
            (row % 3) as u8
        });
        bins.push(0);
        bins.push((row % 255) as u8);
    }
    let matrix = BinnedMatrix::new(rows, 3, u16::from(MISSING_BIN_U8), bins).expect("matrix");
    let layout = matrix.compact_histogram_layout().expect("compact layout");
    assert_eq!(layout.data_bins, vec![3, 1, 255]);
    assert_eq!(layout.edge_limit, usize::from(MISSING_BIN_U8));

    let gradients = (0..rows)
        .map(|row| GradientPair::new((row as f32 * 0.37).sin(), 1.0 + (row % 5) as f32 * 0.1))
        .collect::<Result<Vec<_>, _>>()
        .expect("gradients");
    let node = NodeSlice::new(0, (0..rows as u32).collect()).expect("node");
    let compact = CpuBackend
        .build_histograms(
            &matrix,
            &gradients,
            &node,
            &[FeatureTile::new(0, 3).expect("tile")],
        )
        .expect("histograms");
    assert!(compact.is_compact());
    let lengths: Vec<usize> = compact.features().map(|view| view.len()).collect();
    assert_eq!(lengths, vec![4, 2, 256]);
    assert_eq!(
        compact
            .feature(0)
            .expect("feature")
            .bin(3)
            .expect("missing")
            .count,
        43
    );
}

#[test]
fn compact_and_uniform_layouts_choose_identical_splits() {
    // `max_bin` 255 keeps the missing bin inside the uniform histogram;
    // `max_bin` 254 (what the Python bridge builds) puts it past the end,
    // which is only valid without missing rows.
    for (max_bin, with_missing) in [(MISSING_BIN_U8, true), (MISSING_BIN_U8 - 1, false)] {
        let bins = compact_case_bins(with_missing, MISSING_BIN_U8.into(), None);
        let matrix = BinnedMatrix::new(
            COMPACT_CASE_ROWS,
            4,
            u16::from(max_bin),
            bins.into_iter().map(|bin| bin as u8).collect(),
        )
        .expect("matrix");
        compact_and_uniform_layouts_choose_identical_splits_case(
            &matrix,
            usize::from(max_bin) + 1,
            usize::from(MISSING_BIN_U8),
        );
    }
}

#[test]
fn compact_and_uniform_u16_layouts_choose_identical_splits() {
    // A fifth, 1,000-bin feature needs u16 storage. As with u8 `max_bin` 255,
    // the missing bin is the uniform histogram's last slot.
    let max_bin = 1_000_u16;
    let missing_bin = max_bin;
    let bins = compact_case_bins(true, missing_bin, Some(1_000));
    let matrix = BinnedMatrix::new_u16(COMPACT_CASE_ROWS, 5, max_bin, missing_bin, bins)
        .expect("u16 matrix");
    compact_and_uniform_layouts_choose_identical_splits_case(
        &matrix,
        usize::from(max_bin) + 1,
        usize::from(missing_bin),
    );
}

const COMPACT_CASE_ROWS: usize = 400;

/// Row-major bins: binary with missing values, ternary, a 40-bin feature, a
/// single-valued feature and, optionally, a feature with `wide` bins.
fn compact_case_bins(with_missing: bool, missing_bin: u16, wide: Option<usize>) -> Vec<u16> {
    let mut bins = Vec::new();
    for row in 0..COMPACT_CASE_ROWS {
        bins.push(if with_missing && row % 11 == 0 {
            missing_bin
        } else {
            (row % 2) as u16
        });
        bins.push((row % 3) as u16);
        bins.push(((row * 7) % 40) as u16);
        bins.push(0);
        if let Some(wide) = wide {
            bins.push(((row * 13) % wide) as u16);
        }
    }
    bins
}

fn compact_and_uniform_layouts_choose_identical_splits_case(
    matrix: &BinnedMatrix,
    uniform_bins: usize,
    missing_bin: usize,
) {
    let rows = matrix.row_count;
    let feature_count = matrix.feature_count;
    let gradients = (0..rows)
        .map(|row| {
            let signal = if row % 2 == 0 { 1.0 } else { -0.5 } + ((row * 7) % 40) as f32 * 0.01;
            GradientPair::new(signal + (row as f32 * 0.13).cos() * 0.2, 1.0)
        })
        .collect::<Result<Vec<_>, _>>()
        .expect("gradients");
    let node = NodeSlice::new(0, (0..rows as u32).collect()).expect("node");
    let tiles = [FeatureTile::new(0, feature_count as u32).expect("tile")];
    for include_grad_sq in [false, true] {
        let compact = CpuBackend::build_histograms_internal(
            matrix,
            &gradients,
            &node,
            &tiles,
            false,
            false,
            include_grad_sq,
        )
        .expect("histograms");
        assert!(compact.is_compact());
        // Tiles built separately, serially or in parallel, append to the
        // same bundle as one tile.
        let split_tiles = [
            FeatureTile::new(0, 2).expect("tile"),
            FeatureTile::new(2, feature_count as u32).expect("tile"),
        ];
        for parallel in [false, true] {
            let appended = CpuBackend::build_histograms_internal(
                matrix,
                &gradients,
                &node,
                &split_tiles,
                parallel,
                parallel,
                include_grad_sq,
            )
            .expect("tiled histograms");
            assert_eq!(appended, compact);
        }
        let uniform = uniform_copy(&compact, uniform_bins, missing_bin);
        assert_same_histogram_contents(&compact, &uniform, missing_bin);
        let dro_configs: &[Option<alloygbm_core::DroConfig>] = if include_grad_sq {
            &[
                None,
                Some(alloygbm_core::DroConfig {
                    radius: 0.2,
                    ..alloygbm_core::DroConfig::default()
                }),
            ]
        } else {
            &[None]
        };
        for (min_rows_per_leaf, &dro_config) in [1, 20]
            .into_iter()
            .flat_map(|rows| dro_configs.iter().map(move |dro| (rows, dro)))
        {
            let options = SplitSelectionOptions {
                min_rows_per_leaf,
                missing_bin_index: missing_bin,
                dro_config,
                ..SplitSelectionOptions::default()
            };
            assert_eq!(
                CpuBackend
                    .best_split_with_options(&compact, options, &[], &[])
                    .expect("split"),
                CpuBackend
                    .best_split_with_options(&uniform, options, &[], &[])
                    .expect("split"),
            );
            let categorical = [CategoricalFeatureInfo {
                feature_index: 1,
                num_categories: 3,
            }];
            assert_eq!(
                CpuBackend
                    .best_split_with_options(&compact, options, &[], &categorical)
                    .expect("split"),
                CpuBackend
                    .best_split_with_options(&uniform, options, &[], &categorical)
                    .expect("split"),
            );
            if dro_config.is_none() {
                let cfg = MorphConfig {
                    morph_warmup_iters: 0,
                    ..MorphConfig::default()
                };
                let morph = MorphContext {
                    iteration: 10,
                    total_iterations: 100,
                    grad_mean: 0.0,
                    grad_std: 1.0,
                    config: cfg,
                    precomputed: MorphPrecomputed::for_iteration(10, 100, &cfg),
                };
                for categorical in [&[][..], &categorical[..]] {
                    assert_eq!(
                        CpuBackend
                            .best_split_morph(&compact, options, &[], categorical, &morph)
                            .expect("morph split"),
                        CpuBackend
                            .best_split_morph(&uniform, options, &[], categorical, &morph)
                            .expect("morph split"),
                    );
                }
            }
        }
    }
}

#[test]
fn squared_gradient_column_is_allocated_only_when_requested() {
    let backend = CpuBackend;
    let matrix = sample_binned_matrix();
    let gradients = sample_gradients();
    let node = sample_node();
    let tiles = [FeatureTile::new(0, 2).expect("feature tile is valid")];

    let standard = backend
        .build_histograms(&matrix, &gradients, &node, &tiles)
        .expect("standard histograms should build");
    let dro = backend
        .build_histograms_with_grad_sq(&matrix, &gradients, &node, &tiles, true)
        .expect("DRO histograms should build");

    assert!(!standard.has_grad_sq_sums());
    assert!(dro.has_grad_sq_sums());
    assert_eq!(standard.feature(0).expect("feature").grad_sq_sums(), None);
    assert_eq!(
        dro.feature(0).expect("feature").grad_sq_sums(),
        Some(&[4.0, 1.0, 1.0, 4.0, 0.0][..])
    );
}

#[test]
fn build_histograms_is_tile_partition_invariant() {
    let backend = CpuBackend;
    let matrix = sample_binned_matrix();
    let gradients = sample_gradients();
    let node = sample_node();

    let single_tile = backend
        .build_histograms(
            &matrix,
            &gradients,
            &node,
            &[FeatureTile::new(0, 2).expect("feature tile is valid")],
        )
        .expect("single-tile histograms should build");
    let split_tiles = backend
        .build_histograms(
            &matrix,
            &gradients,
            &node,
            &[
                FeatureTile::new(0, 1).expect("feature tile is valid"),
                FeatureTile::new(1, 2).expect("feature tile is valid"),
            ],
        )
        .expect("split-tile histograms should build");

    assert_eq!(single_tile, split_tiles);
    assert_eq!(
        backend
            .best_split(&single_tile)
            .expect("single-tile split should succeed"),
        backend
            .best_split(&split_tiles)
            .expect("split-tile split should succeed")
    );
}

#[test]
fn histogram_tile_strategies_are_equivalent() {
    let matrix = sample_binned_matrix();
    let gradients = sample_gradients();
    let node = sample_node();
    let bin_count = matrix.max_bin as usize + 1;

    let mut per_feature_arena = HistogramArena::new(2, bin_count, true);
    CpuBackend::build_tile_histograms_per_feature::<true>(
        &matrix,
        &gradients,
        &node,
        0,
        2,
        None,
        &mut per_feature_arena,
    );
    let per_feature = per_feature_arena
        .to_bundle(0, 0)
        .expect("per-feature histogram bundle");

    let mut arena = HistogramArena::new(2, bin_count, true);
    CpuBackend::build_tile_histograms_row_first(&matrix, &gradients, &node, 0, 2, &mut arena);
    let row_first = arena.to_bundle(0, 0).expect("row-first histogram bundle");

    assert_eq!(per_feature, row_first);
}

#[test]
fn histogram_kernel_path_prefers_tiny_node_scalar_for_small_nodes() {
    let path = CpuBackend::select_histogram_kernel_path(8, SMALL_TILE_WORKLOAD_THRESHOLD, 16);
    assert_eq!(path, HistogramKernelPath::TinyNodeScalar);
}

#[test]
fn histogram_kernel_path_prefers_unrolled_for_large_tiles() {
    let path = CpuBackend::select_histogram_kernel_path(256, SMALL_TILE_WORKLOAD_THRESHOLD + 1, 64);
    assert_eq!(path, HistogramKernelPath::ArenaRowFirstUnrolled);
}

#[test]
fn histogram_kernel_path_prefers_bin_heavy_fallback_for_wide_bins() {
    let path = CpuBackend::select_histogram_kernel_path(
        512,
        SMALL_TILE_WORKLOAD_THRESHOLD + 1,
        BIN_HEAVY_THRESHOLD,
    );
    assert_eq!(path, HistogramKernelPath::BinHeavyPerFeatureScalar);
}

#[test]
fn tile_parallelization_policy_requires_sufficient_workload() {
    assert!(!CpuBackend::should_parallelize_tiles(1, 4096, 128));
    assert!(!CpuBackend::should_parallelize_tiles(4, 128, 8));

    let expected = rayon::current_num_threads() > 1;
    assert_eq!(CpuBackend::should_parallelize_tiles(4, 4096, 128), expected);
}

#[test]
fn build_histograms_parallel_tiles_match_sequential() {
    let backend = CpuBackend;
    let matrix = quality_fixture_binned_matrix();
    let gradients = (0..matrix.row_count)
        .map(|row_index| {
            let grad = (row_index as f32 % 23.0) - 11.0;
            let hess = 1.0 + (row_index as f32 % 5.0) * 0.1;
            GradientPair::new(grad, hess).expect("gradient pair should be valid")
        })
        .collect::<Vec<_>>();
    let node =
        NodeSlice::new(0, (0..matrix.row_count as u32).collect()).expect("node should be valid");
    let feature_tiles = vec![
        FeatureTile::new(0, 1).expect("feature tile should be valid"),
        FeatureTile::new(1, 2).expect("feature tile should be valid"),
    ];

    let sequential = CpuBackend::build_histograms_internal(
        &matrix,
        &gradients,
        &node,
        &feature_tiles,
        false,
        false,
        false,
    )
    .expect("sequential histograms should build");
    let parallel = CpuBackend::build_histograms_internal(
        &matrix,
        &gradients,
        &node,
        &feature_tiles,
        true,
        true,
        false,
    )
    .expect("parallel histograms should build");

    assert_eq!(sequential, parallel);
    assert_eq!(
        backend
            .best_split(&sequential)
            .expect("sequential split should succeed"),
        backend
            .best_split(&parallel)
            .expect("parallel split should succeed")
    );
}

#[test]
fn explicit_histogram_execution_policies_are_equivalent() {
    let backend = CpuBackend;
    let matrix = quality_fixture_binned_matrix();
    let gradients = (0..matrix.row_count)
        .map(|row_index| {
            GradientPair::new((row_index as f32 - 3.5) * 0.5, 1.0 + row_index as f32 * 0.1)
                .expect("gradient pair is finite")
        })
        .collect::<Vec<_>>();
    let node =
        NodeSlice::new(0, (0..matrix.row_count as u32).collect()).expect("node indices are valid");
    let tiles = [FeatureTile::new(0, matrix.feature_count as u32).expect("valid feature tile")];

    let sequential = backend
        .build_histograms_with_execution(
            &matrix,
            &gradients,
            &node,
            &tiles,
            false,
            HistogramExecution::Sequential,
        )
        .expect("sequential histograms should build");
    let parallel = backend
        .build_histograms_with_execution(
            &matrix,
            &gradients,
            &node,
            &tiles,
            false,
            HistogramExecution::Parallel,
        )
        .expect("parallel histograms should build");

    assert_eq!(sequential, parallel);
}

#[test]
fn unrolled_row_first_histograms_match_per_feature() {
    let matrix = quality_fixture_binned_matrix();
    let gradients = (0..matrix.row_count)
        .map(|row_index| {
            GradientPair::new((row_index as f32 - 3.5) * 0.5, 1.0 + row_index as f32 * 0.1)
                .expect("gradient pair is finite")
        })
        .collect::<Vec<_>>();
    let node =
        NodeSlice::new(0, (0..matrix.row_count as u32).collect()).expect("node indices are valid");
    let bin_count = matrix.max_bin as usize + 1;

    let mut per_feature_arena = HistogramArena::new(matrix.feature_count, bin_count, true);
    CpuBackend::build_tile_histograms_per_feature::<true>(
        &matrix,
        &gradients,
        &node,
        0,
        matrix.feature_count,
        None,
        &mut per_feature_arena,
    );
    let per_feature = per_feature_arena
        .to_bundle(0, 0)
        .expect("per-feature histogram bundle");

    let mut unrolled_arena = HistogramArena::new(matrix.feature_count, bin_count, true);
    CpuBackend::build_tile_histograms_row_first_unrolled::<true>(
        &matrix,
        &gradients,
        &node,
        0,
        matrix.feature_count,
        &mut unrolled_arena,
    );
    let unrolled = unrolled_arena
        .to_bundle(0, 0)
        .expect("unrolled histogram bundle");

    assert_eq!(per_feature, unrolled);
}

#[test]
fn best_split_returns_high_gain_candidate() {
    let backend = CpuBackend;
    let histograms = backend
        .build_histograms(
            &sample_binned_matrix(),
            &sample_gradients(),
            &sample_node(),
            &[FeatureTile::new(0, 2).expect("feature tile is valid")],
        )
        .expect("histograms should build");
    let split = backend
        .best_split(&histograms)
        .expect("split search should succeed")
        .expect("split should exist");

    assert_eq!(split.feature_index, 0);
    assert_eq!(split.threshold_bin, 1);
    assert!(split.gain > 0.0);
    assert_eq!(split.left_stats.row_count, 2);
    assert_eq!(split.right_stats.row_count, 2);
}

#[test]
fn split_gain_comparison_treats_f32_noise_as_a_tie() {
    assert!(!gain_materially_exceeds(1.0 + 5e-7, 1.0));
    assert!(gain_materially_exceeds(1.0 + 2e-6, 1.0));
}

#[test]
fn best_split_with_l2_regularization_reduces_gain_magnitude() {
    let backend = CpuBackend;
    let histograms = backend
        .build_histograms(
            &sample_binned_matrix(),
            &sample_gradients(),
            &sample_node(),
            &[FeatureTile::new(0, 2).expect("feature tile is valid")],
        )
        .expect("histograms should build");

    let unregularized = backend
        .best_split(&histograms)
        .expect("unregularized split search should succeed")
        .expect("unregularized split should exist");
    let regularized = backend
        .best_split_with_options(
            &histograms,
            SplitSelectionOptions {
                l2_lambda: 1.0,
                l1_alpha: 0.0,
                min_child_hessian: 0.0,
                min_rows_per_leaf: 1,
                min_leaf_magnitude: 0.0,
                dro_config: None,
                missing_bin_index: 255,
                ..SplitSelectionOptions::default()
            },
            &[],
            &[],
        )
        .expect("regularized split search should succeed")
        .expect("regularized split should exist");

    assert_eq!(unregularized.feature_index, regularized.feature_index);
    assert_eq!(unregularized.threshold_bin, regularized.threshold_bin);
    assert!(regularized.gain < unregularized.gain);
}

#[test]
fn best_split_with_l1_regularization_reduces_gain_magnitude() {
    let backend = CpuBackend;
    let histograms = backend
        .build_histograms(
            &sample_binned_matrix(),
            &sample_gradients(),
            &sample_node(),
            &[FeatureTile::new(0, 2).expect("feature tile is valid")],
        )
        .expect("histograms should build");

    let unregularized = backend
        .best_split(&histograms)
        .expect("unregularized split search should succeed")
        .expect("unregularized split should exist");
    let regularized = backend
        .best_split_with_options(
            &histograms,
            SplitSelectionOptions {
                l2_lambda: 0.0,
                l1_alpha: 0.5,
                min_child_hessian: 0.0,
                min_rows_per_leaf: 1,
                min_leaf_magnitude: 0.0,
                dro_config: None,
                missing_bin_index: 255,
                ..SplitSelectionOptions::default()
            },
            &[],
            &[],
        )
        .expect("regularized split search should succeed")
        .expect("regularized split should exist");

    assert_eq!(unregularized.feature_index, regularized.feature_index);
    assert_eq!(unregularized.threshold_bin, regularized.threshold_bin);
    assert!(regularized.gain < unregularized.gain);
}

#[test]
fn factor_split_penalty_reduces_factor_loaded_gain() {
    let backend = CpuBackend;
    let matrix = sample_binned_matrix();
    let node = sample_node();
    let histograms = backend
        .build_histograms(
            &matrix,
            &sample_gradients(),
            &node,
            &[FeatureTile::new(0, 2).expect("feature tile is valid")],
        )
        .expect("histograms should build");
    let exposures = FactorExposureMatrix::new(4, 1, vec![1.0, 1.0, -1.0, -1.0])
        .expect("factor exposures are valid");
    let no_penalty = backend
        .best_split_with_options(&histograms, SplitSelectionOptions::default(), &[], &[])
        .expect("split search should succeed")
        .expect("split should exist");
    let factor_context = FactorSplitContext {
        binned_matrix: &matrix,
        exposures: &exposures,
        row_indices: &node.row_indices,
        factor_penalty: 0.1,
        benchmark: None,
        validated: false,
    };
    let penalized = backend
        .best_split_with_factor_context(
            &histograms,
            SplitSelectionOptions::default(),
            &[],
            &[],
            Some(&factor_context),
        )
        .expect("split search should succeed")
        .expect("split should exist");
    assert!(penalized.gain <= no_penalty.gain);
}

#[test]
fn morph_neutralization_split_penalty_reduces_factor_loaded_gain() {
    use alloygbm_core::{MorphConfig, MorphPrecomputed};
    use alloygbm_engine::MorphContext;

    let backend = CpuBackend;
    let matrix = sample_binned_matrix();
    let node = sample_node();
    let histograms = backend
        .build_histograms(
            &matrix,
            &sample_gradients(),
            &node,
            &[FeatureTile::new(0, 2).expect("feature tile is valid")],
        )
        .expect("histograms should build");
    let exposures = FactorExposureMatrix::new(4, 1, vec![1.0, 1.0, -1.0, -1.0])
        .expect("factor exposures are valid");
    let cfg = MorphConfig {
        morph_warmup_iters: 0,
        balance_penalty: false,
        ..MorphConfig::default()
    };
    let morph = MorphContext {
        iteration: 10,
        total_iterations: 100,
        grad_mean: 0.0,
        grad_std: 1.0,
        config: cfg,
        precomputed: MorphPrecomputed::for_iteration(10, 100, &cfg),
    };
    let no_penalty = backend
        .best_split_morph(
            &histograms,
            SplitSelectionOptions::default(),
            &[],
            &[],
            &morph,
        )
        .expect("morph split search should succeed")
        .expect("split should exist");
    let factor_context = FactorSplitContext {
        binned_matrix: &matrix,
        exposures: &exposures,
        row_indices: &node.row_indices,
        factor_penalty: 0.1,
        benchmark: None,
        validated: false,
    };
    let penalized = backend
        .best_split_morph_with_factor_context(
            &histograms,
            SplitSelectionOptions::default(),
            &[],
            &[],
            &morph,
            Some(&factor_context),
        )
        .expect("morph split search should succeed")
        .expect("split should exist");

    assert_eq!(penalized.feature_index, no_penalty.feature_index);
    assert_eq!(penalized.threshold_bin, no_penalty.threshold_bin);
    let expected_penalty =
        factor_split_penalty(&[2.0], &[-2.0], -1.5, 1.5, 0.1, node.row_indices.len());
    let observed_penalty = no_penalty.gain - penalized.gain;
    assert!(
        (observed_penalty - expected_penalty).abs() < 1e-6,
        "expected Morph factor penalty {expected_penalty}, observed {observed_penalty}"
    );
    assert!(
        observed_penalty > 0.5,
        "factor context should strictly reduce Morph gain, observed {observed_penalty}"
    );
}

#[test]
fn factor_split_penalty_formula_matches_expected() {
    let left_factor_sums = [3.0_f32, -1.0];
    let right_factor_sums = [-2.0_f32, 4.0];
    let penalty = factor_split_penalty(&left_factor_sums, &right_factor_sums, 0.5, -0.25, 2.0, 5);

    let load0 = 3.0 * 0.5 + -2.0 * -0.25;
    let load1 = -0.5 + 4.0 * -0.25;
    let expected = 2.0 * (load0 * load0 + load1 * load1) / 5.0;
    assert!((penalty - expected).abs() < 1e-6);
}

#[test]
fn factor_split_penalty_rejects_malformed_factor_context() {
    let backend = CpuBackend;
    let matrix = sample_binned_matrix();
    let node = sample_node();
    let histograms = backend
        .build_histograms(
            &matrix,
            &sample_gradients(),
            &node,
            &[FeatureTile::new(0, 2).expect("feature tile is valid")],
        )
        .expect("histograms should build");
    let cases = [
        (
            FactorExposureMatrix {
                row_count: 4,
                factor_count: 0,
                values: Vec::new(),
            },
            "factor_exposures factor_count must be greater than 0",
        ),
        (
            FactorExposureMatrix {
                row_count: 4,
                factor_count: 1,
                values: vec![1.0, 1.0, -1.0],
            },
            "factor_exposures values length 3 does not match row_count * factor_count 4",
        ),
        (
            FactorExposureMatrix {
                row_count: 4,
                factor_count: 1,
                values: vec![1.0, f32::NAN, -1.0, -1.0],
            },
            "factor_exposures must contain only finite values",
        ),
    ];

    for (malformed, expected_message) in cases {
        let factor_context = FactorSplitContext {
            binned_matrix: &matrix,
            exposures: &malformed,
            row_indices: &node.row_indices,
            factor_penalty: 0.1,
            benchmark: None,
            validated: false,
        };

        let err = backend
            .best_split_with_factor_context(
                &histograms,
                SplitSelectionOptions::default(),
                &[],
                &[],
                Some(&factor_context),
            )
            .expect_err("malformed factor context should be rejected");
        assert!(matches!(err, EngineError::ContractViolation(_)));
        assert!(
            err.to_string().contains(expected_message),
            "unexpected error: {err}"
        );
    }
}

#[test]
fn best_split_with_min_child_hessian_can_prune_all_splits() {
    let backend = CpuBackend;
    let histograms = backend
        .build_histograms(
            &sample_binned_matrix(),
            &sample_gradients(),
            &sample_node(),
            &[FeatureTile::new(0, 2).expect("feature tile is valid")],
        )
        .expect("histograms should build");

    let split = backend
        .best_split_with_options(
            &histograms,
            SplitSelectionOptions {
                l2_lambda: 0.0,
                l1_alpha: 0.0,
                min_child_hessian: 10.0,
                min_rows_per_leaf: 1,
                min_leaf_magnitude: 0.0,
                dro_config: None,
                missing_bin_index: 255,
                ..SplitSelectionOptions::default()
            },
            &[],
            &[],
        )
        .expect("split search should succeed");

    assert!(split.is_none());
}

#[test]
fn best_split_with_min_leaf_magnitude_skips_weak_leaf_updates() {
    let backend = CpuBackend;
    let histograms = HistogramBundle::from_feature_histograms(
        0,
        vec![
            FeatureHistogram {
                feature_index: 0,
                bins: vec![
                    HistogramBin {
                        grad_sum: 1.0,
                        hess_sum: 20.0,
                        grad_sq_sum: 0.0,
                        count: 5,
                    },
                    HistogramBin {
                        grad_sum: -1.0,
                        hess_sum: 20.0,
                        grad_sq_sum: 0.0,
                        count: 5,
                    },
                    HistogramBin {
                        grad_sum: 0.0,
                        hess_sum: 0.0,
                        grad_sq_sum: 0.0,
                        count: 0,
                    },
                ],
            },
            FeatureHistogram {
                feature_index: 1,
                bins: vec![
                    HistogramBin {
                        grad_sum: 0.5,
                        hess_sum: 5.0,
                        grad_sq_sum: 0.0,
                        count: 5,
                    },
                    HistogramBin {
                        grad_sum: -0.5,
                        hess_sum: 5.0,
                        grad_sq_sum: 0.0,
                        count: 5,
                    },
                    HistogramBin {
                        grad_sum: 0.0,
                        hess_sum: 0.0,
                        grad_sq_sum: 0.0,
                        count: 0,
                    },
                ],
            },
        ],
        true,
    )
    .expect("valid histogram bundle");

    let unfiltered = backend
        .best_split(&histograms)
        .expect("default split search should succeed")
        .expect("default split should exist");
    let filtered = backend
        .best_split_with_options(
            &histograms,
            SplitSelectionOptions {
                l2_lambda: 0.0,
                l1_alpha: 0.0,
                min_child_hessian: 0.0,
                min_rows_per_leaf: 1,
                min_leaf_magnitude: 0.06,
                dro_config: None,
                missing_bin_index: 255,
                ..SplitSelectionOptions::default()
            },
            &[],
            &[],
        )
        .expect("magnitude-filtered split search should succeed")
        .expect("magnitude-filtered split should exist");

    assert_eq!(unfiltered.feature_index, 0);
    assert_eq!(filtered.feature_index, 1);
    assert!(filtered.gain > 0.0);
}

#[test]
fn apply_split_partitions_rows() {
    let backend = CpuBackend;
    let split = SplitCandidate {
        node_id: 0,
        feature_index: 0,
        threshold_bin: 1,
        gain: 1.0,
        default_left: false,
        is_categorical: false,
        categorical_bitset: None,
        left_stats: NodeStats {
            grad_sum: 3.0,
            hess_sum: 2.0,
            grad_sq_sum: 0.0,
            row_count: 2,
        },
        right_stats: NodeStats {
            grad_sum: -3.0,
            hess_sum: 2.0,
            grad_sq_sum: 0.0,
            row_count: 2,
        },
    };
    let partition = backend
        .apply_split(&sample_binned_matrix(), &sample_node(), &split)
        .expect("partition should succeed");

    assert_eq!(partition.left_row_indices, vec![0, 1]);
    assert_eq!(partition.right_row_indices, vec![2, 3]);
}

#[test]
fn apply_split_with_stats_matches_partition_and_reduction_reference() {
    let backend = CpuBackend;
    let matrix = sample_binned_matrix();
    let node = sample_node();
    let gradients = sample_gradients();
    let split = SplitCandidate {
        node_id: 0,
        feature_index: 0,
        threshold_bin: 1,
        gain: 1.0,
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
    };

    let (partition, left_stats, right_stats) = backend
        .apply_split_with_stats(&matrix, &gradients, &node, &split)
        .expect("fused split should succeed");
    let reference_partition = backend
        .apply_split(&matrix, &node, &split)
        .expect("reference split should succeed");
    let reference_left = backend
        .reduce_sums(&gradients, &reference_partition.left_row_indices)
        .expect("reference left reduction should succeed");
    let reference_right = backend
        .reduce_sums(&gradients, &reference_partition.right_row_indices)
        .expect("reference right reduction should succeed");

    assert_eq!(partition, reference_partition);
    assert_eq!(left_stats, reference_left);
    assert_eq!(right_stats, reference_right);
}

#[test]
fn owned_partition_reuses_parent_storage_for_numeric_thresholds() {
    let backend = CpuBackend;
    let matrix = BinnedMatrix::new(5, 1, 4, vec![0, 1, 2, 3, 4]).expect("valid matrix");
    let gradients = vec![GradientPair::new(1.0, 1.0).expect("gradient"); 5];
    let mut rows = Vec::with_capacity(8);
    rows.extend(0..5);
    let node = NodeSlice::new(0, rows).expect("node");
    let split = split_candidate(0, 2, false, false, None);

    let expected = backend
        .apply_split_with_stats(&matrix, &gradients, &node, &split)
        .expect("borrowed partition");
    let parent_ptr = node.row_indices.as_ptr();
    let actual = backend
        .apply_split_owned_with_stats(&matrix, &gradients, node, &split)
        .expect("owned partition");

    assert_eq!(actual, expected);
    assert_eq!(actual.0.right_row_indices.as_ptr(), parent_ptr);
}

#[test]
fn owned_partition_compaction_is_stable_and_preserves_parent_allocation() {
    let mut rows = Vec::with_capacity(12);
    rows.extend(0..8);
    let parent_ptr = rows.as_ptr();
    let parent_capacity = rows.capacity();

    let (left, right) = CpuBackend::stable_partition_owned_rows(rows, 4, |row| row % 2 == 1);

    assert_eq!(left, vec![1, 3, 5, 7]);
    assert_eq!(right, vec![0, 2, 4, 6]);
    assert_eq!(right.as_ptr(), parent_ptr);
    assert_eq!(right.capacity(), parent_capacity);

    let (left, right) = CpuBackend::stable_partition_owned_rows(vec![2, 1, 0], 3, |_| true);
    assert_eq!(left, vec![2, 1, 0]);
    assert!(right.is_empty());

    let (left, right) = CpuBackend::stable_partition_owned_rows(vec![2, 1, 0], 0, |_| false);
    assert!(left.is_empty());
    assert_eq!(right, vec![2, 1, 0]);
}

#[test]
fn owned_partition_reuses_parent_storage_for_missing_values_in_both_directions() {
    let backend = CpuBackend;
    let missing = u16::from(MISSING_BIN_U8);
    let matrix =
        BinnedMatrix::new(4, 1, missing, vec![0, MISSING_BIN_U8, 2, 3]).expect("valid matrix");
    let gradients = vec![GradientPair::new(1.0, 1.0).expect("gradient"); 4];

    for default_left in [false, true] {
        let mut rows = Vec::with_capacity(8);
        rows.extend(0..4);
        let node = NodeSlice::new(0, rows).expect("node");
        let split = split_candidate(0, 1, default_left, false, None);

        let expected = backend
            .apply_split_with_stats(&matrix, &gradients, &node, &split)
            .expect("borrowed partition");
        let parent_ptr = node.row_indices.as_ptr();
        let actual = backend
            .apply_split_owned_with_stats(&matrix, &gradients, node, &split)
            .expect("owned partition");

        assert_eq!(actual, expected);
        assert_eq!(actual.0.right_row_indices.as_ptr(), parent_ptr);
    }
}

#[test]
fn owned_partition_reuses_parent_storage_for_categorical_bitsets() {
    let backend = CpuBackend;
    let matrix = BinnedMatrix::new(6, 1, 2, vec![0, 1, 2, 0, 1, 2]).expect("valid matrix");
    let gradients = vec![GradientPair::new(1.0, 1.0).expect("gradient"); 6];
    let mut rows = Vec::with_capacity(8);
    rows.extend(0..6);
    let node = NodeSlice::new(0, rows).expect("node");
    let split = split_candidate(0, 0, true, true, Some(vec![0b0000_0011]));

    let expected = backend
        .apply_split_with_stats(&matrix, &gradients, &node, &split)
        .expect("borrowed partition");
    let parent_ptr = node.row_indices.as_ptr();
    let actual = backend
        .apply_split_owned_with_stats(&matrix, &gradients, node, &split)
        .expect("owned partition");

    assert_eq!(actual, expected);
    assert_eq!(actual.0.right_row_indices.as_ptr(), parent_ptr);
}

#[test]
fn owned_partition_matches_parallel_chunk_statistic_order() {
    const ROWS: usize = 50_000;

    let backend = CpuBackend;
    let bins = (0..ROWS).map(|row| (row % 2) as u8).collect();
    let matrix = BinnedMatrix::new(ROWS, 1, 1, bins).expect("valid matrix");
    let gradients = (0..ROWS)
        .map(|row| {
            let magnitude = if row % 2 == 0 { 1.0e20 } else { 1.0 };
            let sign = match (row / 2) % 3 {
                1 => -1.0,
                _ => 1.0,
            };
            GradientPair::new(sign * magnitude, 1.0 + (row % 2) as f32).expect("gradient")
        })
        .collect::<Vec<_>>();
    let node = NodeSlice::new(0, (0..ROWS as u32).collect()).expect("node");
    let split = split_candidate(0, 0, false, false, None);

    // The gradients above span 1e20 and 1.0 with alternating signs, so any
    // change in reduction order shows up immediately in the summed node
    // statistics. Partitioning must therefore produce bit-identical stats at
    // every thread count -- AlloyGBM's byte-identical-across-`n_jobs`
    // guarantee at its most sensitive point.
    let mut results = Vec::new();
    for threads in [1, 2, 4, 8] {
        let node = node.clone();
        let stats = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("test pool")
            .install(|| {
                backend
                    .apply_split_owned_with_stats(&matrix, &gradients, node, &split)
                    .expect("owned partition")
            });
        results.push((threads, stats));
    }
    let (_, reference) = &results[0];
    for (threads, actual) in &results[1..] {
        assert_eq!(
            actual, reference,
            "partition statistics changed at {threads} threads"
        );
    }

    // And it must still match a straightforward fixed-chunk reduction.
    let expected = legacy_parallel_partition_with_stats(&matrix, &gradients, &node, &split);
    assert_eq!(&results[0].1, &expected);
}

#[test]
fn parallel_partition_keeps_row_order_and_statistics_on_irregular_nodes() {
    // An odd row count (a partial last chunk), a node that skips rows, a
    // missing bin and an irregular left/right pattern: the chunked parallel
    // partition must still list exactly the rows a serial stable partition
    // would, with statistics folded in the fixed chunk order.
    const ROWS: usize = 3 * 41_153;

    let backend = CpuBackend;
    let bins = (0..ROWS)
        .map(|row| match (row * 7919) % 13 {
            0 => alloygbm_core::MISSING_BIN_U8,
            value => value as u8,
        })
        .collect();
    let matrix = BinnedMatrix::new(ROWS, 1, 12, bins).expect("valid matrix");
    let gradients = (0..ROWS)
        .map(|row| {
            let grad = ((row * 31) % 97) as f32 - 48.5;
            GradientPair::new(
                grad * 1.0e3_f32.powi((row % 3) as i32),
                0.5 + (row % 5) as f32,
            )
            .expect("gradient")
        })
        .collect::<Vec<_>>();
    let rows: Vec<u32> = (0..ROWS as u32).filter(|row| row % 4 != 1).collect();
    let node = NodeSlice::new(0, rows).expect("node");

    for default_left in [false, true] {
        let split = split_candidate(0, 6, default_left, false, None);
        let expected = legacy_parallel_partition_with_stats(&matrix, &gradients, &node, &split);
        assert!(!expected.0.left_row_indices.is_empty());
        assert!(!expected.0.right_row_indices.is_empty());
        for threads in [1, 3] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("test pool");
            let (borrowed, owned) = pool.install(|| {
                (
                    backend
                        .apply_split_with_stats(&matrix, &gradients, &node, &split)
                        .expect("borrowed partition"),
                    backend
                        .apply_split_owned_with_stats(&matrix, &gradients, node.clone(), &split)
                        .expect("owned partition"),
                )
            });
            assert_eq!(borrowed, expected, "borrowed, {threads} threads");
            assert_eq!(owned, expected, "owned, {threads} threads");
        }
        // The owned path hands the parent's buffer on as the right child.
        let parent = node.clone();
        let parent_ptr = parent.row_indices.as_ptr();
        let owned = backend
            .apply_split_owned_with_stats(&matrix, &gradients, parent, &split)
            .expect("owned partition");
        assert_eq!(owned.0.right_row_indices.as_ptr(), parent_ptr);
    }
}

#[test]
fn reduce_sums_aggregates_requested_rows() {
    let backend = CpuBackend;
    let stats = backend
        .reduce_sums(&sample_gradients(), &[0, 3])
        .expect("reductions should succeed");
    assert_eq!(stats.row_count, 2);
    assert!(stats.grad_sum.abs() < 1e-6);
    assert!((stats.hess_sum - 2.0).abs() < 1e-6);
}

#[test]
fn backend_reports_cpu_device() {
    assert_eq!(CpuBackend.device(), Device::Cpu);
}

#[test]
fn cpu_backend_training_beats_naive_baseline_mse() {
    let dataset = quality_fixture_dataset();
    let binned = quality_fixture_binned_matrix();
    let trainer = Trainer::new(fixture_params()).expect("params are valid");
    let backend = CpuBackend;
    let model = trainer
        .fit_iterations(&dataset, &binned, &backend, &SquaredErrorObjective, 6)
        .expect("training succeeds");

    assert!(!model.stumps.is_empty());

    let rows = fixture_rows(&dataset);
    let model_predictions = model.predict_batch(&rows).expect("predictions succeed");
    let baseline_prediction = dataset.targets.iter().sum::<f32>() / dataset.targets.len() as f32;
    let baseline_predictions = vec![baseline_prediction; dataset.targets.len()];

    let model_mse = mean_squared_error(&model_predictions, &dataset.targets);
    let baseline_mse = mean_squared_error(&baseline_predictions, &dataset.targets);
    assert!(model_mse < baseline_mse);
}

#[test]
fn cpu_backend_deterministic_training_has_stable_artifact_bytes() {
    let dataset = quality_fixture_dataset();
    let binned = quality_fixture_binned_matrix();
    let trainer = Trainer::new(fixture_params()).expect("params are valid");
    let backend = CpuBackend;
    let model_a = trainer
        .fit_iterations(&dataset, &binned, &backend, &SquaredErrorObjective, 6)
        .expect("first training succeeds");
    let model_b = trainer
        .fit_iterations(&dataset, &binned, &backend, &SquaredErrorObjective, 6)
        .expect("second training succeeds");

    let bytes_a = model_a.to_artifact_bytes().expect("artifact serializes");
    let bytes_b = model_b.to_artifact_bytes().expect("artifact serializes");
    assert_eq!(bytes_a, bytes_b);
}

#[test]
fn node_parallel_training_has_stable_artifacts_at_eight_threads() {
    let model_a = train_node_parallelism_fixture(8);
    let model_b = train_node_parallelism_fixture(8);

    assert_eq!(
        model_a.to_artifact_bytes().expect("artifact serializes"),
        model_b.to_artifact_bytes().expect("artifact serializes")
    );
}

#[test]
fn node_parallel_training_matches_single_thread_predictions() {
    let (dataset, _) = node_parallelism_fixture();
    let rows = fixture_rows(&dataset);
    let single_thread = train_node_parallelism_fixture(1)
        .predict_batch(&rows)
        .expect("single-thread predictions succeed");
    let eight_threads = train_node_parallelism_fixture(8)
        .predict_batch(&rows)
        .expect("eight-thread predictions succeed");

    assert_eq!(single_thread.len(), eight_threads.len());
    for (row, (single, parallel)) in single_thread.iter().zip(&eight_threads).enumerate() {
        assert!(
            (single - parallel).abs() <= 1e-6,
            "prediction drift at row {row}: single={single}, parallel={parallel}"
        );
    }
}

// ── Native categorical split tests ──────────────────────────────────

#[test]
fn test_best_split_categorical_basic() {
    // 3-category feature (bins 0,1,2) + NaN bin (bin 255)
    // Category 0: positive grad, category 1: positive grad, category 2: negative grad
    // Optimal split: categories 0,1 go left, category 2 goes right (or vice versa)
    let num_cats = 3;
    let nan_bin = 255usize;
    let num_bins = nan_bin + 1;
    let mut bins = vec![
        HistogramBin {
            grad_sum: 0.0,
            hess_sum: 0.0,
            grad_sq_sum: 0.0,
            count: 0,
        };
        num_bins
    ];
    // Category 0: grad=-2.0, hess=2.0 (score = -2/2 = -1.0)
    bins[0] = HistogramBin {
        grad_sum: -2.0,
        hess_sum: 2.0,
        grad_sq_sum: 0.0,
        count: 10,
    };
    // Category 1: grad=-1.5, hess=2.0 (score = -1.5/2 = -0.75)
    bins[1] = HistogramBin {
        grad_sum: -1.5,
        hess_sum: 2.0,
        grad_sq_sum: 0.0,
        count: 10,
    };
    // Category 2: grad=3.5, hess=2.0 (score = 3.5/2 = 1.75)
    bins[2] = HistogramBin {
        grad_sum: 3.5,
        hess_sum: 2.0,
        grad_sq_sum: 0.0,
        count: 10,
    };
    // NaN bin: no data
    let fh = FeatureHistogram {
        feature_index: 0,
        bins,
    };

    let options = SplitSelectionOptions {
        l2_lambda: 0.0,
        l1_alpha: 0.0,
        min_child_hessian: 0.0,
        min_rows_per_leaf: 1,
        min_leaf_magnitude: 0.0,
        dro_config: None,
        missing_bin_index: nan_bin,
        ..SplitSelectionOptions::default()
    };

    let result = with_histogram_feature(&fh, |view| {
        CpuBackend::best_split_for_categorical_feature(view, 0, options, num_cats, None)
    });
    assert!(result.is_some(), "should find a split");
    let split = result.unwrap();
    assert!(split.is_categorical);
    assert!(split.categorical_bitset.is_some());
    assert!(split.gain > 0.0, "gain should be positive");

    // Verify bitset: categories 0 and 1 should be on one side, category 2 on the other
    let bitset = split.categorical_bitset.as_ref().unwrap();
    let cat0_left = bitset[0] & (1 << 0) != 0;
    let cat1_left = bitset[0] & (1 << 1) != 0;
    let cat2_left = bitset[0] & (1 << 2) != 0;
    // Categories 0,1 have similar scores and should be grouped together
    assert_eq!(cat0_left, cat1_left, "cats 0 and 1 should be on same side");
    assert_ne!(cat0_left, cat2_left, "cat 2 should be on opposite side");
}

#[test]
fn dro_categorical_split_stats_match_direct_scan() {
    let num_cats = 4usize;
    let nan_bin = 15usize;
    let mut bins = vec![
        HistogramBin {
            grad_sum: 0.0,
            hess_sum: 0.0,
            grad_sq_sum: 0.0,
            count: 0,
        };
        nan_bin + 1
    ];
    bins[0] = HistogramBin {
        grad_sum: -4.0,
        hess_sum: 3.0,
        grad_sq_sum: 7.0,
        count: 6,
    };
    bins[1] = HistogramBin {
        grad_sum: -2.0,
        hess_sum: 2.0,
        grad_sq_sum: 3.0,
        count: 4,
    };
    bins[2] = HistogramBin {
        grad_sum: 3.0,
        hess_sum: 2.5,
        grad_sq_sum: 5.0,
        count: 5,
    };
    bins[3] = HistogramBin {
        grad_sum: 4.0,
        hess_sum: 3.5,
        grad_sq_sum: 8.0,
        count: 7,
    };
    bins[nan_bin] = HistogramBin {
        grad_sum: 0.75,
        hess_sum: 1.0,
        grad_sq_sum: 0.75,
        count: 2,
    };
    let fh = FeatureHistogram {
        feature_index: 0,
        bins,
    };
    let options = SplitSelectionOptions {
        dro_config: Some(alloygbm_core::DroConfig {
            radius: 0.05,
            metric: alloygbm_core::DroMetric::Wasserstein,
        }),
        missing_bin_index: nan_bin,
        ..SplitSelectionOptions::default()
    };

    let split = with_histogram_feature(&fh, |view| {
        CpuBackend::best_split_for_categorical_feature(view, 0, options, num_cats, None)
    })
    .expect("dro categorical split should exist");
    let bitset = split
        .categorical_bitset
        .as_ref()
        .expect("categorical split has bitset");
    let mut expected_left = HistogramBin {
        grad_sum: 0.0,
        hess_sum: 0.0,
        grad_sq_sum: 0.0,
        count: 0,
    };
    let mut expected_right = HistogramBin {
        grad_sum: 0.0,
        hess_sum: 0.0,
        grad_sq_sum: 0.0,
        count: 0,
    };
    for (bin_id, bin) in fh.bins.iter().enumerate() {
        if bin.count == 0 {
            continue;
        }
        let goes_left = if bin_id == nan_bin {
            split.default_left
        } else if bin_id < num_cats {
            bitset[bin_id / 8] & (1 << (bin_id % 8)) != 0
        } else {
            continue;
        };
        let target = if goes_left {
            &mut expected_left
        } else {
            &mut expected_right
        };
        target.grad_sum += bin.grad_sum;
        target.hess_sum += bin.hess_sum;
        target.grad_sq_sum += bin.grad_sq_sum;
        target.count += bin.count;
    }

    assert!((split.left_stats.grad_sum - expected_left.grad_sum).abs() < 1e-6);
    assert!((split.left_stats.hess_sum - expected_left.hess_sum).abs() < 1e-6);
    assert!((split.left_stats.grad_sq_sum - expected_left.grad_sq_sum).abs() < 1e-6);
    assert_eq!(split.left_stats.row_count, expected_left.count);
    assert!((split.right_stats.grad_sum - expected_right.grad_sum).abs() < 1e-6);
    assert!((split.right_stats.hess_sum - expected_right.hess_sum).abs() < 1e-6);
    assert!((split.right_stats.grad_sq_sum - expected_right.grad_sq_sum).abs() < 1e-6);
    assert_eq!(split.right_stats.row_count, expected_right.count);
}

#[test]
fn test_best_split_categorical_single_populated() {
    // Only 1 category has data -> no valid split possible
    let num_cats = 3;
    let nan_bin = 255usize;
    let num_bins = nan_bin + 1;
    let mut bins = vec![
        HistogramBin {
            grad_sum: 0.0,
            hess_sum: 0.0,
            grad_sq_sum: 0.0,
            count: 0,
        };
        num_bins
    ];
    bins[1] = HistogramBin {
        grad_sum: 2.0,
        hess_sum: 5.0,
        grad_sq_sum: 0.0,
        count: 20,
    };
    let fh = FeatureHistogram {
        feature_index: 0,
        bins,
    };

    let options = SplitSelectionOptions::default();
    let result = with_histogram_feature(&fh, |view| {
        CpuBackend::best_split_for_categorical_feature(view, 0, options, num_cats, None)
    });
    assert!(
        result.is_none(),
        "single populated category should not split"
    );
}

#[test]
fn test_apply_split_categorical_bitset() {
    // Create a BinnedMatrix with 6 rows, 1 feature.
    // Category bin values: [0, 1, 2, 0, 1, 2]
    // Bitset: category 0 and 1 go left (bits 0,1 set = 0b0000_0011 = 3)
    let binned = BinnedMatrix::new(
        6,
        1,
        2, // max_bin = 2
        vec![0, 1, 2, 0, 1, 2],
    )
    .expect("valid matrix");

    let split = SplitCandidate {
        node_id: 0,
        feature_index: 0,
        threshold_bin: 0, // unused for categorical
        gain: 1.0,
        default_left: true,
        is_categorical: true,
        categorical_bitset: Some(vec![0b0000_0011]), // cats 0,1 go left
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
    };

    let node_slice = NodeSlice {
        node_id: 0,
        row_indices: (0..6).collect(),
    };

    let backend = CpuBackend;
    let partition = backend
        .apply_split(&binned, &node_slice, &split)
        .expect("partition should succeed");
    let left = &partition.left_row_indices;
    let right = &partition.right_row_indices;
    // Rows with bin 0 or 1 go left, rows with bin 2 go right
    assert_eq!(left.len(), 4, "categories 0,1 should go left");
    assert_eq!(right.len(), 2, "category 2 should go right");
    // Verify specific rows
    assert!(left.contains(&0)); // bin 0
    assert!(left.contains(&1)); // bin 1
    assert!(left.contains(&3)); // bin 0
    assert!(left.contains(&4)); // bin 1
    assert!(right.contains(&2)); // bin 2
    assert!(right.contains(&5)); // bin 2
}

#[test]
fn best_split_morph_at_warmup_matches_best_split_with_options() {
    use alloygbm_core::{MorphConfig, MorphPrecomputed};
    use alloygbm_engine::MorphContext;

    let backend = CpuBackend;
    let histograms = backend
        .build_histograms(
            &sample_binned_matrix(),
            &sample_gradients(),
            &sample_node(),
            &[FeatureTile::new(0, 2).expect("feature tile is valid")],
        )
        .expect("histograms should build");

    let options = SplitSelectionOptions {
        l2_lambda: 0.0,
        l1_alpha: 0.0,
        min_child_hessian: 0.0,
        min_rows_per_leaf: 1,
        min_leaf_magnitude: 0.0,
        dro_config: None,
        missing_bin_index: 255,
        ..SplitSelectionOptions::default()
    };

    let cfg = MorphConfig {
        balance_penalty: false,
        ..MorphConfig::default()
    };
    let morph = MorphContext {
        iteration: 0,
        total_iterations: 100,
        grad_mean: 0.0,
        grad_std: 1.0,
        config: cfg,
        precomputed: MorphPrecomputed::for_iteration(0, 100, &cfg),
    };

    let standard = backend
        .best_split_with_options(&histograms, options, &[], &[])
        .expect("standard split search should succeed");
    let morph_result = backend
        .best_split_morph(&histograms, options, &[], &[], &morph)
        .expect("morph split search should succeed");

    // At iteration < warmup with balance penalty off, compute_morph_gain returns
    // exactly the standard XGBoost gain, so both paths must select the same split.
    assert!(
        standard.is_some(),
        "test fixture must produce a non-trivial split (standard path returned None)"
    );
    match (standard, morph_result) {
        (Some(a), Some(b)) => assert_split_candidates_match(Some(&a), Some(&b)),
        (None, None) => {}
        (a, b) => panic!(
            "split selection presence disagreed: standard={:?}, morph={:?}",
            a, b
        ),
    }
}

/// Regression test: warmup byte-equivalence must hold even with non-zero L1
/// and L2 regularisation. This specifically guards against the bugs where:
/// - EPSILON was missing from `gradient_gain` denominators (Issue 1)
/// - L1 thresholding was not applied in the morph path (Issue 2)
/// - `min_leaf_magnitude` was not checked in the morph path (Issue 3)
#[test]
fn best_split_morph_at_warmup_matches_with_l1_l2_regularization() {
    use alloygbm_core::{MorphConfig, MorphPrecomputed};
    use alloygbm_engine::MorphContext;

    let backend = CpuBackend;
    let histograms = backend
        .build_histograms(
            &sample_binned_matrix(),
            &sample_gradients(),
            &sample_node(),
            &[FeatureTile::new(0, 2).expect("feature tile is valid")],
        )
        .expect("histograms should build");

    let options = SplitSelectionOptions {
        l2_lambda: 1.0,
        l1_alpha: 0.5,
        min_child_hessian: 0.0,
        min_rows_per_leaf: 1,
        min_leaf_magnitude: 0.1,
        dro_config: None,
        missing_bin_index: 3,
        ..SplitSelectionOptions::default()
    };

    let cfg = MorphConfig {
        balance_penalty: false,
        ..MorphConfig::default()
    };
    let morph = MorphContext {
        iteration: 0,
        total_iterations: 100,
        grad_mean: 0.0,
        grad_std: 1.0,
        config: cfg,
        precomputed: MorphPrecomputed::for_iteration(0, 100, &cfg),
    };

    let standard = backend
        .best_split_with_options(&histograms, options, &[], &[])
        .expect("standard split search should succeed");
    let morph_result = backend
        .best_split_morph(&histograms, options, &[], &[], &morph)
        .expect("morph split search should succeed");

    assert!(
        standard.is_some(),
        "test fixture must produce a non-trivial split (standard path returned None)"
    );
    assert_split_candidates_match(standard.as_ref(), morph_result.as_ref());
}

#[test]
fn morph_standard_scanner_shortcut_excludes_dro_and_factor_penalties() {
    use alloygbm_core::{DroConfig, DroMetric, MorphConfig, MorphPrecomputed};
    use alloygbm_engine::MorphContext;

    let cfg = MorphConfig::default();
    let morph = MorphContext {
        iteration: 0,
        total_iterations: 100,
        grad_mean: 0.0,
        grad_std: 1.0,
        config: cfg,
        precomputed: MorphPrecomputed::for_iteration(0, 100, &cfg),
    };
    let ordinary = SplitSelectionOptions::default();
    assert!(crate::backend_ops::morph_can_use_standard_scanner(
        &morph, &ordinary, false
    ));

    let with_dro = SplitSelectionOptions {
        dro_config: Some(DroConfig {
            radius: 0.05,
            metric: DroMetric::Wasserstein,
        }),
        ..ordinary
    };
    assert!(!crate::backend_ops::morph_can_use_standard_scanner(
        &morph, &with_dro, false
    ));
    assert!(!crate::backend_ops::morph_can_use_standard_scanner(
        &morph, &ordinary, true
    ));
}

#[test]
fn best_split_morph_with_dro_uses_robust_gradient_gain_signal() {
    use alloygbm_core::{DroConfig, DroMetric, MorphConfig, MorphPrecomputed};
    use alloygbm_engine::MorphContext;

    let backend = CpuBackend;
    let histograms = backend
        .build_histograms_with_grad_sq(
            &sample_binned_matrix(),
            &sample_gradients(),
            &sample_node(),
            &[FeatureTile::new(0, 2).expect("feature tile is valid")],
            true,
        )
        .expect("histograms should build");

    let options = SplitSelectionOptions {
        l2_lambda: 0.1,
        l1_alpha: 0.0,
        min_child_hessian: 0.0,
        min_rows_per_leaf: 1,
        min_leaf_magnitude: 0.0,
        dro_config: Some(DroConfig {
            radius: 0.05,
            metric: DroMetric::Wasserstein,
        }),
        missing_bin_index: 255,
        ..SplitSelectionOptions::default()
    };

    let cfg = MorphConfig {
        morph_warmup_iters: 0,
        balance_penalty: false,
        ..MorphConfig::default()
    };
    let morph = MorphContext {
        iteration: 10,
        total_iterations: 100,
        grad_mean: 0.0,
        grad_std: 1.0,
        config: cfg,
        precomputed: MorphPrecomputed::for_iteration(10, 100, &cfg),
    };

    let split = backend
        .best_split_morph(&histograms, options, &[], &[], &morph)
        .expect("morph split search should succeed")
        .expect("test fixture should produce a split");

    let left_gradient_sum = leaf_effective_gradient(
        split.left_stats.grad_sum,
        split.left_stats.grad_sq_sum,
        split.left_stats.row_count,
        options.l1_alpha,
        options.dro_config.as_ref(),
    );
    let right_gradient_sum = leaf_effective_gradient(
        split.right_stats.grad_sum,
        split.right_stats.grad_sq_sum,
        split.right_stats.row_count,
        options.l1_alpha,
        options.dro_config.as_ref(),
    );
    let parent_gradient_sum = leaf_effective_gradient(
        split.left_stats.grad_sum + split.right_stats.grad_sum,
        split.left_stats.grad_sq_sum + split.right_stats.grad_sq_sum,
        split.left_stats.row_count + split.right_stats.row_count,
        options.l1_alpha,
        options.dro_config.as_ref(),
    );
    let expected = compute_morph_gain(
        MorphGainInputs {
            parent: SplitSideStats {
                gain_gradient_sum: parent_gradient_sum,
                info_gradient_sum: parent_gradient_sum,
                hessian_sum: split.left_stats.hess_sum + split.right_stats.hess_sum,
                count: split.left_stats.row_count + split.right_stats.row_count,
            },
            left: SplitSideStats {
                gain_gradient_sum: left_gradient_sum,
                info_gradient_sum: left_gradient_sum,
                hessian_sum: split.left_stats.hess_sum,
                count: split.left_stats.row_count,
            },
            right: SplitSideStats {
                gain_gradient_sum: right_gradient_sum,
                info_gradient_sum: right_gradient_sum,
                hessian_sum: split.right_stats.hess_sum,
                count: split.right_stats.row_count,
            },
            iteration: morph.iteration,
            total_iterations: morph.total_iterations,
            grad_mean: morph.grad_mean,
            grad_std: morph.grad_std,
            lambda_l2: options.l2_lambda,
        },
        &morph.config,
        &morph.precomputed,
    );

    assert!((split.gain - expected).abs() < 1e-6);
}

/// Regression test: at `iteration < morph_warmup_iters` with `balance_penalty=false`,
/// the morph categorical path must select the same partition as the standard path.
///
/// Uses a 4-category bundle where categories 0,1 have strongly negative gradients
/// and categories 2,3 have strongly positive gradients, making the best split
/// unambiguous regardless of the gain formula used.
#[test]
fn best_split_morph_at_warmup_matches_categorical_split() {
    use alloygbm_core::{MorphConfig, MorphPrecomputed};
    use alloygbm_engine::{CategoricalFeatureInfo, MorphContext};

    // Build a HistogramBundle with one categorical feature (4 categories).
    // Categories 0,1: negative gradient (score < 0)
    // Categories 2,3: positive gradient (score > 0)
    // Fisher-sort will place cats 0,1 on the left side, cats 2,3 on the right.
    let num_cats = 4usize;
    let nan_bin = 255usize;
    let num_bins = nan_bin + 1;
    let mut bins = vec![
        HistogramBin {
            grad_sum: 0.0,
            hess_sum: 0.0,
            grad_sq_sum: 0.0,
            count: 0,
        };
        num_bins
    ];
    // Category 0: strongly negative gradient
    bins[0] = HistogramBin {
        grad_sum: -4.0,
        hess_sum: 2.0,
        grad_sq_sum: 0.0,
        count: 20,
    };
    // Category 1: negative gradient
    bins[1] = HistogramBin {
        grad_sum: -3.0,
        hess_sum: 2.0,
        grad_sq_sum: 0.0,
        count: 20,
    };
    // Category 2: positive gradient
    bins[2] = HistogramBin {
        grad_sum: 3.0,
        hess_sum: 2.0,
        grad_sq_sum: 0.0,
        count: 20,
    };
    // Category 3: strongly positive gradient
    bins[3] = HistogramBin {
        grad_sum: 4.0,
        hess_sum: 2.0,
        grad_sq_sum: 0.0,
        count: 20,
    };
    bins[nan_bin] = HistogramBin {
        grad_sum: 0.75,
        hess_sum: 1.0,
        grad_sq_sum: 0.75 * 0.75,
        count: 3,
    };

    let feature_histogram = FeatureHistogram {
        feature_index: 0,
        bins,
    };
    let histograms = HistogramBundle::from_feature_histograms(0, vec![feature_histogram], true)
        .expect("valid histogram bundle");

    let options = SplitSelectionOptions {
        l2_lambda: 0.7,
        l1_alpha: 0.25,
        min_child_hessian: 0.0,
        min_rows_per_leaf: 1,
        min_leaf_magnitude: 0.05,
        dro_config: None,
        missing_bin_index: nan_bin,
        ..SplitSelectionOptions::default()
    };

    let cat_features = vec![CategoricalFeatureInfo {
        feature_index: 0,
        num_categories: num_cats,
    }];

    let cfg = MorphConfig {
        balance_penalty: false,
        ..MorphConfig::default()
    };
    let morph = MorphContext {
        iteration: 0,
        total_iterations: 100,
        grad_mean: 0.0,
        grad_std: 1.0,
        config: cfg,
        precomputed: MorphPrecomputed::for_iteration(0, 100, &cfg),
    };

    let backend = CpuBackend;
    let standard = backend
        .best_split_with_options(&histograms, options, &[], &cat_features)
        .expect("standard split search should succeed");
    let morph_result = backend
        .best_split_morph(&histograms, options, &[], &cat_features, &morph)
        .expect("morph split search should succeed");

    assert!(
        standard.is_some(),
        "test fixture must produce a non-trivial split (standard path returned None)"
    );
    let a = standard.unwrap();
    let b = morph_result.unwrap();

    assert!(a.is_categorical, "standard split should be categorical");
    assert!(b.is_categorical, "morph split should be categorical");
    assert_split_candidates_match(Some(&a), Some(&b));
    assert_eq!(
        a.feature_index, b.feature_index,
        "feature_index disagreed for categorical morph at warmup"
    );
    // Both paths must select the same bitset partition.
    assert_eq!(
        a.categorical_bitset, b.categorical_bitset,
        "categorical_bitset disagreed for morph at warmup"
    );
    assert_eq!(
        a.default_left, b.default_left,
        "default_left (NaN direction) disagreed for morph at warmup"
    );
    assert!(
        (a.gain - b.gain).abs() < 1e-5,
        "gain diverged at warmup: standard={}, morph={}",
        a.gain,
        b.gain
    );
}

fn make_options(
    l1_alpha: f32,
    l2_lambda: f32,
    min_child_hessian: f32,
    min_leaf_magnitude: f32,
    missing_bin_index: usize,
) -> SplitSelectionOptions {
    SplitSelectionOptions {
        l1_alpha,
        l2_lambda,
        min_child_hessian,
        min_rows_per_leaf: 1,
        min_leaf_magnitude,
        dro_config: None,
        missing_bin_index,
        ..SplitSelectionOptions::default()
    }
}

fn assert_split_candidates_match(scalar: Option<&SplitCandidate>, simd: Option<&SplitCandidate>) {
    match (scalar, simd) {
        (Some(scalar), Some(simd)) => {
            assert_eq!(scalar.feature_index, simd.feature_index);
            assert_eq!(scalar.threshold_bin, simd.threshold_bin);
            assert_eq!(scalar.default_left, simd.default_left);
            assert!((scalar.gain - simd.gain).abs() < 1e-4);
            assert_eq!(scalar.left_stats, simd.left_stats);
            assert_eq!(scalar.right_stats, simd.right_stats);
        }
        (None, None) => {}
        (scalar, simd) => panic!(
            "scalar/simd disagree on Some-ness: scalar={}, simd={}",
            scalar.is_some(),
            simd.is_some()
        ),
    }
}

fn standard_simd_and_scalar_candidates(
    feature: &FeatureHistogram,
    options: SplitSelectionOptions,
) -> (Option<SplitCandidate>, Option<SplitCandidate>) {
    let scalar = with_histogram_feature(feature, |view| {
        CpuBackend::best_split_for_feature_inner(view, 0, options, GainStrategy::Standard, None)
    });
    let simd = with_histogram_feature(feature, |view| {
        CpuBackend::best_split_for_feature_standard_simd(view, 0, options)
    });

    assert_split_candidates_match(scalar.as_ref(), simd.as_ref());
    (scalar, simd)
}

#[test]
fn morph_simd_matches_scalar_on_fixed_histogram() {
    use alloygbm_core::{MorphConfig, MorphPrecomputed};
    use alloygbm_engine::MorphContext;

    let feature = FeatureHistogram {
        feature_index: 3,
        bins: (0..17)
            .map(|index| HistogramBin {
                grad_sum: ((index as f32 - 8.0) * 0.37).sin(),
                hess_sum: 0.5 + index as f32 * 0.1,
                grad_sq_sum: 0.0,
                count: 2 + index as u32 % 5,
            })
            .collect(),
    };
    let config = MorphConfig {
        morph_warmup_iters: 0,
        ..MorphConfig::default()
    };
    let morph = MorphContext {
        iteration: 40,
        total_iterations: 100,
        grad_mean: 0.05,
        grad_std: 0.8,
        config,
        precomputed: MorphPrecomputed::for_iteration(40, 100, &config),
    };
    let options = make_options(0.1, 0.2, 0.1, 0.01, 16);
    let scalar = with_histogram_feature(&feature, |view| {
        CpuBackend::best_split_for_feature_inner(
            view,
            7,
            options,
            GainStrategy::Morph(&morph),
            None,
        )
    });
    let simd = with_histogram_feature(&feature, |view| {
        crate::morph_scan::best_split_morph_numeric_simd(view, 7, options, &morph)
    });

    assert_split_candidates_match(scalar.as_ref(), simd.as_ref());
}

fn morph_test_context(iteration: u32, balance_penalty: bool) -> MorphContext {
    let config = MorphConfig {
        morph_warmup_iters: 5,
        balance_penalty,
        ..MorphConfig::default()
    };
    MorphContext {
        iteration,
        total_iterations: 100,
        grad_mean: -0.03,
        grad_std: 0.7,
        config,
        precomputed: MorphPrecomputed::for_iteration(iteration, 100, &config),
    }
}

fn assert_morph_split_parity(scalar: Option<&SplitCandidate>, simd: Option<&SplitCandidate>) {
    match (scalar, simd) {
        (Some(scalar), Some(simd)) => {
            assert_eq!(scalar.feature_index, simd.feature_index);
            assert_eq!(scalar.threshold_bin, simd.threshold_bin);
            assert_eq!(scalar.default_left, simd.default_left);
            let tolerance = 1e-5_f32.max(1e-5 * scalar.gain.abs());
            assert!(
                (scalar.gain - simd.gain).abs() <= tolerance,
                "Morph gain drift: scalar={} simd={} tolerance={tolerance}",
                scalar.gain,
                simd.gain
            );
            assert_eq!(scalar.left_stats, simd.left_stats);
            assert_eq!(scalar.right_stats, simd.right_stats);
        }
        (None, None) => {}
        (scalar, simd) => panic!(
            "Morph scalar/SIMD disagree on Some-ness: scalar={}, simd={}",
            scalar.is_some(),
            simd.is_some()
        ),
    }
}

fn morph_simd_and_scalar_candidates(
    feature: &FeatureHistogram,
    options: SplitSelectionOptions,
    morph: &MorphContext,
) -> (Option<SplitCandidate>, Option<SplitCandidate>) {
    let scalar = with_histogram_feature(feature, |view| {
        CpuBackend::best_split_for_feature_inner(
            view,
            11,
            options,
            GainStrategy::Morph(morph),
            None,
        )
    });
    let simd = with_histogram_feature(feature, |view| {
        crate::morph_scan::best_split_morph_numeric_simd(view, 11, options, morph)
    });
    assert_morph_split_parity(scalar.as_ref(), simd.as_ref());
    (scalar, simd)
}

#[test]
fn morph_simd_matches_scalar_across_randomized_histograms() {
    for &bin_count in &[16_usize, 64, 255] {
        for seed in 0..8_u32 {
            let mut state = 0xA341_316C_u32 ^ seed ^ bin_count as u32;
            let mut bins = Vec::with_capacity(bin_count);
            for _ in 0..bin_count {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let gradient = ((state >> 8) as i16 as f32) / 8192.0;
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                bins.push(HistogramBin {
                    grad_sum: gradient,
                    hess_sum: 0.05 + (state % 2_000) as f32 / 1_000.0,
                    grad_sq_sum: gradient * gradient,
                    count: 1 + state % 13,
                });
            }
            let feature = FeatureHistogram {
                feature_index: seed,
                bins,
            };
            for &iteration in &[0_u32, 25, 99] {
                let morph = morph_test_context(iteration, seed % 2 == 0);
                let missing_bin = if seed % 2 == 0 {
                    bin_count - 1
                } else {
                    bin_count
                };
                let options = make_options(
                    if seed % 3 == 0 { 0.15 } else { 0.0 },
                    0.2,
                    if seed % 4 == 0 { 0.1 } else { 0.0 },
                    if seed % 5 == 0 { 0.01 } else { 0.0 },
                    missing_bin,
                );
                morph_simd_and_scalar_candidates(&feature, options, &morph);
            }
        }
    }
}

#[test]
fn morph_simd_masks_tail_invalid_and_non_finite_candidates() {
    let all_invalid = FeatureHistogram {
        feature_index: 0,
        bins: (0..11)
            .map(|index| HistogramBin {
                grad_sum: index as f32 - 5.0,
                hess_sum: 0.1,
                grad_sq_sum: 0.0,
                count: 1,
            })
            .collect(),
    };
    let morph = morph_test_context(40, true);
    let options = SplitSelectionOptions {
        min_rows_per_leaf: 20,
        missing_bin_index: 10,
        ..SplitSelectionOptions::default()
    };
    let (scalar, simd) = morph_simd_and_scalar_candidates(&all_invalid, options, &morph);
    assert!(scalar.is_none() && simd.is_none());

    let non_finite = FeatureHistogram {
        feature_index: 0,
        bins: vec![
            HistogramBin {
                grad_sum: 1.0e30,
                hess_sum: 1.0,
                grad_sq_sum: 0.0,
                count: 4,
            },
            HistogramBin {
                grad_sum: -1.0e30,
                hess_sum: 1.0,
                grad_sq_sum: 0.0,
                count: 4,
            },
        ],
    };
    let (scalar, simd) =
        morph_simd_and_scalar_candidates(&non_finite, make_options(0.0, 0.0, 0.0, 0.0, 2), &morph);
    assert!(scalar.is_none() && simd.is_none());
}

#[test]
fn morph_simd_preserves_balance_boundary_behavior() {
    let feature = FeatureHistogram {
        feature_index: 0,
        bins: vec![
            HistogramBin {
                grad_sum: 3.0,
                hess_sum: 1.0,
                grad_sq_sum: 0.0,
                count: 9,
            },
            HistogramBin {
                grad_sum: -1.0,
                hess_sum: 1.0,
                grad_sq_sum: 0.0,
                count: 1,
            },
            HistogramBin {
                grad_sum: -2.0,
                hess_sum: 8.0,
                grad_sq_sum: 0.0,
                count: 90,
            },
        ],
    };
    let morph = morph_test_context(50, true);
    morph_simd_and_scalar_candidates(&feature, make_options(0.0, 0.1, 0.0, 0.0, 3), &morph);
}

#[test]
fn morph_simd_matches_scalar_on_unbalanced_splits() {
    let ratios = [1_u32, 5, 9, 10, 11];
    for &left_count in &ratios {
        let right_count = 100 - left_count;
        let feature = FeatureHistogram {
            feature_index: 2,
            bins: vec![
                HistogramBin {
                    grad_sum: 2.5,
                    hess_sum: 1.0,
                    grad_sq_sum: 3.0,
                    count: left_count,
                },
                HistogramBin {
                    grad_sum: -2.0,
                    hess_sum: 2.0,
                    grad_sq_sum: 2.0,
                    count: right_count,
                },
                HistogramBin {
                    grad_sum: -0.5,
                    hess_sum: 0.5,
                    grad_sq_sum: 0.25,
                    count: 2,
                },
            ],
        };
        let morph = morph_test_context(60, true);
        // Test both with missing bin present (index 2) and absent (index 3).
        morph_simd_and_scalar_candidates(&feature, make_options(0.0, 0.1, 0.0, 0.0, 2), &morph);
        morph_simd_and_scalar_candidates(&feature, make_options(0.0, 0.1, 0.0, 0.0, 3), &morph);
    }
}

#[test]
#[ignore = "release-mode MorphBoost profiling"]
fn benchmark_morph_categorical_scan() {
    use std::hint::black_box;
    use std::time::Instant;

    let num_categories = 64;
    let missing_bin = num_categories;
    let mut bins: Vec<HistogramBin> = (0..num_categories)
        .map(|category| {
            let gradient = ((category as f32) * 0.37).sin() * 4.0;
            HistogramBin {
                grad_sum: gradient,
                hess_sum: 0.5 + category as f32 * 0.03,
                grad_sq_sum: 0.0,
                count: 2 + category as u32 % 11,
            }
        })
        .collect();
    bins.push(HistogramBin {
        grad_sum: 0.75,
        hess_sum: 1.5,
        grad_sq_sum: 0.0,
        count: 7,
    });
    let feature = FeatureHistogram {
        feature_index: 0,
        bins,
    };
    let options = make_options(0.05, 0.1, 0.0, 0.0, missing_bin);
    let morph = morph_test_context(50, true);
    with_histogram_feature(&feature, |view| {
        for _ in 0..3 {
            black_box(CpuBackend::best_split_morph_categorical_feature(
                view,
                0,
                &options,
                num_categories,
                &morph,
                None,
            ));
        }
        for _ in 0..7 {
            let started = Instant::now();
            for _ in 0..2_048 {
                black_box(CpuBackend::best_split_morph_categorical_feature(
                    view,
                    0,
                    &options,
                    num_categories,
                    &morph,
                    None,
                ));
            }
            let ns_per_iter = started.elapsed().as_nanos() as f64 / 2_048.0;
            println!("benchmark_morph_categorical_scan: ns_per_iter={ns_per_iter:.2}");
        }
    });
}

#[test]
fn split_scan_simd_matches_scalar_across_bin_counts_missing_directions_and_ties() {
    let mut missing_left_fixture = None;
    let mut missing_right_fixture = None;
    for &bin_count in &[2_usize, 7, 8, 9, 63, 255, 65_535] {
        let mut state = 0x9E37_79B9_u32 ^ bin_count as u32;
        let mut bins = Vec::with_capacity(bin_count);
        for _ in 0..bin_count {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let grad_sum = ((state >> 8) as i16 as f32) / 4096.0;
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let hess_sum = 0.5 + (state % 10_000) as f32 / 10_000.0;
            bins.push(HistogramBin {
                grad_sum,
                hess_sum,
                grad_sq_sum: 0.0,
                count: 1 + state % 11,
            });
        }
        let feature = FeatureHistogram {
            feature_index: 0,
            bins,
        };

        for missing_bin_index in [bin_count, bin_count - 1] {
            let (scalar, _) = standard_simd_and_scalar_candidates(
                &feature,
                make_options(0.05, 0.1, 0.0, 0.0, missing_bin_index),
            );
            match (bin_count, missing_bin_index) {
                (8, 7) => missing_left_fixture = scalar,
                (7, 6) => missing_right_fixture = scalar,
                _ => {}
            }
        }
    }

    let missing_left_fixture =
        missing_left_fixture.expect("seeded missing-left fixture should produce a split");
    assert_eq!(missing_left_fixture.threshold_bin, 3);
    assert!(missing_left_fixture.default_left);

    let missing_right_fixture =
        missing_right_fixture.expect("seeded missing-right fixture should produce a split");
    assert_eq!(missing_right_fixture.threshold_bin, 0);
    assert!(!missing_right_fixture.default_left);

    let tied = FeatureHistogram {
        feature_index: 0,
        bins: vec![
            HistogramBin {
                grad_sum: 1.0,
                hess_sum: 1.0,
                grad_sq_sum: 0.0,
                count: 1,
            },
            HistogramBin {
                grad_sum: -1.0,
                hess_sum: 1.0,
                grad_sq_sum: 0.0,
                count: 1,
            },
            HistogramBin {
                grad_sum: -1.0,
                hess_sum: 1.0,
                grad_sq_sum: 0.0,
                count: 1,
            },
            HistogramBin {
                grad_sum: 1.0,
                hess_sum: 1.0,
                grad_sq_sum: 0.0,
                count: 1,
            },
        ],
    };
    let (scalar_tie, simd_tie) =
        standard_simd_and_scalar_candidates(&tied, make_options(0.0, 0.1, 0.0, 0.0, 4));
    let scalar_tie = scalar_tie.expect("symmetric fixture should produce a split");
    let simd_tie = simd_tie.expect("symmetric fixture should produce a split");
    assert_eq!(scalar_tie.threshold_bin, 0);
    assert!(scalar_tie.default_left);
    assert_eq!(simd_tie.threshold_bin, 0);
    assert!(simd_tie.default_left);
}

#[test]
fn split_scan_nested_rayon_multi_worker_selection_matches_sequential_scalar_oracle() {
    const FEATURE_COUNT: usize = 16;
    let gradients = [3.0_f32, 2.0, 1.0, -1.0, -2.0, -3.0, 1.0, -1.0, 0.5];
    let features = (0..FEATURE_COUNT)
        .map(|feature_index| {
            let scale = feature_index as f32 + 1.0;
            FeatureHistogram {
                feature_index: feature_index as u32,
                bins: gradients
                    .iter()
                    .enumerate()
                    .map(|(bin_index, &gradient)| HistogramBin {
                        grad_sum: gradient * scale,
                        hess_sum: 1.0 + bin_index as f32 * 0.125,
                        grad_sq_sum: 0.0,
                        count: 3 + bin_index as u32,
                    })
                    .collect(),
            }
        })
        .collect();
    let histograms = HistogramBundle::from_feature_histograms(7, features, true)
        .expect("parallel split fixture");
    let options = make_options(0.05, 0.1, 0.0, 0.0, 8);
    let expected = histograms
        .features()
        .filter_map(|feature| {
            CpuBackend::best_split_for_feature_inner(
                feature,
                histograms.node_id,
                options,
                GainStrategy::Standard,
                None,
            )
        })
        .reduce(|left, right| {
            if apply_feature_weight(&right, &[]) > apply_feature_weight(&left, &[]) {
                right
            } else {
                left
            }
        });

    let nested_histograms = histograms.clone();
    let (sender, receiver) = std::sync::mpsc::channel();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("nested split test pool");
    pool.spawn(move || {
        let actual = CpuBackend::best_split_with_options_internal(
            &nested_histograms,
            options,
            &[],
            &[],
            None,
            None,
        );
        sender
            .send((
                rayon::current_num_threads(),
                rayon::current_thread_index(),
                actual,
            ))
            .expect("test receiver remains live");
    });
    let (thread_count, worker_index, actual) = receiver.recv().expect("nested split result");

    assert_eq!(thread_count, 4);
    assert!(worker_index.is_some());
    assert_split_candidates_match(expected.as_ref(), actual.as_ref());
}

#[test]
fn simd_standard_bin_scan_matches_scalar() {
    let bins: Vec<HistogramBin> = (0..32)
        .map(|i| HistogramBin {
            grad_sum: ((i as f32 - 15.5) * 0.1).sin(),
            hess_sum: 0.5 + (i as f32 * 0.05).cos().abs(),
            grad_sq_sum: 0.0,
            count: 10 + (i as u32 % 7),
        })
        .collect();
    let fh = FeatureHistogram {
        feature_index: 0,
        bins,
    };
    let options = make_options(0.05, 0.1, 1.0, 0.0, 31);
    let scalar = with_histogram_feature(&fh, |view| {
        CpuBackend::best_split_for_feature_inner(view, 0, options, GainStrategy::Standard, None)
    });
    let simd = with_histogram_feature(&fh, |view| {
        CpuBackend::best_split_for_feature_standard_simd(view, 0, options)
    });
    match (scalar, simd) {
        (Some(s), Some(v)) => {
            assert_eq!(s.threshold_bin, v.threshold_bin, "threshold_bin mismatch");
            assert!(
                (s.gain - v.gain).abs() < 1e-4,
                "gain drift: scalar={} simd={}",
                s.gain,
                v.gain
            );
            assert_eq!(s.default_left, v.default_left);
        }
        (None, None) => {}
        (a, b) => panic!(
            "scalar/simd disagree on Some-ness: scalar={}, simd={}",
            a.is_some(),
            b.is_some()
        ),
    }
}

#[test]
fn simd_standard_bin_scan_matches_scalar_with_l1() {
    let bins: Vec<HistogramBin> = (0..16)
        .map(|i| HistogramBin {
            grad_sum: (i as f32 - 7.5) * 0.02,
            hess_sum: 1.0,
            grad_sq_sum: 0.0,
            count: 20,
        })
        .collect();
    let fh = FeatureHistogram {
        feature_index: 0,
        bins,
    };
    let options = make_options(0.10, 0.1, 0.5, 0.0, 15);
    let scalar = with_histogram_feature(&fh, |view| {
        CpuBackend::best_split_for_feature_inner(view, 0, options, GainStrategy::Standard, None)
    });
    let simd = with_histogram_feature(&fh, |view| {
        CpuBackend::best_split_for_feature_standard_simd(view, 0, options)
    });
    match (scalar, simd) {
        (Some(s), Some(v)) => {
            assert_eq!(s.threshold_bin, v.threshold_bin);
            assert!((s.gain - v.gain).abs() < 1e-4);
        }
        (None, None) => {}
        _ => panic!("scalar/simd disagreement"),
    }
}

#[test]
fn simd_standard_bin_scan_matches_scalar_with_min_leaf_magnitude() {
    // Exercise the min_leaf_magnitude rejection branch.
    let bins: Vec<HistogramBin> = (0..16)
        .map(|i| HistogramBin {
            grad_sum: ((i as f32 - 7.5) * 0.05).sin(),
            hess_sum: 1.0 + (i as f32 * 0.1).cos().abs(),
            grad_sq_sum: 0.0,
            count: 12 + (i as u32 % 5),
        })
        .collect();
    let fh = FeatureHistogram {
        feature_index: 0,
        bins,
    };
    let options = make_options(0.0, 0.1, 0.0, 0.05, 15);
    let scalar = with_histogram_feature(&fh, |view| {
        CpuBackend::best_split_for_feature_inner(view, 0, options, GainStrategy::Standard, None)
    });
    let simd = with_histogram_feature(&fh, |view| {
        CpuBackend::best_split_for_feature_standard_simd(view, 0, options)
    });
    match (scalar, simd) {
        (Some(s), Some(v)) => {
            assert_eq!(s.threshold_bin, v.threshold_bin);
            assert!((s.gain - v.gain).abs() < 1e-4);
            assert_eq!(s.default_left, v.default_left);
        }
        (None, None) => {}
        _ => panic!("scalar/simd disagreement on min_leaf_magnitude path"),
    }
}

#[test]
fn simd_standard_bin_scan_matches_scalar_with_missing_bin() {
    // Real missing-bin contribution exercises the NaN-direction routing.
    let mut bins: Vec<HistogramBin> = (0..16)
        .map(|i| HistogramBin {
            grad_sum: ((i as f32 - 7.5) * 0.1).sin(),
            hess_sum: 1.0 + (i as f32 * 0.05).cos().abs(),
            grad_sq_sum: 0.0,
            count: 8 + (i as u32 % 4),
        })
        .collect();
    // Simulate non-trivial missing bin at index 15.
    bins[15] = HistogramBin {
        grad_sum: 0.4,
        hess_sum: 1.5,
        grad_sq_sum: 0.0,
        count: 7,
    };
    let fh = FeatureHistogram {
        feature_index: 0,
        bins,
    };
    let options = make_options(0.0, 0.1, 0.5, 0.0, 15);
    let scalar = with_histogram_feature(&fh, |view| {
        CpuBackend::best_split_for_feature_inner(view, 0, options, GainStrategy::Standard, None)
    });
    let simd = with_histogram_feature(&fh, |view| {
        CpuBackend::best_split_for_feature_standard_simd(view, 0, options)
    });
    match (scalar, simd) {
        (Some(s), Some(v)) => {
            assert_eq!(s.threshold_bin, v.threshold_bin);
            assert!((s.gain - v.gain).abs() < 1e-4);
            assert_eq!(s.default_left, v.default_left);
            assert_eq!(s.left_stats.row_count, v.left_stats.row_count);
            assert_eq!(s.right_stats.row_count, v.right_stats.row_count);
        }
        (None, None) => {}
        _ => panic!("scalar/simd disagreement on missing-bin path"),
    }
}

#[test]
fn dro_missing_bin_split_stats_match_direct_scan() {
    let missing_bin = 7usize;
    let mut bins: Vec<HistogramBin> = (0..=missing_bin)
        .map(|i| HistogramBin {
            grad_sum: (i as f32 - 3.0) * 0.7,
            hess_sum: 1.0 + i as f32 * 0.2,
            grad_sq_sum: 0.5 + i as f32 * 0.4,
            count: 3 + i as u32,
        })
        .collect();
    bins[missing_bin] = HistogramBin {
        grad_sum: -0.8,
        hess_sum: 1.4,
        grad_sq_sum: 1.2,
        count: 5,
    };
    let fh = FeatureHistogram {
        feature_index: 0,
        bins,
    };
    let options = SplitSelectionOptions {
        dro_config: Some(alloygbm_core::DroConfig {
            radius: 0.05,
            metric: alloygbm_core::DroMetric::Wasserstein,
        }),
        missing_bin_index: missing_bin,
        ..SplitSelectionOptions::default()
    };

    let split = with_histogram_feature(&fh, |view| {
        CpuBackend::best_split_for_feature_inner(view, 0, options, GainStrategy::Standard, None)
    })
    .expect("dro split with missing bin should exist");
    let mut expected_left = HistogramBin {
        grad_sum: 0.0,
        hess_sum: 0.0,
        grad_sq_sum: 0.0,
        count: 0,
    };
    let mut expected_right = HistogramBin {
        grad_sum: 0.0,
        hess_sum: 0.0,
        grad_sq_sum: 0.0,
        count: 0,
    };
    for (bin_id, bin) in fh.bins.iter().enumerate() {
        let goes_left = if bin_id == missing_bin {
            split.default_left
        } else {
            bin_id <= split.threshold_bin as usize
        };
        let target = if goes_left {
            &mut expected_left
        } else {
            &mut expected_right
        };
        target.grad_sum += bin.grad_sum;
        target.hess_sum += bin.hess_sum;
        target.grad_sq_sum += bin.grad_sq_sum;
        target.count += bin.count;
    }

    assert!((split.left_stats.grad_sum - expected_left.grad_sum).abs() < 1e-6);
    assert!((split.left_stats.hess_sum - expected_left.hess_sum).abs() < 1e-6);
    assert!((split.left_stats.grad_sq_sum - expected_left.grad_sq_sum).abs() < 1e-6);
    assert_eq!(split.left_stats.row_count, expected_left.count);
    assert!((split.right_stats.grad_sum - expected_right.grad_sum).abs() < 1e-6);
    assert!((split.right_stats.hess_sum - expected_right.hess_sum).abs() < 1e-6);
    assert!((split.right_stats.grad_sq_sum - expected_right.grad_sq_sum).abs() < 1e-6);
    assert_eq!(split.right_stats.row_count, expected_right.count);
}

#[test]
fn numeric_split_scanner_skips_candidates_below_min_rows_per_leaf() {
    let fh = FeatureHistogram {
        feature_index: 0,
        bins: vec![
            HistogramBin {
                grad_sum: 20.0,
                hess_sum: 1.0,
                grad_sq_sum: 400.0,
                count: 1,
            },
            HistogramBin {
                grad_sum: 3.0,
                hess_sum: 3.0,
                grad_sq_sum: 9.0,
                count: 3,
            },
            HistogramBin {
                grad_sum: -23.0,
                hess_sum: 5.0,
                grad_sq_sum: 529.0,
                count: 5,
            },
        ],
    };
    let split = with_histogram_feature(&fh, |view| {
        CpuBackend::best_split_for_feature_inner(
            view,
            0,
            SplitSelectionOptions {
                min_rows_per_leaf: 4,
                missing_bin_index: 255,
                ..SplitSelectionOptions::default()
            },
            GainStrategy::Standard,
            None,
        )
    })
    .expect("expected feasible fallback split");

    assert_eq!(split.threshold_bin, 1);
    assert!(split.left_stats.row_count >= 4);
    assert!(split.right_stats.row_count >= 4);
}

#[test]
fn categorical_split_scanner_skips_candidates_below_min_rows_per_leaf() {
    let num_cats = 3;
    let fh = FeatureHistogram {
        feature_index: 0,
        bins: vec![
            HistogramBin {
                grad_sum: -20.0,
                hess_sum: 1.0,
                grad_sq_sum: 400.0,
                count: 1,
            },
            HistogramBin {
                grad_sum: -3.0,
                hess_sum: 3.0,
                grad_sq_sum: 9.0,
                count: 3,
            },
            HistogramBin {
                grad_sum: 23.0,
                hess_sum: 5.0,
                grad_sq_sum: 529.0,
                count: 5,
            },
        ],
    };
    let split = with_histogram_feature(&fh, |view| {
        CpuBackend::best_split_for_categorical_feature(
            view,
            0,
            SplitSelectionOptions {
                min_rows_per_leaf: 4,
                missing_bin_index: 255,
                ..SplitSelectionOptions::default()
            },
            num_cats,
            None,
        )
    })
    .expect("expected feasible categorical fallback split");

    assert!(split.left_stats.row_count >= 4);
    assert!(split.right_stats.row_count >= 4);
}

fn dro_scan_options(
    radius: f32,
    l1_alpha: f32,
    l2_lambda: f32,
    min_rows_per_leaf: usize,
    min_child_hessian: f32,
    min_leaf_magnitude: f32,
    missing_bin_index: usize,
) -> SplitSelectionOptions {
    SplitSelectionOptions {
        l1_alpha,
        l2_lambda,
        min_child_hessian,
        min_rows_per_leaf,
        min_leaf_magnitude,
        dro_config: Some(alloygbm_core::DroConfig {
            radius,
            metric: alloygbm_core::DroMetric::Wasserstein,
        }),
        missing_bin_index,
        ..SplitSelectionOptions::default()
    }
}

fn dro_random_feature(bin_count: usize, seed: u32, missing_bin_index: usize) -> FeatureHistogram {
    let mut state = 0xA341_316C_u32 ^ seed ^ bin_count as u32;
    let bins = (0..bin_count)
        .map(|index| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let gradient = ((state >> 8) as i16 as f32) / 4096.0;
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let count = 1 + state % 13;
            let hess_sum = 0.05 + (state % 2_000) as f32 / 1_000.0;
            let variance_per_row = 0.01 + (state % 17) as f32 / 100.0;
            let grad_sq_sum = gradient * gradient / count as f32 + variance_per_row;
            let mut bin = HistogramBin {
                grad_sum: gradient,
                hess_sum,
                grad_sq_sum: grad_sq_sum * count as f32,
                count,
            };
            if index == missing_bin_index {
                bin.grad_sum = -gradient * 1.7;
                bin.hess_sum += 0.4;
                bin.grad_sq_sum += 0.8 * count as f32;
                bin.count += 3;
            }
            bin
        })
        .collect();
    FeatureHistogram {
        feature_index: seed + 3,
        bins,
    }
}

fn assert_dro_split_candidates_match(
    scalar: Option<&SplitCandidate>,
    simd: Option<&SplitCandidate>,
) {
    match (scalar, simd) {
        (Some(scalar), Some(simd)) => {
            assert_eq!(scalar.node_id, simd.node_id);
            assert_eq!(scalar.feature_index, simd.feature_index);
            assert_eq!(scalar.threshold_bin, simd.threshold_bin);
            assert_eq!(scalar.default_left, simd.default_left);
            let tolerance = 1e-5_f32.max(1e-5 * scalar.gain.abs());
            assert!(
                (scalar.gain - simd.gain).abs() <= tolerance,
                "DRO gain drift: scalar={} simd={} tolerance={tolerance}",
                scalar.gain,
                simd.gain
            );
            assert_eq!(scalar.left_stats, simd.left_stats);
            assert_eq!(scalar.right_stats, simd.right_stats);
        }
        (None, None) => {}
        (scalar, simd) => panic!(
            "DRO scalar/SIMD disagree on Some-ness: scalar={}, simd={}",
            scalar.is_some(),
            simd.is_some()
        ),
    }
}

fn dro_simd_and_scalar_candidates(
    feature: &FeatureHistogram,
    node_id: u32,
    options: SplitSelectionOptions,
) -> (Option<SplitCandidate>, Option<SplitCandidate>) {
    let scalar = with_histogram_feature(feature, |view| {
        CpuBackend::best_split_for_feature_inner(
            view,
            node_id,
            options,
            GainStrategy::Standard,
            None,
        )
    });
    let simd = with_histogram_feature(feature, |view| {
        crate::dro_scan::best_split_dro_numeric_simd(view, node_id, options)
    });
    assert_dro_split_candidates_match(scalar.as_ref(), simd.as_ref());
    (scalar, simd)
}

#[test]
fn dro_simd_matches_scalar_across_bin_counts_radii_regularization_and_missing_directions() {
    for &bin_count in &[16_usize, 64, 255] {
        for seed in 0..4_u32 {
            let missing_bin_index = if seed % 2 == 0 {
                bin_count - 1
            } else {
                bin_count
            };
            let feature = dro_random_feature(bin_count, seed, missing_bin_index);
            for &radius in &[0.001_f32, 0.05, 0.5] {
                for &l1_alpha in &[0.0_f32, 0.1, 1.0] {
                    let options =
                        dro_scan_options(radius, l1_alpha, 0.7, 1, 0.0, 0.0, missing_bin_index);
                    dro_simd_and_scalar_candidates(&feature, 17, options);
                }
            }
        }
    }
}

#[test]
fn dro_simd_routes_missing_mass_left_and_right_with_exact_child_statistics() {
    let make_feature = |missing_gradient: f32| FeatureHistogram {
        feature_index: 4,
        bins: vec![
            HistogramBin {
                grad_sum: 10.0,
                hess_sum: 10.0,
                grad_sq_sum: 10.0,
                count: 10,
            },
            HistogramBin {
                grad_sum: -10.0,
                hess_sum: 10.0,
                grad_sq_sum: 10.0,
                count: 10,
            },
            HistogramBin {
                grad_sum: missing_gradient,
                hess_sum: 10.0,
                grad_sq_sum: 10.0,
                count: 10,
            },
        ],
    };
    let options = dro_scan_options(0.05, 0.0, 1.0, 1, 0.0, 0.0, 2);

    let (missing_left, _) = dro_simd_and_scalar_candidates(&make_feature(10.0), 3, options);
    assert!(
        missing_left
            .as_ref()
            .expect("missing-left split")
            .default_left
    );

    let (missing_right, _) = dro_simd_and_scalar_candidates(&make_feature(-10.0), 3, options);
    assert!(
        !missing_right
            .as_ref()
            .expect("missing-right split")
            .default_left
    );
}

// Golden-reference parent-baseline invariant for the DRO scanner.
//
// The scalar/SIMD parity tests cross-check the two scanners against each other,
// but that shares a blind spot: a parent-term regression applied to *both*
// paths would still pass.  This test instead pins the DRO SIMD gain to an
// independent `alloygbm_core::leaf_gain_term` reference whose parent term is
// computed from the node's OWN aggregates — never `eff(left) + eff(right)` —
// and proves that the sum-of-children baseline is measurably different.  Under
// DRO's non-linear shrinkage the two diverge (they coincide only for a linear
// leaf transform), so this guards the invariant for the DRO path and the
// upcoming PL work.  Mirrors `morph_parent_baseline_matches_standard_leaf_gain_*`.
#[test]
fn dro_simd_parent_baseline_matches_core_leaf_gain_not_sum_of_children() {
    use alloygbm_core::{DroConfig, DroMetric, leaf_effective_gradient, leaf_gain_term};

    // Two data bins whose per-side variances differ enough that DRO shrinkage
    // makes eff(parent) != eff(l) + eff(r) while leaving all three effective
    // gradients clearly nonzero — so the test is sensitive to *any* parent
    // miscalculation, not only the exact sum-of-children value.
    let feature = FeatureHistogram {
        feature_index: 7,
        bins: vec![
            HistogramBin {
                grad_sum: 8.0,
                hess_sum: 4.0,
                grad_sq_sum: 21.6,
                count: 40,
            },
            HistogramBin {
                grad_sum: 1.0,
                hess_sum: 4.0,
                grad_sq_sum: 4.025,
                count: 40,
            },
        ],
    };
    let (radius, l1, l2) = (0.1_f32, 0.0_f32, 0.7_f32);
    let dro = DroConfig {
        radius,
        metric: DroMetric::Wasserstein,
    };
    // `missing_bin_index` past the two bins => no missing mass, single interior
    // split at threshold 0 (left = bin 0, right = bin 1).
    let options = dro_scan_options(radius, l1, l2, 1, 0.0, 0.0, 5);
    let candidate = with_histogram_feature(&feature, |view| {
        crate::dro_scan::best_split_dro_numeric_simd(view, 17, options)
    })
    .expect("dro split exists");
    assert_eq!(candidate.threshold_bin, 0);

    // Independent reference: 2*leaf_gain_term per side, parent from its own
    // aggregates. `leaf_gain_term` is `0.5 * eff^2/(h+l2+eps)`, so `2*` matches
    // the scanner's `eff^2/(h+l2+eps)` gain term exactly.
    let lgt = |g, h, gsq, c| leaf_gain_term(g, h, gsq, c, l1, l2, Some(&dro));
    let (gp, hp, gsp, cp) = (8.0_f32 + 1.0, 4.0_f32 + 4.0, 21.6_f32 + 4.025, 80_u32);
    let reference =
        2.0 * lgt(8.0, 4.0, 21.6, 40) + 2.0 * lgt(1.0, 4.0, 4.025, 40) - 2.0 * lgt(gp, hp, gsp, cp);
    assert!(
        (candidate.gain - reference).abs() <= 1e-5 * reference.abs().max(1.0),
        "DRO SIMD gain must equal core::leaf_gain_term with the parent from totals: \
         got {} expected {}",
        candidate.gain,
        reference,
    );

    // The buggy sum-of-children parent baseline must differ, so this actually
    // locks out the regression rather than tautologically passing.
    let eff = |g, gsq, c| leaf_effective_gradient(g, gsq, c, l1, Some(&dro));
    let buggy_parent = eff(8.0, 21.6, 40) + eff(1.0, 4.025, 40);
    let buggy = 2.0 * lgt(8.0, 4.0, 21.6, 40) + 2.0 * lgt(1.0, 4.0, 4.025, 40)
        - buggy_parent * buggy_parent / (hp + l2 + 1e-6);
    assert!(
        (reference - buggy).abs() > 1e-4,
        "fixture must distinguish the sum-of-children parent regression",
    );
}

#[test]
fn dro_simd_handles_tail_lengths_zero_variance_and_cancellation() {
    for tail in 1..=3_usize {
        let bin_count = 4 + tail;
        let feature = dro_random_feature(bin_count, tail as u32 + 40, bin_count);
        dro_simd_and_scalar_candidates(
            &feature,
            19,
            dro_scan_options(0.05, 0.1, 1.0, 1, 0.0, 0.0, bin_count),
        );
    }

    let cancellation = FeatureHistogram {
        feature_index: 5,
        bins: vec![
            HistogramBin {
                grad_sum: 1_000.0,
                hess_sum: 4.0,
                grad_sq_sum: 250_000.0,
                count: 4,
            },
            HistogramBin {
                grad_sum: -800.0,
                hess_sum: 4.0,
                grad_sq_sum: 160_000.0,
                count: 4,
            },
            HistogramBin {
                grad_sum: 200.0,
                hess_sum: 4.0,
                grad_sq_sum: 10_000.0,
                count: 4,
            },
            HistogramBin {
                grad_sum: 0.0,
                hess_sum: 4.0,
                grad_sq_sum: 0.0,
                count: 4,
            },
            HistogramBin {
                grad_sum: 0.0,
                hess_sum: 0.0,
                grad_sq_sum: 0.0,
                count: 0,
            },
        ],
    };
    dro_simd_and_scalar_candidates(
        &cancellation,
        23,
        dro_scan_options(0.5, 1.0, 2.0, 2, 0.5, 0.001, 5),
    );
}

#[test]
fn dro_simd_applies_minimum_constraints_and_rejects_invalid_edges() {
    let feature = FeatureHistogram {
        feature_index: 6,
        bins: vec![
            HistogramBin {
                grad_sum: 3.0,
                hess_sum: 1.0,
                grad_sq_sum: 9.0,
                count: 1,
            },
            HistogramBin {
                grad_sum: -1.0,
                hess_sum: 1.0,
                grad_sq_sum: 1.0,
                count: 1,
            },
            HistogramBin {
                grad_sum: -2.0,
                hess_sum: 1.0,
                grad_sq_sum: 4.0,
                count: 10,
            },
        ],
    };
    let (_, simd) = dro_simd_and_scalar_candidates(
        &feature,
        29,
        dro_scan_options(0.05, 0.0, 1.0, 2, 0.0, 0.0, 3),
    );
    let split = simd.expect("the middle split meets the row minimum");
    assert!(
        split.threshold_bin < 2,
        "the final edge threshold must be rejected"
    );

    let (_, no_rows) = dro_simd_and_scalar_candidates(
        &feature,
        29,
        dro_scan_options(0.05, 0.0, 1.0, 20, 0.0, 0.0, 3),
    );
    assert!(no_rows.is_none());

    let (_, no_hessian) = dro_simd_and_scalar_candidates(
        &feature,
        29,
        dro_scan_options(0.05, 0.0, 1.0, 1, 1.1, 0.0, 3),
    );
    assert!(no_hessian.is_none());

    let (_, no_leaf_magnitude) = dro_simd_and_scalar_candidates(
        &feature,
        29,
        dro_scan_options(0.05, 0.0, 1.0, 1, 0.0, 100.0, 3),
    );
    assert!(no_leaf_magnitude.is_none());
}

#[test]
fn dro_simd_keeps_row_minimum_exact_above_f32_precision_limit() {
    let feature = FeatureHistogram {
        feature_index: 21,
        bins: vec![
            HistogramBin {
                grad_sum: 100.0,
                hess_sum: 16_777_216.0,
                grad_sq_sum: 10_000.0,
                count: 16_777_216,
            },
            HistogramBin {
                grad_sum: 0.0,
                hess_sum: 1.0,
                grad_sq_sum: 0.0,
                count: 1,
            },
            HistogramBin {
                grad_sum: -100.0,
                hess_sum: 16_777_217.0,
                grad_sq_sum: 10_000.0,
                count: 16_777_217,
            },
        ],
    };
    let options = dro_scan_options(0.05, 0.0, 1.0, 16_777_217, 0.0, 0.0, 3);

    let (scalar, simd) = dro_simd_and_scalar_candidates(&feature, 23, options);
    let scalar = scalar.expect("exact row minimum should leave one valid threshold");
    assert_eq!(scalar.threshold_bin, 1);
    assert_dro_split_candidates_match(Some(&scalar), simd.as_ref());
}

#[test]
fn dro_simd_masks_non_finite_gain_and_requires_gradient_square_plane() {
    let non_finite = FeatureHistogram {
        feature_index: 7,
        bins: vec![
            HistogramBin {
                grad_sum: 1.0,
                hess_sum: -1e-6,
                grad_sq_sum: 1.0,
                count: 1,
            },
            HistogramBin {
                grad_sum: -1.0,
                hess_sum: 1.0,
                grad_sq_sum: 1.0,
                count: 5,
            },
            HistogramBin {
                grad_sum: 0.2,
                hess_sum: 1.0,
                grad_sq_sum: 0.2,
                count: 5,
            },
        ],
    };
    dro_simd_and_scalar_candidates(
        &non_finite,
        31,
        dro_scan_options(0.05, 0.0, 0.0, 1, -1.0, 0.0, 3),
    );

    let bundle = HistogramBundle::from_feature_histograms(0, vec![non_finite], false)
        .expect("histogram without gradient-square plane");
    let view = bundle
        .feature(0)
        .expect("feature without gradient-square plane");
    assert!(
        crate::dro_scan::best_split_dro_numeric_simd(
            view,
            31,
            dro_scan_options(0.05, 0.0, 0.0, 1, 0.0, 0.0, 3),
        )
        .is_none()
    );
}

#[test]
fn dro_simd_nested_rayon_calls_keep_thread_local_scratch_isolated() {
    let features = (0..16_u32)
        .map(|feature_index| dro_random_feature(17, feature_index + 100, 17))
        .map(|mut feature| {
            feature.feature_index %= 16;
            feature
        })
        .collect::<Vec<_>>();
    let histograms = HistogramBundle::from_feature_histograms(7, features, true)
        .expect("DRO nested parallel histogram fixture");
    let options = dro_scan_options(0.05, 0.1, 0.5, 1, 0.0, 0.0, 17);
    let expected = histograms
        .features()
        .filter_map(|view| {
            CpuBackend::best_split_for_feature_inner(
                view,
                histograms.node_id,
                options,
                GainStrategy::Standard,
                None,
            )
        })
        .reduce(|left, right| {
            if gain_materially_exceeds(right.gain, left.gain) {
                right
            } else {
                left
            }
        });

    let nested_histograms = histograms.clone();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("DRO nested split test pool");
    let actual = pool.install(|| {
        CpuBackend::best_split_with_options_internal(
            &nested_histograms,
            options,
            &[],
            &[],
            None,
            None,
        )
    });
    assert_dro_split_candidates_match(expected.as_ref(), actual.as_ref());
}

#[test]
fn dro_routing_uses_dedicated_numeric_scanner_and_radius_zero_uses_standard_simd() {
    let feature = dro_random_feature(32, 91, 31);
    let active = dro_scan_options(0.05, 0.1, 0.5, 1, 0.0, 0.0, 31);
    let active_production = with_histogram_feature(&feature, |view| {
        CpuBackend::best_split_for_feature(view, 11, active, None)
    });
    let active_simd = with_histogram_feature(&feature, |view| {
        crate::dro_scan::best_split_dro_numeric_simd(view, 11, active)
    });
    assert_dro_split_candidates_match(active_simd.as_ref(), active_production.as_ref());

    let radius_zero = dro_scan_options(0.0, 0.1, 0.5, 1, 0.0, 0.0, 31);
    let routed = with_histogram_feature(&feature, |view| {
        CpuBackend::best_split_for_feature(view, 11, radius_zero, None)
    });
    let standard_simd = with_histogram_feature(&feature, |view| {
        CpuBackend::best_split_for_feature_standard_simd(view, 11, radius_zero)
    });
    assert_split_candidates_match(routed.as_ref(), standard_simd.as_ref());
}

#[test]
fn dro_factor_and_morph_combinations_retain_scalar_fallbacks() {
    let mut feature = dro_random_feature(8, 113, 7);
    feature.feature_index = 0;
    let options = dro_scan_options(0.05, 0.1, 0.5, 1, 0.0, 0.0, 7);
    let matrix = sample_binned_matrix();
    let exposures = FactorExposureMatrix::new(4, 1, vec![1.0, 1.0, -1.0, -1.0])
        .expect("factor exposure fixture");
    let node = sample_node();
    let factor_context = FactorSplitContext {
        binned_matrix: &matrix,
        exposures: &exposures,
        row_indices: &node.row_indices,
        factor_penalty: 0.1,
        benchmark: None,
        validated: false,
    };
    let factor_routed = with_histogram_feature(&feature, |view| {
        CpuBackend::best_split_for_feature(view, 13, options, Some(&factor_context))
    });
    let factor_scalar = with_histogram_feature(&feature, |view| {
        CpuBackend::best_split_for_feature_inner(
            view,
            13,
            options,
            GainStrategy::Standard,
            Some(&factor_context),
        )
    });
    assert_dro_split_candidates_match(factor_scalar.as_ref(), factor_routed.as_ref());

    let config = alloygbm_core::MorphConfig {
        morph_warmup_iters: 0,
        ..alloygbm_core::MorphConfig::default()
    };
    let morph = MorphContext {
        iteration: 20,
        total_iterations: 100,
        grad_mean: 0.0,
        grad_std: 1.0,
        config,
        precomputed: alloygbm_core::MorphPrecomputed::for_iteration(20, 100, &config),
    };
    let morph_routed = with_histogram_feature(&feature, |view| {
        CpuBackend::best_split_morph_numeric_feature(view, 13, &options, &morph, None)
    });
    let morph_scalar = with_histogram_feature(&feature, |view| {
        CpuBackend::best_split_for_feature_inner(
            view,
            13,
            options,
            GainStrategy::Morph(&morph),
            None,
        )
    });
    assert_dro_split_candidates_match(morph_scalar.as_ref(), morph_routed.as_ref());
}

#[test]
fn dro_categorical_production_dispatch_retains_scalar_fallback() {
    use alloygbm_engine::CategoricalFeatureInfo;

    let feature = FeatureHistogram {
        feature_index: 0,
        bins: vec![
            HistogramBin {
                grad_sum: -4.0,
                hess_sum: 2.0,
                grad_sq_sum: 8.0,
                count: 20,
            },
            HistogramBin {
                grad_sum: -3.0,
                hess_sum: 2.0,
                grad_sq_sum: 4.5,
                count: 20,
            },
            HistogramBin {
                grad_sum: 3.0,
                hess_sum: 2.0,
                grad_sq_sum: 4.5,
                count: 20,
            },
            HistogramBin {
                grad_sum: 4.0,
                hess_sum: 2.0,
                grad_sq_sum: 8.0,
                count: 20,
            },
            HistogramBin {
                grad_sum: 0.75,
                hess_sum: 1.0,
                grad_sq_sum: 0.75 * 0.75,
                count: 3,
            },
        ],
    };
    let histograms = HistogramBundle::from_feature_histograms(0, vec![feature.clone()], true)
        .expect("valid categorical DRO histogram bundle");
    let options = SplitSelectionOptions {
        l2_lambda: 0.7,
        l1_alpha: 0.25,
        min_child_hessian: 0.0,
        min_rows_per_leaf: 1,
        min_leaf_magnitude: 0.05,
        dro_config: Some(alloygbm_core::DroConfig {
            radius: 0.05,
            metric: alloygbm_core::DroMetric::Wasserstein,
        }),
        missing_bin_index: 4,
        ..SplitSelectionOptions::default()
    };
    let categorical_features = [CategoricalFeatureInfo {
        feature_index: 0,
        num_categories: 4,
    }];

    let scalar = with_histogram_feature(&feature, |view| {
        CpuBackend::best_split_for_categorical_feature(view, 0, options, 4, None)
    });
    let production = CpuBackend::best_split_with_options_internal(
        &histograms,
        options,
        &[],
        &categorical_features,
        None,
        None,
    );

    assert_split_candidates_match(scalar.as_ref(), production.as_ref());
    let scalar = scalar.expect("categorical DRO oracle should produce a split");
    let production = production.expect("categorical DRO production dispatch should split");
    assert!(production.is_categorical);
    assert_eq!(scalar.categorical_bitset, production.categorical_bitset);
}

#[test]
fn histogram_kernels_index_gathered_gradients_by_position() {
    // The histogram kernels take gradients already gathered into the node's
    // row order, so they index by position in `row_indices` rather than by
    // row. The fixture uses a scattered row list: with a contiguous `0..n`
    // node -- which every other kernel test here uses -- position and row
    // index coincide and a kernel that confused them would still pass.
    let row_count = 16usize;
    let feature_count = 3usize;
    let max_bin = 3u16;
    let bins = (0..row_count * feature_count)
        .map(|cell| ((cell * 7 + cell / 3) % (max_bin as usize + 1)) as u8)
        .collect::<Vec<_>>();
    let matrix =
        BinnedMatrix::new(row_count, feature_count, max_bin, bins).expect("binned matrix is valid");
    let gradients = (0..row_count)
        .map(|row| {
            GradientPair::new(row as f32 * 1.5 - 4.0, 1.0 + row as f32 * 0.25)
                .expect("gradient pair is finite")
        })
        .collect::<Vec<_>>();
    let node = NodeSlice::new(0, vec![1, 4, 7, 11, 13]).expect("node indices are valid");
    assert!(
        node.row_indices
            .iter()
            .enumerate()
            .any(|(position, &row)| position as u32 != row),
        "fixture must use rows whose positions differ from their indices"
    );

    let bin_count = max_bin as usize + 1;
    let node_gradients = CpuBackend::gather_node_gradients(&gradients, &node.row_indices);

    let mut gathered_arena = HistogramArena::new(feature_count, bin_count, true);
    CpuBackend::build_tile_histograms_per_feature::<true>(
        &matrix,
        &node_gradients,
        &node,
        0,
        feature_count,
        None,
        &mut gathered_arena,
    );
    let gathered = gathered_arena.to_bundle(0, 0).expect("gathered bundle");

    // Reference: the row-indexed oracle kernel, which looks up `gradients[row]`
    // directly and so is independent of the gather.
    let mut reference_arena = HistogramArena::new(feature_count, bin_count, true);
    CpuBackend::build_tile_histograms_row_first(
        &matrix,
        &gradients,
        &node,
        0,
        feature_count,
        &mut reference_arena,
    );
    let reference = reference_arena.to_bundle(0, 0).expect("reference bundle");
    assert_eq!(
        gathered, reference,
        "gathering gradients into node order must not change the histogram"
    );

    // Confirm the fixture is sharp enough to detect the mix-up it guards
    // against: feeding the row-indexed array to a position-indexing kernel
    // must produce a different histogram.
    let mut mismatched_arena = HistogramArena::new(feature_count, bin_count, true);
    CpuBackend::build_tile_histograms_per_feature::<true>(
        &matrix,
        &gradients,
        &node,
        0,
        feature_count,
        None,
        &mut mismatched_arena,
    );
    let mismatched = mismatched_arena.to_bundle(0, 0).expect("mismatched bundle");
    assert_ne!(
        mismatched, reference,
        "fixture cannot distinguish position indexing from row indexing"
    );
}

/// Sparse histograms (most bins empty, as in deep nodes and low-cardinality
/// features) exercise the pruned standard scan: empty-bin runs, float residue
/// left in count-zero bins by histogram subtraction, `-0.0` sums, and nodes
/// with and without missing rows. The pruned SIMD scan must choose exactly
/// the split the unpruned scalar scan chooses.
#[test]
fn pruned_standard_scan_matches_scalar_on_sparse_histograms() {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let missing_bin_index = 255;
    let option_sets = [
        make_options(0.0, 0.0, 0.0, 0.0, missing_bin_index),
        make_options(0.0, 1.0, 1e-3, 0.0, missing_bin_index),
        make_options(0.3, 2.0, 0.0, 0.01, missing_bin_index),
    ];
    for case in 0..400 {
        let occupancy = [2_u64, 5, 15, 60][case % 4];
        let bins = (0..256)
            .map(|index| {
                let roll = next() % 100;
                let (grad_sum, hess_sum, count) = if index == missing_bin_index {
                    if case % 3 == 0 {
                        (0.0, 0.0, 0)
                    } else {
                        let count = 1 + (next() % 4) as u32;
                        ((next() % 1000) as f32 / 250.0 - 2.0, count as f32, count)
                    }
                } else if roll < occupancy {
                    let count = 1 + (next() % 6) as u32;
                    (
                        (next() % 2000) as f32 / 500.0 - 2.0,
                        count as f32 * 0.25,
                        count,
                    )
                } else if roll < occupancy + 2 {
                    // Subtraction residue: no rows, tiny nonzero sums.
                    (1e-7 * ((next() % 3) as f32 - 1.0), 1e-8, 0)
                } else if roll < occupancy + 3 {
                    (-0.0, -0.0, 0)
                } else {
                    (0.0, 0.0, 0)
                };
                HistogramBin {
                    grad_sum,
                    hess_sum,
                    grad_sq_sum: 0.0,
                    count,
                }
            })
            .collect();
        let feature = FeatureHistogram {
            feature_index: 0,
            bins,
        };
        for options in option_sets {
            standard_simd_and_scalar_candidates(&feature, options);
        }
    }
}

/// A node whose only non-missing rows share one bin can still split missing
/// from non-missing; bin 0 (left side empty) must stay a candidate even when
/// it is itself empty.
#[test]
fn pruned_standard_scan_keeps_missing_only_threshold() {
    let mut bins = vec![
        HistogramBin {
            grad_sum: 0.0,
            hess_sum: 0.0,
            grad_sq_sum: 0.0,
            count: 0,
        };
        256
    ];
    bins[40] = HistogramBin {
        grad_sum: 4.0,
        hess_sum: 4.0,
        grad_sq_sum: 0.0,
        count: 4,
    };
    bins[255] = HistogramBin {
        grad_sum: -3.0,
        hess_sum: 3.0,
        grad_sq_sum: 0.0,
        count: 3,
    };
    let feature = FeatureHistogram {
        feature_index: 0,
        bins,
    };
    let options = make_options(0.0, 0.0, 0.0, 0.0, 255);
    let (_, simd) = standard_simd_and_scalar_candidates(&feature, options);
    let split = simd.expect("missing-vs-present split");
    assert_eq!(split.left_stats.row_count + split.right_stats.row_count, 7);
    assert!(split.left_stats.row_count == 3 || split.right_stats.row_count == 3);
}

/// Histograms of features with a dominant bin, built by skipping that bin
/// (and, for small row lists, by walking the feature's other rows), against
/// direct per-row sums: counts and every other bin match exactly, and the
/// dominant bin matches up to the rounding of its subtraction.
#[test]
fn dominant_bin_histograms_match_direct_sums() {
    let rows = 2_000;
    let feature_count = 3;
    let mut bins = Vec::with_capacity(rows * feature_count);
    for row in 0..rows {
        // Sparse: 95% bin 0. Dense: no dominant bin. Mostly missing.
        bins.push(if row % 20 == 3 {
            1 + (row % 4) as u8
        } else {
            0
        });
        bins.push((row % 17) as u8);
        bins.push(if row % 10 == 7 {
            (row % 5) as u8
        } else {
            MISSING_BIN_U8
        });
    }
    let matrix = BinnedMatrix::new(rows, feature_count, u16::from(MISSING_BIN_U8), bins.clone())
        .expect("matrix");
    assert_eq!(
        matrix.dominant_bins(),
        &[Some(0), None, Some(u16::from(MISSING_BIN_U8))]
    );
    assert_eq!(matrix.non_dominant_rows(0).len(), rows / 20);
    assert!(
        matrix
            .non_dominant_rows(0)
            .windows(2)
            .all(|pair| pair[0] < pair[1])
    );
    assert!(matrix.non_dominant_rows(1).is_empty());

    let gradients = (0..rows)
        .map(|row| GradientPair::new((row as f32 * 0.37).sin(), 0.5 + (row % 7) as f32 * 0.1))
        .collect::<Result<Vec<_>, _>>()
        .expect("gradients");
    // Large row lists walk the sparse features' other rows (100 and 200 of
    // them); the last, ~100-row list is too small for that and skips the
    // dominant bin while reading every row.
    for node_rows in [
        (0..rows as u32).collect::<Vec<_>>(),
        (0..rows as u32).step_by(3).collect(),
        (0..rows as u32).filter(|row| row % 97 < 5).collect(),
    ] {
        let node = NodeSlice::new(0, node_rows.clone()).expect("node");
        let histograms = CpuBackend
            .build_histograms(
                &matrix,
                &gradients,
                &node,
                &[FeatureTile::new(0, feature_count as u32).expect("tile")],
            )
            .expect("histograms");
        for (feature, view) in histograms.features().enumerate() {
            let slots = view.len();
            let mut grad = vec![0.0_f32; slots];
            let mut hess = vec![0.0_f32; slots];
            let mut count = vec![0_u32; slots];
            for &row in &node_rows {
                let bin = usize::from(bins[row as usize * feature_count + feature]);
                let slot = bin.min(slots - 1);
                grad[slot] += gradients[row as usize].grad;
                hess[slot] += gradients[row as usize].hess;
                count[slot] += 1;
            }
            assert_eq!(view.counts(), count.as_slice(), "feature {feature} counts");
            for slot in 0..slots {
                assert!((view.grad_sums()[slot] - grad[slot]).abs() <= 1e-3);
                assert!((view.hess_sums()[slot] - hess[slot]).abs() <= 1e-3);
            }
        }
    }
}

#[test]
fn split_noise_lets_close_features_take_turns_but_keeps_true_gains() {
    use alloygbm_engine::SplitNoise;

    // Two features with the same two-bin shape; feature 0's split is
    // slightly stronger.
    let feature = |feature_index: u32, edge: f32| FeatureHistogram {
        feature_index,
        bins: vec![
            HistogramBin {
                grad_sum: -edge,
                hess_sum: 10.0,
                grad_sq_sum: edge * edge,
                count: 10,
            },
            HistogramBin {
                grad_sum: edge,
                hess_sum: 10.0,
                grad_sq_sum: edge * edge,
                count: 10,
            },
        ],
    };
    let options = SplitSelectionOptions {
        missing_bin_index: 255,
        ..SplitSelectionOptions::default()
    };
    let mut wins = [0_usize; 2];
    for node_id in 0..200_u32 {
        let histograms = HistogramBundle::from_feature_histograms(
            node_id,
            vec![feature(0, 5.0), feature(1, 4.9)],
            true,
        )
        .expect("valid bundle");
        let plain = CpuBackend::best_split_with_options_internal(
            &histograms,
            options,
            &[],
            &[],
            None,
            None,
        )
        .expect("split");
        assert_eq!(plain.feature_index, 0);
        let noisy = CpuBackend::best_split_with_options_internal(
            &histograms,
            options,
            &[],
            &[],
            None,
            SplitNoise::new(0.5, 42),
        )
        .expect("split");
        wins[noisy.feature_index as usize] += 1;
        // The winner reports its own, un-noised gain.
        let reference = CpuBackend::best_split_with_options_internal(
            &HistogramBundle::from_feature_histograms(
                node_id,
                vec![feature(
                    noisy.feature_index,
                    if noisy.feature_index == 0 { 5.0 } else { 4.9 },
                )],
                true,
            )
            .expect("valid bundle"),
            options,
            &[],
            &[],
            None,
            None,
        )
        .expect("split");
        assert_eq!(noisy.gain, reference.gain);
    }
    assert!(wins[0] > 50 && wins[1] > 50, "wins {wins:?}");
}

/// Quantized-gradient histograms against direct per-row sums of the
/// dequantized levels: counts exact, sums equal up to float rounding, for
/// sparse (dominant-bin) features, small and large nodes (plain and
/// interleaved kernels), constant and varying Hessians, and bundled matrices
/// (which take the float fallback).
#[test]
fn quantized_histograms_match_dequantized_level_sums() {
    use alloygbm_engine::QuantizedGradients;

    let rows = 3_000;
    let feature_count = 3;
    let mut bins = Vec::with_capacity(rows * feature_count);
    let mut exclusive_bins = Vec::with_capacity(rows * 2);
    for row in 0..rows {
        // Sparse with a dominant bin, dense, and mostly missing.
        bins.push(if row % 20 == 3 {
            1 + (row % 4) as u8
        } else {
            0
        });
        bins.push((row % 17) as u8);
        bins.push(if row % 10 == 7 {
            (row % 5) as u8
        } else {
            MISSING_BIN_U8
        });
        // Two mutually exclusive sparse features, which bundle.
        exclusive_bins.push(if row % 20 == 3 {
            1 + (row % 4) as u8
        } else {
            0
        });
        exclusive_bins.push(if row % 20 == 11 {
            1 + (row % 3) as u8
        } else {
            0
        });
    }
    let matrix =
        BinnedMatrix::new(rows, feature_count, u16::from(MISSING_BIN_U8), bins).expect("matrix");
    let exclusive = BinnedMatrix::new(rows, 2, 4, exclusive_bins).expect("matrix");
    let map = discover_exact_feature_bundles(&exclusive, &[false; 2]).expect("bundle map");
    let bundled = exclusive
        .with_exact_feature_bundles(map)
        .expect("bundled matrix");
    assert!(bundled.feature_bundle_map().is_some());

    let varying = (0..rows)
        .map(|row| GradientPair::new((row as f32 * 0.37).sin(), 0.5 + (row % 7) as f32 * 0.1))
        .collect::<Result<Vec<_>, _>>()
        .expect("gradients");
    let constant = (0..rows)
        .map(|row| GradientPair::new((row as f32 * 0.11).cos() * 3.0, 1.0))
        .collect::<Result<Vec<_>, _>>()
        .expect("gradients");
    for (gradients, bits) in [
        (&varying, 4_u8),
        (&varying, 2),
        (&constant, 4),
        (&constant, 8),
    ] {
        let quantized = QuantizedGradients::quantize(gradients, bits, 17).expect("quantize");
        assert_eq!(
            quantized.constant_hess(),
            std::ptr::eq(gradients, &constant)
        );
        let levels = quantized.dequantize_all();
        for node_rows in [
            (0..rows as u32).collect::<Vec<_>>(),
            (0..rows as u32).step_by(3).collect(),
            (0..rows as u32).filter(|row| row % 97 < 5).collect(),
            vec![5, 9, 400],
        ] {
            let node = NodeSlice::new(0, node_rows.clone()).expect("node");
            for (matrix, execution) in [
                (&matrix, HistogramExecution::Sequential),
                (&matrix, HistogramExecution::Parallel),
                (&bundled, HistogramExecution::Sequential),
            ] {
                let tile = [FeatureTile::new(0, matrix.feature_count as u32).expect("tile")];
                let histograms = CpuBackend
                    .build_histograms_quantized(matrix, &quantized, &node, &tile, execution)
                    .expect("quantized histograms");
                let expected = CpuBackend
                    .build_histograms(matrix, &levels, &node, &tile)
                    .expect("float histograms");
                assert_eq!(histograms.feature_count(), expected.feature_count());
                for (view, want) in histograms.features().zip(expected.features()) {
                    assert_eq!(view.feature_index(), want.feature_index());
                    assert_eq!(view.counts(), want.counts());
                    for (got, want) in view
                        .grad_sums()
                        .iter()
                        .zip(want.grad_sums())
                        .chain(view.hess_sums().iter().zip(want.hess_sums()))
                    {
                        assert!(
                            (got - want).abs() <= 1e-4 * (1.0 + want.abs()),
                            "bits {bits}: {got} vs {want}"
                        );
                    }
                }
            }
        }
    }
}

/// Training with quantized gradients stays close to float training, is
/// reproducible, and a different seed draws different rounding.
#[test]
fn quantized_gradient_training_is_reproducible_and_close_to_float() {
    let rows = 4_000;
    let features = 6;
    let mut values = Vec::with_capacity(rows * features);
    let mut targets = Vec::with_capacity(rows);
    for row in 0..rows {
        let x = (0..features)
            .map(|feature| ((row * (feature + 3) * 7919) % 1000) as f32 / 500.0 - 1.0)
            .collect::<Vec<_>>();
        targets.push(2.0 * x[0] + (3.0 * x[1]).sin() + x[2] * x[3]);
        values.extend(x);
    }
    let bins = values
        .iter()
        .map(|value| (((value + 1.0) * 31.9) as u8).min(63))
        .collect::<Vec<_>>();
    let matrix = BinnedMatrix::new(rows, features, 63, bins).expect("matrix");
    let dataset = TrainingDataset {
        matrix: DatasetMatrix::new(rows, features, values).expect("dataset matrix"),
        targets,
        sample_weights: None,
        time_index: None,
        group_id: None,
        factor_exposures: None,
    };
    let fit = |quantized_grad_bits: Option<u8>, seed: u64| {
        let params = TrainParams {
            learning_rate: 0.1,
            max_depth: 5,
            seed,
            quantized_grad_bits,
            ..TrainParams::default()
        };
        let trainer = Trainer::new(params).expect("trainer");
        let controls = trainer
            .iteration_controls_for_policy(&dataset, &matrix, 60, TrainingPolicyMode::Manual)
            .expect("controls");
        trainer
            .fit_iterations_with_summary(
                &dataset,
                &matrix,
                &CpuBackend,
                &SquaredErrorObjective,
                controls,
            )
            .expect("fit")
    };
    let float = fit(None, 1);
    let quantized = fit(Some(4), 1);
    let again = fit(Some(4), 1);
    let other_seed = fit(Some(4), 2);
    let final_loss = |summary: &alloygbm_engine::IterationRunSummary| {
        *summary.loss_per_completed_round.last().expect("rounds")
    };
    assert_eq!(final_loss(&quantized), final_loss(&again));
    assert_ne!(final_loss(&quantized), final_loss(&other_seed));
    let ratio = final_loss(&quantized) / final_loss(&float);
    assert!(
        (0.8..1.25).contains(&ratio),
        "quantized {} vs float {}",
        final_loss(&quantized),
        final_loss(&float)
    );
}

#[test]
fn era_splitting_prefers_persistent_feature_over_regime_spike() {
    use alloygbm_core::{EraSplitConfig, EraSplitMode};
    use alloygbm_engine::EraSplitContext;

    let num_eras = 10_usize;
    let rows_per_era = 20_usize;
    let rows = num_eras * rows_per_era;
    let features = 2_usize;
    let mut bins = Vec::with_capacity(rows * features);
    let mut gradients = Vec::with_capacity(rows);
    let mut eras = Vec::with_capacity(rows);
    for era in 0..num_eras {
        let f0_eff = if era == 0 { 50.0_f32 } else { -2.0_f32 };
        let f1_eff = 2.2_f32;
        for r in 0..rows_per_era {
            let f0 = if (r % 2) == 0 { 0_u8 } else { 1_u8 };
            let f1 = if ((r / 2) % 2) == 0 { 0_u8 } else { 1_u8 };
            let y =
                (if f0 == 1 { f0_eff } else { -f0_eff }) + (if f1 == 1 { f1_eff } else { -f1_eff });
            bins.push(f0);
            bins.push(f1);
            gradients.push(GradientPair {
                grad: -y,
                hess: 1.0,
            });
            eras.push(era as u8);
        }
    }
    let matrix = BinnedMatrix::new(rows, features, 1, bins).expect("matrix");
    let row_indices = (0..rows as u32).collect::<Vec<_>>();
    let node = NodeSlice::new(0, row_indices.clone()).expect("node");
    let tiles = vec![FeatureTile::new(0, features as u32).expect("tile")];
    let hist = CpuBackend
        .build_histograms(&matrix, &gradients, &node, &tiles)
        .expect("hist");
    let options = SplitSelectionOptions::default();

    // Standard pooled split picks feature 0 (pooled effect +3.2 vs +2.2).
    let standard = CpuBackend
        .best_split_with_options(&hist, options, &[], &[])
        .expect("standard")
        .expect("split");
    assert_eq!(standard.feature_index, 0);

    // Directional, directional_gain, and boltzmann(beta=-2.0) pick feature 1.
    for (mode, beta) in [
        (EraSplitMode::Directional, 0.0),
        (EraSplitMode::DirectionalGain, 0.0),
        (EraSplitMode::Boltzmann, -2.0),
    ] {
        let ctx = EraSplitContext {
            binned_matrix: &matrix,
            gradients: &gradients,
            row_indices: &row_indices,
            era_buckets: &eras,
            num_buckets: num_eras,
            config: EraSplitConfig {
                mode,
                max_buckets: 64,
                min_active_eras: 2,
                boltzmann_beta: beta,
                directional_power: 1.0,
                ..EraSplitConfig::default()
            },
            min_split_gain: 0.0,
            monotone_constraints: &[],
        };
        let split = CpuBackend
            .best_split_era(&hist, options, &[], &[], &ctx, None)
            .expect("era split")
            .expect("split found");
        assert_eq!(
            split.feature_index, 1,
            "mode {:?} (beta={beta}) should prefer persistent feature 1",
            mode
        );
    }

    // Mean mode is also valid and dominated by era 0 spike (picks feature 0).
    let mean_ctx = EraSplitContext {
        binned_matrix: &matrix,
        gradients: &gradients,
        row_indices: &row_indices,
        era_buckets: &eras,
        num_buckets: num_eras,
        config: EraSplitConfig {
            mode: EraSplitMode::Mean,
            max_buckets: 64,
            min_active_eras: 2,
            boltzmann_beta: 0.0,
            directional_power: 1.0,
            ..EraSplitConfig::default()
        },
        min_split_gain: 0.0,
        monotone_constraints: &[],
    };
    let mean_split = CpuBackend
        .best_split_era(&hist, options, &[], &[], &mean_ctx, None)
        .expect("mean era split")
        .expect("split found");
    assert_eq!(mean_split.feature_index, 0);

    // Boltzmann(beta=0.0) reduces exactly to Mean.
    let boltz0_ctx = EraSplitContext {
        config: EraSplitConfig {
            mode: EraSplitMode::Boltzmann,
            boltzmann_beta: 0.0,
            ..mean_ctx.config
        },
        ..mean_ctx
    };
    let boltz0_split = CpuBackend
        .best_split_era(&hist, options, &[], &[], &boltz0_ctx, None)
        .expect("boltzmann beta=0")
        .expect("split found");
    assert_eq!(boltz0_split.feature_index, mean_split.feature_index);
    assert_eq!(boltz0_split.threshold_bin, mean_split.threshold_bin);
}

#[test]
fn era_splitting_handles_categorical_and_missing_values() {
    use alloygbm_core::{EraSplitConfig, EraSplitMode, MISSING_BIN_U8};
    use alloygbm_engine::EraSplitContext;

    let rows = 40_usize;
    let mut bins = Vec::with_capacity(rows * 2);
    let mut gradients = Vec::with_capacity(rows);
    let mut eras = Vec::with_capacity(rows);
    for era in 0..4_u8 {
        for r in 0..10_usize {
            let cat = (r % 4) as u8;
            let num = if r == 9 {
                MISSING_BIN_U8
            } else {
                (r % 2) as u8
            };
            let y = if cat == 0 || cat == 2 {
                3.0_f32
            } else {
                -3.0_f32
            } + if num == 1 || num == MISSING_BIN_U8 {
                1.0_f32
            } else {
                -1.0_f32
            };
            bins.push(cat);
            bins.push(num);
            gradients.push(GradientPair {
                grad: -y,
                hess: 1.0,
            });
            eras.push(era);
        }
    }
    let matrix = BinnedMatrix::new(rows, 2, 3, bins).expect("matrix");
    let row_indices = (0..rows as u32).collect::<Vec<_>>();
    let node = NodeSlice::new(0, row_indices.clone()).expect("node");
    let tiles = vec![FeatureTile::new(0, 2).expect("tile")];
    let hist = CpuBackend
        .build_histograms(&matrix, &gradients, &node, &tiles)
        .expect("hist");
    let cat_info = [CategoricalFeatureInfo {
        feature_index: 0,
        num_categories: 4,
    }];
    let ctx = EraSplitContext {
        binned_matrix: &matrix,
        gradients: &gradients,
        row_indices: &row_indices,
        era_buckets: &eras,
        num_buckets: 4,
        config: EraSplitConfig {
            mode: EraSplitMode::DirectionalGain,
            max_buckets: 64,
            min_active_eras: 2,
            boltzmann_beta: 0.0,
            directional_power: 1.0,
            ..EraSplitConfig::default()
        },
        min_split_gain: 0.0,
        monotone_constraints: &[],
    };
    let cat_split = CpuBackend
        .best_split_era(
            &hist,
            SplitSelectionOptions::default(),
            &[],
            &cat_info,
            &ctx,
            None,
        )
        .expect("cat era split")
        .expect("split found");
    assert!(cat_split.is_categorical);
    assert_eq!(cat_split.feature_index, 0);
    assert!(cat_split.categorical_bitset.is_some());

    // Numeric-only with missing values learns default_left=false when missing aligns with bin 1.
    let num_only_hist = CpuBackend
        .build_histograms(
            &matrix,
            &gradients,
            &node,
            &[FeatureTile::new(1, 2).unwrap()],
        )
        .expect("num hist");
    let num_split = CpuBackend
        .best_split_era(
            &num_only_hist,
            SplitSelectionOptions::default(),
            &[],
            &[],
            &ctx,
            None,
        )
        .expect("num missing era split")
        .expect("split found");
    assert!(!num_split.is_categorical);
    assert_eq!(num_split.feature_index, 1);
    assert!(!num_split.default_left);
}

#[test]
fn era_splitting_end_to_end_level_leaf_multiclass_and_determinism() {
    use alloygbm_core::{EraSplitConfig, EraSplitMode};
    use alloygbm_engine::MultiClassSoftmaxObjective;

    let rows = 120_usize;
    let features = 3_usize;
    let mut values = Vec::with_capacity(rows * features);
    let mut targets = Vec::with_capacity(rows);
    let mut mc_targets = Vec::with_capacity(rows);
    let mut eras = Vec::with_capacity(rows);
    let mut bins = Vec::with_capacity(rows * features);
    for i in 0..rows {
        let era = (i / 20) as i64;
        let x0 = ((i * 7) % 11) as f32 / 10.0;
        let x1 = ((i * 13) % 17) as f32 / 16.0;
        let x2 = ((i * 5) % 13) as f32 / 12.0;
        values.extend([x0, x1, x2]);
        bins.extend([(x0 * 10.0) as u8, (x1 * 16.0) as u8, (x2 * 12.0) as u8]);
        targets.push(2.0 * x0 - x1 + 0.3 * era as f32);
        mc_targets.push((i % 3) as f32);
        eras.push(era);
    }
    let matrix = BinnedMatrix::new(rows, features, 16, bins).expect("matrix");
    let dataset = TrainingDataset {
        matrix: DatasetMatrix::new(rows, features, values.clone()).expect("dm"),
        targets,
        sample_weights: None,
        time_index: None,
        group_id: None,
        factor_exposures: None,
    };

    // EraSplitMode::None matches default TrainParams byte-identically.
    let base_bytes = Trainer::new(TrainParams {
        max_depth: 3,
        seed: 7,
        ..TrainParams::default()
    })
    .unwrap()
    .fit_iterations(&dataset, &matrix, &CpuBackend, &SquaredErrorObjective, 5)
    .unwrap()
    .to_artifact_bytes()
    .unwrap();
    let none_bytes = Trainer::new(TrainParams {
        max_depth: 3,
        seed: 7,
        era_split_config: Some(EraSplitConfig::default()),
        ..TrainParams::default()
    })
    .unwrap()
    .fit_iterations(&dataset, &matrix, &CpuBackend, &SquaredErrorObjective, 5)
    .unwrap()
    .to_artifact_bytes()
    .unwrap();
    assert_eq!(base_bytes, none_bytes);

    // Level-wise and leaf-wise with n_jobs=1 vs n_jobs=4 are byte-identical.
    for (growth, max_leaves) in [(TreeGrowth::Level, None), (TreeGrowth::Leaf, Some(6))] {
        let params = TrainParams {
            max_depth: 4,
            max_leaves,
            tree_growth: growth,
            seed: 42,
            deterministic: true,
            era_split_config: Some(EraSplitConfig {
                mode: EraSplitMode::DirectionalGain,
                max_buckets: 8,
                min_active_eras: 2,
                boltzmann_beta: 0.0,
                directional_power: 1.5,
                ..EraSplitConfig::default()
            }),
            ..TrainParams::default()
        };
        let fit_in_threads = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                Trainer::new(params.clone())
                    .unwrap()
                    .with_era_ids(eras.clone())
                    .fit_iterations(&dataset, &matrix, &CpuBackend, &SquaredErrorObjective, 5)
                    .unwrap()
                    .to_artifact_bytes()
                    .unwrap()
            })
        };
        assert_eq!(fit_in_threads(1), fit_in_threads(4));
    }

    // Multiclass works with era splitting.
    let mc_dataset = TrainingDataset {
        matrix: DatasetMatrix::new(rows, features, values).expect("dm"),
        targets: mc_targets,
        sample_weights: None,
        time_index: Some(eras),
        group_id: None,
        factor_exposures: None,
    };
    let mc_params = TrainParams {
        max_depth: 3,
        seed: 11,
        era_split_config: Some(EraSplitConfig {
            mode: EraSplitMode::Directional,
            max_buckets: 6,
            min_active_eras: 2,
            boltzmann_beta: 0.0,
            directional_power: 1.0,
            ..EraSplitConfig::default()
        }),
        ..TrainParams::default()
    };
    let mc_trainer = Trainer::new(mc_params).unwrap();
    let mc_controls = mc_trainer
        .iteration_controls_for_policy(&mc_dataset, &matrix, 4, TrainingPolicyMode::Manual)
        .unwrap();
    let mc_summary = mc_trainer
        .fit_multiclass_iterations_with_summary(
            &mc_dataset,
            &matrix,
            &CpuBackend,
            &MultiClassSoftmaxObjective::new(3).unwrap(),
            mc_controls,
        )
        .expect("multiclass era split fit");
    assert_eq!(mc_summary.rounds_completed, 4);
}

#[test]
fn mask_in_scan_matches_filtered_bundle_bit_identically() {
    let f0 = FeatureHistogram {
        feature_index: 0,
        bins: vec![
            HistogramBin {
                grad_sum: 8.0,
                hess_sum: 2.0,
                grad_sq_sum: 32.0,
                count: 5,
            },
            HistogramBin {
                grad_sum: -8.0,
                hess_sum: 2.0,
                grad_sq_sum: 32.0,
                count: 5,
            },
        ],
    };
    let f1 = FeatureHistogram {
        feature_index: 1,
        bins: vec![
            HistogramBin {
                grad_sum: 3.0,
                hess_sum: 2.0,
                grad_sq_sum: 4.5,
                count: 5,
            },
            HistogramBin {
                grad_sum: -3.0,
                hess_sum: 2.0,
                grad_sq_sum: 4.5,
                count: 5,
            },
        ],
    };
    let f2 = FeatureHistogram {
        feature_index: 2,
        bins: vec![
            HistogramBin {
                grad_sum: 5.0,
                hess_sum: 2.0,
                grad_sq_sum: 12.5,
                count: 5,
            },
            HistogramBin {
                grad_sum: -5.0,
                hess_sum: 2.0,
                grad_sq_sum: 12.5,
                count: 5,
            },
        ],
    };
    let full = HistogramBundle::from_feature_histograms(7, vec![f0, f1.clone(), f2], true).unwrap();
    let filtered = HistogramBundle::from_feature_histograms(7, vec![f1], true).unwrap();
    let mask = [false, true, false];
    let options = make_options(0.0, 0.1, 0.0, 0.0, 2);

    let std_masked = CpuBackend
        .best_split_with_noise_and_mask(&full, options, &[], &[], None, None, Some(&mask))
        .unwrap();
    let std_filtered = CpuBackend
        .best_split_with_noise(&filtered, options, &[], &[], None, None)
        .unwrap();
    assert_eq!(std_masked, std_filtered);
    assert_eq!(std_masked.as_ref().unwrap().feature_index, 1);

    let morph = morph_test_context(40, true);
    let morph_masked = CpuBackend
        .best_split_morph_with_factor_context_and_mask(
            &full,
            options,
            &[],
            &[],
            &morph,
            None,
            Some(&mask),
        )
        .unwrap();
    let morph_filtered = CpuBackend
        .best_split_morph_with_factor_context(&filtered, options, &[], &[], &morph, None)
        .unwrap();
    assert_eq!(morph_masked, morph_filtered);
    assert_eq!(morph_masked.as_ref().unwrap().feature_index, 1);
}

/// Leaf projection writes the round's candidate predictions itself instead
/// of replaying the tree; in debug builds the trainer checks that against
/// the replay bit for bit, so this fit exercises that check on every round.
#[test]
fn benchmark_leaf_projection_candidate_matches_replay() {
    use alloygbm_engine::{BenchmarkBudget, BenchmarkOrthogonalConfig};
    const ROW_COUNT: usize = 600;
    const FEATURE_COUNT: usize = 3;
    let mut values = Vec::with_capacity(ROW_COUNT * FEATURE_COUNT);
    let mut bins = Vec::with_capacity(ROW_COUNT * FEATURE_COUNT);
    let mut targets = Vec::with_capacity(ROW_COUNT);
    let mut benchmark = Vec::with_capacity(ROW_COUNT);
    let mut eras = Vec::with_capacity(ROW_COUNT);
    for row in 0..ROW_COUNT {
        let mut feature_bins = [0_u8; FEATURE_COUNT];
        for (feature, slot) in feature_bins.iter_mut().enumerate() {
            *slot = ((row * (7 + 3 * feature) + feature * 5) % 16) as u8;
        }
        for &bin in &feature_bins {
            values.push(f32::from(bin));
            bins.push(bin);
        }
        let x0 = f32::from(feature_bins[0]);
        let x1 = f32::from(feature_bins[1]);
        targets.push(0.3 * x0 + 0.2 * x1 + ((row % 11) as f32 - 5.0) * 0.1);
        benchmark.push(x0 + ((row % 5) as f32 - 2.0) * 0.5);
        eras.push((row / 60) as i64);
    }
    let dataset = TrainingDataset {
        matrix: DatasetMatrix::new(ROW_COUNT, FEATURE_COUNT, values).expect("matrix is valid"),
        targets,
        sample_weights: None,
        time_index: None,
        group_id: None,
        factor_exposures: None,
    };
    let binned =
        BinnedMatrix::new(ROW_COUNT, FEATURE_COUNT, 15, bins).expect("binned matrix is valid");
    for (steer, budget) in [
        (false, BenchmarkBudget::Schedule(vec![0.0])),
        (true, BenchmarkBudget::Schedule(vec![0.0, 0.2])),
        (false, BenchmarkBudget::Adaptive { target_corr: 0.1 }),
    ] {
        let trainer = Trainer::new(TrainParams {
            max_depth: 4,
            ..fixture_params()
        })
        .expect("params are valid")
        .with_benchmark_orthogonal(Some(BenchmarkOrthogonalConfig {
            values: benchmark.clone(),
            column_count: 1,
            eras: Some(eras.clone()),
            leaf_projection: true,
            budget,
            steer_gradients: steer,
            split_penalty: Vec::new(),
        }));
        let model = trainer
            .fit_iterations(&dataset, &binned, &CpuBackend, &SquaredErrorObjective, 8)
            .expect("training succeeds");
        assert!(!model.stumps.is_empty());
    }
}

#[test]
fn factor_context_pruning_matches_unpruned_bit_for_bit() {
    use alloygbm_engine::SplitNoise;

    let backend = CpuBackend;
    // 6 features:
    // f0: identical copy of f2 (tests earlier feature tying seed_pos)
    // f1: weaker feature (tests pruning)
    // f2: strongest feature (becomes seed_pos)
    // f3: categorical feature
    // f4: high unpenalized gain, strongly correlated with exposure (penalized down)
    // f5: zero-weight candidate
    let row_count = 32;
    let feature_count = 6;
    let mut bins = Vec::with_capacity(row_count * feature_count);
    let mut gradients = Vec::with_capacity(row_count);
    let mut exposure_vals = Vec::with_capacity(row_count);
    for r in 0..row_count {
        let f2 = (r % 4) as u8;
        let f0 = f2;
        let f1 = (r % 2) as u8;
        let f3 = ((r / 3) % 4) as u8;
        let f4 = if r < row_count / 2 { 0 } else { 3 };
        let f5 = if r < row_count / 2 { 0 } else { 3 };
        bins.extend_from_slice(&[f0, f1, f2, f3, f4, f5]);
        let g =
            if f4 == 0 { -2.0 } else { 2.0 } + (f2 as f32 - 1.5) * 0.8 + (f3 as f32 - 1.5) * 0.3;
        gradients.push(GradientPair { grad: g, hess: 1.0 });
        exposure_vals.push(if f4 == 0 { 3.0 } else { -3.0 });
    }
    let matrix = BinnedMatrix::new(row_count, feature_count, 3, bins).expect("matrix");
    let exposures = FactorExposureMatrix::new(row_count, 1, exposure_vals).expect("exposures");
    let row_indices: Vec<u32> = (0..row_count as u32).collect();
    let node = NodeSlice::new(7, row_indices).expect("node");
    let histograms = backend
        .build_histograms(
            &matrix,
            &gradients,
            &node,
            &[FeatureTile::new(0, feature_count as u32).expect("tile")],
        )
        .expect("histograms");
    let categorical = [CategoricalFeatureInfo {
        feature_index: 3,
        num_categories: 4,
    }];
    let options = SplitSelectionOptions {
        l2_lambda: 0.5,
        min_rows_per_leaf: 2,
        ..SplitSelectionOptions::default()
    };

    let unpruned_select = |weights: &[f32],
                           noise: Option<SplitNoise>,
                           ctx: &FactorSplitContext<'_>|
     -> Option<SplitCandidate> {
        let find_one = |fh: HistogramFeatureView<'_>| {
            let fi = fh.feature_index() as usize;
            if let Some(ci) = categorical.iter().find(|c| c.feature_index == fi) {
                CpuBackend::best_split_for_categorical_feature(
                    fh,
                    histograms.node_id,
                    options,
                    ci.num_categories,
                    Some(ctx),
                )
            } else {
                CpuBackend::best_split_for_feature(fh, histograms.node_id, options, Some(ctx))
            }
        };
        if let Some(n) = noise {
            let mut best: Option<(f32, SplitCandidate)> = None;
            for cand in histograms
                .features()
                .filter_map(find_one)
                .filter(|c| feature_weight_allows_split(c, weights))
            {
                let noisy = apply_feature_weight(&cand, weights)
                    * n.gain_multiplier(histograms.node_id, cand.feature_index);
                if best.as_ref().is_none_or(|(g, _)| noisy > *g) {
                    best = Some((noisy, cand));
                }
            }
            best.map(|(_, c)| c)
        } else {
            histograms
                .features()
                .filter_map(find_one)
                .filter(|c| feature_weight_allows_split(c, weights))
                .reduce(|a, b| {
                    if gain_materially_exceeds(
                        apply_feature_weight(&b, weights),
                        apply_feature_weight(&a, weights),
                    ) {
                        b
                    } else {
                        a
                    }
                })
        }
    };

    let weight_cases: &[&[f32]] = &[
        &[],
        &[1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
        &[0.5, 2.0, 1.0, 1.5, 1.2, 0.0],
        &[1.0, 1.0, 1.0, 2.5, 0.0, 0.0],
    ];
    let noise_cases = [None, SplitNoise::new(0.5, 42), SplitNoise::new(2.0, 99)];
    let penalties = [0.0, 0.05, 0.5, 10.0, 1000.0];

    for penalty in penalties {
        let ctx = FactorSplitContext {
            binned_matrix: &matrix,
            exposures: &exposures,
            row_indices: &node.row_indices,
            factor_penalty: penalty,
            benchmark: None,
            validated: true,
        };
        for weights in weight_cases {
            for noise in noise_cases {
                let expected = unpruned_select(weights, noise, &ctx);
                let actual = backend
                    .best_split_with_noise(
                        &histograms,
                        options,
                        weights,
                        &categorical,
                        Some(&ctx),
                        noise,
                    )
                    .expect("pruned split search");
                match (expected, actual) {
                    (None, None) => {}
                    (Some(e), Some(a)) => {
                        assert_eq!(
                            (
                                e.feature_index,
                                e.threshold_bin,
                                e.default_left,
                                e.is_categorical
                            ),
                            (
                                a.feature_index,
                                a.threshold_bin,
                                a.default_left,
                                a.is_categorical
                            ),
                            "mismatch for penalty={penalty} weights={weights:?} noise={noise:?}"
                        );
                        assert_eq!(
                            e.categorical_bitset, a.categorical_bitset,
                            "bitset mismatch for penalty={penalty} weights={weights:?} noise={noise:?}"
                        );
                        assert_eq!(
                            e.gain.to_bits(),
                            a.gain.to_bits(),
                            "gain bits mismatch for penalty={penalty} weights={weights:?} noise={noise:?}"
                        );
                    }
                    (e, a) => panic!(
                        "presence mismatch for penalty={penalty} weights={weights:?} noise={noise:?}: {e:?} vs {a:?}"
                    ),
                }
            }
        }
    }
}

#[test]
fn benchmark_zero_budget_split_penalty_and_leaf_projection() {
    use alloygbm_engine::{BenchmarkBudget, BenchmarkOrthogonalConfig};
    let row_count = 256;
    let feature_count = 3;
    let mut values = Vec::with_capacity(row_count * feature_count);
    let mut bins = Vec::with_capacity(row_count * feature_count);
    let mut targets = Vec::with_capacity(row_count);
    let mut benchmark = Vec::with_capacity(row_count);
    let mut eras = Vec::with_capacity(row_count);
    for row in 0..row_count {
        let x0 = (row % 8) as u8;
        let x1 = ((row * 3) % 8) as u8;
        let x2 = ((row * 5) % 8) as u8;
        for b in [x0, x1, x2] {
            values.push(f32::from(b));
            bins.push(b);
        }
        targets.push(0.4 * f32::from(x0) - 0.3 * f32::from(x1) + 0.1 * f32::from(x2));
        benchmark.push(f32::from(x0));
        eras.push((row / 32) as i64);
    }
    let dataset = TrainingDataset {
        matrix: DatasetMatrix::new(row_count, feature_count, values).expect("matrix"),
        targets,
        sample_weights: None,
        time_index: None,
        group_id: None,
        factor_exposures: None,
    };
    let binned = BinnedMatrix::new(row_count, feature_count, 7, bins).expect("binned");
    let trainer = Trainer::new(TrainParams {
        max_depth: 3,
        ..fixture_params()
    })
    .expect("params")
    .with_benchmark_orthogonal(Some(BenchmarkOrthogonalConfig {
        values: benchmark,
        column_count: 1,
        eras: Some(eras),
        leaf_projection: true,
        budget: BenchmarkBudget::Schedule(vec![0.0]),
        steer_gradients: true,
        split_penalty: vec![0.5, 0.25],
    }));
    let model = trainer
        .fit_iterations(&dataset, &binned, &CpuBackend, &SquaredErrorObjective, 5)
        .expect("fit succeeds");
    assert!(!model.stumps.is_empty());
}

/// Shared fixture for the pruning checks below: six features (one aligned with
/// the exposure, a weak one, the strongest clean one, a categorical one, a
/// duplicate of the strongest, and one given zero weight in some cases).
fn pruning_fixture() -> (BinnedMatrix, FactorExposureMatrix, Vec<GradientPair>) {
    let row_count = 48;
    let feature_count = 6;
    let mut bins = Vec::with_capacity(row_count * feature_count);
    let mut gradients = Vec::with_capacity(row_count);
    let mut exposure_vals = Vec::with_capacity(row_count);
    for r in 0..row_count {
        let f2 = (r % 4) as u8;
        let f1 = (r % 2) as u8;
        let f3 = ((r / 3) % 4) as u8;
        let f4 = if r < row_count / 2 { 0 } else { 3 };
        let f5 = ((r / 5) % 4) as u8;
        // The exposure-aligned feature comes first so it seeds the search and
        // every other feature is checked against a running best.
        bins.extend_from_slice(&[f4, f1, f2, f3, f2, f5]);
        let g = if f4 == 0 { -2.0 } else { 2.0 }
            + (f32::from(f2) - 1.5) * 0.8
            + (f32::from(f3) - 1.5) * 0.3
            + ((r % 7) as f32 - 3.0) * 0.05;
        gradients.push(GradientPair {
            grad: g,
            hess: 0.5 + (r % 3) as f32 * 0.25,
        });
        exposure_vals.push(if f4 == 0 { 3.0 } else { -3.0 } + (r % 5) as f32 * 0.1);
    }
    let matrix = BinnedMatrix::new(row_count, feature_count, 3, bins).expect("matrix");
    let exposures = FactorExposureMatrix::new(row_count, 1, exposure_vals).expect("exposures");
    (matrix, exposures, gradients)
}

fn assert_same_split(
    expected: Option<SplitCandidate>,
    actual: Option<SplitCandidate>,
    label: &str,
) {
    match (expected, actual) {
        (None, None) => {}
        (Some(e), Some(a)) => {
            assert_eq!(
                (
                    e.feature_index,
                    e.threshold_bin,
                    e.default_left,
                    e.is_categorical
                ),
                (
                    a.feature_index,
                    a.threshold_bin,
                    a.default_left,
                    a.is_categorical
                ),
                "split mismatch for {label}"
            );
            assert_eq!(
                e.categorical_bitset, a.categorical_bitset,
                "bitset mismatch for {label}"
            );
            assert_eq!(
                e.gain.to_bits(),
                a.gain.to_bits(),
                "gain bits mismatch for {label}"
            );
        }
        (e, a) => panic!("presence mismatch for {label}: {e:?} vs {a:?}"),
    }
}

fn reduce_like_unpruned(
    candidates: impl Iterator<Item = SplitCandidate>,
    weights: &[f32],
) -> Option<SplitCandidate> {
    candidates
        .filter(|c| feature_weight_allows_split(c, weights))
        .reduce(|a, b| {
            if gain_materially_exceeds(
                apply_feature_weight(&b, weights),
                apply_feature_weight(&a, weights),
            ) {
                b
            } else {
                a
            }
        })
}

/// Pruned search with the benchmark split penalty (interval terms) picks the
/// same split, bit for bit, as scanning every feature with the penalty.
#[test]
fn benchmark_terms_pruning_matches_unpruned_bit_for_bit() {
    use alloygbm_engine::{BenchmarkSplitTerms, SplitNoise};
    let backend = CpuBackend;
    let (matrix, exposures, gradients) = pruning_fixture();
    let row_indices: Vec<u32> = (0..matrix.row_count as u32).collect();
    let node = NodeSlice::new(7, row_indices).expect("node");
    let histograms = backend
        .build_histograms(
            &matrix,
            &gradients,
            &node,
            &[FeatureTile::new(0, matrix.feature_count as u32).expect("tile")],
        )
        .expect("histograms");
    let categorical = [CategoricalFeatureInfo {
        feature_index: 3,
        num_categories: 4,
    }];
    let options = SplitSelectionOptions {
        l2_lambda: 0.5,
        min_rows_per_leaf: 2,
        ..SplitSelectionOptions::default()
    };
    let weight_cases: &[&[f32]] = &[
        &[],
        &[1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
        &[0.5, 2.0, 1.0, 1.5, 1.2, 0.7],
    ];
    let noise_cases = [None, SplitNoise::new(0.5, 42)];
    let intervals: [(f32, f32); 4] = [(0.0, 0.0), (-0.5, 0.5), (1.0, 4.0), (-6.0, -2.0)];
    for (low, high) in intervals {
        let low_v = [low];
        let high_v = [high];
        for penalty in [0.5_f32, 20.0, 1000.0] {
            let ctx = FactorSplitContext {
                binned_matrix: &matrix,
                exposures: &exposures,
                row_indices: &node.row_indices,
                factor_penalty: penalty,
                benchmark: Some(BenchmarkSplitTerms {
                    low: &low_v,
                    high: &high_v,
                }),
                validated: true,
            };
            let find_one = |fh: HistogramFeatureView<'_>| {
                let fi = fh.feature_index() as usize;
                if let Some(ci) = categorical.iter().find(|c| c.feature_index == fi) {
                    CpuBackend::best_split_for_categorical_feature(
                        fh,
                        histograms.node_id,
                        options,
                        ci.num_categories,
                        Some(&ctx),
                    )
                } else {
                    CpuBackend::best_split_for_feature(fh, histograms.node_id, options, Some(&ctx))
                }
            };
            for weights in weight_cases {
                for noise in noise_cases {
                    let expected = match noise {
                        None => reduce_like_unpruned(
                            histograms.features().filter_map(find_one),
                            weights,
                        ),
                        Some(n) => {
                            let mut best: Option<(f32, SplitCandidate)> = None;
                            for cand in histograms
                                .features()
                                .filter_map(find_one)
                                .filter(|c| feature_weight_allows_split(c, weights))
                            {
                                let noisy = apply_feature_weight(&cand, weights)
                                    * n.gain_multiplier(histograms.node_id, cand.feature_index);
                                if best.as_ref().is_none_or(|(g, _)| noisy > *g) {
                                    best = Some((noisy, cand));
                                }
                            }
                            best.map(|(_, c)| c)
                        }
                    };
                    let actual = backend
                        .best_split_with_noise(
                            &histograms,
                            options,
                            weights,
                            &categorical,
                            Some(&ctx),
                            noise,
                        )
                        .expect("pruned split search");
                    assert_same_split(
                        expected,
                        actual,
                        &format!(
                            "interval=({low},{high}) penalty={penalty} weights={weights:?} noise={noise:?}"
                        ),
                    );
                }
            }
        }
    }
}

/// Morph split search with a factor context prunes with bounds from the
/// scalar Morph scan; it must pick the same split as scanning every feature.
#[test]
fn morph_factor_pruning_matches_unpruned_bit_for_bit() {
    let backend = CpuBackend;
    let (matrix, exposures, gradients) = pruning_fixture();
    let row_indices: Vec<u32> = (0..matrix.row_count as u32).collect();
    let node = NodeSlice::new(9, row_indices).expect("node");
    let histograms = backend
        .build_histograms(
            &matrix,
            &gradients,
            &node,
            &[FeatureTile::new(0, matrix.feature_count as u32).expect("tile")],
        )
        .expect("histograms");
    let categorical = [CategoricalFeatureInfo {
        feature_index: 3,
        num_categories: 4,
    }];
    let options = SplitSelectionOptions {
        l2_lambda: 0.5,
        min_rows_per_leaf: 2,
        ..SplitSelectionOptions::default()
    };
    let weight_cases: &[&[f32]] = &[
        &[],
        &[1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
        &[0.5, 2.0, 1.0, 1.5, 1.2, 0.7],
    ];
    for (iteration, balance_penalty) in [(0_u32, false), (30, true), (80, false)] {
        let cfg = MorphConfig {
            morph_warmup_iters: 0,
            balance_penalty,
            ..MorphConfig::default()
        };
        let morph = MorphContext {
            iteration,
            total_iterations: 100,
            grad_mean: 0.1,
            grad_std: 1.3,
            config: cfg,
            precomputed: MorphPrecomputed::for_iteration(iteration, 100, &cfg),
        };
        for penalty in [0.0_f32, 0.05, 0.5, 10.0, 1000.0] {
            let ctx = FactorSplitContext {
                binned_matrix: &matrix,
                exposures: &exposures,
                row_indices: &node.row_indices,
                factor_penalty: penalty,
                benchmark: None,
                validated: true,
            };
            let find_one = |fh: HistogramFeatureView<'_>| {
                let fi = fh.feature_index() as usize;
                if let Some(ci) = categorical.iter().find(|c| c.feature_index == fi) {
                    CpuBackend::best_split_morph_categorical_feature_with_floor(
                        fh,
                        histograms.node_id,
                        &options,
                        ci.num_categories,
                        &morph,
                        Some(&ctx),
                        0.0,
                    )
                } else {
                    CpuBackend::best_split_morph_numeric_feature_with_floor(
                        fh,
                        histograms.node_id,
                        &options,
                        &morph,
                        Some(&ctx),
                        0.0,
                    )
                }
            };
            for weights in weight_cases {
                let expected =
                    reduce_like_unpruned(histograms.features().filter_map(find_one), weights);
                let actual = backend
                    .best_split_morph_with_factor_context(
                        &histograms,
                        options,
                        weights,
                        &categorical,
                        &morph,
                        Some(&ctx),
                    )
                    .expect("pruned morph split search");
                assert_same_split(
                    expected,
                    actual,
                    &format!("iteration={iteration} penalty={penalty} weights={weights:?}"),
                );
            }
        }
    }
}

#[test]
fn row_parallel_float_histogram_is_bit_identical_across_threads() {
    let rows = 20_000_usize;
    let pool1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let pool4 = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();

    for &features in &[1usize, 4, 20] {
        // Test u8 columns (max_bin = 63) and u16 columns (max_bin = 300).
        let bins_u8: Vec<u8> = (0..rows * features)
            .map(|i| ((i * 37 + 13) % 64) as u8)
            .collect();
        let matrix_u8 = BinnedMatrix::new(rows, features, 63, bins_u8).expect("u8 matrix");

        let bins_u16: Vec<u16> = (0..rows * features)
            .map(|i| ((i * 197 + 17) % 301) as u16)
            .collect();
        let matrix_u16 =
            BinnedMatrix::new_u16(rows, features, 300, 301, bins_u16).expect("u16 matrix");

        let gradients: Vec<GradientPair> = (0..rows)
            .map(|r| {
                GradientPair::new(
                    ((r as f32) * 0.173).sin() * 2.5,
                    0.25 + ((r * 11) % 13) as f32 * 0.1,
                )
                .unwrap()
            })
            .collect();
        let node = NodeSlice::new(0, (0..rows as u32).collect()).expect("node");
        let tiles = vec![FeatureTile::new(0, features as u32).expect("tile")];

        for (label, matrix) in [("u8", &matrix_u8), ("u16", &matrix_u16)] {
            let h1 = pool1.install(|| {
                CpuBackend
                    .build_histograms_with_execution(
                        matrix,
                        &gradients,
                        &node,
                        &tiles,
                        true,
                        HistogramExecution::Parallel,
                    )
                    .unwrap()
            });
            let h4 = pool4.install(|| {
                CpuBackend
                    .build_histograms_with_execution(
                        matrix,
                        &gradients,
                        &node,
                        &tiles,
                        true,
                        HistogramExecution::Parallel,
                    )
                    .unwrap()
            });
            assert_eq!(h1.feature_count(), h4.feature_count());
            for (v1, v4) in h1.features().zip(h4.features()) {
                assert_eq!(v1.counts(), v4.counts(), "F={features} {label} counts");
                for (a, b) in v1.grad_sums().iter().zip(v4.grad_sums()) {
                    assert_eq!(a.to_bits(), b.to_bits(), "F={features} {label} grad bits");
                }
                for (a, b) in v1.hess_sums().iter().zip(v4.hess_sums()) {
                    assert_eq!(a.to_bits(), b.to_bits(), "F={features} {label} hess bits");
                }
                for (a, b) in v1
                    .grad_sq_sums()
                    .unwrap()
                    .iter()
                    .zip(v4.grad_sq_sums().unwrap())
                {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "F={features} {label} grad_sq bits"
                    );
                }
            }
        }
    }
}

#[test]
fn era_screen_top_q_and_max_depth_behave_as_specified() {
    use alloygbm_core::{EraSplitConfig, EraSplitMode};
    use alloygbm_engine::EraSplitContext;

    // Feature 0: spiky in era 0 (highest pooled gain, rejected by Directional).
    // Feature 1: persistent across all eras (lower pooled gain, selected by Directional).
    let num_eras = 10_usize;
    let rows_per_era = 20_usize;
    let rows = num_eras * rows_per_era;
    let features = 2_usize;
    let mut bins = Vec::with_capacity(rows * features);
    let mut values = Vec::with_capacity(rows * features);
    let mut gradients = Vec::with_capacity(rows);
    let mut targets = Vec::with_capacity(rows);
    let mut eras = Vec::with_capacity(rows);
    let mut era_ids = Vec::with_capacity(rows);
    for era in 0..num_eras {
        let f0_eff = if era == 0 { 50.0_f32 } else { -2.0_f32 };
        let f1_eff = 2.2_f32;
        for r in 0..rows_per_era {
            let f0 = if (r % 2) == 0 { 0_u8 } else { 1_u8 };
            let f1 = if ((r / 2) % 2) == 0 { 0_u8 } else { 1_u8 };
            let y =
                (if f0 == 1 { f0_eff } else { -f0_eff }) + (if f1 == 1 { f1_eff } else { -f1_eff });
            bins.extend([f0, f1]);
            values.extend([f0 as f32, f1 as f32]);
            gradients.push(GradientPair {
                grad: -y,
                hess: 1.0,
            });
            targets.push(y);
            eras.push(era as u8);
            era_ids.push(era as i64);
        }
    }
    let matrix = BinnedMatrix::new(rows, features, 1, bins).expect("matrix");
    let row_indices = (0..rows as u32).collect::<Vec<_>>();
    let node = NodeSlice::new(0, row_indices.clone()).expect("node");
    let tiles = vec![FeatureTile::new(0, features as u32).expect("tile")];
    let hist = CpuBackend
        .build_histograms(&matrix, &gradients, &node, &tiles)
        .expect("hist");

    let run_with_q = |screen_top_q: Option<usize>| {
        let ctx = EraSplitContext {
            binned_matrix: &matrix,
            gradients: &gradients,
            row_indices: &row_indices,
            era_buckets: &eras,
            num_buckets: num_eras,
            config: EraSplitConfig {
                mode: EraSplitMode::Directional,
                max_buckets: 64,
                min_active_eras: 2,
                boltzmann_beta: 0.0,
                directional_power: 1.0,
                screen_top_q,
                max_depth: None,
            },
            min_split_gain: 0.0,
            monotone_constraints: &[],
        };
        CpuBackend
            .best_split_era(
                &hist,
                SplitSelectionOptions::default(),
                &[],
                &[],
                &ctx,
                None,
            )
            .unwrap()
    };

    // Exact (None) and screen_top_q=Some(2) both pick persistent feature 1.
    let exact = run_with_q(None).expect("exact split");
    let top2 = run_with_q(Some(2)).expect("top2 split");
    assert_eq!(exact.feature_index, 1);
    assert_eq!(top2.feature_index, 1);
    assert_eq!(top2.gain.to_bits(), exact.gain.to_bits());

    // screen_top_q=Some(1) keeps only feature 0 (highest pooled gain), which
    // Directional rejects, yielding None.
    assert!(run_with_q(Some(1)).is_none());

    // era_max_depth=Some(0) matches standard pooled training byte-identically.
    let dataset = TrainingDataset {
        matrix: DatasetMatrix::new(rows, features, values).expect("dm"),
        targets,
        sample_weights: None,
        time_index: None,
        group_id: None,
        factor_exposures: None,
    };
    let pooled_bytes = Trainer::new(TrainParams {
        max_depth: 3,
        seed: 7,
        ..TrainParams::default()
    })
    .unwrap()
    .fit_iterations(&dataset, &matrix, &CpuBackend, &SquaredErrorObjective, 3)
    .unwrap()
    .to_artifact_bytes()
    .unwrap();
    let gated_zero_bytes = Trainer::new(TrainParams {
        max_depth: 3,
        seed: 7,
        era_split_config: Some(EraSplitConfig {
            mode: EraSplitMode::Directional,
            max_depth: Some(0),
            ..EraSplitConfig::default()
        }),
        ..TrainParams::default()
    })
    .unwrap()
    .with_era_ids(era_ids)
    .fit_iterations(&dataset, &matrix, &CpuBackend, &SquaredErrorObjective, 3)
    .unwrap()
    .to_artifact_bytes()
    .unwrap();
    assert_eq!(pooled_bytes, gated_zero_bytes);
}
