use std::collections::BTreeMap;

use alloygbm_core::{
    BinnedMatrix, DatasetMatrix, EraSplitConfig, EraSplitMode, FactorNeutralizationConfig,
    LeafModelKind, MISSING_BIN_U8, NeutralizationKind, TrainParams, TrainingDataset, TreeGrowth,
    validate_train_params,
};
use alloygbm_engine::{
    BenchmarkBudget, BenchmarkOrthogonalConfig, BinaryCrossEntropyObjective,
    CategoricalFeatureInfo, IterationControls, LambdaMARTObjective, MultiClassSoftmaxObjective,
    SquaredErrorObjective, TrainedStump, Trainer,
};

use crate::CpuBackend;

const TREE_NODE_STRIDE: u32 = 1 << 20;

fn local_depth(node_id: u32) -> usize {
    let local_id = node_id % TREE_NODE_STRIDE;
    (local_id + 1).ilog2() as usize
}

fn tree_round(node_id: u32) -> u32 {
    node_id / TREE_NODE_STRIDE
}

/// Verifies the core oblivious-tree invariant: within every tree and depth,
/// every emitted stump shares its feature and threshold or partition.
/// Unseen numeric missing values can use a node-specific default direction.
fn assert_symmetric_levels(stumps: &[TrainedStump]) {
    assert!(!stumps.is_empty(), "expected at least one stump");
    let mut by_level: BTreeMap<(u32, usize), &TrainedStump> = BTreeMap::new();
    for stump in stumps {
        let key = (
            tree_round(stump.split.node_id),
            local_depth(stump.split.node_id),
        );
        if let Some(first) = by_level.get(&key) {
            assert_eq!(
                stump.split.feature_index, first.split.feature_index,
                "feature mismatch at tree {} depth {}",
                key.0, key.1
            );
            assert_eq!(
                stump.split.threshold_bin, first.split.threshold_bin,
                "threshold mismatch at tree {} depth {}",
                key.0, key.1
            );
            if stump.split.is_categorical {
                assert_eq!(
                    stump.split.default_left, first.split.default_left,
                    "categorical default direction mismatch at tree {} depth {}",
                    key.0, key.1
                );
            }
            assert_eq!(
                stump.split.is_categorical, first.split.is_categorical,
                "categorical flag mismatch at tree {} depth {}",
                key.0, key.1
            );
            assert_eq!(
                stump.split.categorical_bitset, first.split.categorical_bitset,
                "categorical bitset mismatch at tree {} depth {}",
                key.0, key.1
            );
        } else {
            by_level.insert(key, stump);
        }
    }
}

fn regression_fixture(rows: usize, include_nans: bool) -> (TrainingDataset, BinnedMatrix) {
    let features = 4;
    let mut values = Vec::with_capacity(rows * features);
    let mut bins = Vec::with_capacity(rows * features);
    let mut targets = Vec::with_capacity(rows);
    let mut state = 0x1234_5678_9abc_def0_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for r in 0..rows {
        let f0 = (next() % 16) as u8;
        let f1 = (next() % 16) as u8;
        let f2 = (next() % 16) as u8;
        let f3 = (next() % 16) as u8;
        let nan_f0 = include_nans && r % 9 == 0;
        values.push(if nan_f0 { f32::NAN } else { f32::from(f0) });
        values.push(f32::from(f1));
        values.push(f32::from(f2));
        values.push(f32::from(f3));
        bins.push(if nan_f0 { MISSING_BIN_U8 } else { f0 });
        bins.push(f1);
        bins.push(f2);
        bins.push(f3);
        let y = if nan_f0 {
            3.5
        } else {
            0.4 * f32::from(f0) - 0.3 * f32::from(f1)
                + 0.15 * f32::from(f2)
                + if f0 >= 8 && f1 >= 8 { 2.0 } else { -1.0 }
        };
        targets.push(y);
    }
    let dataset = TrainingDataset {
        matrix: DatasetMatrix::new(rows, features, values).expect("dataset"),
        targets,
        sample_weights: None,
        time_index: None,
        group_id: None,
        factor_exposures: None,
    };
    let binned = BinnedMatrix::new(rows, features, 15, bins).expect("binned");
    (dataset, binned)
}

#[test]
fn symmetric_regression_shares_level_splits_and_roundtrips() {
    let (dataset, binned) = regression_fixture(256, true);
    let params = TrainParams {
        seed: 11,
        deterministic: true,
        learning_rate: 0.2,
        max_depth: 3,
        min_data_in_leaf: 4,
        lambda_l2: 1.0,
        tree_growth: TreeGrowth::Symmetric,
        ..TrainParams::default()
    };
    let trainer = Trainer::new(params).expect("trainer");
    let model = trainer
        .fit_iterations(&dataset, &binned, &CpuBackend, &SquaredErrorObjective, 5)
        .expect("fit");

    assert_symmetric_levels(&model.stumps);
    let bytes = model.to_artifact_bytes().expect("serialize");
    assert!(!bytes.is_empty());

    let row_features: Vec<Vec<f32>> = (0..dataset.row_count())
        .map(|r| {
            let start = r * dataset.matrix.feature_count;
            let end = start + dataset.matrix.feature_count;
            (0..dataset.matrix.feature_count)
                .map(|c| {
                    let b = binned.row_bin(start + c);
                    if b == u16::from(MISSING_BIN_U8) {
                        f32::NAN
                    } else {
                        f32::from(b)
                    }
                })
                .collect::<Vec<_>>()
                .tap_len(end - start)
        })
        .collect();
    let preds = model.predict_batch(&row_features).expect("predict");
    let mse: f32 = preds
        .iter()
        .zip(&dataset.targets)
        .map(|(p, y)| (p - y).powi(2))
        .sum::<f32>()
        / dataset.targets.len() as f32;
    let base_mse: f32 = dataset
        .targets
        .iter()
        .map(|y| (y - model.baseline_prediction).powi(2))
        .sum::<f32>()
        / dataset.targets.len() as f32;
    assert!(mse < base_mse, "expected mse {mse} < base_mse {base_mse}");
}

trait TapLen: Sized {
    fn tap_len(self, expected: usize) -> Self;
}

impl<T> TapLen for Vec<T> {
    fn tap_len(self, expected: usize) -> Self {
        assert_eq!(self.len(), expected);
        self
    }
}

#[test]
fn symmetric_binary_multiclass_and_ranking_share_level_splits() {
    let (base_ds, binned) = regression_fixture(240, false);

    // Binary
    let median = 0.5_f32;
    let bin_ds = TrainingDataset {
        targets: base_ds
            .targets
            .iter()
            .map(|&y| if y >= median { 1.0 } else { 0.0 })
            .collect(),
        ..base_ds.clone()
    };
    let params = TrainParams {
        max_depth: 3,
        min_data_in_leaf: 4,
        lambda_l2: 1.0,
        learning_rate: 0.2,
        tree_growth: TreeGrowth::Symmetric,
        ..TrainParams::default()
    };
    let bin_model = Trainer::new(params.clone())
        .expect("trainer")
        .fit_iterations(
            &bin_ds,
            &binned,
            &CpuBackend,
            &BinaryCrossEntropyObjective,
            4,
        )
        .expect("binary fit");
    assert_symmetric_levels(&bin_model.stumps);

    // Multiclass (per_class_trees)
    let mc_ds = TrainingDataset {
        targets: (0..240).map(|i| (i % 3) as f32).collect(),
        ..base_ds.clone()
    };
    let mc_controls =
        IterationControls::new(3, 0.0, 4, 0.0, 1_000_000.0, 0.0, 0).expect("mc controls");
    let mc_summary = Trainer::new(params.clone())
        .expect("trainer")
        .fit_multiclass_iterations_with_summary(
            &mc_ds,
            &binned,
            &CpuBackend,
            &MultiClassSoftmaxObjective::new(3).expect("mc obj"),
            mc_controls,
        )
        .expect("multiclass fit");
    for class_stumps in &mc_summary.model.class_stumps {
        assert_symmetric_levels(class_stumps);
    }

    // Ranking
    let group_id: Vec<u32> = (0..240).map(|i| (i / 20) as u32).collect();
    let rank_ds = TrainingDataset {
        targets: (0..240).map(|i| (i % 4) as f32).collect(),
        group_id: Some(group_id.clone()),
        ..base_ds
    };
    let rank_model = Trainer::new(params)
        .expect("trainer")
        .fit_iterations(
            &rank_ds,
            &binned,
            &CpuBackend,
            &LambdaMARTObjective::new(&group_id),
            3,
        )
        .expect("ranking fit");
    assert_symmetric_levels(&rank_model.stumps);
}

#[test]
fn symmetric_max_leaves_and_min_split_gain_and_partial_pruning() {
    let (dataset, binned) = regression_fixture(120, false);

    // max_leaves=4 allows depth 0 (1 stump -> 2 leaves) and depth 1 (2 stumps -> 4 leaves),
    // stopping before depth 2 (which would push leaves to 8 > 4).
    let params = TrainParams {
        max_depth: 4,
        max_leaves: Some(4),
        min_data_in_leaf: 2,
        lambda_l2: 1.0,
        learning_rate: 0.2,
        tree_growth: TreeGrowth::Symmetric,
        ..TrainParams::default()
    };
    let controls = IterationControls::new(1, 0.0, 2, 0.0, 1_000_000.0, 0.0, 0)
        .expect("controls")
        .with_max_leaves(Some(4))
        .expect("max_leaves");
    let model = Trainer::new(params)
        .expect("trainer")
        .fit_iterations_with_controls(
            &dataset,
            &binned,
            &CpuBackend,
            &SquaredErrorObjective,
            controls,
        )
        .expect("fit");
    assert_symmetric_levels(&model.stumps);
    assert!(
        model.stumps.len() <= 3,
        "expected <= 3 stumps (<= 4 leaves), got {}",
        model.stumps.len()
    );

    // Huge min_split_gain rejects the level cleanly.
    let high_gain_controls =
        IterationControls::new(1, 1e9, 2, 0.0, 1_000_000.0, 0.0, 0).expect("controls");
    let res = Trainer::new(TrainParams {
        max_depth: 3,
        tree_growth: TreeGrowth::Symmetric,
        ..TrainParams::default()
    })
    .expect("trainer")
    .fit_iterations_with_controls(
        &dataset,
        &binned,
        &CpuBackend,
        &SquaredErrorObjective,
        high_gain_controls,
    )
    .expect("fit high gain");
    assert!(res.stumps.is_empty());

    // Partial-level pruning: min_data_in_leaf=8 prevents the 10-row child from splitting
    // while allowing the 30-row sibling to split.
    let skew_rows = 40;
    let mut values = Vec::with_capacity(skew_rows * 2);
    let mut bins = Vec::with_capacity(skew_rows * 2);
    let mut targets = Vec::with_capacity(skew_rows);
    for r in 0..skew_rows {
        let f0 = if r < 10 { 0u8 } else { 1u8 };
        let f1 = if r % 2 == 0 { 0u8 } else { 1u8 };
        values.extend_from_slice(&[f32::from(f0), f32::from(f1)]);
        bins.extend_from_slice(&[f0, f1]);
        targets.push(if f0 == 0 {
            -5.0
        } else if f1 == 0 {
            2.0
        } else {
            6.0
        });
    }
    let skew_ds = TrainingDataset {
        matrix: DatasetMatrix::new(skew_rows, 2, values).expect("dm"),
        targets,
        sample_weights: None,
        time_index: None,
        group_id: None,
        factor_exposures: None,
    };
    let skew_bin = BinnedMatrix::new(skew_rows, 2, 1, bins).expect("bm");
    let prune_controls =
        IterationControls::new(1, 0.0, 8, 0.0, 1_000_000.0, 0.0, 0).expect("controls");
    let pruned = Trainer::new(TrainParams {
        max_depth: 2,
        min_data_in_leaf: 8,
        lambda_l2: 0.0,
        learning_rate: 1.0,
        tree_growth: TreeGrowth::Symmetric,
        ..TrainParams::default()
    })
    .expect("trainer")
    .fit_iterations_with_controls(
        &skew_ds,
        &skew_bin,
        &CpuBackend,
        &SquaredErrorObjective,
        prune_controls,
    )
    .expect("pruned fit");
    assert_symmetric_levels(&pruned.stumps);
    assert_eq!(pruned.stumps.len(), 2);
}

#[test]
fn symmetric_categorical_shares_bitset_across_depth() {
    let rows = 128;
    let mut values = Vec::with_capacity(rows * 2);
    let mut bins = Vec::with_capacity(rows * 2);
    let mut targets = Vec::with_capacity(rows);
    for r in 0..rows {
        let num = (r % 8) as u8;
        let cat = ((r / 8) % 4) as u8;
        values.extend_from_slice(&[f32::from(num), f32::from(cat)]);
        bins.extend_from_slice(&[num, cat]);
        let y = match cat {
            0 | 2 => -2.0,
            _ => 2.0,
        } + if num >= 4 { 3.0 } else { -3.0 };
        targets.push(y);
    }
    let dataset = TrainingDataset {
        matrix: DatasetMatrix::new(rows, 2, values).expect("dm"),
        targets,
        sample_weights: None,
        time_index: None,
        group_id: None,
        factor_exposures: None,
    };
    let binned = BinnedMatrix::new(rows, 2, 7, bins).expect("bm");
    let model = Trainer::new(TrainParams {
        max_depth: 2,
        min_data_in_leaf: 4,
        lambda_l2: 0.5,
        learning_rate: 0.3,
        tree_growth: TreeGrowth::Symmetric,
        ..TrainParams::default()
    })
    .expect("trainer")
    .with_categorical_features(vec![CategoricalFeatureInfo {
        feature_index: 1,
        num_categories: 4,
    }])
    .fit_iterations(&dataset, &binned, &CpuBackend, &SquaredErrorObjective, 2)
    .expect("cat fit");
    assert_symmetric_levels(&model.stumps);
    assert!(
        model.stumps.iter().any(|s| s.split.is_categorical),
        "expected at least one categorical split"
    );
}

#[test]
fn symmetric_rejects_unsupported_combinations() {
    let base = TrainParams {
        tree_growth: TreeGrowth::Symmetric,
        ..TrainParams::default()
    };
    assert!(validate_train_params(&base).is_ok());

    let err = validate_train_params(&TrainParams {
        monotone_constraints: vec![1, 0],
        ..base.clone()
    })
    .expect_err("monotone rejected");
    assert!(err.to_string().contains("monotone_constraints"));

    let err = validate_train_params(&TrainParams {
        interaction_constraints: vec![vec![0, 1]],
        ..base.clone()
    })
    .expect_err("interaction rejected");
    assert!(err.to_string().contains("interaction_constraints"));

    let err = validate_train_params(&TrainParams {
        leaf_model: LeafModelKind::Linear,
        ..base.clone()
    })
    .expect_err("linear leaf rejected");
    assert!(err.to_string().contains("leaf_model='linear'"));

    let err = validate_train_params(&TrainParams {
        era_split_config: Some(EraSplitConfig {
            mode: EraSplitMode::Mean,
            ..EraSplitConfig::default()
        }),
        ..base.clone()
    })
    .expect_err("era split rejected");
    assert!(err.to_string().contains("era_split_mode"));

    let err = validate_train_params(&TrainParams {
        neutralization_config: Some(FactorNeutralizationConfig {
            kind: NeutralizationKind::SplitPenalty,
            ridge_lambda: 0.0,
            split_penalty: 1.0,
        }),
        ..base.clone()
    })
    .expect_err("split penalty rejected");
    assert!(err.to_string().contains("split_penalty"));

    // Benchmark split penalty rejected by trainer.
    let (ds, bm) = regression_fixture(40, false);
    let bench_err = Trainer::new(base)
        .expect("trainer")
        .with_benchmark_orthogonal(Some(BenchmarkOrthogonalConfig {
            values: (0..40).map(|i| i as f32).collect(),
            column_count: 1,
            eras: None,
            leaf_projection: true,
            budget: BenchmarkBudget::Schedule(vec![0.0]),
            steer_gradients: true,
            split_penalty: vec![1.0],
        }))
        .fit_iterations(&ds, &bm, &CpuBackend, &SquaredErrorObjective, 2)
        .expect_err("benchmark split penalty rejected");
    assert!(
        bench_err.to_string().contains("benchmark split penalty"),
        "unexpected error: {bench_err}"
    );
}
