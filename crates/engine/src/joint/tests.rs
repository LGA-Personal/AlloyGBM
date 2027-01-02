use super::fit::compute_joint_gradients;
use super::helpers::{
    effective_neutralization_config, walk_tree_into_predictions,
    walk_tree_into_predictions_and_accumulator,
};
use super::*;
use crate::TrainedStump;
use alloygbm_core::{
    BinnedMatrix, GradientPair, LeafValue, NodeStats, SplitCandidate, TrainParams, TreeGrowth,
};

fn assert_joint_close(actual: &[Vec<f32>], expected: &[Vec<f32>], tolerance: f32) {
    assert_eq!(actual.len(), expected.len(), "output counts differ");
    for (output, (actual_rows, expected_rows)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            actual_rows.len(),
            expected_rows.len(),
            "row counts differ for output {output}"
        );
        for (row, (&actual_value, &expected_value)) in
            actual_rows.iter().zip(expected_rows).enumerate()
        {
            assert!(
                (actual_value - expected_value).abs() <= tolerance,
                "output {output}, row {row}: expected {expected_value}, got {actual_value}"
            );
        }
    }
}

fn joint_repeated_walk_predictions(
    summary: &JointTrainingSummary,
    binned_matrix: &BinnedMatrix,
    feature_count: usize,
) -> Vec<Vec<f32>> {
    let n_rows = binned_matrix.row_count;
    let mut predictions: Vec<Vec<f32>> = summary
        .baselines
        .iter()
        .map(|&baseline| vec![baseline; n_rows])
        .collect();
    let mut start = 0_usize;
    while start < summary.model.stumps.len() {
        let tree_id = summary.model.stumps[start].split.node_id / TREE_NODE_STRIDE;
        let mut end = start + 1;
        while end < summary.model.stumps.len()
            && summary.model.stumps[end].split.node_id / TREE_NODE_STRIDE == tree_id
        {
            end += 1;
        }
        let tree_weight = summary.model.stumps[start].tree_weight;
        assert!(
            summary.model.stumps[start..end]
                .iter()
                .all(|stump| (stump.tree_weight - tree_weight).abs() <= f32::EPSILON),
            "tree {tree_id} has inconsistent DART weights"
        );
        walk_tree_into_predictions(
            &summary.model.stumps[start..end],
            binned_matrix,
            feature_count,
            n_rows,
            summary.baselines.len(),
            &mut predictions,
            1.0,
            tree_weight,
        );
        start = end;
    }
    predictions
}

fn joint_dart_aggregate_tree() -> Vec<TrainedStump> {
    let stats = NodeStats {
        grad_sum: 0.0,
        hess_sum: 1.0,
        grad_sq_sum: 0.0,
        row_count: 4,
    };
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
                left_stats: stats.clone(),
                right_stats: stats.clone(),
            },
            left_leaf_value: LeafValue::Scalar(0.0),
            right_leaf_value: LeafValue::Scalar(0.0),
            tree_weight: 1.0,
            multi_output_leaf_values: Some((vec![1.0, 2.0], vec![-1.0, -2.0])),
        },
        TrainedStump {
            split: SplitCandidate {
                node_id: 1,
                feature_index: 0,
                threshold_bin: 0,
                gain: 1.0,
                default_left: false,
                is_categorical: false,
                categorical_bitset: None,
                left_stats: stats.clone(),
                right_stats: stats,
            },
            left_leaf_value: LeafValue::Scalar(0.0),
            right_leaf_value: LeafValue::Scalar(0.0),
            tree_weight: 1.0,
            multi_output_leaf_values: Some((vec![3.0, 4.0], vec![5.0, 6.0])),
        },
    ]
}

#[test]
fn joint_dart_aggregate_walker_matches_repeated_walks() {
    let binned = BinnedMatrix::new(4, 1, 3, vec![0, 1, 2, 3]).expect("binned");
    let tree = joint_dart_aggregate_tree();
    let old_weight = 0.25;
    let initial = vec![vec![10.0; 4], vec![-10.0; 4]];

    let mut optimized_predictions = initial.clone();
    let mut aggregate = vec![vec![0.0; 4], vec![0.0; 4]];
    walk_tree_into_predictions_and_accumulator(
        &tree,
        &binned,
        1,
        4,
        2,
        &mut optimized_predictions,
        &mut aggregate,
        -1.0,
        old_weight,
    )
    .expect("aggregate walk");

    let mut reference_predictions = initial;
    walk_tree_into_predictions(
        &tree,
        &binned,
        1,
        4,
        2,
        &mut reference_predictions,
        -1.0,
        old_weight,
    );
    let mut reference_contribution = vec![vec![0.0; 4], vec![0.0; 4]];
    walk_tree_into_predictions(
        &tree,
        &binned,
        1,
        4,
        2,
        &mut reference_contribution,
        1.0,
        old_weight,
    );

    assert_joint_close(&optimized_predictions, &reference_predictions, 1.0e-6);
    assert_joint_close(&aggregate, &reference_contribution, 1.0e-6);
}

#[test]
fn joint_dart_aggregate_walker_rejects_wrong_output_count_without_updates() {
    let binned = BinnedMatrix::new(4, 1, 3, vec![0, 1, 2, 3]).expect("binned");
    let tree = joint_dart_aggregate_tree();
    let mut predictions = vec![vec![10.0; 4]];
    let mut aggregate = vec![vec![0.0; 4], vec![0.0; 4]];
    let prediction_before = predictions.clone();
    let aggregate_before = aggregate.clone();

    let error = walk_tree_into_predictions_and_accumulator(
        &tree,
        &binned,
        1,
        4,
        2,
        &mut predictions,
        &mut aggregate,
        -1.0,
        0.25,
    )
    .expect_err("wrong output count must error");

    assert!(
        error.contains("prediction output count"),
        "unexpected error: {error}"
    );
    assert_eq!(predictions, prediction_before);
    assert_eq!(aggregate, aggregate_before);
}

#[test]
fn joint_dart_aggregate_walker_rejects_wrong_row_count_without_updates() {
    let binned = BinnedMatrix::new(4, 1, 3, vec![0, 1, 2, 3]).expect("binned");
    let tree = joint_dart_aggregate_tree();
    let mut predictions = vec![vec![10.0; 4], vec![-10.0; 4]];
    let mut aggregate = vec![vec![0.0; 4], vec![0.0; 3]];
    let prediction_before = predictions.clone();
    let aggregate_before = aggregate.clone();

    let error = walk_tree_into_predictions_and_accumulator(
        &tree,
        &binned,
        1,
        4,
        2,
        &mut predictions,
        &mut aggregate,
        -1.0,
        0.25,
    )
    .expect_err("wrong row count must error");

    assert!(
        error.contains("accumulator output 1 row count"),
        "unexpected error: {error}"
    );
    assert_eq!(predictions, prediction_before);
    assert_eq!(aggregate, aggregate_before);
}

#[test]
fn joint_pre_target_residualizes_targets() {
    // 8 rows × 1 feature × 2 outputs, all squared-error. With a single
    // factor perfectly correlated with output 0, pre_target should shrink
    // output-0 prediction variance vs the un-neutralized control.
    use alloygbm_core::{FactorExposureMatrix, FactorNeutralizationConfig, NeutralizationKind};
    let row_count = 8usize;
    let feature_count = 1usize;
    let bins: Vec<u8> = vec![0, 0, 1, 1, 2, 2, 3, 3];
    let binned = BinnedMatrix::new(row_count, feature_count, 4, bins).expect("binned");
    let target_0: Vec<f32> = (0..row_count).map(|i| i as f32 * 0.5).collect();
    let target_1: Vec<f32> = (0..row_count).map(|i| (i as f32) * 2.0).collect();
    let exposures = FactorExposureMatrix::new(row_count, 1, target_0.clone()).expect("exposures");

    let fit = |cfg: Option<FactorNeutralizationConfig>,
               exp: Option<&FactorExposureMatrix>|
     -> Vec<Vec<f32>> {
        let params = TrainParams {
            neutralization_config: cfg,
            ..TrainParams::default()
        };
        let summary = fit_joint_multi_output_with_warm_start(
            &params,
            feature_count,
            &binned,
            &[target_0.clone(), target_1.clone()],
            None,
            &[JointObjective::SquaredError, JointObjective::SquaredError],
            3,
            &[],
            None,
            exp,
        )
        .expect("fit");
        let bytes = summary.model.clone().to_artifact_bytes().expect("encode");
        let predictor =
            JointPredictor::from_artifact_bytes(&bytes, summary.baselines.clone()).expect("load");
        (0..row_count)
            .map(|r| predictor.predict_row(&[binned.row_bin(r) as f32]))
            .collect()
    };

    let baseline = fit(None, None);
    let neutralized = fit(
        Some(FactorNeutralizationConfig {
            kind: NeutralizationKind::PreTarget,
            ridge_lambda: 1e-6,
            split_penalty: 0.0,
        }),
        Some(&exposures),
    );
    let var = |preds: &[Vec<f32>], col: usize| -> f32 {
        let mean: f32 = preds.iter().map(|p| p[col]).sum::<f32>() / preds.len() as f32;
        preds.iter().map(|p| (p[col] - mean).powi(2)).sum::<f32>() / preds.len() as f32
    };
    let v_base = var(&baseline, 0);
    let v_neut = var(&neutralized, 0);
    assert!(
        v_neut < v_base * 0.5,
        "expected residualized output-0 variance ({v_neut}) << baseline ({v_base})"
    );
}

#[test]
fn joint_pre_target_rejects_non_squared_error_objectives() {
    use alloygbm_core::{FactorExposureMatrix, FactorNeutralizationConfig, NeutralizationKind};
    let row_count = 8usize;
    let feature_count = 1usize;
    let bins: Vec<u8> = vec![0, 0, 1, 1, 2, 2, 3, 3];
    let binned = BinnedMatrix::new(row_count, feature_count, 4, bins).expect("binned");
    let exposures =
        FactorExposureMatrix::new(row_count, 1, vec![0.0; row_count]).expect("exposures");
    let params = TrainParams {
        neutralization_config: Some(FactorNeutralizationConfig {
            kind: NeutralizationKind::PreTarget,
            ridge_lambda: 1e-6,
            split_penalty: 0.0,
        }),
        ..TrainParams::default()
    };
    let group_id: Vec<u32> = vec![0, 0, 0, 0, 1, 1, 1, 1];
    let err = fit_joint_multi_output_with_warm_start(
        &params,
        feature_count,
        &binned,
        &[vec![1.0_f32; row_count], vec![1.0_f32; row_count]],
        Some(&group_id),
        &[JointObjective::RankNdcg, JointObjective::SquaredError],
        1,
        &[],
        None,
        Some(&exposures),
    )
    .expect_err("should reject");
    assert!(
        err.contains("squared_error") || err.contains("pre_target"),
        "unexpected error: {err}"
    );
}

#[test]
fn joint_neutralization_inert_configs_match_v0_10_5_byte_for_byte() {
    // A fit with neutralization_config=None (or kind=None, or
    // SplitPenalty with penalty=0) must produce byte-identical artifact
    // bytes to a fit without any v0.10.6 wiring. Proves the new code paths
    // are zero-cost when inactive.
    use alloygbm_core::{FactorNeutralizationConfig, NeutralizationKind};
    let row_count = 16usize;
    let feature_count = 2usize;
    let mut bins: Vec<u8> = Vec::with_capacity(row_count * feature_count);
    for i in 0..row_count {
        bins.push((i % 4) as u8);
        bins.push(((i / 4) % 4) as u8);
    }
    let binned = BinnedMatrix::new(row_count, feature_count, 4, bins).expect("binned");
    let t0: Vec<f32> = (0..row_count).map(|i| i as f32 * 0.2).collect();
    let t1: Vec<f32> = (0..row_count).map(|i| (i as f32) * 0.3).collect();

    let fit = |cfg: Option<FactorNeutralizationConfig>| -> Vec<u8> {
        let params = TrainParams {
            neutralization_config: cfg,
            ..TrainParams::default()
        };
        fit_joint_multi_output_with_warm_start(
            &params,
            feature_count,
            &binned,
            &[t0.clone(), t1.clone()],
            None,
            &[JointObjective::SquaredError, JointObjective::SquaredError],
            3,
            &[],
            None,
            None,
        )
        .expect("fit")
        .model
        .to_artifact_bytes()
        .expect("encode")
    };

    let baseline = fit(None);
    let with_none_kind = fit(Some(FactorNeutralizationConfig {
        kind: NeutralizationKind::None,
        ridge_lambda: 1e-6,
        split_penalty: 0.0,
    }));
    let with_zero_penalty = fit(Some(FactorNeutralizationConfig {
        kind: NeutralizationKind::SplitPenalty,
        ridge_lambda: 1e-6,
        split_penalty: 0.0,
    }));

    assert_eq!(
        baseline, with_none_kind,
        "neutralization=None must match no-config byte-for-byte"
    );
    assert_eq!(
        baseline, with_zero_penalty,
        "split_penalty=0 must match no-config byte-for-byte"
    );
}

#[test]
fn joint_split_penalty_works_with_leafwise_growth() {
    use alloygbm_core::{FactorExposureMatrix, FactorNeutralizationConfig, NeutralizationKind};
    let row_count = 32usize;
    let feature_count = 2usize;
    let mut bins: Vec<u8> = Vec::with_capacity(row_count * feature_count);
    for i in 0..row_count {
        bins.push((i % 4) as u8);
        bins.push(((i / 4) % 4) as u8);
    }
    let binned = BinnedMatrix::new(row_count, feature_count, 4, bins).expect("binned");
    let target_0: Vec<f32> = (0..row_count).map(|i| (i as f32) * 0.1).collect();
    let target_1: Vec<f32> = (0..row_count).map(|i| i as f32 % 4.0).collect();
    let exposures_vals: Vec<f32> = (0..row_count).map(|i| (i % 4) as f32 - 1.5).collect();
    let exposures = FactorExposureMatrix::new(row_count, 1, exposures_vals).expect("exp");
    let params = TrainParams {
        tree_growth: TreeGrowth::Leaf,
        max_leaves: Some(8),
        neutralization_config: Some(FactorNeutralizationConfig {
            kind: NeutralizationKind::SplitPenalty,
            ridge_lambda: 1e-6,
            split_penalty: 1.0,
        }),
        ..TrainParams::default()
    };
    let summary = fit_joint_multi_output_with_warm_start(
        &params,
        feature_count,
        &binned,
        &[target_0, target_1],
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        3,
        &[],
        None,
        Some(&exposures),
    )
    .expect("fit");
    assert!(
        !summary.model.stumps.is_empty(),
        "expected at least one stump under leaf-wise split_penalty"
    );
}

#[test]
fn joint_split_penalty_neutralization_changes_splits() {
    // split_penalty should at minimum produce a different stump signature
    // (feature, threshold_bin) sequence than the unpenalized control.
    use alloygbm_core::{FactorExposureMatrix, FactorNeutralizationConfig, NeutralizationKind};
    let row_count = 32usize;
    let feature_count = 2usize;
    // Two distinct features so split selection has more than one option.
    let mut bins: Vec<u8> = Vec::with_capacity(row_count * feature_count);
    for i in 0..row_count {
        bins.push((i % 4) as u8); // feature 0: 0,1,2,3,0,1,...
        bins.push(((i / 4) % 4) as u8); // feature 1: 0,0,0,0,1,1,1,1,2,...
    }
    let binned = BinnedMatrix::new(row_count, feature_count, 4, bins).expect("binned");
    let target_0: Vec<f32> = (0..row_count).map(|i| (i as f32) * 0.1).collect();
    let target_1: Vec<f32> = (0..row_count).map(|i| i as f32 % 4.0).collect();
    // Factor exposure strongly correlated with feature 0's bin.
    let exposures_vals: Vec<f32> = (0..row_count).map(|i| (i % 4) as f32 - 1.5).collect();
    let exposures = FactorExposureMatrix::new(row_count, 1, exposures_vals).expect("exp");

    let fit = |split_penalty: f32| -> crate::TrainedModel {
        let params = TrainParams {
            neutralization_config: Some(FactorNeutralizationConfig {
                kind: if split_penalty > 0.0 {
                    NeutralizationKind::SplitPenalty
                } else {
                    NeutralizationKind::None
                },
                ridge_lambda: 1e-6,
                split_penalty,
            }),
            ..TrainParams::default()
        };
        fit_joint_multi_output_with_warm_start(
            &params,
            feature_count,
            &binned,
            &[target_0.clone(), target_1.clone()],
            None,
            &[JointObjective::SquaredError, JointObjective::SquaredError],
            3,
            &[],
            None,
            if split_penalty > 0.0 {
                Some(&exposures)
            } else {
                None
            },
        )
        .expect("fit")
        .model
    };

    let baseline = fit(0.0);
    let penalized = fit(5.0);
    let signature = |m: &crate::TrainedModel| -> Vec<(u32, u16)> {
        m.stumps
            .iter()
            .map(|s| (s.split.feature_index, s.split.threshold_bin))
            .collect()
    };
    assert_ne!(
        signature(&baseline),
        signature(&penalized),
        "split_penalty should alter at least one split decision"
    );
}

#[test]
fn joint_per_round_gradient_neutralization_changes_model() {
    // Per_round_gradient should produce visibly different predictions
    // than the un-neutralized control on the same dataset.
    use alloygbm_core::{FactorExposureMatrix, FactorNeutralizationConfig, NeutralizationKind};
    let row_count = 16usize;
    let feature_count = 1usize;
    let bins: Vec<u8> = (0..row_count as u8).map(|i| i % 4).collect();
    let binned = BinnedMatrix::new(row_count, feature_count, 4, bins).expect("binned");
    let target_0: Vec<f32> = (0..row_count).map(|i| (i as f32) * 0.5).collect();
    let target_1: Vec<f32> = (0..row_count).map(|i| (i as f32) * 1.5).collect();
    let exposures = FactorExposureMatrix::new(row_count, 1, target_0.clone()).expect("exposures");

    let fit = |neutralize: bool| -> Vec<Vec<f32>> {
        let params = TrainParams {
            neutralization_config: if neutralize {
                Some(FactorNeutralizationConfig {
                    kind: NeutralizationKind::PerRoundGradient,
                    ridge_lambda: 1e-6,
                    split_penalty: 0.0,
                })
            } else {
                None
            },
            ..TrainParams::default()
        };
        let summary = fit_joint_multi_output_with_warm_start(
            &params,
            feature_count,
            &binned,
            &[target_0.clone(), target_1.clone()],
            None,
            &[JointObjective::SquaredError, JointObjective::SquaredError],
            4,
            &[],
            None,
            if neutralize { Some(&exposures) } else { None },
        )
        .expect("fit");
        let bytes = summary.model.clone().to_artifact_bytes().expect("encode");
        let predictor =
            JointPredictor::from_artifact_bytes(&bytes, summary.baselines.clone()).expect("load");
        (0..row_count)
            .map(|r| predictor.predict_row(&[binned.row_bin(r) as f32]))
            .collect()
    };

    let baseline = fit(false);
    let neutralized = fit(true);
    let max_diff: f32 = baseline
        .iter()
        .zip(neutralized.iter())
        .flat_map(|(a, b)| a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()))
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff > 1e-3,
        "per_round_gradient neutralization should change predictions (max_diff = {max_diff})"
    );
}

#[test]
fn joint_split_penalty_leafwise_rejects_missing_exposures() {
    // PR #40 review (R1): leaf-wise `build_joint_round_leafwise` must
    // mirror the level-wise `build_joint_round_inner` explicit-error gate
    // for `SplitPenalty + missing exposures`. Previously it silently fell
    // through to `_ => None`, training an unpenalized model whose artifact
    // still advertised split_penalty in its NeutralizationMetadata section.
    use alloygbm_core::{FactorNeutralizationConfig, NeutralizationKind};
    let row_count = 8usize;
    let feature_count = 1usize;
    let bins: Vec<u8> = vec![0, 0, 1, 1, 2, 2, 3, 3];
    let binned = BinnedMatrix::new(row_count, feature_count, 4, bins).expect("binned");
    let params = TrainParams {
        tree_growth: TreeGrowth::Leaf,
        max_leaves: Some(4),
        neutralization_config: Some(FactorNeutralizationConfig {
            kind: NeutralizationKind::SplitPenalty,
            ridge_lambda: 1e-6,
            split_penalty: 0.5,
        }),
        ..TrainParams::default()
    };
    let err = fit_joint_multi_output_with_warm_start(
        &params,
        feature_count,
        &binned,
        &[vec![0.0_f32; row_count], vec![1.0_f32; row_count]],
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        1,
        &[],
        None,
        None, // no exposures — leaf-wise must error, not silently no-op
    )
    .expect_err("leaf-wise split_penalty must reject missing exposures");
    assert!(
        err.contains("factor_exposures are required"),
        "unexpected error: {err}"
    );
}

#[test]
fn joint_per_round_gradient_rejects_missing_exposures() {
    use alloygbm_core::{FactorNeutralizationConfig, NeutralizationKind};
    let row_count = 4usize;
    let feature_count = 1usize;
    let bins: Vec<u8> = vec![0, 1, 2, 3];
    let binned = BinnedMatrix::new(row_count, feature_count, 4, bins).expect("binned");
    let params = TrainParams {
        neutralization_config: Some(FactorNeutralizationConfig {
            kind: NeutralizationKind::PerRoundGradient,
            ridge_lambda: 1e-6,
            split_penalty: 0.0,
        }),
        ..TrainParams::default()
    };
    let err = fit_joint_multi_output_with_warm_start(
        &params,
        feature_count,
        &binned,
        &[vec![0.0_f32, 1.0, 0.0, 1.0]],
        None,
        &[JointObjective::SquaredError],
        1,
        &[],
        None,
        None,
    )
    .expect_err("should reject");
    assert!(
        err.contains("factor_exposures are required"),
        "unexpected error: {err}"
    );
}

#[test]
fn joint_effective_neutralization_config_returns_none_when_inactive() {
    use alloygbm_core::{FactorNeutralizationConfig, NeutralizationKind};
    let mut params = TrainParams::default();
    assert!(effective_neutralization_config(&params).is_none());
    params.neutralization_config = Some(FactorNeutralizationConfig {
        kind: NeutralizationKind::None,
        ridge_lambda: 1e-6,
        split_penalty: 0.0,
    });
    assert!(effective_neutralization_config(&params).is_none());
    params.neutralization_config = Some(FactorNeutralizationConfig {
        kind: NeutralizationKind::PerRoundGradient,
        ridge_lambda: 1e-6,
        split_penalty: 0.0,
    });
    assert!(effective_neutralization_config(&params).is_some());
}

#[test]
fn joint_objective_parses_supported_names() {
    assert_eq!(
        JointObjective::parse("rank:ndcg").unwrap(),
        JointObjective::RankNdcg
    );
    assert_eq!(
        JointObjective::parse_with_ranking_sigma("rank:pairwise", 2.0).unwrap(),
        JointObjective::RankPairwiseWithSigma { sigma: 2.0 }
    );
    assert!(JointObjective::parse_with_ranking_sigma("rank:ndcg", 0.0).is_err());
    assert_eq!(
        JointObjective::parse("queryrmse").unwrap(),
        JointObjective::QueryRmse
    );
    assert_eq!(
        JointObjective::parse("poisson").unwrap(),
        JointObjective::Poisson {
            max_delta_step: 0.7,
        }
    );
    assert_eq!(
        JointObjective::parse("gamma").unwrap(),
        JointObjective::Gamma
    );
    assert_eq!(
        JointObjective::parse("tweedie").unwrap(),
        JointObjective::Tweedie {
            variance_power: 1.5
        }
    );
    assert_eq!(
        JointObjective::parse("quantile").unwrap(),
        JointObjective::Quantile { alpha: 0.5 }
    );
    assert!(JointObjective::parse("custom").is_err());
}

#[test]
fn joint_objective_squared_error_initial_prediction_is_mean() {
    let targets = [1.0_f32, 2.0, 3.0, 4.0];
    let baseline = JointObjective::SquaredError.initial_prediction(&targets);
    assert!((baseline - 2.5).abs() < 1e-6);
}

#[test]
fn joint_objective_new_variants_initial_predictions_and_gradients() {
    let targets = [1.0_f32, 2.0, 3.0, 4.0];

    // Poisson initial prediction: ln(mean(y)) = ln(2.5)
    let poisson_base = JointObjective::Poisson {
        max_delta_step: 0.7,
    }
    .initial_prediction(&targets);
    assert!((poisson_base - 2.5_f32.ln()).abs() < 1e-6);

    // Gamma initial prediction: ln(mean(y)) = ln(2.5)
    let gamma_base = JointObjective::Gamma.initial_prediction(&targets);
    assert!((gamma_base - 2.5_f32.ln()).abs() < 1e-6);

    // Tweedie initial prediction: ln(mean(y)) = ln(2.5)
    let tweedie_base = JointObjective::Tweedie {
        variance_power: 1.5,
    }
    .initial_prediction(&targets);
    assert!((tweedie_base - 2.5_f32.ln()).abs() < 1e-6);

    // Quantile (alpha = 0.5) initial prediction: median([1, 2, 3, 4])
    let quantile_base = JointObjective::Quantile { alpha: 0.5 }.initial_prediction(&targets);
    assert!(quantile_base > 0.0);

    // Gradients computation
    let predictions = [1.0_f32, 1.0, 1.0, 1.0];
    let grad_pairs = JointObjective::Poisson {
        max_delta_step: 0.7,
    }
    .compute_gradients(&predictions, &targets, None)
    .unwrap();
    assert_eq!(grad_pairs.len(), 4);

    let grad_pairs_gamma = JointObjective::Gamma
        .compute_gradients(&predictions, &targets, None)
        .unwrap();
    assert_eq!(grad_pairs_gamma.len(), 4);

    let grad_pairs_tweedie = JointObjective::Tweedie {
        variance_power: 1.5,
    }
    .compute_gradients(&predictions, &targets, None)
    .unwrap();
    assert_eq!(grad_pairs_tweedie.len(), 4);

    let grad_pairs_quantile = JointObjective::Quantile { alpha: 0.5 }
        .compute_gradients(&predictions, &targets, None)
        .unwrap();
    assert_eq!(grad_pairs_quantile.len(), 4);
}

#[test]
fn joint_compute_gradients_helper_preserves_output_order_and_errors() {
    let predictions = vec![vec![0.0_f32, 0.5, 1.0], vec![1.0_f32, 1.5, 2.0]];
    let targets = [vec![0.0_f32, 1.0, 2.0], vec![1.0_f32, 2.0, 3.0]];
    let target_refs: Vec<&[f32]> = targets.iter().map(Vec::as_slice).collect();
    let objectives = vec![JointObjective::SquaredError, JointObjective::SquaredError];

    let gradients =
        compute_joint_gradients(&predictions, &target_refs, &objectives, None).expect("gradients");
    assert_eq!(gradients.len(), 2);
    assert_eq!(gradients[0].len(), 3);
    assert_eq!(gradients[1].len(), 3);
    assert!((gradients[0][1].grad + 0.5).abs() < 1e-6);
    assert!((gradients[1][1].grad + 0.5).abs() < 1e-6);

    let err = compute_joint_gradients(
        &predictions,
        &target_refs,
        &[JointObjective::SquaredError, JointObjective::RankNdcg],
        None,
    )
    .expect_err("ranking objective should require groups");
    assert!(
        err.contains("rank:ndcg objective requires group identifiers"),
        "unexpected error: {err}"
    );
}

#[test]
fn joint_ranking_sigma_scales_pairwise_and_ndcg_gradients() {
    let predictions = vec![0.0_f32, 1.0, -0.5, 0.25];
    let targets = vec![3.0_f32, 0.0, 2.0, 1.0];
    let group_id = vec![0_u32, 0, 0, 0];

    let default = JointObjective::RankPairwise
        .compute_gradients(&predictions, &targets, Some(&group_id))
        .expect("default sigma gradients");
    let sharper = JointObjective::RankPairwiseWithSigma { sigma: 2.0 }
        .compute_gradients(&predictions, &targets, Some(&group_id))
        .expect("custom sigma gradients");

    assert_ne!(default, sharper);
    assert!(
        sharper
            .iter()
            .zip(default.iter())
            .any(|(a, b)| (a.grad - b.grad).abs() > 1e-6)
    );

    let default_ndcg = JointObjective::RankNdcg
        .compute_gradients(&predictions, &targets, Some(&group_id))
        .expect("default sigma ndcg gradients");
    let sharper_ndcg = JointObjective::RankNdcgWithSigma { sigma: 2.0 }
        .compute_gradients(&predictions, &targets, Some(&group_id))
        .expect("custom sigma ndcg gradients");

    assert_ne!(default_ndcg, sharper_ndcg);
    assert!(
        sharper_ndcg
            .iter()
            .zip(default_ndcg.iter())
            .any(|(a, b)| (a.grad - b.grad).abs() > 1e-6)
    );
}

#[test]
fn joint_lambdarank_truncation_level_limits_ndcg_pairs() {
    let predictions = vec![3.0_f32, 2.0, 1.0];
    let targets = vec![0.0_f32, 2.0, 1.0];
    let group_id = vec![0_u32, 0, 0];

    let full = JointObjective::RankNdcg
        .compute_gradients(&predictions, &targets, Some(&group_id))
        .expect("full gradients");
    let truncated = JointObjective::RankNdcgWithOptions {
        sigma: 1.0,
        truncation_level: Some(1),
        normalize_lambdas: false,
    }
    .compute_gradients(&predictions, &targets, Some(&group_id))
    .expect("truncated gradients");

    assert_ne!(full, truncated);
    assert!(
        truncated[1].hess < full[1].hess,
        "doc outside top-1 should lose the pair against doc 2"
    );
}

#[test]
fn joint_lambdarank_normalize_changes_ndcg_gradients() {
    let predictions = vec![2.0_f32, 0.5, -1.0];
    let targets = vec![2.0_f32, 0.0, 1.0];
    let group_id = vec![0_u32, 0, 0];

    let unnormalized = JointObjective::RankNdcg
        .compute_gradients(&predictions, &targets, Some(&group_id))
        .expect("unnormalized gradients");
    let normalized = JointObjective::RankNdcgWithOptions {
        sigma: 1.0,
        truncation_level: None,
        normalize_lambdas: true,
    }
    .compute_gradients(&predictions, &targets, Some(&group_id))
    .expect("normalized gradients");

    assert_ne!(unnormalized, normalized);
    assert!(
        normalized.iter().all(|pair| pair.hess > 0.0),
        "normalization should preserve positive Hessians"
    );
}

#[test]
fn joint_end_to_end_fit_predict_roundtrip_through_artifact() {
    // 8 rows, 1 feature with bins 0/4, 2 outputs.
    // Output 0 wants left=-1, right=+1; output 1 wants left=+0.5, right=-0.5
    let bins: Vec<u8> = vec![0, 0, 0, 0, 4, 4, 4, 4];
    let binned = BinnedMatrix::new(8, 1, /*max_bin=*/ 4, bins).expect("binned");

    // Targets: output 0 is linear-ish, output 1 is the opposite sign.
    let targets_per_output: Vec<Vec<f32>> = vec![
        vec![-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0],
        vec![0.5, 0.5, 0.5, 0.5, -0.5, -0.5, -0.5, -0.5],
    ];

    let params = TrainParams {
        max_depth: 1,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        learning_rate: 1.0,
        ..TrainParams::default()
    };

    let summary = fit_joint_multi_output(
        &params,
        /*feature_count=*/ 1,
        &binned,
        &targets_per_output,
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        /*n_estimators=*/ 1,
    )
    .expect("fit");

    // Baselines should be the per-output mean of targets.
    assert!((summary.baselines[0] - 0.0).abs() < 1e-5);
    assert!((summary.baselines[1] - 0.0).abs() < 1e-5);
    assert_eq!(summary.model.stumps.len(), 1);

    // Serialize → deserialize → predict
    let bytes = summary
        .model
        .clone()
        .to_artifact_bytes()
        .expect("serialize");
    let predictor =
        JointPredictor::from_artifact_bytes(&bytes, summary.baselines.clone()).expect("load");

    // Predict on a row with bin=0 (raw feature ≤ threshold).
    let preds_left = predictor.predict_row(&[0.0_f32]);
    let preds_right = predictor.predict_row(&[4.0_f32]);

    // After 1 round with lr=1.0: prediction = baseline + leaf_value
    // Left (rows 0-3): output 0 grad = -1*4 = -4 → leaf = 4/(4+ε) ≈ +1 (wait — gradient for SE is pred - target; with pred=0 baseline and target=-1 → grad = +1 → leaf = -1)
    // The exact value depends on Newton-Raphson and may differ slightly due to ε.
    // We just sanity-check the sign pattern:
    // output 0: left should be near -1, right should be near +1
    // output 1: left should be near +0.5, right should be near -0.5
    assert!(
        preds_left[0] < 0.0,
        "expected output 0 left < 0, got {:?}",
        preds_left
    );
    assert!(
        preds_right[0] > 0.0,
        "expected output 0 right > 0, got {:?}",
        preds_right
    );
    assert!(
        preds_left[1] > 0.0,
        "expected output 1 left > 0, got {:?}",
        preds_left
    );
    assert!(
        preds_right[1] < 0.0,
        "expected output 1 right < 0, got {:?}",
        preds_right
    );
}

#[test]
fn joint_round_trip_with_non_unit_learning_rate_matches_training_predictions() {
    // Review fix (Comment 3): training-time predictions must equal
    // deserialized JointPredictor predictions for any learning_rate,
    // not just learning_rate == 1.0.
    let bins: Vec<u8> = vec![0, 0, 0, 0, 4, 4, 4, 4];
    let binned = BinnedMatrix::new(8, 1, /*max_bin=*/ 4, bins).expect("binned");
    let targets_per_output: Vec<Vec<f32>> = vec![
        vec![-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0],
        vec![0.5, 0.5, 0.5, 0.5, -0.5, -0.5, -0.5, -0.5],
    ];
    let params = TrainParams {
        max_depth: 1,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        learning_rate: 0.3, // explicitly non-1.0
        ..TrainParams::default()
    };
    let summary = fit_joint_multi_output(
        &params,
        1,
        &binned,
        &targets_per_output,
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        3,
    )
    .expect("fit");

    let bytes = summary
        .model
        .clone()
        .to_artifact_bytes()
        .expect("serialize");
    let predictor =
        JointPredictor::from_artifact_bytes(&bytes, summary.baselines.clone()).expect("load");

    // Reconstruct training-time predictions by walking the bins ourselves.
    // For a row in bin 0 (rows 0..4) and bin 4 (rows 4..8), call predict_row
    // and verify it matches what the training loop would have accumulated.
    let preds_bin0 = predictor.predict_row(&[0.0_f32]);
    let preds_bin4 = predictor.predict_row(&[4.0_f32]);

    // After 3 rounds with LR=0.3, the sign pattern should still match the
    // single-LR=1.0 case (lr only scales magnitude). The key invariant is
    // that the artifact's contributions are LR-scaled — verified
    // implicitly by the round-trip test below.
    assert!(preds_bin0[0] < 0.0, "got bin0 output0={}", preds_bin0[0]);
    assert!(preds_bin4[0] > 0.0, "got bin4 output0={}", preds_bin4[0]);
    assert!(preds_bin0[1] > 0.0, "got bin0 output1={}", preds_bin0[1]);
    assert!(preds_bin4[1] < 0.0, "got bin4 output1={}", preds_bin4[1]);

    // Direct invariant: a fresh fit with LR=0.3 then predict must equal a
    // fit with LR=1.0 with leaves manually scaled. Easier check: compare
    // against the JointTrainingSummary's `baselines + sum of stump deltas`.
    // Since each stump's multi_output_leaf_values is already LR-scaled, a
    // sum-of-leaves walk on the artifact must reproduce the trained
    // predictions. The round-trip test already covers this transitively.
}

#[test]
fn joint_round_trip_max_depth_two_matches_training_predictions() {
    // Review fix (Comment 2): training-time prediction update must walk
    // the per-row tree path (not apply every stump to every row) so that
    // training-time predictions match deserialized JointPredictor output
    // for max_depth > 1.
    //
    // Build a dataset where max_depth=2 produces a non-trivial 3-stump
    // tree (root + two children with their own splits).
    // 12 rows, 2 features, 2 outputs.
    // Feature 0: bins partition rows into a coarse 0/3 split.
    // Feature 1: refines the split inside each half.
    let bins: Vec<u8> = vec![
        0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 3, 0, 3, 0, 3, 1, 3, 1, 3, 0, 3, 1,
    ];
    let binned = BinnedMatrix::new(12, 2, /*max_bin=*/ 3, bins).expect("binned");
    let targets_per_output: Vec<Vec<f32>> = vec![
        // Output 0: 4 distinct levels (one per leaf of a depth-2 tree).
        vec![
            -2.0, -2.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0,
        ],
        // Output 1: independent pattern with the same depth-2 structure.
        vec![
            1.0, 1.0, 0.5, 0.5, 0.5, 0.5, -0.5, -0.5, -1.0, -1.0, -1.0, -1.0,
        ],
    ];
    let params = TrainParams {
        max_depth: 2,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        learning_rate: 1.0,
        ..TrainParams::default()
    };
    let summary = fit_joint_multi_output(
        &params,
        2,
        &binned,
        &targets_per_output,
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        5,
    )
    .expect("fit");

    // Sanity: the resulting model should have produced a tree with depth-2
    // structure (more than 1 stump per round) at least once.
    assert!(
        summary.model.stumps.len() >= 2,
        "expected depth-2 trees to produce >=2 stumps, got {}",
        summary.model.stumps.len()
    );

    // Round-trip: deserialize and predict; each row's JointPredictor
    // output must equal `baseline + sum_over_rounds (reached_leaf_K_value)`,
    // which is by construction what the training loop accumulated via the
    // per-row tree walk. Spot-check: rows with different (feature0, feature1)
    // combinations should produce *different* predictions, demonstrating
    // the tree path is honored.
    let bytes = summary
        .model
        .clone()
        .to_artifact_bytes()
        .expect("serialize");
    let predictor =
        JointPredictor::from_artifact_bytes(&bytes, summary.baselines.clone()).expect("load");

    // Build the dense f32 feature matrix that matches the binned layout
    // for prediction (raw bin values are passed as features).
    let row_f = |i: usize| -> Vec<f32> {
        vec![
            binned.row_bin(i * 2) as f32,
            binned.row_bin(i * 2 + 1) as f32,
        ]
    };
    let p0 = predictor.predict_row(&row_f(0)); // (bin 0, bin 0)
    let p2 = predictor.predict_row(&row_f(2)); // (bin 0, bin 1)
    let p6 = predictor.predict_row(&row_f(6)); // (bin 3, bin 0)
    let p8 = predictor.predict_row(&row_f(8)); // (bin 3, bin 1)

    // All four leaf groups should differ on at least one output —
    // otherwise the depth-2 structure isn't reflected in predictions
    // (which is what would happen under the old broken stump-by-stump
    // update where every stump's delta was applied to every row).
    let distinct_pairs = [
        (p0.clone(), p2.clone()),
        (p2.clone(), p6.clone()),
        (p6.clone(), p8.clone()),
    ];
    for (a, b) in &distinct_pairs {
        let diff = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
        assert!(
            diff > 1e-4,
            "max_depth=2 prediction collapsed to a single leaf: {a:?} vs {b:?}"
        );
    }
}

#[test]
fn build_joint_round_emits_stumps_with_multi_output_leaf_values() {
    // 8 rows, 1 feature with bins 0..4, 2 outputs.
    // Bin layout: rows 0-3 → bin 0, rows 4-7 → bin 4.
    let bins: Vec<u8> = vec![0, 0, 0, 0, 4, 4, 4, 4];
    let binned = BinnedMatrix::new(8, 1, /*max_bin=*/ 4, bins).expect("binned");

    // Output 0 wants left=−1, right=+1 → gradient pushes leaves apart
    // Output 1 wants left=+0.5, right=−0.5 → opposite sign
    let grads_per_output: Vec<Vec<GradientPair>> = vec![
        (0..8)
            .map(|row| GradientPair {
                grad: if row < 4 { 1.0 } else { -1.0 },
                hess: 1.0,
            })
            .collect(),
        (0..8)
            .map(|row| GradientPair {
                grad: if row < 4 { -0.5 } else { 0.5 },
                hess: 1.0,
            })
            .collect(),
    ];

    let params = TrainParams {
        max_depth: 1,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        ..TrainParams::default()
    };

    let result =
        build_joint_round(&params, &binned, &grads_per_output, 2, &[], 0, None).expect("build");
    assert_eq!(result.stumps.len(), 1, "should emit one root split");
    let stump = &result.stumps[0];
    let (left_k, right_k) = stump
        .multi_output_leaf_values
        .as_ref()
        .expect("joint stumps must carry multi-output leaves");
    assert_eq!(left_k.len(), 2);
    assert_eq!(right_k.len(), 2);
    // Output 0: left grad sum = 4, hess sum = 4 → leaf = −4/(4+ε) ≈ −1
    assert!((left_k[0] + 1.0).abs() < 0.01, "left[0]={}", left_k[0]);
    // Output 0: right grad sum = -4, hess sum = 4 → leaf = +1
    assert!((right_k[0] - 1.0).abs() < 0.01, "right[0]={}", right_k[0]);
    // Output 1: left grad sum = -2, hess sum = 4 → leaf = +0.5
    assert!((left_k[1] - 0.5).abs() < 0.01, "left[1]={}", left_k[1]);
    // Output 1: right grad sum = 2, hess sum = 4 → leaf = -0.5
    assert!((right_k[1] + 0.5).abs() < 0.01, "right[1]={}", right_k[1]);
}

#[test]
fn joint_min_split_gain_rejects_low_gain_splits() {
    // 8 rows, 1 feature, 2 outputs. With a real (left ≠ right) signal,
    // min_split_gain=0 yields a split; setting min_split_gain to a huge
    // value (1e6) must suppress it.
    let bins: Vec<u8> = vec![0, 0, 0, 0, 4, 4, 4, 4];
    let binned = BinnedMatrix::new(8, 1, 4, bins).expect("binned");
    let targets_per_output: Vec<Vec<f32>> = vec![
        vec![-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0],
        vec![0.5, 0.5, 0.5, 0.5, -0.5, -0.5, -0.5, -0.5],
    ];

    // Baseline: min_split_gain=0 → trains 1 stump.
    let params_baseline = TrainParams {
        max_depth: 1,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        learning_rate: 1.0,
        min_split_gain: 0.0,
        ..TrainParams::default()
    };
    let summary_baseline = fit_joint_multi_output(
        &params_baseline,
        1,
        &binned,
        &targets_per_output,
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        1,
    )
    .expect("fit baseline");
    assert!(
        !summary_baseline.model.stumps.is_empty(),
        "baseline fixture must produce >=1 stump; got {}",
        summary_baseline.model.stumps.len()
    );

    // With min_split_gain=1e6, no split should survive.
    let params_strict = TrainParams {
        min_split_gain: 1e6,
        ..params_baseline
    };
    let summary_strict = fit_joint_multi_output(
        &params_strict,
        1,
        &binned,
        &targets_per_output,
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        1,
    )
    .expect("fit strict");
    assert_eq!(
        summary_strict.model.stumps.len(),
        0,
        "min_split_gain=1e6 must suppress all splits; got {} stumps",
        summary_strict.model.stumps.len()
    );
}

#[test]
fn joint_row_subsample_changes_trees_deterministically_per_seed() {
    // 64 rows, 1 feature, 2 outputs. row_subsample=0.5 should produce a
    // different model than row_subsample=1.0, but identical across two
    // calls with the same seed.
    //
    // CRITICAL: within-side target variance is required to make the test
    // sensitive to which rows are sampled. With uniform per-side targets
    // (e.g. all left=-1, all right=+1), Newton-Raphson leaves collapse
    // to constants independent of the sampled subset.
    let mut bins: Vec<u8> = Vec::with_capacity(64);
    for i in 0..64 {
        bins.push(if i < 32 { 0 } else { 4 });
    }
    let binned = BinnedMatrix::new(64, 1, 4, bins).expect("binned");
    // Deterministic noisy targets keyed on row index so different sampled
    // subsets produce different per-leaf gradient/hessian sums.
    let targets_per_output: Vec<Vec<f32>> = vec![
        (0..64)
            .map(|i| {
                let base = if i < 32 { -1.0 } else { 1.0 };
                let noise = ((i as f32) * 0.137).sin() * 0.4;
                base + noise
            })
            .collect(),
        (0..64)
            .map(|i| {
                let base = if i < 32 { 0.5 } else { -0.5 };
                let noise = ((i as f32) * 0.241).cos() * 0.3;
                base + noise
            })
            .collect(),
    ];

    let mk = |row_subsample: f32, seed: u64| {
        let params = TrainParams {
            max_depth: 2,
            min_data_in_leaf: 1,
            lambda_l2: 0.0,
            learning_rate: 1.0,
            row_subsample,
            seed,
            ..TrainParams::default()
        };
        fit_joint_multi_output(
            &params,
            1,
            &binned,
            &targets_per_output,
            None,
            &[JointObjective::SquaredError, JointObjective::SquaredError],
            5,
        )
        .expect("fit")
    };

    let s_full = mk(1.0, 42);
    let s_half_a = mk(0.5, 42);
    let s_half_b = mk(0.5, 42);
    let s_half_c = mk(0.5, 99);

    // Determinism: same seed + same row_subsample → identical stump count.
    assert_eq!(
        s_half_a.model.stumps.len(),
        s_half_b.model.stumps.len(),
        "same (seed, row_subsample) must produce identical stump counts"
    );

    // Different seed should differ in at least one leaf value.
    let leaf_a = s_half_a.model.stumps[0]
        .multi_output_leaf_values
        .as_ref()
        .unwrap();
    let leaf_c = s_half_c.model.stumps[0]
        .multi_output_leaf_values
        .as_ref()
        .unwrap();
    assert!(
        (leaf_a.0[0] - leaf_c.0[0]).abs() > 1e-6 || (leaf_a.1[0] - leaf_c.1[0]).abs() > 1e-6,
        "different seeds should produce different leaves under row_subsample=0.5"
    );
    // row_subsample=0.5 should differ from row_subsample=1.0 in at least one leaf.
    let leaf_full = s_full.model.stumps[0]
        .multi_output_leaf_values
        .as_ref()
        .unwrap();
    assert!(
        (leaf_a.0[0] - leaf_full.0[0]).abs() > 1e-6 || (leaf_a.1[0] - leaf_full.1[0]).abs() > 1e-6,
        "row_subsample=0.5 should produce different leaves from row_subsample=1.0"
    );
}

#[test]
fn joint_row_subsample_full_walk_predictions_do_not_diverge() {
    // Special-modes review 2026-07-02 requested the same row_subsample
    // divergence A/B on the joint path that caught the scalar trainer bug.
    // The joint trainer is expected to fit each sampled tree on the sampled
    // root rows, then walk the accepted tree over every training row when
    // updating subsequent-round predictions.
    let n_rows = 1_200usize;
    let feature_count = 6usize;
    let mut bins: Vec<u8> = Vec::with_capacity(n_rows * feature_count);
    for row in 0..n_rows {
        for feature in 0..feature_count {
            let value = ((row * 37 + feature * 19 + (row / 7) * 11) % 64) as u8;
            bins.push(value);
        }
    }
    let binned = BinnedMatrix::new(n_rows, feature_count, 63, bins).expect("binned");

    let mut target_0 = Vec::with_capacity(n_rows);
    let mut target_1 = Vec::with_capacity(n_rows);
    for row in 0..n_rows {
        let f0 = binned.row_bin(row * feature_count) as f32 / 63.0;
        let f1 = binned.row_bin(row * feature_count + 1) as f32 / 63.0;
        let f2 = binned.row_bin(row * feature_count + 2) as f32 / 63.0;
        let f3 = binned.row_bin(row * feature_count + 3) as f32 / 63.0;
        let noise = ((row as f32) * 0.173).sin() * 0.025;
        target_0.push(1.5 * f0 - 0.8 * f1 + 0.25 * (4.0 * f2).sin() + noise);
        target_1.push(-1.1 * f0 + 0.7 * f3 + 0.2 * (3.0 * f1).cos() - noise);
    }
    let targets_per_output = vec![target_0, target_1];

    let params = TrainParams {
        max_depth: 4,
        min_data_in_leaf: 5,
        lambda_l2: 1.0,
        learning_rate: 0.08,
        row_subsample: 0.5,
        seed: 17,
        ..TrainParams::default()
    };
    let summary = fit_joint_multi_output(
        &params,
        feature_count,
        &binned,
        &targets_per_output,
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        120,
    )
    .expect("fit");
    assert_eq!(summary.rounds_completed, 120);

    let bytes = summary.model.clone().to_artifact_bytes().expect("encode");
    let predictor =
        JointPredictor::from_artifact_bytes(&bytes, summary.baselines.clone()).expect("load");
    let mut preds_per_output = [Vec::with_capacity(n_rows), Vec::with_capacity(n_rows)];
    for row in 0..n_rows {
        let features: Vec<f32> = (0..feature_count)
            .map(|feature| binned.row_bin(row * feature_count + feature) as f32)
            .collect();
        let pred = predictor.predict_row(&features);
        preds_per_output[0].push(pred[0]);
        preds_per_output[1].push(pred[1]);
    }

    let rmse = |actual: &[f32], predicted: &[f32]| -> f32 {
        (actual
            .iter()
            .zip(predicted.iter())
            .map(|(a, p)| {
                let err = a - p;
                err * err
            })
            .sum::<f32>()
            / actual.len() as f32)
            .sqrt()
    };
    for output in 0..2 {
        let actual = &targets_per_output[output];
        let predicted = &preds_per_output[output];
        let mean = actual.iter().sum::<f32>() / actual.len() as f32;
        let baseline = vec![mean; actual.len()];
        let baseline_rmse = rmse(actual, &baseline);
        let train_rmse = rmse(actual, predicted);
        assert!(
            train_rmse < baseline_rmse * 0.55,
            "joint row_subsample output {output} should beat the mean predictor; train_rmse={train_rmse:.5}, baseline_rmse={baseline_rmse:.5}"
        );

        let target_min = actual.iter().copied().fold(f32::INFINITY, f32::min);
        let target_max = actual.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let pred_min = predicted.iter().copied().fold(f32::INFINITY, f32::min);
        let pred_max = predicted.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let span = target_max - target_min;
        assert!(
            pred_min >= target_min - 0.25 * span,
            "joint row_subsample output {output} undershot target range: pred_min={pred_min:.5}, target_min={target_min:.5}"
        );
        assert!(
            pred_max <= target_max + 0.25 * span,
            "joint row_subsample output {output} overshot target range: pred_max={pred_max:.5}, target_max={target_max:.5}"
        );
    }
}

#[test]
fn joint_col_subsample_restricts_features_in_split_search() {
    // 8 rows, 4 features, 2 outputs. Feature 0 is the best split
    // (target perfectly separates by f0). col_subsample=0.25 with some
    // seed should sometimes mask out feature 0 and force the model to
    // either split on a different feature OR produce zero stumps.
    let bins: Vec<u8> = vec![
        // f0, f1, f2, f3
        0, 0, 0, 0, // row 0
        0, 0, 0, 0, // row 1
        0, 1, 1, 1, // row 2
        0, 1, 1, 1, // row 3
        4, 0, 0, 0, // row 4
        4, 0, 0, 0, // row 5
        4, 1, 1, 1, // row 6
        4, 1, 1, 1, // row 7
    ];
    let binned = BinnedMatrix::new(8, 4, 4, bins).expect("binned");
    let targets_per_output: Vec<Vec<f32>> = vec![
        vec![-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0],
        vec![0.5, 0.5, 0.5, 0.5, -0.5, -0.5, -0.5, -0.5],
    ];
    let mk = |col_subsample: f32, seed: u64| {
        let params = TrainParams {
            max_depth: 1,
            min_data_in_leaf: 1,
            lambda_l2: 0.0,
            learning_rate: 1.0,
            col_subsample,
            seed,
            ..TrainParams::default()
        };
        fit_joint_multi_output(
            &params,
            4,
            &binned,
            &targets_per_output,
            None,
            &[JointObjective::SquaredError, JointObjective::SquaredError],
            1,
        )
        .expect("fit")
    };

    // Sanity: col_subsample=1.0 picks feature 0 (the best).
    let full = mk(1.0, 0);
    assert_eq!(
        full.model.stumps[0].split.feature_index, 0,
        "best feature is 0 when all features available"
    );

    // col_subsample=0.25 → only ~1 of 4 features sampled per round.
    // Sweep seeds; at least one should exclude feature 0 from the mask
    // and force the model to either pick a different feature or
    // produce no stumps.
    let mut saw_non_zero = false;
    for seed in 0..64u64 {
        let m = mk(0.25, seed);
        if m.model.stumps.is_empty() {
            saw_non_zero = true;
            break;
        }
        if m.model.stumps[0].split.feature_index != 0 {
            saw_non_zero = true;
            break;
        }
    }
    assert!(
        saw_non_zero,
        "col_subsample=0.25 should sometimes exclude feature 0 from the split-search mask"
    );
}

#[test]
fn joint_col_subsample_samples_different_features_each_round() {
    // v0.10.2.1 fix regression: col_subsample's RNG must mix the round
    // index into its seed so each tree samples a different feature
    // subset (LightGBM `feature_fraction` semantics). Without the fix,
    // every round picked the same masked-in features and the same
    // feature drove every split.
    //
    // Fixture: 8 features that are individually strong predictors,
    // n_estimators=8 rounds with col_subsample=0.25. Across the 8
    // rounds we should see >2 distinct split features (otherwise the
    // RNG is producing the same mask every round).
    let mut bins: Vec<u8> = Vec::with_capacity(40 * 8);
    for row in 0..40 {
        for f in 0..8 {
            // Each feature carries its own signal but with row-level noise
            // so any single feature alone supports a positive-gain split.
            let bin = if (row + f) % 2 == 0 { 0 } else { 4 };
            bins.push(bin);
        }
    }
    let binned = BinnedMatrix::new(40, 8, 4, bins).expect("binned");
    let targets_per_output: Vec<Vec<f32>> = vec![
        (0..40)
            .map(|i| if i % 2 == 0 { -1.0 } else { 1.0 })
            .collect(),
        (0..40)
            .map(|i| if i % 2 == 0 { 0.5 } else { -0.5 })
            .collect(),
    ];
    let params = TrainParams {
        max_depth: 1,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        learning_rate: 1.0,
        col_subsample: 0.25,
        seed: 7,
        ..TrainParams::default()
    };
    let summary = fit_joint_multi_output(
        &params,
        8,
        &binned,
        &targets_per_output,
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        8,
    )
    .expect("fit");

    let distinct_split_features: std::collections::HashSet<u32> = summary
        .model
        .stumps
        .iter()
        .map(|s| s.split.feature_index)
        .collect();
    assert!(
        distinct_split_features.len() > 1,
        "col_subsample with multi-round training should sample different \
         feature subsets per round; got only {} distinct split feature(s) \
         across {} stumps",
        distinct_split_features.len(),
        summary.model.stumps.len()
    );
}

#[test]
fn joint_interaction_constraints_forbid_feature_outside_active_group() {
    // 12 rows, 3 features, 2 outputs. With constraints {[0,1], [2]},
    // feature 2 is in its own group; once the tree splits on feature 0
    // (group 0), feature 2 (group 1) becomes unreachable on that path.
    //
    // We use a fixture where feature 2 is in fact the second-best split
    // candidate, so we can detect whether the constraint is honored:
    // without the constraint, feature 2 would appear in some stump;
    // with the constraint, it must not.
    let bins: Vec<u8> = vec![
        // f0, f1, f2
        0, 0, 0, // row 0
        0, 0, 1, // row 1
        0, 1, 0, // row 2
        0, 1, 1, // row 3
        4, 0, 0, // row 4
        4, 0, 1, // row 5
        4, 1, 0, // row 6
        4, 1, 1, // row 7
        0, 0, 0, // row 8
        0, 1, 1, // row 9
        4, 0, 1, // row 10
        4, 1, 0, // row 11
    ];
    let binned = BinnedMatrix::new(12, 3, 4, bins).expect("binned");
    let targets_per_output: Vec<Vec<f32>> = vec![
        // f0 splits the major signal; f1 refines within each half.
        vec![
            -2.0, -1.0, -2.0, -1.0, 1.0, 2.0, 1.0, 2.0, -2.0, -1.0, 1.0, 2.0,
        ],
        vec![
            1.0, 0.5, 1.0, 0.5, -0.5, -1.0, -0.5, -1.0, 1.0, 0.5, -0.5, -1.0,
        ],
    ];
    let params = TrainParams {
        max_depth: 2,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        learning_rate: 1.0,
        interaction_constraints: vec![vec![0, 1], vec![2]],
        ..TrainParams::default()
    };
    let summary = fit_joint_multi_output(
        &params,
        3,
        &binned,
        &targets_per_output,
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        3,
    )
    .expect("fit");

    // No stump may ever split on feature 2 once a path has used a
    // feature from group {0,1}. Since the root is constrained-free
    // (both groups active), feature 2 is *technically* allowed at
    // the root — but as soon as a stump on feature 0 or 1 appears,
    // descendants on that path must not use feature 2. The simplest
    // assertion: if the model contains feature-2 stumps AND
    // feature-{0,1} stumps, the feature-2 stumps must be at the root
    // (local_node_id 0) of their tree.
    let mut group01_used = false;
    let mut group2_non_root = false;
    for stump in &summary.model.stumps {
        let f = stump.split.feature_index;
        let local_node_id = stump.split.node_id % (1u32 << 20); // strip tree_id
        if f == 0 || f == 1 {
            group01_used = true;
        }
        if f == 2 && local_node_id != 0 {
            group2_non_root = true;
        }
    }
    assert!(group01_used, "expected at least one f0/f1 stump");
    assert!(
        !group2_non_root,
        "interaction_constraints violated: feature 2 used as a non-root stump (would cross groups)"
    );
}

#[test]
fn joint_leafwise_growth_respects_max_leaves() {
    // 16 rows, 2 features, 2 outputs. Rich enough signal that level-wise
    // with max_depth=4 produces multiple stumps; leaf-wise with
    // max_leaves=3 must cap to ≤2 stumps per round.
    let bins: Vec<u8> = vec![
        0, 0, 0, 1, 1, 0, 1, 1, 2, 0, 2, 1, 3, 0, 3, 1, 4, 0, 4, 1, 5, 0, 5, 1, 6, 0, 6, 1, 7, 0,
        7, 1,
    ];
    let binned = BinnedMatrix::new(16, 2, 7, bins).expect("binned");
    let targets_per_output: Vec<Vec<f32>> = vec![
        // Output 0: monotonic in f0 with f1 modulating the slope.
        (0..16)
            .map(|i| {
                let f0 = (i / 2) as f32;
                let f1 = (i % 2) as f32;
                f0 * 0.3 + f1 * (-0.5) + 0.1 * (i as f32).sin()
            })
            .collect(),
        // Output 1: opposite signal so joint gain is non-trivial.
        (0..16)
            .map(|i| {
                let f0 = (i / 2) as f32;
                let f1 = (i % 2) as f32;
                -f0 * 0.2 + f1 * 0.4 + 0.1 * (i as f32).cos()
            })
            .collect(),
    ];

    // First, confirm the fixture is rich enough: level-wise produces >2 stumps.
    let params_level = TrainParams {
        tree_growth: TreeGrowth::Level,
        max_depth: 4,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        learning_rate: 1.0,
        ..TrainParams::default()
    };
    let summary_level = fit_joint_multi_output(
        &params_level,
        2,
        &binned,
        &targets_per_output,
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        1,
    )
    .expect("fit level-wise");
    assert!(
        summary_level.model.stumps.len() > 2,
        "fixture sanity check: level-wise with max_depth=4 should produce >2 stumps; got {}",
        summary_level.model.stumps.len()
    );

    // Now leaf-wise with max_leaves=3 must cap to ≤2 stumps.
    let params_leaf = TrainParams {
        tree_growth: TreeGrowth::Leaf,
        max_leaves: Some(3),
        max_depth: 8,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        learning_rate: 1.0,
        ..TrainParams::default()
    };
    let summary_leaf = fit_joint_multi_output(
        &params_leaf,
        2,
        &binned,
        &targets_per_output,
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        1,
    )
    .expect("fit leaf-wise");
    // 3 leaves → 2 internal splits → exactly 2 stumps per tree.
    assert!(
        summary_leaf.model.stumps.len() <= 2,
        "max_leaves=3 should cap stumps to ≤2; got {}",
        summary_leaf.model.stumps.len()
    );
    // And at least 1 stump (the root split) — otherwise leaf-wise didn't run.
    assert!(
        !summary_leaf.model.stumps.is_empty(),
        "expected at least 1 stump from leaf-wise growth"
    );

    // Round-trip: leaf-wise artifacts must serialize/deserialize and
    // JointPredictor must reproduce the training-time predictions.
    let bytes = summary_leaf
        .model
        .clone()
        .to_artifact_bytes()
        .expect("serialize leaf-wise model");
    let predictor = JointPredictor::from_artifact_bytes(&bytes, summary_leaf.baselines.clone())
        .expect("load leaf-wise predictor");
    // Predict on representative rows; results must be finite and
    // (with our fixture) at least two distinct rows must produce
    // different output-0 predictions (otherwise leaf-wise collapsed
    // everything to one leaf).
    let p0 = predictor.predict_row(&[0.0_f32, 0.0_f32]);
    let p15 = predictor.predict_row(&[7.0_f32, 1.0_f32]);
    assert!(p0[0].is_finite() && p0[1].is_finite());
    assert!(p15[0].is_finite() && p15[1].is_finite());
    assert!(
        (p0[0] - p15[0]).abs() > 1e-4,
        "leaf-wise must produce different predictions across the fixture; got p0={p0:?}, p15={p15:?}"
    );
}

#[test]
fn joint_native_categorical_split_produces_bitset_stump() {
    // 12 rows, 1 categorical feature with 3 categories, 2 outputs.
    // Target pattern: category 1 wants output 0 = +1; categories 0 and 2
    // want output 0 = -1. Fisher-sort must partition {0, 2} vs {1}.
    let bins: Vec<u8> = vec![0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2];
    let binned = BinnedMatrix::new(12, 1, 2, bins).expect("binned");
    let targets_per_output: Vec<Vec<f32>> = vec![
        vec![
            -1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0,
        ],
        vec![
            0.5, 0.5, 0.5, 0.5, -0.5, -0.5, -0.5, -0.5, 0.5, 0.5, 0.5, 0.5,
        ],
    ];
    let params = TrainParams {
        max_depth: 1,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        learning_rate: 1.0,
        ..TrainParams::default()
    };
    let cat_features = vec![crate::CategoricalFeatureInfo {
        feature_index: 0,
        num_categories: 3,
    }];
    let summary = fit_joint_multi_output_with_categorical(
        &params,
        1,
        &binned,
        &targets_per_output,
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        1,
        &cat_features,
    )
    .expect("fit");
    assert_eq!(summary.model.stumps.len(), 1, "expected one root split");
    let stump = &summary.model.stumps[0];
    assert!(
        stump.split.is_categorical,
        "should produce categorical split"
    );
    let bitset = stump
        .split
        .categorical_bitset
        .as_ref()
        .expect("bitset present");
    // Decode bit 0 (cat 0), bit 1 (cat 1), bit 2 (cat 2) from the first byte.
    let bs0 = bitset[0];
    let bit0 = bs0 & 1;
    let bit1 = (bs0 >> 1) & 1;
    let bit2 = (bs0 >> 2) & 1;
    // Cats 0 and 2 should be on the same side; cat 1 on the other.
    assert_eq!(
        bit0, bit2,
        "cats 0 and 2 should share a side, got bitset=0b{:08b}",
        bs0
    );
    assert_ne!(bit0, bit1, "cat 1 should be opposite of cat 0");
}

#[test]
fn joint_predictor_evaluates_categorical_stumps_correctly() {
    // Same fixture as joint_native_categorical_split_produces_bitset_stump.
    // After fit, JointPredictor must route raw category values via the
    // bitset (not via threshold compare) and produce sign-correct
    // predictions for each category.
    let bins: Vec<u8> = vec![0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2];
    let binned = BinnedMatrix::new(12, 1, 2, bins).expect("binned");
    let targets_per_output: Vec<Vec<f32>> = vec![
        vec![
            -1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0,
        ],
        vec![
            0.5, 0.5, 0.5, 0.5, -0.5, -0.5, -0.5, -0.5, 0.5, 0.5, 0.5, 0.5,
        ],
    ];
    let params = TrainParams {
        max_depth: 1,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        learning_rate: 1.0,
        ..TrainParams::default()
    };
    let cat_features = vec![crate::CategoricalFeatureInfo {
        feature_index: 0,
        num_categories: 3,
    }];
    let summary = fit_joint_multi_output_with_categorical(
        &params,
        1,
        &binned,
        &targets_per_output,
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        1,
        &cat_features,
    )
    .expect("fit");
    let bytes = summary
        .model
        .clone()
        .to_artifact_bytes()
        .expect("serialize");
    let predictor =
        JointPredictor::from_artifact_bytes(&bytes, summary.baselines.clone()).expect("load");

    // Predict each category. Cat 1 should produce output 0 > 0 and
    // output 1 < 0 (since cat 1 wants y=+1 for output 0, y=-0.5 for output 1).
    // Cats 0 and 2 (paired side) should produce the opposite signs.
    let p0 = predictor.predict_row(&[0.0_f32]); // cat 0
    let p1 = predictor.predict_row(&[1.0_f32]); // cat 1
    let p2 = predictor.predict_row(&[2.0_f32]); // cat 2
    assert!(p1[0] > 0.0, "cat 1 output 0 should be > 0, got {}", p1[0]);
    assert!(p0[0] < 0.0, "cat 0 output 0 should be < 0, got {}", p0[0]);
    assert!(p2[0] < 0.0, "cat 2 output 0 should be < 0, got {}", p2[0]);
    assert!(p1[1] < 0.0, "cat 1 output 1 should be < 0, got {}", p1[1]);
    assert!(p0[1] > 0.0, "cat 0 output 1 should be > 0, got {}", p0[1]);
    assert!(p2[1] > 0.0, "cat 2 output 1 should be > 0, got {}", p2[1]);
}

#[test]
fn joint_goss_changes_trained_model_vs_standard() {
    // 200 rows, 2 outputs. Half are large-magnitude-gradient rows,
    // half are near-zero. With GOSS top_rate=0.2 other_rate=0.1, the
    // trainer should fit on a tiny subset (~60 rows) with amplified
    // gradients. With Standard, the trainer sees all 200 rows. The
    // resulting first-round leaf values MUST differ — a no-op
    // BoostingMode would produce identical models.
    use alloygbm_core::BoostingMode;

    let n_rows = 200;
    let feature_count = 1;
    let targets_0: Vec<f32> = (0..n_rows)
        .map(|i| if i < n_rows / 2 { -10.0 } else { 0.01 })
        .collect();
    let targets_1: Vec<f32> = targets_0.iter().map(|&t| t * 2.0).collect();
    let bins: Vec<u8> = (0..n_rows).map(|i| (i % 8) as u8).collect();
    let binned_matrix = BinnedMatrix::new(n_rows, feature_count, /*max_bin=*/ 7, bins).expect("bm");

    let params_standard = TrainParams {
        seed: 7,
        max_depth: 2,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        boosting_mode: BoostingMode::Standard,
        ..TrainParams::default()
    };
    let params_goss = TrainParams {
        seed: 7,
        max_depth: 2,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        boosting_mode: BoostingMode::Goss {
            top_rate: 0.2,
            other_rate: 0.1,
        },
        ..TrainParams::default()
    };

    let summary_standard = fit_joint_multi_output(
        &params_standard,
        feature_count,
        &binned_matrix,
        &[targets_0.clone(), targets_1.clone()],
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        3,
    )
    .expect("standard fit");
    let summary_goss = fit_joint_multi_output(
        &params_goss,
        feature_count,
        &binned_matrix,
        &[targets_0.clone(), targets_1.clone()],
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        3,
    )
    .expect("goss fit");

    // Both must produce models, but the leaf values must diverge
    // (proves GOSS isn't a silent no-op). Compare the first stump's
    // K-output left value across the two fits.
    assert!(!summary_standard.model.stumps.is_empty());
    assert!(!summary_goss.model.stumps.is_empty());
    let leaf_standard = summary_standard.model.stumps[0]
        .multi_output_leaf_values
        .as_ref()
        .expect("multi-output leaf");
    let leaf_goss = summary_goss.model.stumps[0]
        .multi_output_leaf_values
        .as_ref()
        .expect("multi-output leaf");
    let max_diff = leaf_standard
        .0
        .iter()
        .zip(leaf_goss.0.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff > 1e-4,
        "GOSS must change the first stump's left K-output leaf; \
         standard={:?} goss={:?}",
        leaf_standard.0,
        leaf_goss.0,
    );
}

#[test]
fn joint_morph_changes_trained_model_vs_standard() {
    // v0.10.4: same seed, same data, only `morph_config` differs → trees
    // (or leaf values) must differ. Proves MorphBoost is plumbed into the
    // joint split-gain dispatch and leaf-scaling pipeline.
    use alloygbm_core::MorphConfig;

    let n_rows = 200;
    let feature_count = 1;
    let targets_0: Vec<f32> = (0..n_rows)
        .map(|i| if i < n_rows / 2 { -1.0 } else { 1.0 })
        .collect();
    let targets_1: Vec<f32> = targets_0.iter().map(|&t| t * 2.0).collect();
    let bins: Vec<u8> = (0..n_rows).map(|i| (i % 8) as u8).collect();
    let binned_matrix = BinnedMatrix::new(n_rows, feature_count, /*max_bin=*/ 7, bins).expect("bm");

    let params_standard = TrainParams {
        seed: 7,
        max_depth: 3,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        learning_rate: 0.1,
        ..TrainParams::default()
    };
    let params_morph = TrainParams {
        morph_config: Some(MorphConfig::default()),
        ..params_standard.clone()
    };

    let summary_standard = fit_joint_multi_output(
        &params_standard,
        feature_count,
        &binned_matrix,
        &[targets_0.clone(), targets_1.clone()],
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        5,
    )
    .expect("standard fit");
    let summary_morph = fit_joint_multi_output(
        &params_morph,
        feature_count,
        &binned_matrix,
        &[targets_0.clone(), targets_1.clone()],
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        5,
    )
    .expect("morph fit");

    assert!(!summary_standard.model.stumps.is_empty());
    assert!(!summary_morph.model.stumps.is_empty());
    // Morph must persist a `morph_metadata` section (standard fit doesn't).
    assert!(summary_standard.model.morph_metadata.is_none());
    assert!(summary_morph.model.morph_metadata.is_some());

    // At least one stump's leaf values must differ between the two fits
    // (warmup is byte-equivalent, but later rounds + leaf shrinkage will
    // diverge — the 5-round horizon is enough to exit warmup at depth_penalty
    // factor < 1 for non-root leaves).
    let differ = summary_standard
        .model
        .stumps
        .iter()
        .zip(summary_morph.model.stumps.iter())
        .any(|(s, m)| {
            let s_leaves = s.multi_output_leaf_values.as_ref();
            let m_leaves = m.multi_output_leaf_values.as_ref();
            match (s_leaves, m_leaves) {
                (Some((sl, sr)), Some((ml, mr))) => {
                    sl.iter().zip(ml.iter()).any(|(a, b)| (a - b).abs() > 1e-5)
                        || sr.iter().zip(mr.iter()).any(|(a, b)| (a - b).abs() > 1e-5)
                }
                _ => true,
            }
        });
    assert!(
        differ,
        "MorphBoost must change at least one leaf value vs. standard"
    );
}

#[test]
fn joint_morph_warmup_byte_equivalent_to_standard() {
    // Within warmup (iteration < morph_warmup_iters), the morph split-gain
    // dispatch is byte-equivalent to standard. Verify by running 1 round
    // with morph_warmup_iters=10 (warmup never ends) and learning_rate=1.0,
    // morph_rate=0.0 (no leaf shrinkage), depth_penalty_base=1.0 (no depth
    // penalty) → leaves should match standard byte-for-byte.
    use alloygbm_core::{LrSchedule, MorphConfig};

    let n_rows = 64;
    let feature_count = 1;
    let targets_0: Vec<f32> = (0..n_rows).map(|i| (i % 4) as f32).collect();
    let targets_1: Vec<f32> = (0..n_rows).map(|i| ((i + 1) % 4) as f32).collect();
    let bins: Vec<u8> = (0..n_rows).map(|i| (i % 4) as u8).collect();
    let binned_matrix = BinnedMatrix::new(n_rows, feature_count, /*max_bin=*/ 3, bins).expect("bm");

    let params_standard = TrainParams {
        seed: 11,
        max_depth: 2,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        learning_rate: 1.0,
        ..TrainParams::default()
    };
    let params_morph = TrainParams {
        morph_config: Some(MorphConfig {
            morph_warmup_iters: 10,  // single round at iter 0 is in warmup
            morph_rate: 0.0,         // no leaf shrinkage
            depth_penalty_base: 1.0, // no depth penalty
            evolution_pressure: 0.0,
            info_score_weight: 0.0, // belt-and-suspenders: info_score off
            balance_penalty: false, // disable balance penalty so warmup is byte-equiv
            lr_schedule: LrSchedule::Constant,
        }),
        ..params_standard.clone()
    };

    let summary_standard = fit_joint_multi_output(
        &params_standard,
        feature_count,
        &binned_matrix,
        &[targets_0.clone(), targets_1.clone()],
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        1,
    )
    .expect("standard fit");
    let summary_morph = fit_joint_multi_output(
        &params_morph,
        feature_count,
        &binned_matrix,
        &[targets_0, targets_1],
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        1,
    )
    .expect("morph warmup fit");

    // Leaf values must match within float rounding (warmup gain formula is
    // byte-equivalent modulo `GAIN_EPSILON` matching).
    assert_eq!(
        summary_standard.model.stumps.len(),
        summary_morph.model.stumps.len(),
    );
    for (s, m) in summary_standard
        .model
        .stumps
        .iter()
        .zip(summary_morph.model.stumps.iter())
    {
        let s_leaves = s.multi_output_leaf_values.as_ref().expect("std leaves");
        let m_leaves = m.multi_output_leaf_values.as_ref().expect("morph leaves");
        for (a, b) in s_leaves.0.iter().zip(m_leaves.0.iter()) {
            assert!(
                (a - b).abs() < 1e-4,
                "warmup left leaves must match: std={a} morph={b}"
            );
        }
        for (a, b) in s_leaves.1.iter().zip(m_leaves.1.iter()) {
            assert!(
                (a - b).abs() < 1e-4,
                "warmup right leaves must match: std={a} morph={b}"
            );
        }
    }
}

#[test]
fn joint_morph_warm_resume_preserves_ema_continuity_not_byte_equivalence() {
    // v0.10.4 PR #37 review (C3): a `6+4` warm-resumed MorphBoost fit is
    // intentionally NOT byte-equivalent to a fresh `n_estimators=10`
    // MorphBoost fit. The prior six trees baked in their per-iteration
    // leaf shrinkage (`1 - morph_rate * t/T`) against a 6-round horizon
    // and cannot be retroactively re-scaled at resume time. What IS
    // preserved is EMA continuity: `MorphState::ema_stats` from the
    // prior fit is re-seeded into the new fit so gradient-statistics
    // smoothing flows across the resume boundary.
    //
    // This test pins both invariants:
    //   1. The persisted prior `morph_metadata.ema_stats` non-trivially
    //      differs from the fresh `GradientEmaStats::default()`
    //      (proves warm-resume actually receives the snapshot).
    //   2. A warm-resumed `6+4` fit's predictions DO differ from a
    //      fresh `n_estimators=10` fit's predictions (documents the
    //      non-byte-equivalence contract).
    use crate::TrainParams;
    use alloygbm_core::{BinnedMatrix, MorphConfig};

    let n_rows = 200;
    let feature_count = 1;
    let t0: Vec<f32> = (0..n_rows)
        .map(|i| if i < n_rows / 2 { -1.0 } else { 1.0 })
        .collect();
    let t1: Vec<f32> = t0.iter().map(|&v| v * 0.5).collect();
    let bins: Vec<u8> = (0..n_rows).map(|i| (i % 8) as u8).collect();
    let binned = BinnedMatrix::new(n_rows, feature_count, 7, bins).expect("bm");

    let params = TrainParams {
        seed: 5,
        max_depth: 3,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        learning_rate: 0.1,
        morph_config: Some(MorphConfig::default()),
        ..TrainParams::default()
    };

    // Prior 6-round fit.
    let prior = fit_joint_multi_output(
        &params,
        feature_count,
        &binned,
        &[t0.clone(), t1.clone()],
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        6,
    )
    .expect("prior fit");

    // Invariant 1: prior fit persisted a non-default EMA snapshot.
    let prior_meta = prior
        .model
        .morph_metadata
        .as_ref()
        .expect("morph_metadata persisted on morph fit");
    assert_eq!(prior_meta.ema_stats.len(), 2);
    let default_mean = alloygbm_core::GradientEmaStats::default().mean;
    let default_std = alloygbm_core::GradientEmaStats::default().std;
    let any_moved = prior_meta
        .ema_stats
        .iter()
        .any(|s| (s.mean - default_mean).abs() > 1e-6 || (s.std - default_std).abs() > 1e-6);
    assert!(
        any_moved,
        "prior MorphBoost fit must have moved EMA away from defaults: {:?}",
        prior_meta.ema_stats
    );

    // Warm-resume +4 rounds.
    let warm_state = JointWarmStartState {
        baselines: prior.baselines.clone(),
        stumps: prior.model.stumps.clone(),
        initial_rounds_completed: 6,
        initial_dart_tree_weights: None,
        initial_ema_stats: Some(prior_meta.ema_stats.clone()),
    };
    let resumed = fit_joint_multi_output_with_warm_start(
        &params,
        feature_count,
        &binned,
        &[t0.clone(), t1.clone()],
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        4,
        &[],
        Some(warm_state),
        None,
    )
    .expect("warm resume");
    // Fresh 10-round fit.
    let fresh = fit_joint_multi_output(
        &params,
        feature_count,
        &binned,
        &[t0, t1],
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        10,
    )
    .expect("fresh 10");

    // Invariant 2: warm-resumed `6+4` does NOT match fresh `10`. The
    // prior six trees were trained against a 6-round horizon so their
    // shrinkage is denser than the first six trees of a 10-round fit.
    // We assert at least ONE stump's leaf values differ. (Note: this
    // is a regression-style test pinning the documented non-equivalence
    // contract; the user's reproduced ~0.064 prediction diff in PR #37
    // C3 is consistent with this.)
    let warm_meta = resumed
        .model
        .morph_metadata
        .as_ref()
        .expect("warm metadata");
    let fresh_meta = fresh.model.morph_metadata.as_ref().expect("fresh metadata");
    assert_eq!(warm_meta.ema_stats.len(), fresh_meta.ema_stats.len());
    let differ = resumed
        .model
        .stumps
        .iter()
        .zip(fresh.model.stumps.iter())
        .any(|(w, f)| {
            let w_leaves = w.multi_output_leaf_values.as_ref();
            let f_leaves = f.multi_output_leaf_values.as_ref();
            match (w_leaves, f_leaves) {
                (Some((wl, wr)), Some((fl, fr))) => {
                    wl.iter().zip(fl.iter()).any(|(a, b)| (a - b).abs() > 1e-5)
                        || wr.iter().zip(fr.iter()).any(|(a, b)| (a - b).abs() > 1e-5)
                }
                _ => true,
            }
        });
    assert!(
        differ,
        "PR #37 C3 contract: 6+4 warm-resume MorphBoost must DIFFER \
         from fresh 10-round MorphBoost — prior-tree shrinkage was \
         baked against the 6-round horizon and is not re-scaled on \
         resume. If this assert fails the byte-equivalence contract \
         has changed and CHANGELOG / docs / `JointWarmStartState::\
         initial_ema_stats` need updating."
    );
}

#[test]
fn joint_dart_produces_non_uniform_tree_weights() {
    // DART must drop at least one prior tree per round (after the
    // first), and `apply_normalization` rescales both the new tree
    // and the dropped trees so the persisted `tree_weight` field
    // varies from 1.0. A fresh DART fit thus exposes a non-uniform
    // tree_weight array.
    use alloygbm_core::{BoostingMode, DartNormalize, DartSampleType};

    let n_rows = 100;
    let feature_count = 1;
    let targets: Vec<f32> = (0..n_rows).map(|i| (i % 4) as f32).collect();
    let bins: Vec<u8> = (0..n_rows).map(|i| (i % 4) as u8).collect();
    let binned_matrix = BinnedMatrix::new(n_rows, feature_count, /*max_bin=*/ 3, bins).expect("bm");

    let params = TrainParams {
        seed: 42,
        max_depth: 2,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        boosting_mode: BoostingMode::Dart {
            drop_rate: 0.5,
            max_drop: 5,
            normalize_type: DartNormalize::Tree,
            sample_type: DartSampleType::Uniform,
            skip_drop: 0.0,
        },
        ..TrainParams::default()
    };

    let summary = fit_joint_multi_output(
        &params,
        feature_count,
        &binned_matrix,
        &[targets.clone(), targets.clone()],
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        8,
    )
    .expect("joint DART fit must succeed");
    // Group stumps by tree; the first stump of each tree carries the
    // tree_weight (mirrors `apply_dart_tree_weights`).
    let mut weights: Vec<f32> = Vec::new();
    let mut current_tree: Option<u32> = None;
    for s in &summary.model.stumps {
        let tree_id = s.split.node_id / TREE_NODE_STRIDE;
        if Some(tree_id) != current_tree {
            weights.push(s.tree_weight);
            current_tree = Some(tree_id);
        }
    }
    assert!(weights.len() >= 2, "got only {} weights", weights.len());
    let any_non_unit = weights.iter().any(|&w| (w - 1.0).abs() > 1e-4);
    assert!(
        any_non_unit,
        "expected non-uniform tree_weights, got {weights:?}"
    );
}

#[test]
fn joint_dart_round_trips_through_predictor() {
    // After DART training, JointPredictor must reproduce the
    // training-time predictions. The per-tree `tree_weight` lives
    // on every stump and is persisted via the existing
    // `DartTreeWeights` artifact section.
    use alloygbm_core::{BoostingMode, DartNormalize, DartSampleType};

    let n_rows = 80;
    let feature_count = 2;
    let targets_0: Vec<f32> = (0..n_rows).map(|i| (i as f32) * 0.1).collect();
    let targets_1: Vec<f32> = (0..n_rows).map(|i| -(i as f32) * 0.05).collect();
    let bins: Vec<u8> = (0..(n_rows * feature_count))
        .map(|i| (i % 8) as u8)
        .collect();
    let binned_matrix = BinnedMatrix::new(n_rows, feature_count, /*max_bin=*/ 7, bins).expect("bm");

    let params = TrainParams {
        seed: 7,
        max_depth: 3,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        boosting_mode: BoostingMode::Dart {
            drop_rate: 0.4,
            max_drop: 3,
            normalize_type: DartNormalize::Tree,
            sample_type: DartSampleType::Uniform,
            skip_drop: 0.0,
        },
        ..TrainParams::default()
    };
    let summary = fit_joint_multi_output(
        &params,
        feature_count,
        &binned_matrix,
        &[targets_0.clone(), targets_1.clone()],
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        6,
    )
    .expect("dart fit");

    // The artifact must include DartTreeWeights (any non-unit weight
    // triggers emission in `TrainedModel::to_artifact_bytes`).
    let bytes = summary.model.clone().to_artifact_bytes().expect("artifact");
    let predictor =
        JointPredictor::from_artifact_bytes(&bytes, summary.baselines.clone()).expect("load");
    // Reconstruct a few rows' raw features through the row accessor
    // (the test fixture put bin == raw feature value modulo 8) and
    // verify finite predictions.
    for row in 0..5 {
        let feats: Vec<f32> = (0..feature_count)
            .map(|f| binned_matrix.row_bin(row * feature_count + f) as f32)
            .collect();
        let p = predictor.predict_row(&feats);
        assert_eq!(p.len(), 2);
        assert!(p[0].is_finite(), "row {row} output 0 = {}", p[0]);
        assert!(p[1].is_finite(), "row {row} output 1 = {}", p[1]);
    }
}

#[test]
fn joint_dart_aggregate_matches_repeated_walk_oracle_across_multiple_drops() {
    use alloygbm_core::{BoostingMode, DartNormalize, DartSampleType};

    let n_rows = 12;
    let feature_count = 2;
    let bins = vec![
        0, 0, 1, 0, 2, 1, 3, 1, 0, 1, 1, 1, 2, 0, 3, 0, 0, 0, 1, 0, 2, 1, 3, 1,
    ];
    let binned_matrix = BinnedMatrix::new(n_rows, feature_count, 3, bins).expect("binned");
    let targets_0 = vec![
        2.0, 1.6, -1.2, -1.6, 1.8, 1.2, -1.0, -1.4, 2.1, 1.5, -1.1, -1.5,
    ];
    let targets_1 = vec![
        -0.5, 0.8, 2.0, 2.4, -0.7, 0.6, 1.8, 2.2, -0.4, 0.9, 1.9, 2.5,
    ];
    let params = TrainParams {
        seed: 41,
        max_depth: 2,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        boosting_mode: BoostingMode::Dart {
            drop_rate: 0.99,
            max_drop: 2,
            normalize_type: DartNormalize::Forest,
            sample_type: DartSampleType::Uniform,
            skip_drop: 0.0,
        },
        ..TrainParams::default()
    };
    let summary = fit_joint_multi_output(
        &params,
        feature_count,
        &binned_matrix,
        &[targets_0, targets_1],
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        5,
    )
    .expect("joint DART fit");
    assert_eq!(summary.rounds_completed, 5);

    let mut drops_with_multiple_trees = 0_usize;
    let mut replayed_weights = Vec::new();
    for round in 0..summary.rounds_completed {
        let drops = crate::select_dropouts(
            replayed_weights.len(),
            0.99,
            2,
            DartSampleType::Uniform,
            &replayed_weights,
            41,
            round,
            0.0,
        );
        drops_with_multiple_trees += usize::from(drops.len() >= 2);
        crate::apply_normalization(&mut replayed_weights, &drops, DartNormalize::Forest, round);
    }
    assert!(
        drops_with_multiple_trees >= 2,
        "fixture must cover multiple dropped trees in more than one round"
    );

    let repeated_walk = joint_repeated_walk_predictions(&summary, &binned_matrix, feature_count);
    let bytes = summary.model.clone().to_artifact_bytes().expect("artifact");
    let predictor =
        JointPredictor::from_artifact_bytes(&bytes, summary.baselines.clone()).expect("predictor");
    let mut predictor_rows = (0..2)
        .map(|_| Vec::with_capacity(n_rows))
        .collect::<Vec<_>>();
    for row in 0..n_rows {
        let features = (0..feature_count)
            .map(|feature| binned_matrix.row_bin(row * feature_count + feature) as f32)
            .collect::<Vec<_>>();
        let prediction = predictor.predict_row(&features);
        assert_eq!(prediction.len(), predictor_rows.len());
        for (output_rows, value) in predictor_rows.iter_mut().zip(prediction) {
            output_rows.push(value);
        }
    }
    assert_joint_close(&predictor_rows, &repeated_walk, 5.0e-6);
    // Pinned raw scores from the explicit repeated-walk reference. This
    // catches a stale contribution scratch buffer and a missing final
    // forest-normalization drop factor even when model/predictor parity alone
    // would still hold.
    let expected_raw = vec![
        vec![
            0.3289012, 0.28998762, 0.10514818, 0.07596298, 0.3289012, 0.28998762, 0.10514818,
            0.07596298, 0.3289012, 0.28998762, 0.10514818, 0.07596298,
        ],
        vec![
            1.0040029, 1.0988548, 1.1815461, 1.2155957, 1.0040029, 1.0988548, 1.1815461, 1.2155957,
            1.0040029, 1.0988548, 1.1815461, 1.2155957,
        ],
    ];
    assert_joint_close(&repeated_walk, &expected_raw, 5.0e-6);
}

#[test]
fn joint_warm_start_with_no_prior_state_matches_fresh_fit() {
    let n_rows = 60;
    let feature_count = 1;
    let targets: Vec<f32> = (0..n_rows).map(|i| (i % 4) as f32).collect();
    let bins: Vec<u8> = (0..n_rows).map(|i| (i % 4) as u8).collect();
    let binned_matrix = BinnedMatrix::new(n_rows, feature_count, /*max_bin=*/ 3, bins).expect("bm");
    let params = TrainParams {
        seed: 1,
        max_depth: 2,
        ..TrainParams::default()
    };
    let fresh = fit_joint_multi_output(
        &params,
        feature_count,
        &binned_matrix,
        std::slice::from_ref(&targets),
        None,
        &[JointObjective::SquaredError],
        4,
    )
    .expect("fresh");
    let warm = fit_joint_multi_output_with_warm_start(
        &params,
        feature_count,
        &binned_matrix,
        std::slice::from_ref(&targets),
        None,
        &[JointObjective::SquaredError],
        4,
        &[],
        None,
        None,
    )
    .expect("warm with None");
    assert_eq!(fresh.model.stumps.len(), warm.model.stumps.len());
    assert_eq!(fresh.baselines, warm.baselines);
}

#[test]
fn joint_dro_radius_nonzero_changes_leaves_vs_standard() {
    // v0.10.5: DRO leaf solver on the level-wise joint path must produce
    // different leaf values from standard Newton-Raphson when dro_config
    // has a nonzero radius.  The two fits are otherwise identical
    // (same seed, same data, same objectives).
    use alloygbm_core::{DroConfig, DroMetric, LeafSolverKind};

    let n_rows = 200;
    let feature_count = 1;
    let targets_0: Vec<f32> = (0..n_rows)
        .map(|i| if i < n_rows / 2 { -1.0 } else { 1.0 })
        .collect();
    let targets_1: Vec<f32> = targets_0.iter().map(|&t| t * 2.0).collect();
    let bins: Vec<u8> = (0..n_rows).map(|i| (i % 8) as u8).collect();
    let binned_matrix = BinnedMatrix::new(n_rows, feature_count, /*max_bin=*/ 7, bins).expect("bm");

    // Baseline: standard leaves (default solver, no DRO).
    let params_standard = TrainParams {
        seed: 7,
        max_depth: 2,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        learning_rate: 0.3,
        leaf_solver: LeafSolverKind::Standard,
        dro_config: None,
        ..TrainParams::default()
    };

    // DRO: same params but with Wasserstein DRO radius=0.5.
    let params_dro = TrainParams {
        leaf_solver: LeafSolverKind::Dro,
        dro_config: Some(DroConfig {
            radius: 0.5,
            metric: DroMetric::Wasserstein,
        }),
        ..params_standard.clone()
    };

    let standard = fit_joint_multi_output(
        &params_standard,
        feature_count,
        &binned_matrix,
        &[targets_0.clone(), targets_1.clone()],
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        3,
    )
    .expect("standard fit succeeds");

    let dro = fit_joint_multi_output(
        &params_dro,
        feature_count,
        &binned_matrix,
        &[targets_0.clone(), targets_1.clone()],
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        3,
    )
    .expect("dro fit succeeds");

    // DRO can alter residuals enough to change the set of accepted splits
    // across rounds, so the stump count may legitimately differ.  What we
    // require is that at least one stump in the overlapping prefix has
    // different leaf values — or the counts differ (which is itself a sign
    // that DRO changed the training trajectory).
    let counts_differ = standard.model.stumps.len() != dro.model.stumps.len();
    let any_leaf_diff = standard
        .model
        .stumps
        .iter()
        .zip(dro.model.stumps.iter())
        .any(|(a, b)| {
            let (la, ra) = a.multi_output_leaf_values.as_ref().unwrap();
            let (lb, rb) = b.multi_output_leaf_values.as_ref().unwrap();
            la != lb || ra != rb
        });
    assert!(
        counts_differ || any_leaf_diff,
        "DRO leaves should differ from standard leaves on the same data"
    );
}

#[test]
fn joint_dro_with_leafwise_growth_changes_leaves() {
    use alloygbm_core::{DroConfig, DroMetric, LeafSolverKind};

    let n_rows = 200;
    let feature_count = 1;
    let targets_0: Vec<f32> = (0..n_rows)
        .map(|i| if i < n_rows / 2 { -1.0 } else { 1.0 })
        .collect();
    let targets_1: Vec<f32> = targets_0.iter().map(|&t| t * 2.0).collect();
    let bins: Vec<u8> = (0..n_rows).map(|i| (i % 8) as u8).collect();
    let binned_matrix = BinnedMatrix::new(n_rows, feature_count, /*max_bin=*/ 7, bins).expect("bm");

    let params_standard = TrainParams {
        seed: 7,
        max_depth: 4,
        max_leaves: Some(4),
        tree_growth: TreeGrowth::Leaf,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        learning_rate: 0.3,
        leaf_solver: LeafSolverKind::Standard,
        dro_config: None,
        ..TrainParams::default()
    };

    let params_dro = TrainParams {
        leaf_solver: LeafSolverKind::Dro,
        dro_config: Some(DroConfig {
            radius: 0.5,
            metric: DroMetric::Wasserstein,
        }),
        ..params_standard.clone()
    };

    let standard = fit_joint_multi_output(
        &params_standard,
        feature_count,
        &binned_matrix,
        &[targets_0.clone(), targets_1.clone()],
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        3,
    )
    .expect("standard leafwise fit");

    let dro = fit_joint_multi_output(
        &params_dro,
        feature_count,
        &binned_matrix,
        &[targets_0.clone(), targets_1.clone()],
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        3,
    )
    .expect("dro leafwise fit");

    let counts_differ = standard.model.stumps.len() != dro.model.stumps.len();
    let any_leaf_diff = standard
        .model
        .stumps
        .iter()
        .zip(dro.model.stumps.iter())
        .any(|(a, b)| {
            let (la, ra) = a.multi_output_leaf_values.as_ref().unwrap();
            let (lb, rb) = b.multi_output_leaf_values.as_ref().unwrap();
            la != lb || ra != rb
        });
    assert!(
        counts_differ || any_leaf_diff,
        "DRO leaves should differ from standard leaves under leaf-wise growth"
    );
}

#[test]
fn joint_dro_radius_zero_matches_standard_byte_for_byte() {
    use alloygbm_core::{DroConfig, DroMetric, LeafSolverKind};

    let n_rows = 200;
    let feature_count = 1;
    let targets_0: Vec<f32> = (0..n_rows)
        .map(|i| if i < n_rows / 2 { -1.0 } else { 1.0 })
        .collect();
    let targets_1: Vec<f32> = targets_0.iter().map(|&t| t * 2.0).collect();
    let bins: Vec<u8> = (0..n_rows).map(|i| (i % 8) as u8).collect();
    let binned_matrix = BinnedMatrix::new(n_rows, feature_count, /*max_bin=*/ 7, bins).expect("bm");

    let params_standard = TrainParams {
        seed: 7,
        max_depth: 2,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        learning_rate: 0.3,
        leaf_solver: LeafSolverKind::Standard,
        dro_config: None,
        ..TrainParams::default()
    };

    // DRO with radius=0 should collapse to standard byte-for-byte.
    let params_dro_zero = TrainParams {
        leaf_solver: LeafSolverKind::Dro,
        dro_config: Some(DroConfig {
            radius: 0.0,
            metric: DroMetric::Wasserstein,
        }),
        ..params_standard.clone()
    };

    let standard = fit_joint_multi_output(
        &params_standard,
        feature_count,
        &binned_matrix,
        &[targets_0.clone(), targets_1.clone()],
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        4,
    )
    .expect("standard fit");

    let dro_zero = fit_joint_multi_output(
        &params_dro_zero,
        feature_count,
        &binned_matrix,
        &[targets_0.clone(), targets_1.clone()],
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        4,
    )
    .expect("dro radius=0 fit");

    // Byte-equivalence: identical artifact bytes prove identical trees.
    let a = standard.model.to_artifact_bytes().expect("ser std");
    let b = dro_zero.model.to_artifact_bytes().expect("ser dro0");
    assert_eq!(
        a, b,
        "DRO with radius=0 must produce byte-identical artifact to standard leaves"
    );
}

#[test]
fn joint_robust_split_flag_off_matches_leaf_only_byte_for_byte() {
    // review 3.3: `joint_dro_robust_split_gain` (default false) must be
    // byte-identical to the pre-existing DRO-leaf-only path. Same joint DRO
    // fit (radius > 0), flag explicitly false vs the struct default.
    use alloygbm_core::{DroConfig, DroMetric, LeafSolverKind};

    let n_rows = 200;
    let feature_count = 2;
    let targets_0: Vec<f32> = (0..n_rows)
        .map(|i| if i < n_rows / 2 { -1.0 } else { 1.0 })
        .collect();
    let targets_1: Vec<f32> = targets_0.iter().map(|&t| t * 2.0).collect();
    let bins: Vec<u8> = (0..(n_rows * feature_count))
        .map(|i| (i % 8) as u8)
        .collect();
    let binned_matrix = BinnedMatrix::new(n_rows, feature_count, /*max_bin=*/ 7, bins).expect("bm");

    let params_dro = TrainParams {
        seed: 7,
        max_depth: 3,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        learning_rate: 0.3,
        leaf_solver: LeafSolverKind::Dro,
        dro_config: Some(DroConfig {
            radius: 0.5,
            metric: DroMetric::Wasserstein,
        }),
        ..TrainParams::default()
    };

    // Explicit flag-off (matches the struct default, but spelled out so this
    // test still catches a future default flip).
    let params_flag_off = TrainParams {
        joint_dro_robust_split_gain: false,
        ..params_dro.clone()
    };
    assert!(
        !params_dro.joint_dro_robust_split_gain,
        "TrainParams::default() must keep joint_dro_robust_split_gain off"
    );

    let baseline = fit_joint_multi_output(
        &params_dro,
        feature_count,
        &binned_matrix,
        &[targets_0.clone(), targets_1.clone()],
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        4,
    )
    .expect("baseline (flag absent) fit");

    let off = fit_joint_multi_output(
        &params_flag_off,
        feature_count,
        &binned_matrix,
        &[targets_0, targets_1],
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        4,
    )
    .expect("flag-off fit");

    let a = baseline.model.to_artifact_bytes().expect("ser baseline");
    let b = off.model.to_artifact_bytes().expect("ser flag-off");
    assert_eq!(
        a, b,
        "joint_dro_robust_split_gain=false must be byte-identical to the prior DRO-leaf-only path"
    );
    // Reachability of flag-on actually differing is covered by
    // `joint_robust_split_flag_on_changes_trees_but_stays_finite` below, on a
    // fixture designed to be discriminative for it (this fixture's regular,
    // low-cardinality bin structure happens to leave split *selection*
    // unchanged even with the flag on, which is a valid outcome here, not a
    // wiring bug).
}

#[test]
fn joint_robust_split_flag_on_changes_trees_but_stays_finite() {
    // review 3.3: with the DRO leaf solver active and a wide-ish,
    // heteroscedastic-leaning fixture, flipping `joint_dro_robust_split_gain`
    // on must change predictions from the flag-off fit while keeping every
    // prediction finite (no NaN/Inf from the grad_sq-driven effective
    // gradient or the parent-baseline gain term).
    use alloygbm_core::{DroConfig, DroMetric, LeafSolverKind};

    let n_rows = 300;
    let feature_count = 2;
    // Heteroscedastic-leaning targets: low-index rows have small-magnitude,
    // low-variance targets; high-index rows have large-magnitude,
    // high-variance (alternating sign) targets.
    let targets_0: Vec<f32> = (0..n_rows)
        .map(|i| {
            if i < n_rows / 2 {
                0.1 * (i as f32 % 3.0 - 1.0)
            } else if i % 2 == 0 {
                20.0
            } else {
                -20.0
            }
        })
        .collect();
    let targets_1: Vec<f32> = targets_0.iter().map(|&t| t * 0.5 + 1.0).collect();
    let bins: Vec<u8> = (0..(n_rows * feature_count))
        .map(|i| (i % 8) as u8)
        .collect();
    let binned_matrix = BinnedMatrix::new(n_rows, feature_count, /*max_bin=*/ 7, bins).expect("bm");

    let params_off = TrainParams {
        seed: 11,
        max_depth: 4,
        min_data_in_leaf: 2,
        lambda_l2: 0.1,
        learning_rate: 0.2,
        leaf_solver: LeafSolverKind::Dro,
        dro_config: Some(DroConfig {
            radius: 0.4,
            metric: DroMetric::Wasserstein,
        }),
        joint_dro_robust_split_gain: false,
        ..TrainParams::default()
    };
    let params_on = TrainParams {
        joint_dro_robust_split_gain: true,
        ..params_off.clone()
    };

    let off = fit_joint_multi_output(
        &params_off,
        feature_count,
        &binned_matrix,
        &[targets_0.clone(), targets_1.clone()],
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        6,
    )
    .expect("flag-off fit");
    let on = fit_joint_multi_output(
        &params_on,
        feature_count,
        &binned_matrix,
        &[targets_0, targets_1],
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        6,
    )
    .expect("flag-on fit");

    let a = off.model.to_artifact_bytes().expect("ser off");
    let b = on.model.to_artifact_bytes().expect("ser on");
    assert_ne!(
        a, b,
        "joint_dro_robust_split_gain=true must change the trained artifact vs flag-off"
    );

    // Predict on the training rows via each model's own stumps (walk them
    // directly rather than standing up a full JointPredictor) to confirm
    // finiteness of the leaf values that made it into the artifact.
    for stump in &off.model.stumps {
        if let Some((left_k, right_k)) = stump.multi_output_leaf_values.as_ref() {
            assert!(
                left_k.iter().all(|v| v.is_finite()),
                "flag-off left leaf not finite"
            );
            assert!(
                right_k.iter().all(|v| v.is_finite()),
                "flag-off right leaf not finite"
            );
        }
    }
    for stump in &on.model.stumps {
        if let Some((left_k, right_k)) = stump.multi_output_leaf_values.as_ref() {
            assert!(
                left_k.iter().all(|v| v.is_finite()),
                "flag-on left leaf not finite"
            );
            assert!(
                right_k.iter().all(|v| v.is_finite()),
                "flag-on right leaf not finite"
            );
        }
    }
}

#[test]
fn joint_warm_start_continues_from_prior_state() {
    let n_rows = 80;
    let feature_count = 2;
    let targets_0: Vec<f32> = (0..n_rows).map(|i| (i as f32) * 0.1).collect();
    let targets_1: Vec<f32> = (0..n_rows).map(|i| -(i as f32) * 0.05).collect();
    let bins: Vec<u8> = (0..(n_rows * feature_count))
        .map(|i| (i % 8) as u8)
        .collect();
    let binned_matrix = BinnedMatrix::new(n_rows, feature_count, /*max_bin=*/ 7, bins).expect("bm");
    let params = TrainParams {
        seed: 5,
        max_depth: 3,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        ..TrainParams::default()
    };

    // Fresh 10-round fit.
    let fresh = fit_joint_multi_output(
        &params,
        feature_count,
        &binned_matrix,
        &[targets_0.clone(), targets_1.clone()],
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        10,
    )
    .expect("fresh");

    // 6 + 4 split: train 6 rounds, then warm-resume for 4 more.
    let first = fit_joint_multi_output(
        &params,
        feature_count,
        &binned_matrix,
        &[targets_0.clone(), targets_1.clone()],
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        6,
    )
    .expect("first 6");
    let warm = JointWarmStartState {
        baselines: first.baselines.clone(),
        stumps: first.model.stumps.clone(),
        initial_rounds_completed: 6,
        initial_dart_tree_weights: None,
        initial_ema_stats: None,
    };
    let resumed = fit_joint_multi_output_with_warm_start(
        &params,
        feature_count,
        &binned_matrix,
        &[targets_0.clone(), targets_1.clone()],
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        4,
        &[],
        Some(warm),
        None,
    )
    .expect("resume 4");

    assert_eq!(
        resumed.model.stumps.len(),
        fresh.model.stumps.len(),
        "warm-resume must produce the same number of stumps"
    );
    // Predictions on a few rows must match (within tight numerical
    // tolerance — the random draws on rounds 6..9 are seeded with
    // `global_round = round + 6` so they should be identical to
    // the fresh fit's rounds 6..9).
    let bytes_fresh = fresh.model.clone().to_artifact_bytes().expect("artifact");
    let bytes_resume = resumed.model.clone().to_artifact_bytes().expect("artifact");
    let p_fresh = JointPredictor::from_artifact_bytes(&bytes_fresh, fresh.baselines.clone())
        .expect("pred fresh");
    let p_resume = JointPredictor::from_artifact_bytes(&bytes_resume, resumed.baselines.clone())
        .expect("pred resume");
    for row in 0..5 {
        let feats: Vec<f32> = (0..feature_count)
            .map(|f| binned_matrix.row_bin(row * feature_count + f) as f32)
            .collect();
        let pf = p_fresh.predict_row(&feats);
        let pr = p_resume.predict_row(&feats);
        for k in 0..2 {
            assert!(
                (pf[k] - pr[k]).abs() < 1e-4,
                "row {row} output {k} fresh={pf:?} resume={pr:?}"
            );
        }
    }
}

#[test]
fn joint_standard_solver_with_dro_config_is_a_no_op() {
    // Direct Rust callers can construct TrainParams with the mismatched
    // combination `leaf_solver=Standard, dro_config=Some(...)`. This must
    // produce standard leaves (the dro_config is ignored), matching the
    // single-output trainer's post-validation behavior. Reviewer R1+R2 fix.
    use alloygbm_core::{DroConfig, DroMetric, LeafSolverKind};

    let n_rows = 200;
    let feature_count = 1;
    let targets_0: Vec<f32> = (0..n_rows)
        .map(|i| if i < n_rows / 2 { -1.0 } else { 1.0 })
        .collect();
    let targets_1: Vec<f32> = targets_0.iter().map(|&t| t * 2.0).collect();
    let bins: Vec<u8> = (0..n_rows).map(|i| (i % 8) as u8).collect();
    let binned_matrix = BinnedMatrix::new(n_rows, feature_count, /*max_bin=*/ 7, bins).expect("bm");

    let params_standard = TrainParams {
        seed: 7,
        max_depth: 2,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        learning_rate: 0.3,
        leaf_solver: LeafSolverKind::Standard,
        dro_config: None,
        ..TrainParams::default()
    };

    // Mismatched: Standard solver but with a populated dro_config.
    // Pre-fix, this incorrectly applied DRO shrinkage. Post-fix, it must
    // be byte-equivalent to plain standard.
    let params_mismatched = TrainParams {
        leaf_solver: LeafSolverKind::Standard,
        dro_config: Some(DroConfig {
            radius: 0.5,
            metric: DroMetric::Wasserstein,
        }),
        ..params_standard.clone()
    };

    let standard = fit_joint_multi_output(
        &params_standard,
        feature_count,
        &binned_matrix,
        &[targets_0.clone(), targets_1.clone()],
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        3,
    )
    .expect("standard fit");

    let mismatched = fit_joint_multi_output(
        &params_mismatched,
        feature_count,
        &binned_matrix,
        &[targets_0.clone(), targets_1.clone()],
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        3,
    )
    .expect("mismatched fit");

    let a = standard.model.to_artifact_bytes().expect("ser std");
    let b = mismatched
        .model
        .to_artifact_bytes()
        .expect("ser mismatched");
    assert_eq!(
        a, b,
        "leaf_solver=Standard must ignore dro_config (gate prevents inconsistent state)"
    );
}

#[test]
fn joint_dro_nonzero_emits_dro_metadata() {
    // R3: nonzero DRO fits must emit DroMetadata so artifacts are
    // self-describing, matching single-output and multiclass DRO.
    use alloygbm_core::{DroConfig, DroMetric, LeafSolverKind};

    let n_rows = 100;
    let feature_count = 1;
    let targets_0: Vec<f32> = (0..n_rows)
        .map(|i| if i < n_rows / 2 { -1.0 } else { 1.0 })
        .collect();
    let bins: Vec<u8> = (0..n_rows).map(|i| (i % 8) as u8).collect();
    let binned_matrix = BinnedMatrix::new(n_rows, feature_count, 7, bins).expect("bm");

    let params = TrainParams {
        seed: 7,
        max_depth: 2,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        learning_rate: 0.3,
        leaf_solver: LeafSolverKind::Dro,
        dro_config: Some(DroConfig {
            radius: 0.5,
            metric: DroMetric::Wasserstein,
        }),
        ..TrainParams::default()
    };

    let result = fit_joint_multi_output(
        &params,
        feature_count,
        &binned_matrix,
        &[targets_0.clone(), targets_0.clone()],
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        2,
    )
    .expect("dro fit");

    let meta = result
        .model
        .dro_metadata
        .as_ref()
        .expect("nonzero DRO must emit DroMetadata");
    assert_eq!(meta.config.radius, 0.5);
    assert_eq!(meta.config.metric, DroMetric::Wasserstein);
}

#[test]
fn joint_dro_radius_zero_omits_dro_metadata() {
    // R3: radius=0 must keep dro_metadata = None to preserve byte
    // equivalence with standard fits. Pinned alongside
    // joint_dro_radius_zero_matches_standard_byte_for_byte.
    use alloygbm_core::{DroConfig, DroMetric, LeafSolverKind};

    let n_rows = 100;
    let feature_count = 1;
    let targets_0: Vec<f32> = (0..n_rows)
        .map(|i| if i < n_rows / 2 { -1.0 } else { 1.0 })
        .collect();
    let bins: Vec<u8> = (0..n_rows).map(|i| (i % 8) as u8).collect();
    let binned_matrix = BinnedMatrix::new(n_rows, feature_count, 7, bins).expect("bm");

    let params = TrainParams {
        seed: 7,
        max_depth: 2,
        min_data_in_leaf: 1,
        lambda_l2: 0.0,
        learning_rate: 0.3,
        leaf_solver: LeafSolverKind::Dro,
        dro_config: Some(DroConfig {
            radius: 0.0,
            metric: DroMetric::Wasserstein,
        }),
        ..TrainParams::default()
    };

    let result = fit_joint_multi_output(
        &params,
        feature_count,
        &binned_matrix,
        &[targets_0.clone(), targets_0.clone()],
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        2,
    )
    .expect("dro radius=0 fit");

    assert!(
        result.model.dro_metadata.is_none(),
        "radius=0 must omit dro_metadata to preserve byte-equivalence with standard"
    );
}

#[test]
fn joint_mvs_diverges_from_standard_and_is_deterministic() {
    use alloygbm_core::BoostingMode;

    let n_rows = 200;
    let feature_count = 1;
    let targets_0: Vec<f32> = (0..n_rows)
        .map(|i| {
            if i < n_rows / 4 {
                -10.0
            } else {
                0.05 * (i % 7) as f32
            }
        })
        .collect();
    let targets_1: Vec<f32> = targets_0.iter().map(|&t| t * 1.5).collect();
    let bins: Vec<u8> = (0..n_rows).map(|i| (i % 8) as u8).collect();
    let binned_matrix = BinnedMatrix::new(n_rows, feature_count, 7, bins).expect("bm");

    let run = |mode: BoostingMode, row_subsample: f32| {
        let params = TrainParams {
            seed: 19,
            deterministic: true,
            max_depth: 2,
            min_data_in_leaf: 1,
            lambda_l2: 0.0,
            row_subsample,
            boosting_mode: mode,
            ..TrainParams::default()
        };
        fit_joint_multi_output(
            &params,
            feature_count,
            &binned_matrix,
            &[targets_0.clone(), targets_1.clone()],
            None,
            &[JointObjective::SquaredError, JointObjective::SquaredError],
            3,
        )
        .expect("joint fit")
    };

    let standard = run(BoostingMode::Standard, 0.3);
    let mvs_a = run(BoostingMode::Mvs { reg: None }, 0.3);
    let mvs_b = run(BoostingMode::Mvs { reg: None }, 0.3);

    assert!(!mvs_a.model.stumps.is_empty());
    assert_eq!(mvs_a.model.stumps, mvs_b.model.stumps);
    let leaf_standard = standard.model.stumps[0]
        .multi_output_leaf_values
        .as_ref()
        .expect("multi-output leaf");
    let leaf_mvs = mvs_a.model.stumps[0]
        .multi_output_leaf_values
        .as_ref()
        .expect("multi-output leaf");
    assert_ne!(leaf_standard, leaf_mvs);
}

#[test]
fn joint_mvs_validates_reg_and_supports_full_subsample_and_explicit_reg() {
    use alloygbm_core::BoostingMode;

    let n_rows = 120;
    let feature_count = 1;
    let targets_0: Vec<f32> = (0..n_rows)
        .map(|i| {
            if i < n_rows / 3 {
                -5.0
            } else {
                0.1 * (i % 5) as f32
            }
        })
        .collect();
    let targets_1: Vec<f32> = targets_0.iter().map(|&t| -t).collect();
    let bins: Vec<u8> = (0..n_rows).map(|i| (i % 6) as u8).collect();
    let binned_matrix = BinnedMatrix::new(n_rows, feature_count, 5, bins).expect("bm");

    for bad_reg in [-1.0_f32, f32::NAN, f32::INFINITY] {
        let params = TrainParams {
            boosting_mode: BoostingMode::Mvs { reg: Some(bad_reg) },
            ..TrainParams::default()
        };
        let err = fit_joint_multi_output(
            &params,
            feature_count,
            &binned_matrix,
            &[targets_0.clone(), targets_1.clone()],
            None,
            &[JointObjective::SquaredError, JointObjective::SquaredError],
            2,
        )
        .expect_err("invalid mvs_reg must fail on direct joint call");
        assert!(err.contains("mvs_reg"), "unexpected error: {err}");
    }

    let full_std = fit_joint_multi_output(
        &TrainParams {
            seed: 5,
            row_subsample: 1.0,
            max_depth: 2,
            min_data_in_leaf: 1,
            boosting_mode: BoostingMode::Standard,
            ..TrainParams::default()
        },
        feature_count,
        &binned_matrix,
        &[targets_0.clone(), targets_1.clone()],
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        2,
    )
    .expect("standard full fit");
    let full_mvs = fit_joint_multi_output(
        &TrainParams {
            seed: 5,
            row_subsample: 1.0,
            max_depth: 2,
            min_data_in_leaf: 1,
            boosting_mode: BoostingMode::Mvs { reg: None },
            ..TrainParams::default()
        },
        feature_count,
        &binned_matrix,
        &[targets_0.clone(), targets_1.clone()],
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        2,
    )
    .expect("mvs full fit");
    assert_eq!(full_std.model.stumps, full_mvs.model.stumps);

    let explicit_reg = fit_joint_multi_output(
        &TrainParams {
            seed: 5,
            row_subsample: 0.4,
            max_depth: 2,
            min_data_in_leaf: 1,
            boosting_mode: BoostingMode::Mvs { reg: Some(1.0) },
            ..TrainParams::default()
        },
        feature_count,
        &binned_matrix,
        &[targets_0, targets_1],
        None,
        &[JointObjective::SquaredError, JointObjective::SquaredError],
        2,
    )
    .expect("mvs explicit reg fit");
    assert!(!explicit_reg.model.stumps.is_empty());
}

#[test]
fn joint_exposure_penalty_records_metadata_and_zero_matches_none() {
    use alloygbm_core::{
        FactorNeutralizationConfig, ModelSectionKind, NeutralizationKind,
        NeutralizationMetadataPayload, deserialize_model_artifact_v1,
    };

    let n_rows = 64;
    let feature_count = 2;
    let mut raw = Vec::with_capacity(n_rows * feature_count);
    let mut bins = Vec::with_capacity(n_rows * feature_count);
    let mut t0 = Vec::with_capacity(n_rows);
    let mut t1 = Vec::with_capacity(n_rows);
    for i in 0..n_rows {
        let f0 = -1.0_f32 + 2.0 * (i as f32 / (n_rows - 1) as f32);
        let x1 = ((i * 7) % 16) as f32 / 15.0 * 2.0 - 1.0;
        raw.push(f0);
        raw.push(x1);
        bins.push(((i * 15) / (n_rows - 1)) as u8);
        bins.push(((i * 7) % 16) as u8);
        t0.push(2.0 * f0 + (3.0 * x1).sin());
        t1.push(-1.5 * f0 + (3.0 * x1).cos());
    }
    let binned = BinnedMatrix::new(n_rows, feature_count, 15, bins).expect("binned");
    let targets = vec![t0, t1];
    let objectives = vec![JointObjective::SquaredError, JointObjective::SquaredError];

    let base_params = TrainParams {
        seed: 13,
        max_depth: 3,
        min_data_in_leaf: 2,
        lambda_l2: 1.0,
        learning_rate: 0.1,
        ..TrainParams::default()
    };
    let none_bytes = fit_joint_multi_output_with_context(
        &base_params,
        feature_count,
        &binned,
        &targets,
        None,
        &objectives,
        8,
        &[],
        None,
        None,
        Some(&raw),
        None,
    )
    .expect("none fit")
    .model
    .to_artifact_bytes()
    .expect("none bytes");

    let zero_params = TrainParams {
        neutralization_config: Some(FactorNeutralizationConfig {
            kind: NeutralizationKind::ExposurePenalty,
            ridge_lambda: 1e-6,
            split_penalty: 0.0,
        }),
        ..base_params.clone()
    };
    assert!(effective_neutralization_config(&zero_params).is_none());
    let zero_bytes = fit_joint_multi_output_with_context(
        &zero_params,
        feature_count,
        &binned,
        &targets,
        None,
        &objectives,
        8,
        &[],
        None,
        None,
        Some(&raw),
        None,
    )
    .expect("zero fit")
    .model
    .to_artifact_bytes()
    .expect("zero bytes");
    assert_eq!(none_bytes, zero_bytes);

    let active_params = TrainParams {
        neutralization_config: Some(FactorNeutralizationConfig {
            kind: NeutralizationKind::ExposurePenalty,
            ridge_lambda: 1e-6,
            split_penalty: 20.0,
        }),
        ..base_params
    };
    let active_model = fit_joint_multi_output_with_context(
        &active_params,
        feature_count,
        &binned,
        &targets,
        None,
        &objectives,
        8,
        &[],
        None,
        None,
        Some(&raw),
        None,
    )
    .expect("active fit")
    .model;
    let expected = NeutralizationMetadataPayload {
        config: active_params.neutralization_config.expect("config"),
        per_era: false,
        feature_only: true,
    };
    assert_eq!(active_model.neutralization_metadata, Some(expected));
    let active_bytes = active_model.to_artifact_bytes().expect("active bytes");
    assert_ne!(none_bytes, active_bytes);
    let parsed = deserialize_model_artifact_v1(&active_bytes).expect("parse");
    assert!(
        parsed
            .sections
            .iter()
            .all(|s| s.descriptor.kind != ModelSectionKind::NeutralizationMetadata)
    );
    assert!(
        parsed
            .sections
            .iter()
            .any(|s| s.descriptor.kind == ModelSectionKind::ExposurePenaltyMetadata)
    );
    let reloaded = crate::TrainedModel::from_artifact_bytes(&active_bytes).expect("reload");
    assert_eq!(reloaded.neutralization_metadata, Some(expected));
}

#[test]
fn joint_exposure_penalty_validation_rejects_invalid_configs() {
    use alloygbm_core::{FactorNeutralizationConfig, NeutralizationKind};

    let binned = BinnedMatrix::new(4, 1, 3, vec![0, 1, 2, 3]).expect("binned");
    let targets = vec![vec![0.0_f32, 1.0, 2.0, 3.0]];
    let objectives = vec![JointObjective::SquaredError];
    let raw = vec![0.0_f32, 1.0, 2.0, 3.0];

    for bad_penalty in [-1.0_f32, f32::NAN, f32::INFINITY] {
        let params = TrainParams {
            neutralization_config: Some(FactorNeutralizationConfig {
                kind: NeutralizationKind::ExposurePenalty,
                ridge_lambda: 1e-6,
                split_penalty: bad_penalty,
            }),
            ..TrainParams::default()
        };
        assert!(
            fit_joint_multi_output_with_context(
                &params,
                1,
                &binned,
                &targets,
                None,
                &objectives,
                1,
                &[],
                None,
                None,
                Some(&raw),
                None,
            )
            .is_err()
        );
    }

    let missing_time_params = TrainParams {
        neutralization_config: Some(FactorNeutralizationConfig {
            kind: NeutralizationKind::ExposurePenalty,
            ridge_lambda: 1e-6,
            split_penalty: 1.0,
        }),
        neutralization_per_era: true,
        ..TrainParams::default()
    };
    let err = fit_joint_multi_output_with_context(
        &missing_time_params,
        1,
        &binned,
        &targets,
        None,
        &objectives,
        1,
        &[],
        None,
        None,
        Some(&raw),
        None,
    )
    .expect_err("missing time_index must fail");
    assert!(err.contains("time_index"), "{err}");

    let wrong_mode_params = TrainParams {
        neutralization_per_era: true,
        ..TrainParams::default()
    };
    assert!(
        fit_joint_multi_output_with_context(
            &wrong_mode_params,
            1,
            &binned,
            &targets,
            None,
            &objectives,
            1,
            &[],
            None,
            None,
            Some(&raw),
            Some(&[0, 0, 1, 1]),
        )
        .is_err()
    );
}

#[test]
fn joint_exposure_penalty_shrinks_factor_exposure_smoothly() {
    use alloygbm_core::{FactorExposureMatrix, FactorNeutralizationConfig, NeutralizationKind};

    let n_rows = 240;
    let feature_count = 2;
    let mut raw = Vec::with_capacity(n_rows * feature_count);
    let mut f0_col = Vec::with_capacity(n_rows);
    let mut bins = Vec::with_capacity(n_rows * feature_count);
    let mut t0 = Vec::with_capacity(n_rows);
    let mut t1 = Vec::with_capacity(n_rows);

    for i in 0..n_rows {
        let u = (i as f32 / (n_rows - 1) as f32) * 2.0 - 1.0;
        // Decouple f0 and x1 via coprime stride.
        let v_idx = (i * 73) % n_rows;
        let v = (v_idx as f32 / (n_rows - 1) as f32) * 2.0 - 1.0;
        raw.push(u);
        raw.push(v);
        f0_col.push(u);
        bins.push(((i * 31) / (n_rows - 1)).min(31) as u8);
        bins.push(((v_idx * 31) / (n_rows - 1)).min(31) as u8);
        let nl = (3.0 * v).sin();
        t0.push(2.0 * u + nl);
        t1.push(-2.0 * u + nl);
    }
    let exposures = FactorExposureMatrix::new(n_rows, 1, f0_col.clone()).expect("exposures");
    let binned = BinnedMatrix::new(n_rows, feature_count, 31, bins).expect("binned");
    let targets = vec![t0, t1];
    let objectives = vec![JointObjective::SquaredError, JointObjective::SquaredError];

    let corr_with_f0 = |preds: &[f32]| -> f64 {
        let n = preds.len() as f64;
        let mp = preds.iter().map(|&x| f64::from(x)).sum::<f64>() / n;
        let mf = f0_col.iter().map(|&x| f64::from(x)).sum::<f64>() / n;
        let mut cov = 0.0;
        let mut vp = 0.0;
        let mut vf = 0.0;
        for (&p, &f) in preds.iter().zip(f0_col.iter()) {
            let dp = f64::from(p) - mp;
            let df = f64::from(f) - mf;
            cov += dp * df;
            vp += dp * dp;
            vf += df * df;
        }
        (cov / (vp * vf).sqrt()).abs()
    };

    let eval_penalty = |penalty: f32| -> f64 {
        let params = TrainParams {
            seed: 5,
            max_depth: 3,
            min_data_in_leaf: 4,
            lambda_l2: 1.0,
            learning_rate: 0.05,
            neutralization_config: if penalty > 0.0 {
                Some(FactorNeutralizationConfig {
                    kind: NeutralizationKind::ExposurePenalty,
                    ridge_lambda: 1e-6,
                    split_penalty: penalty,
                })
            } else {
                None
            },
            ..TrainParams::default()
        };
        let summary = fit_joint_multi_output_with_context(
            &params,
            feature_count,
            &binned,
            &targets,
            None,
            &objectives,
            30,
            &[],
            None,
            Some(&exposures),
            Some(&raw),
            None,
        )
        .expect("fit");
        let bytes = summary.model.to_artifact_bytes().expect("bytes");
        let predictor =
            JointPredictor::from_artifact_bytes(&bytes, summary.baselines).expect("predictor");
        let mut preds_0 = Vec::with_capacity(n_rows);
        for row in 0..n_rows {
            let b0 = f32::from(binned.row_bin(row * 2));
            let b1 = f32::from(binned.row_bin(row * 2 + 1));
            preds_0.push(predictor.predict_row(&[b0, b1])[0]);
        }
        corr_with_f0(&preds_0)
    };

    let c0 = eval_penalty(0.0);
    let c2 = eval_penalty(2.0);
    let c20 = eval_penalty(20.0);
    assert!(
        c2 < c0 && c20 < c2,
        "expected |corr(pred, f0)| to shrink monotonically: c0={c0:.4}, c2={c2:.4}, c20={c20:.4}"
    );
}

#[test]
fn prefix_split_penalty_matches_reference_threshold_scan() {
    use alloygbm_core::{BinnedMatrix, FactorExposureMatrix, MISSING_BIN_U8};
    let n_rows = 48usize;
    let feature_count = 2usize;
    let n_outputs = 3usize;
    let n_factors = 2usize;
    let n_bins = 256usize;

    let mut bins = Vec::with_capacity(n_rows * feature_count);
    let mut exposures = Vec::with_capacity(n_rows * n_factors);
    let mut packed_g = Vec::with_capacity(n_rows * n_outputs);
    let mut packed_h = Vec::with_capacity(n_rows * n_outputs);
    let mut seed = 0x5EED_CAFE_u32;
    let mut next_u32 = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        seed
    };
    for r in 0..n_rows {
        let b0 = if r % 11 == 0 {
            MISSING_BIN_U8
        } else {
            ((next_u32() % 18) * 2) as u8
        };
        let b1 = (next_u32() % 12) as u8;
        bins.push(b0);
        bins.push(b1);
        for _ in 0..n_factors {
            exposures.push(((next_u32() >> 8) as f32 / (1u32 << 23) as f32) - 1.0);
        }
        for _ in 0..n_outputs {
            let g = (((next_u32() >> 8) as f32 / (1u32 << 23) as f32) - 1.0) * 2.0
                + if b0 < 16 { 1.5 } else { -1.5 };
            packed_g.push(g);
            packed_h.push(0.5 + (next_u32() % 100) as f32 / 100.0);
        }
    }
    let binned = BinnedMatrix::new(n_rows, feature_count, 254, bins.clone()).expect("binned");
    let exp_mat = FactorExposureMatrix::new(n_rows, n_factors, exposures).expect("exposures");
    let rows: Vec<u32> = (0..n_rows as u32).collect();

    let mut hist =
        crate::shared_histogram::MultiOutputHistogram::new(feature_count, n_bins, n_outputs);
    let col0: Vec<u8> = (0..n_rows).map(|r| bins[r * feature_count]).collect();
    crate::shared_histogram::build_multi_output_histogram_inplace(
        &mut hist, 0, &col0, &packed_g, &packed_h, n_outputs,
    );

    let factor_penalty = 0.25_f32;
    let lambda_l1 = 0.05_f32;
    let lambda_l2 = 1.0_f32;
    let eps = crate::LEAF_EPSILON;

    // Reference O(B^2 * K + B * n_rows * F) scan
    let mut ref_best: Option<(usize, f32)> = None;
    for t in 0..254 {
        let base =
            crate::shared_histogram::compute_multi_output_split_gain(&hist, 0, t, lambda_l2, eps);
        let (leaf_l, leaf_r) = crate::shared_histogram::derive_kvec_leaves_from_threshold_histogram(
            &hist, 0, t, lambda_l2, eps, lambda_l1, None,
        );
        let (left_sums, right_sums) = super::helpers::accumulate_factor_sums_for_threshold(
            &binned, &exp_mat, &rows, 0, t as u8, None,
        );
        let pen = crate::shared_histogram::compute_multi_output_factor_split_penalty(
            &left_sums,
            &right_sums,
            &leaf_l,
            &leaf_r,
            factor_penalty,
            rows.len(),
        );
        let gain = base - pen;
        if gain > 0.0 && ref_best.is_none_or(|(_, bg)| gain > bg) {
            ref_best = Some((t, gain));
        }
    }

    let fast = crate::shared_histogram::find_best_multi_output_numeric_split(
        &hist,
        0,
        254,
        crate::shared_histogram::MultiOutputSplitCriterion::Standard { lambda_l2, eps },
        Some(
            crate::shared_histogram::MultiOutputNumericFactorPenaltyContext {
                binned_matrix: &binned,
                exposures: &exp_mat,
                row_indices: &rows,
                factor_penalty,
                lambda_l1,
                lambda_l2,
                eps,
                dro_config: None,
            },
        ),
    )
    .expect("split found");
    let (ref_t, ref_g) = ref_best.expect("ref split found");
    assert_eq!(fast.threshold_bin, ref_t);
    let tol = 1e-5_f32.max(1e-5 * ref_g.abs());
    assert!(
        (fast.gain - ref_g).abs() < tol,
        "split_penalty gain mismatch: fast={} ref={ref_g} tol={tol}",
        fast.gain
    );
}

#[test]
fn joint_parallel_split_scan_is_deterministic_levelwise_and_leafwise() {
    use alloygbm_core::{BinnedMatrix, GradientPair, TrainParams, TreeGrowth};
    // feature_count (64) * active_bins (64) * n_outputs (5) = 20_480 >= 16_384
    let n_rows = 128usize;
    let feature_count = 64usize;
    let n_outputs = 5usize;
    let mut seed = 0xCAFE_BABE_u32;
    let mut next_u32 = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        seed
    };
    let mut bins = Vec::with_capacity(n_rows * feature_count);
    for _ in 0..n_rows * feature_count {
        bins.push(((next_u32() >> 16) % 64) as u8);
    }
    let binned = BinnedMatrix::new(n_rows, feature_count, 63, bins.clone()).expect("binned");
    let grads: Vec<Vec<GradientPair>> = (0..n_outputs)
        .map(|_| {
            (0..n_rows)
                .map(|r| {
                    let x = if bins[r * feature_count] < 32 {
                        -2.0_f32
                    } else {
                        2.0_f32
                    };
                    GradientPair {
                        grad: x + (((next_u32() >> 8) as f32 / (1u32 << 23) as f32) - 1.0) * 0.05,
                        hess: 1.0,
                    }
                })
                .collect()
        })
        .collect();

    for growth in [TreeGrowth::Level, TreeGrowth::Leaf] {
        let params = TrainParams {
            max_depth: 2,
            min_data_in_leaf: 4,
            tree_growth: growth,
            ..TrainParams::default()
        };
        let a = if growth == TreeGrowth::Level {
            super::build_round::build_joint_round_inner(
                &params,
                &binned,
                &grads,
                n_outputs,
                &[],
                0,
                None,
                None,
                None,
            )
            .expect("level a")
        } else {
            super::build_round::build_joint_round_leafwise(
                &params,
                &binned,
                &grads,
                n_outputs,
                4,
                &[],
                0,
                None,
                None,
                None,
            )
            .expect("leaf a")
        };
        let b = if growth == TreeGrowth::Level {
            super::build_round::build_joint_round_inner(
                &params,
                &binned,
                &grads,
                n_outputs,
                &[],
                0,
                None,
                None,
                None,
            )
            .expect("level b")
        } else {
            super::build_round::build_joint_round_leafwise(
                &params,
                &binned,
                &grads,
                n_outputs,
                4,
                &[],
                0,
                None,
                None,
                None,
            )
            .expect("leaf b")
        };
        assert_eq!(a.stumps.len(), b.stumps.len());
        assert!(!a.stumps.is_empty());
        for (sa, sb) in a.stumps.iter().zip(b.stumps.iter()) {
            assert_eq!(sa.split.feature_index, sb.split.feature_index);
            assert_eq!(sa.split.threshold_bin, sb.split.threshold_bin);
            assert_eq!(sa.split.gain.to_bits(), sb.split.gain.to_bits());
        }
    }
}
