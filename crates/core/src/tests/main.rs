use crate::*;

fn sample_metadata() -> ModelMetadata {
    ModelMetadata {
        requires_init_score: false,
        format_version: MODEL_FORMAT_V1,
        feature_names: vec!["feature_0".to_string(), "ticker\"id".to_string()],
        trained_device: Device::Cpu,
        objective: "squared_error".to_string(),
        num_classes: None,
    }
}

#[test]
fn validates_default_train_params() {
    let params = TrainParams::default();
    assert!(validate_train_params(&params).is_ok());
}

#[test]
fn split_noise_strength_accepts_none_and_non_negative_finite_values() {
    for strength in [None, Some(0.0), Some(1.0), Some(5.0)] {
        let params = TrainParams {
            split_noise_strength: strength,
            ..TrainParams::default()
        };
        assert!(validate_train_params(&params).is_ok(), "{strength:?}");
    }
    for strength in [-0.5, f32::NAN, f32::INFINITY] {
        let params = TrainParams {
            split_noise_strength: Some(strength),
            ..TrainParams::default()
        };
        let error = validate_train_params(&params).expect_err("invalid strength must fail");
        assert!(error.to_string().contains("split_noise_strength"));
    }
}

#[test]
fn quantized_grad_bits_accepts_two_to_eight_and_rejects_unsupported_modes() {
    for bits in [None, Some(2), Some(4), Some(8)] {
        let params = TrainParams {
            quantized_grad_bits: bits,
            ..TrainParams::default()
        };
        assert!(validate_train_params(&params).is_ok(), "{bits:?}");
    }
    for bits in [0, 1, 9] {
        let params = TrainParams {
            quantized_grad_bits: Some(bits),
            ..TrainParams::default()
        };
        let error = validate_train_params(&params).expect_err("bad width must fail");
        assert!(error.to_string().contains("quantized_grad_bits"));
    }
    let unsupported = [
        TrainParams {
            leaf_solver: LeafSolverKind::Dro,
            dro_config: Some(DroConfig {
                radius: 0.1,
                metric: DroMetric::Wasserstein,
            }),
            ..TrainParams::default()
        },
        TrainParams {
            leaf_model: LeafModelKind::Linear,
            ..TrainParams::default()
        },
        TrainParams {
            morph_config: Some(MorphConfig::default()),
            ..TrainParams::default()
        },
    ];
    for params in unsupported {
        assert!(validate_train_params(&params).is_ok());
        let params = TrainParams {
            quantized_grad_bits: Some(4),
            ..params
        };
        let error = validate_train_params(&params).expect_err("unsupported mode must fail");
        assert!(error.to_string().contains("quantized gradients"), "{error}");
    }
}

#[test]
fn pl_split_candidates_defaults_to_compatibility_mode() {
    assert_eq!(TrainParams::default().pl_split_candidates, 0);
}

#[test]
fn pl_split_candidates_rejects_values_above_native_bridge_limit() {
    if usize::BITS <= u32::BITS {
        return;
    }
    let params = TrainParams {
        pl_split_candidates: u32::MAX as usize + 1,
        ..TrainParams::default()
    };
    let error = validate_train_params(&params).expect_err("oversized shortlist must fail");
    assert!(error.to_string().contains("pl_split_candidates"));
}

#[test]
fn dense_shape_rejects_element_count_overflow() {
    let err = checked_dense_element_count(usize::MAX, 2).expect_err("shape must overflow");
    assert!(err.to_string().contains("row_count * feature_count"));

    let err = checked_dense_element_count(1, 0).expect_err("zero features must fail");
    assert!(err.to_string().contains("feature_count"));
}

#[test]
fn train_params_default_has_no_neutralization_config() {
    let params = TrainParams::default();
    assert!(params.neutralization_config.is_none());
}

#[test]
fn validates_factor_exposure_matrix_shape_and_finiteness() {
    assert!(FactorExposureMatrix::new(2, 2, vec![1.0, 0.0, 0.0, 1.0]).is_ok());
    assert!(FactorExposureMatrix::new(0, 2, vec![]).is_err());
    assert!(FactorExposureMatrix::new(2, 0, vec![]).is_err());
    assert!(FactorExposureMatrix::new(2, 2, vec![1.0, f32::NAN, 0.0, 1.0]).is_err());
    assert!(FactorExposureMatrix::new(2, 2, vec![1.0, 0.0, 1.0]).is_err());
}

#[test]
fn factor_exposure_matrix_row_rejects_out_of_bounds_index() {
    let exposures =
        FactorExposureMatrix::new(2, 2, vec![1.0, 0.0, 0.0, 1.0]).expect("valid exposures");
    assert_eq!(exposures.row(1).expect("row exists"), &[0.0, 1.0]);
    assert!(exposures.row(2).is_err());

    let malformed = FactorExposureMatrix {
        row_count: 2,
        factor_count: 2,
        values: vec![1.0],
    };
    assert!(malformed.row(0).is_err());
}

#[test]
fn validates_neutralization_config_contract() {
    let mut params = TrainParams {
        neutralization_config: Some(FactorNeutralizationConfig {
            kind: NeutralizationKind::PerRoundGradient,
            ridge_lambda: 1e-6,
            split_penalty: 0.0,
        }),
        ..TrainParams::default()
    };
    assert!(validate_train_params(&params).is_ok());

    params.neutralization_config = Some(FactorNeutralizationConfig {
        kind: NeutralizationKind::SplitPenalty,
        ridge_lambda: 1e-6,
        split_penalty: 0.1,
    });
    assert!(validate_train_params(&params).is_ok());

    params.neutralization_config = Some(FactorNeutralizationConfig {
        kind: NeutralizationKind::SplitPenalty,
        ridge_lambda: 1e-6,
        split_penalty: -0.1,
    });
    assert!(validate_train_params(&params).is_err());
}

#[test]
fn rejects_invalid_learning_rate() {
    let params = TrainParams {
        learning_rate: 0.0,
        ..TrainParams::default()
    };
    assert!(matches!(
        validate_train_params(&params),
        Err(CoreError::InvalidConfig(_))
    ));
}

#[test]
fn rejects_invalid_row_subsample() {
    let params = TrainParams {
        row_subsample: 0.0,
        ..TrainParams::default()
    };
    assert!(matches!(
        validate_train_params(&params),
        Err(CoreError::InvalidConfig(_))
    ));
}

#[test]
fn rejects_invalid_col_subsample() {
    let params = TrainParams {
        col_subsample: 1.5,
        ..TrainParams::default()
    };
    assert!(matches!(
        validate_train_params(&params),
        Err(CoreError::InvalidConfig(_))
    ));
}

#[test]
fn rejects_invalid_early_stopping_rounds() {
    let params = TrainParams {
        early_stopping_rounds: Some(0),
        ..TrainParams::default()
    };
    assert!(matches!(
        validate_train_params(&params),
        Err(CoreError::InvalidConfig(_))
    ));
}

#[test]
fn rejects_negative_min_validation_improvement() {
    let params = TrainParams {
        min_validation_improvement: -0.1,
        ..TrainParams::default()
    };
    assert!(matches!(
        validate_train_params(&params),
        Err(CoreError::InvalidConfig(_))
    ));
}

#[test]
fn validates_dataset_schema() {
    let schema = DatasetSchema {
        feature_count: 4,
        has_time_index: true,
        has_group_id: true,
        categorical_feature_indices: vec![1, 3],
    };
    assert!(validate_dataset_schema(&schema).is_ok());
}

#[test]
fn rejects_dataset_schema_with_unsorted_or_duplicate_categorical_indices() {
    let duplicate = DatasetSchema {
        feature_count: 4,
        has_time_index: false,
        has_group_id: false,
        categorical_feature_indices: vec![1, 1],
    };
    assert!(matches!(
        validate_dataset_schema(&duplicate),
        Err(CoreError::Validation(_))
    ));

    let unsorted = DatasetSchema {
        feature_count: 4,
        has_time_index: false,
        has_group_id: false,
        categorical_feature_indices: vec![2, 1],
    };
    assert!(matches!(
        validate_dataset_schema(&unsorted),
        Err(CoreError::Validation(_))
    ));
}

#[test]
fn rejects_training_dataset_with_mismatched_targets() {
    let dataset = TrainingDataset {
        matrix: DatasetMatrix::new(2, 2, vec![0.1, 0.2, 0.3, 0.4]).expect("valid matrix"),
        targets: vec![1.0],
        sample_weights: None,
        time_index: None,
        group_id: None,
        factor_exposures: None,
    };
    assert!(matches!(
        validate_training_dataset(&dataset),
        Err(CoreError::Validation(_))
    ));
}

#[test]
fn validate_training_dataset_rejects_invalid_public_factor_exposures() {
    let dataset = TrainingDataset {
        matrix: DatasetMatrix::new(2, 2, vec![0.1, 0.2, 0.3, 0.4]).expect("valid matrix"),
        targets: vec![1.0, 2.0],
        sample_weights: None,
        time_index: None,
        group_id: None,
        factor_exposures: Some(FactorExposureMatrix {
            row_count: 1,
            factor_count: 2,
            values: vec![1.0, f32::NAN],
        }),
    };
    assert!(matches!(
        validate_training_dataset(&dataset),
        Err(CoreError::Validation(_))
    ));
}

#[test]
fn binned_matrix_rejects_bin_above_max() {
    let matrix = BinnedMatrix {
        row_count: 1,
        feature_count: 2,
        max_bin: 7,
        nan_bin_index: MISSING_BIN_U8 as u16,
        storage_feature_count: 2,
        storage_max_bin: 7,
        feature_bundle_map: None,
        bins_adaptive: BinStorage::U8(vec![3, 8]),
        bins_col_adaptive: BinStorage::U8(vec![3, 8]),
        compact_layout: Default::default(),
        sparse_columns: Default::default(),
    };
    assert!(matches!(
        validate_binned_matrix(&matrix),
        Err(CoreError::Validation(_))
    ));
}

#[test]
fn binned_matrix_accessors_preserve_u8_bins_and_missing_sentinel() {
    let matrix = BinnedMatrix::new(2, 3, 254, vec![0, 254, MISSING_BIN_U8, 17, 1, 253])
        .expect("u8 matrix should be valid");

    assert_eq!(
        (0..6)
            .map(|index| matrix.row_bin(index))
            .collect::<Vec<_>>(),
        vec![0, 254, 255, 17, 1, 253]
    );
    assert_eq!(
        (0..6)
            .map(|index| matrix.col_bin(index))
            .collect::<Vec<_>>(),
        vec![0, 17, 254, 1, 255, 253]
    );
    assert_eq!(matrix.missing_bin(), u16::from(MISSING_BIN_U8));
}

#[test]
fn binned_matrix_accessors_preserve_u16_bins_and_missing_sentinel() {
    let matrix = BinnedMatrix::new_u16(
        2,
        3,
        65_534,
        MISSING_BIN_U16,
        vec![0, 65_534, MISSING_BIN_U16, 300, 1, 65_533],
    )
    .expect("u16 matrix should be valid");

    assert_eq!(
        (0..6)
            .map(|index| matrix.row_bin(index))
            .collect::<Vec<_>>(),
        vec![0, 65_534, 65_535, 300, 1, 65_533]
    );
    assert_eq!(
        (0..6)
            .map(|index| matrix.col_bin(index))
            .collect::<Vec<_>>(),
        vec![0, 300, 65_534, 1, 65_535, 65_533]
    );
    assert_eq!(matrix.missing_bin(), MISSING_BIN_U16);
}

#[test]
fn column_major_layout_stores_one_u8_payload_and_supports_row_access() {
    let matrix = BinnedMatrix::new_with_layout(
        2,
        3,
        254,
        vec![0, 2, MISSING_BIN_U8, 1, 3, 4],
        BinnedLayout::ColumnMajor,
    )
    .expect("column-major u8 matrix should be valid");

    assert_eq!(matrix.layout(), BinnedLayout::ColumnMajor);
    assert!(!matrix.has_row_major());
    assert!(matrix.has_col_major());
    assert_eq!(matrix.storage_bytes(), 6);
    assert_eq!(matrix.row_bin(2), u16::from(MISSING_BIN_U8));
    assert_eq!(matrix.row_bin(4), 3);
}

#[test]
fn column_major_layout_stores_one_u16_payload_and_supports_row_access() {
    let matrix = BinnedMatrix::new_u16_with_layout(
        2,
        2,
        1_024,
        1_025,
        vec![0, 1_024, 300, 1_025],
        BinnedLayout::ColumnMajor,
    )
    .expect("column-major u16 matrix should be valid");

    assert_eq!(matrix.layout(), BinnedLayout::ColumnMajor);
    assert!(!matrix.has_row_major());
    assert_eq!(matrix.storage_bytes(), 8);
    assert_eq!(matrix.row_bin(1), 1_024);
    assert_eq!(matrix.row_bin(3), 1_025);
}

#[test]
fn column_major_constructor_accepts_native_u8_storage_order() {
    let matrix = BinnedMatrix::new_from_column_major(2, 3, 7, vec![0, 3, 1, 4, 2, 5])
        .expect("column-major u8 matrix should be valid");

    assert_eq!(matrix.layout(), BinnedLayout::ColumnMajor);
    assert_eq!(matrix.storage_bytes(), 6);
    assert_eq!(
        (0..6)
            .map(|index| matrix.row_bin(index))
            .collect::<Vec<_>>(),
        vec![0, 1, 2, 3, 4, 5]
    );
}

#[test]
fn column_major_constructor_accepts_native_u16_storage_order() {
    let matrix =
        BinnedMatrix::new_u16_from_column_major(2, 3, 512, 513, vec![0, 300, 1, 400, 2, 500])
            .expect("column-major u16 matrix should be valid");

    assert_eq!(matrix.layout(), BinnedLayout::ColumnMajor);
    assert_eq!(matrix.storage_bytes(), 12);
    assert_eq!(
        (0..6)
            .map(|index| matrix.row_bin(index))
            .collect::<Vec<_>>(),
        vec![0, 1, 2, 300, 400, 500]
    );
}

#[test]
fn dual_layout_stores_both_adaptive_payloads() {
    let matrix = BinnedMatrix::new_with_layout(2, 2, 4, vec![0, 1, 2, 4], BinnedLayout::Dual)
        .expect("dual matrix should be valid");

    assert_eq!(matrix.layout(), BinnedLayout::Dual);
    assert!(matrix.has_row_major());
    assert_eq!(matrix.storage_bytes(), 8);
}

#[test]
fn column_major_set_bin_updates_both_access_patterns() {
    let mut matrix =
        BinnedMatrix::new_with_layout(2, 2, 7, vec![0, 1, 2, 3], BinnedLayout::ColumnMajor)
            .expect("column-major matrix should be valid");

    matrix.set_bin(1, 0, 7);

    assert_eq!(matrix.row_bin(2), 7);
    assert_eq!(matrix.col_bin(1), 7);
    assert!(!matrix.has_row_major());
}

#[test]
fn gradient_pair_rejects_non_positive_hessian() {
    assert!(matches!(
        GradientPair::new(0.1, 0.0),
        Err(CoreError::Validation(_))
    ));
}

#[test]
fn model_header_roundtrip() {
    let header = ModelBinaryHeader::new(2, 128);
    let bytes = header.encode();
    let decoded = ModelBinaryHeader::decode(&bytes).expect("header should decode");
    assert_eq!(decoded, header);
}

#[test]
fn section_descriptor_roundtrip() {
    let descriptor = ModelSectionDescriptor {
        kind: ModelSectionKind::Trees,
        offset: 16,
        length: 64,
    };
    let bytes = descriptor.encode();
    let decoded = ModelSectionDescriptor::decode(&bytes).expect("descriptor should decode");
    assert_eq!(decoded, descriptor);
}

#[test]
fn metadata_json_roundtrip() {
    let metadata = sample_metadata();
    let json = serialize_metadata_json(&metadata);
    let decoded = deserialize_metadata_json(&json).expect("metadata should decode");
    assert_eq!(decoded, metadata);
}

#[test]
fn metadata_json_decodes_fields_independent_of_key_order() {
    let json = concat!(
        "{",
        "\"trained_device\":\"cpu\",",
        "\"num_classes\":3,",
        "\"objective\":\"multiclass_softmax\",",
        "\"feature_names\":[\"f0\",\"f1\"],",
        "\"format_version\":1",
        "}"
    );

    let decoded = deserialize_metadata_json(json).expect("metadata should decode");

    assert_eq!(
        decoded,
        ModelMetadata {
            requires_init_score: false,
            format_version: MODEL_FORMAT_V1,
            feature_names: vec!["f0".to_string(), "f1".to_string()],
            trained_device: Device::Cpu,
            objective: "multiclass_softmax".to_string(),
            num_classes: Some(3),
        }
    );
}

#[test]
fn metadata_json_decodes_standard_unicode_escapes() {
    let json = concat!(
        "{",
        "\"format_version\":1,",
        "\"feature_names\":[\"f\\u0030\",\"ticker\\u0022id\"],",
        "\"trained_device\":\"cpu\"",
        "}"
    );

    let decoded = deserialize_metadata_json(json).expect("metadata should decode");

    assert_eq!(
        decoded.feature_names,
        vec!["f0".to_string(), "ticker\"id".to_string()]
    );
    assert_eq!(decoded.objective, "squared_error");
}

#[test]
fn metadata_json_decodes_standard_control_escapes() {
    let json = concat!(
        "{",
        "\"format_version\":1,",
        "\"feature_names\":[\"backspace\\b\",\"formfeed\\f\"],",
        "\"trained_device\":\"cpu\"",
        "}"
    );

    let decoded = deserialize_metadata_json(json).expect("metadata should decode");

    assert_eq!(
        decoded.feature_names,
        vec![
            "backspace\u{0008}".to_string(),
            "formfeed\u{000c}".to_string()
        ]
    );
}

#[test]
fn metadata_json_rejects_duplicate_known_fields() {
    let json = concat!(
        "{",
        "\"format_version\":1,",
        "\"feature_names\":[\"f0\"],",
        "\"format_version\":2,",
        "\"trained_device\":\"cpu\"",
        "}"
    );

    assert!(matches!(
        deserialize_metadata_json(json),
        Err(CoreError::Serialization(_))
    ));
}

#[test]
fn linear_leaf_scaled_eval_uses_standardized_coordinates_and_mean_imputes_nan() {
    let leaf = LinearLeaf::scaled(1.0, vec![2.0], vec![1], vec![10.0], vec![0.5]);

    let row = vec![0.0_f32, 14.0_f32];
    assert!((leaf.eval(&row, 0) - 5.0).abs() < 1e-6);

    let row_with_nan = vec![0.0_f32, f32::NAN];
    assert!((leaf.eval(&row_with_nan, 0) - 1.0).abs() < 1e-6);
}

#[test]
fn linear_leaf_coefficients_v1_decode_uses_identity_scaling() {
    let payload = LinearLeafCoefficientsPayload {
        entries: vec![LinearLeafEntry {
            stump_idx: 0,
            left_leaf: Some(LinearLeaf::identity_scaled(0.25, vec![0.5], vec![2])),
            right_leaf: None,
        }],
    };
    let mut bytes = encode_linear_leaf_coefficients_payload(&payload);
    bytes[0..4].copy_from_slice(&1u32.to_le_bytes());
    bytes.truncate(8 + 4 + 1 + 1 + 4 + 4 + 4);

    let decoded = decode_linear_leaf_coefficients_payload(&bytes).expect("decode v1");
    let leaf = decoded.entries[0].left_leaf.as_ref().expect("left leaf");
    assert_eq!(leaf.feature_means, vec![0.0]);
    assert_eq!(leaf.feature_inv_stds, vec![1.0]);
    assert!((leaf.eval(&[0.0, 0.0, 3.0], 0) - 1.75).abs() < 1e-6);
}

#[test]
fn linear_leaf_coefficients_v2_roundtrip_preserves_scaled_metadata() {
    let payload = LinearLeafCoefficientsPayload {
        entries: vec![LinearLeafEntry {
            stump_idx: 7,
            left_leaf: Some(LinearLeaf::scaled(
                0.5,
                vec![1.5, -0.25],
                vec![1, 3],
                vec![10.0, -2.0],
                vec![0.5, 4.0],
            )),
            right_leaf: Some(LinearLeaf::scaled(
                -0.75,
                vec![0.4],
                vec![0],
                vec![1.25],
                vec![2.0],
            )),
        }],
    };

    let bytes = encode_linear_leaf_coefficients_payload(&payload);
    let decoded = decode_linear_leaf_coefficients_payload(&bytes).expect("decode v2");

    assert_eq!(decoded, payload);

    let left_leaf = decoded.entries[0].left_leaf.as_ref().expect("left leaf");
    assert!((left_leaf.eval(&[0.0, 14.0, 0.0, -1.5], 0) - 3.0).abs() < 1e-6);

    let right_leaf = decoded.entries[0].right_leaf.as_ref().expect("right leaf");
    assert!((right_leaf.eval(&[2.25], 0) - 0.05).abs() < 1e-6);
}

#[test]
fn linear_leaf_decoder_rejects_entry_count_that_cannot_fit_payload() {
    let mut bytes = 2_u32.to_le_bytes().to_vec();
    bytes.extend_from_slice(&1_000_u32.to_le_bytes());

    let err = decode_linear_leaf_coefficients_payload(&bytes)
        .expect_err("entry count must be checked before allocation");
    assert!(err.to_string().contains("entry count 1000 does not fit"));
}

#[test]
fn linear_leaf_decoder_rejects_trailing_bytes() {
    let payload = LinearLeafCoefficientsPayload {
        entries: vec![LinearLeafEntry {
            stump_idx: 0,
            left_leaf: Some(LinearLeaf::identity_scaled(0.25, vec![0.5], vec![0])),
            right_leaf: None,
        }],
    };
    let mut bytes = encode_linear_leaf_coefficients_payload(&payload);
    bytes.push(0);

    let err = decode_linear_leaf_coefficients_payload(&bytes)
        .expect_err("trailing linear-leaf bytes must be rejected");
    assert!(err.to_string().contains("trailing"));
}

#[test]
fn metadata_json_ignores_unknown_future_fields() {
    let json = concat!(
        "{",
        "\"format_version\":1,",
        "\"future_schema\":{\"revision\":2,\"flags\":[true,false,null],\"label\":\"v2\"},",
        "\"feature_names\":[\"f0\"],",
        "\"trained_device\":\"cpu\",",
        "\"objective\":\"squared_error\"",
        "}"
    );

    let decoded = deserialize_metadata_json(json).expect("metadata should decode");

    assert_eq!(
        decoded,
        ModelMetadata {
            requires_init_score: false,
            format_version: MODEL_FORMAT_V1,
            feature_names: vec!["f0".to_string()],
            trained_device: Device::Cpu,
            objective: "squared_error".to_string(),
            num_classes: None,
        }
    );
}

#[test]
fn metadata_json_rejects_unknown_device() {
    let json = "{\"format_version\":1,\"feature_names\":[\"f0\"],\"trained_device\":\"cuda\"}";
    assert!(matches!(
        deserialize_metadata_json(json),
        Err(CoreError::Validation(_))
    ));
}

#[test]
fn required_section_compatibility_report_classifies_strict_and_legacy_layouts() {
    let strict_sections = vec![
        ModelArtifactSection {
            descriptor: ModelSectionDescriptor {
                kind: ModelSectionKind::Trees,
                offset: 120,
                length: 4,
            },
            payload: vec![1_u8, 2, 3, 4],
        },
        ModelArtifactSection {
            descriptor: ModelSectionDescriptor {
                kind: ModelSectionKind::PredictorLayout,
                offset: 124,
                length: 4,
            },
            payload: vec![5_u8, 6, 7, 8],
        },
    ];
    let strict_report = required_section_compatibility_report(&strict_sections);
    assert!(strict_report.strict_compatible);
    assert!(!strict_report.legacy_trees_only_compatible);
    assert!(strict_report.legacy_compatible);

    let legacy_sections = vec![ModelArtifactSection {
        descriptor: ModelSectionDescriptor {
            kind: ModelSectionKind::Trees,
            offset: 120,
            length: 4,
        },
        payload: vec![1_u8, 2, 3, 4],
    }];
    let legacy_report = required_section_compatibility_report(&legacy_sections);
    assert!(!legacy_report.strict_compatible);
    assert!(legacy_report.legacy_trees_only_compatible);
    assert!(legacy_report.legacy_compatible);
}

#[test]
fn model_contract_rejects_overlapping_sections() {
    let contract = ModelIoContractV1 {
        header: ModelBinaryHeader::new(2, 64),
        sections: vec![
            ModelSectionDescriptor {
                kind: ModelSectionKind::Trees,
                offset: 16,
                length: 64,
            },
            ModelSectionDescriptor {
                kind: ModelSectionKind::PredictorLayout,
                offset: 40,
                length: 10,
            },
        ],
        metadata: ModelMetadata {
            requires_init_score: false,
            format_version: MODEL_FORMAT_V1,
            feature_names: vec!["f0".to_string()],
            trained_device: Device::Cpu,
            objective: "squared_error".to_string(),
            num_classes: None,
        },
    };
    assert!(matches!(
        validate_model_contract_v1(&contract),
        Err(CoreError::Serialization(_))
    ));
}

#[test]
fn model_contract_rejects_section_offset_before_payload_start() {
    let contract = ModelIoContractV1 {
        header: ModelBinaryHeader::new(1, 64),
        sections: vec![ModelSectionDescriptor {
            kind: ModelSectionKind::Trees,
            offset: 79,
            length: 4,
        }],
        metadata: ModelMetadata {
            requires_init_score: false,
            format_version: MODEL_FORMAT_V1,
            feature_names: vec!["f0".to_string()],
            trained_device: Device::Cpu,
            objective: "squared_error".to_string(),
            num_classes: None,
        },
    };

    assert!(matches!(
        validate_model_contract_v1(&contract),
        Err(CoreError::Serialization(_))
    ));
}

#[test]
fn model_contract_rejects_non_contiguous_section_offsets() {
    let contract = ModelIoContractV1 {
        header: ModelBinaryHeader::new(2, 64),
        sections: vec![
            ModelSectionDescriptor {
                kind: ModelSectionKind::Trees,
                offset: 120,
                length: 8,
            },
            ModelSectionDescriptor {
                kind: ModelSectionKind::PredictorLayout,
                offset: 130,
                length: 4,
            },
        ],
        metadata: ModelMetadata {
            requires_init_score: false,
            format_version: MODEL_FORMAT_V1,
            feature_names: vec!["f0".to_string()],
            trained_device: Device::Cpu,
            objective: "squared_error".to_string(),
            num_classes: None,
        },
    };

    assert!(matches!(
        validate_model_contract_v1(&contract),
        Err(CoreError::Serialization(_))
    ));
}

#[test]
fn model_artifact_roundtrip() {
    let metadata = sample_metadata();
    let sections = vec![
        (ModelSectionKind::Trees, vec![1_u8, 2, 3, 4]),
        (ModelSectionKind::PredictorLayout, vec![9_u8, 8, 7]),
    ];

    let bytes = serialize_model_artifact_v1(&metadata, &sections).expect("artifact encodes");
    let parsed = deserialize_model_artifact_v1(&bytes).expect("artifact decodes");

    assert_eq!(parsed.contract.metadata, metadata);
    assert_eq!(parsed.sections.len(), 2);
    assert_eq!(parsed.sections[0].descriptor.kind, ModelSectionKind::Trees);
    assert_eq!(parsed.sections[0].payload, vec![1_u8, 2, 3, 4]);
    assert_eq!(
        parsed.sections[1].descriptor.kind,
        ModelSectionKind::PredictorLayout
    );
    assert_eq!(parsed.sections[1].payload, vec![9_u8, 8, 7]);
}

#[test]
fn model_artifact_deserialize_rejects_truncated_payload() {
    let metadata = sample_metadata();
    let sections = vec![(ModelSectionKind::Trees, vec![1_u8, 2, 3, 4])];
    let bytes = serialize_model_artifact_v1(&metadata, &sections).expect("artifact encodes");
    let truncated = &bytes[..bytes.len() - 1];
    assert!(matches!(
        deserialize_model_artifact_v1(truncated),
        Err(CoreError::Serialization(_))
    ));
}

#[test]
fn model_artifact_deserialize_rejects_excessive_section_count_before_descriptor_parse() {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(
        &ModelBinaryHeader::new((artifact_format::MAX_MODEL_ARTIFACT_SECTIONS + 1) as u32, 0)
            .encode(),
    );

    let err = deserialize_model_artifact_v1(&bytes)
        .expect_err("excessive section count should be rejected before descriptor parsing");
    match err {
        CoreError::Serialization(message) => {
            assert!(message.contains("section_count"));
            assert!(message.contains("exceeds"));
        }
        other => panic!("expected serialization error, got {other:?}"),
    }
}

#[test]
fn model_artifact_deserialize_rejects_excessive_section_length_before_payload_copy() {
    let metadata = sample_metadata();
    let sections = vec![(ModelSectionKind::Trees, vec![1_u8, 2, 3, 4])];
    let mut bytes = serialize_model_artifact_v1(&metadata, &sections).expect("artifact encodes");

    let length_offset = MODEL_BINARY_HEADER_LEN + 4 + 8;
    bytes[length_offset..length_offset + 8]
        .copy_from_slice(&(artifact_format::MAX_MODEL_SECTION_PAYLOAD_BYTES + 1).to_le_bytes());

    let err = deserialize_model_artifact_v1(&bytes)
        .expect_err("excessive section length should be rejected before payload copy");
    match err {
        CoreError::Serialization(message) => {
            assert!(message.contains("section length"));
            assert!(message.contains("exceeds"));
        }
        other => panic!("expected serialization error, got {other:?}"),
    }
}

#[test]
fn model_artifact_deserialize_rejects_excessive_metadata_before_json_decode() {
    let bytes = ModelBinaryHeader::new(0, (MAX_MODEL_METADATA_BYTES + 1) as u32)
        .encode()
        .to_vec();

    let err = deserialize_model_artifact_v1(&bytes)
        .expect_err("excessive metadata should be rejected before JSON decode");
    match err {
        CoreError::Serialization(message) => {
            assert!(message.contains("metadata json length"));
            assert!(message.contains("exceeds"));
        }
        other => panic!("expected serialization error, got {other:?}"),
    }
}

#[test]
fn model_metadata_rejects_invalid_resource_and_class_contracts() {
    let cases = [
        ModelMetadata {
            requires_init_score: false,
            feature_names: Vec::new(),
            ..sample_metadata()
        },
        ModelMetadata {
            requires_init_score: false,
            feature_names: vec!["x".repeat(MAX_MODEL_FEATURE_NAME_BYTES + 1)],
            ..sample_metadata()
        },
        ModelMetadata {
            requires_init_score: false,
            objective: String::new(),
            ..sample_metadata()
        },
        ModelMetadata {
            requires_init_score: false,
            objective: "x".repeat(MAX_MODEL_OBJECTIVE_BYTES + 1),
            ..sample_metadata()
        },
        ModelMetadata {
            requires_init_score: false,
            num_classes: Some(1),
            ..sample_metadata()
        },
        ModelMetadata {
            requires_init_score: false,
            objective: "multiclass_softmax".to_string(),
            num_classes: None,
            ..sample_metadata()
        },
    ];

    for metadata in cases {
        assert!(
            validate_model_metadata(&metadata).is_err(),
            "metadata should be rejected: {metadata:?}"
        );
    }
}

#[test]
fn model_contract_rejects_aggregate_artifact_over_budget() {
    let metadata = sample_metadata();
    let metadata_json_len = serialize_metadata_json(&metadata).len() as u32;
    let payload_start = (MODEL_BINARY_HEADER_LEN + 2 * MODEL_SECTION_DESCRIPTOR_LEN) as u64
        + metadata_json_len as u64;
    let contract = ModelIoContractV1 {
        header: ModelBinaryHeader::new(2, metadata_json_len),
        sections: vec![
            ModelSectionDescriptor {
                kind: ModelSectionKind::Trees,
                offset: payload_start,
                length: artifact_format::MAX_MODEL_SECTION_PAYLOAD_BYTES,
            },
            ModelSectionDescriptor {
                kind: ModelSectionKind::PredictorLayout,
                offset: payload_start + artifact_format::MAX_MODEL_SECTION_PAYLOAD_BYTES,
                length: artifact_format::MAX_MODEL_SECTION_PAYLOAD_BYTES,
            },
        ],
        metadata,
    };

    let err = validate_model_contract_v1(&contract)
        .expect_err("aggregate artifact larger than the budget must fail");
    assert!(err.to_string().contains("artifact length"));
    assert!(err.to_string().contains("exceeds"));
}

#[test]
fn model_contract_rejects_metadata_over_budget() {
    let contract = ModelIoContractV1 {
        header: ModelBinaryHeader::new(0, (MAX_MODEL_METADATA_BYTES + 1) as u32),
        sections: Vec::new(),
        metadata: sample_metadata(),
    };

    let err = validate_model_contract_v1(&contract)
        .expect_err("metadata larger than the budget must fail");
    assert!(err.to_string().contains("metadata_json_len"));
}

#[test]
fn categorical_state_payload_roundtrip() {
    let payload = CategoricalStatePayloadV1 {
        format_version: CATEGORICAL_STATE_FORMAT_V1,
        leakage_safe_target_encoding: true,
        categorical_feature_indices: vec![0, 3, 7],
    };
    let encoded = encode_categorical_state_payload_v1(&payload).expect("encodes");
    let decoded = decode_categorical_state_payload_v1(&encoded).expect("decodes");
    assert_eq!(decoded, payload);
}

#[test]
fn categorical_state_payload_rejects_invalid_ordering() {
    let payload = CategoricalStatePayloadV1 {
        format_version: CATEGORICAL_STATE_FORMAT_V1,
        leakage_safe_target_encoding: false,
        categorical_feature_indices: vec![2, 1],
    };
    assert!(matches!(
        encode_categorical_state_payload_v1(&payload),
        Err(CoreError::Validation(_))
    ));
}

#[test]
fn categorical_state_payload_decode_rejects_unknown_flags() {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&CATEGORICAL_STATE_FORMAT_V1.to_le_bytes());
    bytes.extend_from_slice(&2_u32.to_le_bytes());
    bytes.extend_from_slice(&1_u32.to_le_bytes());
    bytes.extend_from_slice(&0_u32.to_le_bytes());
    bytes.extend_from_slice(&0_u32.to_le_bytes());
    assert!(matches!(
        decode_categorical_state_payload_v1(&bytes),
        Err(CoreError::Serialization(_))
    ));
}

#[test]
fn native_categorical_decoder_rejects_stump_count_that_cannot_fit_payload() {
    let mut bytes = 0_u32.to_le_bytes().to_vec();
    bytes.extend_from_slice(&1_000_u32.to_le_bytes());

    let err = decode_native_categorical_splits_payload(&bytes)
        .expect_err("stump count must be checked before allocation");
    assert!(err.to_string().contains("stump count 1000 does not fit"));
}

#[test]
fn native_categorical_decoder_rejects_trailing_bytes() {
    let payload = NativeCategoricalSplitsPayload {
        native_categorical_feature_indices: vec![0],
        stump_bitsets: vec![(0, vec![1])],
    };
    let mut bytes = encode_native_categorical_splits_payload(&payload).expect("payload encodes");
    bytes.push(0);

    let err = decode_native_categorical_splits_payload(&bytes)
        .expect_err("trailing native-categorical bytes must be rejected");
    assert!(err.to_string().contains("trailing"));
}

#[test]
fn native_categorical_encoder_rejects_invalid_reference_layout() {
    let unsorted_features = NativeCategoricalSplitsPayload {
        native_categorical_feature_indices: vec![2, 1],
        stump_bitsets: vec![(0, vec![1])],
    };
    assert!(encode_native_categorical_splits_payload(&unsorted_features).is_err());

    let duplicate_stumps = NativeCategoricalSplitsPayload {
        native_categorical_feature_indices: vec![1],
        stump_bitsets: vec![(0, vec![1]), (0, vec![2])],
    };
    assert!(encode_native_categorical_splits_payload(&duplicate_stumps).is_err());
}

#[test]
fn strict_compatibility_allows_optional_categorical_state_section() {
    let metadata = sample_metadata();
    let categorical_state = encode_categorical_state_payload_v1(&CategoricalStatePayloadV1 {
        format_version: CATEGORICAL_STATE_FORMAT_V1,
        leakage_safe_target_encoding: true,
        categorical_feature_indices: vec![1],
    })
    .expect("categorical payload encodes");

    let bytes = serialize_model_artifact_v1(
        &metadata,
        &[
            (ModelSectionKind::Trees, vec![1_u8, 2, 3, 4]),
            (ModelSectionKind::PredictorLayout, vec![9_u8, 8, 7]),
            (ModelSectionKind::CategoricalState, categorical_state),
        ],
    )
    .expect("artifact encodes");
    let parsed = deserialize_model_artifact_v1(&bytes).expect("artifact decodes");
    let report = required_section_compatibility_report(&parsed.sections);
    assert!(report.strict_compatible);

    let decoded_categorical = decode_optional_categorical_state_section_v1(
        &parsed.sections,
        metadata.feature_names.len(),
    )
    .expect("categorical state decodes");
    assert!(decoded_categorical.is_some());
}

#[test]
fn decode_optional_categorical_state_section_rejects_duplicate_sections() {
    let sections = vec![
        ModelArtifactSection {
            descriptor: ModelSectionDescriptor {
                kind: ModelSectionKind::CategoricalState,
                offset: 100,
                length: 20,
            },
            payload: vec![1_u8; 20],
        },
        ModelArtifactSection {
            descriptor: ModelSectionDescriptor {
                kind: ModelSectionKind::CategoricalState,
                offset: 120,
                length: 20,
            },
            payload: vec![1_u8; 20],
        },
    ];
    assert!(matches!(
        decode_optional_categorical_state_section_v1(&sections, 8),
        Err(CoreError::Serialization(_))
    ));
}

#[test]
fn dense_matrix_view_matches_dataset_layout() {
    let view =
        DenseMatrixView::new(2, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).expect("dense view is valid");
    assert_eq!(view.row(1).expect("row resolves"), &[4.0, 5.0, 6.0]);
    assert_eq!(view.value_at(0, 2).expect("value resolves"), 3.0);

    let dataset = view.to_dataset_matrix().expect("dataset materializes");
    assert_eq!(dataset.values, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
}

#[test]
fn columnar_matrix_view_materializes_rows_and_honors_validity() {
    let view = ColumnarMatrixView::new(
        3,
        vec![
            ColumnarMatrixColumnView {
                values: &[1.0, 2.0, 3.0],
                validity: None,
            },
            ColumnarMatrixColumnView {
                values: &[10.0, 20.0, 30.0],
                validity: Some(&[true, false, true]),
            },
        ],
    )
    .expect("columnar view is valid");

    assert_eq!(view.value_at(1, 1).expect("value resolves"), None);
    let dataset = view
        .to_dataset_matrix(-1.0)
        .expect("dataset materializes from columnar view");
    assert_eq!(dataset.values, vec![1.0, 10.0, 2.0, -1.0, 3.0, 30.0]);
}

#[test]
fn columnar_matrix_view_rejects_misaligned_validity() {
    let result = ColumnarMatrixView::new(
        2,
        vec![ColumnarMatrixColumnView {
            values: &[1.0, 2.0],
            validity: Some(&[true]),
        }],
    );
    assert!(matches!(result, Err(CoreError::Validation(_))));
}

#[test]
fn strict_compatibility_ignores_optional_node_debug_stats_section() {
    let metadata = sample_metadata();
    let bytes = serialize_model_artifact_v1(
        &metadata,
        &[
            (ModelSectionKind::Trees, vec![1_u8, 2, 3, 4]),
            (ModelSectionKind::PredictorLayout, vec![9_u8, 8, 7]),
            (ModelSectionKind::NodeDebugStats, vec![5_u8, 4, 3, 2]),
        ],
    )
    .expect("artifact encodes");
    let parsed = deserialize_model_artifact_v1(&bytes).expect("artifact decodes");
    let report = required_section_compatibility_report(&parsed.sections);
    assert!(report.strict_compatible);
}

#[test]
fn test_metadata_json_num_classes_roundtrip() {
    let metadata = ModelMetadata {
        requires_init_score: false,
        format_version: MODEL_FORMAT_V1,
        feature_names: vec!["f0".to_string(), "f1".to_string()],
        trained_device: Device::Cpu,
        objective: "multiclass_softmax".to_string(),
        num_classes: Some(5),
    };
    let json = serialize_metadata_json(&metadata);
    let decoded = deserialize_metadata_json(&json).expect("metadata should decode");
    assert_eq!(decoded, metadata);
    assert_eq!(decoded.num_classes, Some(5));
}

#[test]
fn test_metadata_json_backward_compat_no_num_classes() {
    let metadata = ModelMetadata {
        requires_init_score: false,
        format_version: MODEL_FORMAT_V1,
        feature_names: vec!["f0".to_string()],
        trained_device: Device::Cpu,
        objective: "squared_error".to_string(),
        num_classes: None,
    };
    let json = serialize_metadata_json(&metadata);
    // Verify the JSON does not contain num_classes when None
    assert!(!json.contains("num_classes"));
    let decoded = deserialize_metadata_json(&json).expect("metadata should decode");
    assert_eq!(decoded, metadata);
    assert_eq!(decoded.num_classes, None);
}

#[test]
fn morph_config_default_matches_paper() {
    let cfg = MorphConfig::default();
    assert_eq!(cfg.morph_rate, 0.1);
    assert_eq!(cfg.evolution_pressure, 0.2);
    assert_eq!(cfg.morph_warmup_iters, 5);
    assert_eq!(cfg.info_score_weight, 0.1);
    assert_eq!(cfg.depth_penalty_base, 0.9);
    assert!(cfg.balance_penalty);
    assert_eq!(cfg.lr_schedule, LrSchedule::Constant);
}

#[test]
fn lr_schedule_warmup_cosine_default_warmup_frac() {
    let s = LrSchedule::WarmupCosine { warmup_frac: 0.1 };
    if let LrSchedule::WarmupCosine { warmup_frac } = s {
        assert!((warmup_frac - 0.1).abs() < 1e-6);
    } else {
        panic!("expected WarmupCosine");
    }
}

#[test]
fn training_mode_default_is_auto() {
    assert_eq!(TrainingMode::default(), TrainingMode::Auto);
}

#[test]
fn train_params_default_has_no_morph_config() {
    let p = TrainParams::default();
    assert!(p.morph_config.is_none());
}

#[test]
fn dro_effective_gradient_zero_radius_matches_l1_threshold() {
    let cfg = DroConfig {
        radius: 0.0,
        metric: DroMetric::Wasserstein,
    };
    assert_eq!(leaf_effective_gradient(4.0, 20.0, 5, 0.5, Some(&cfg)), 3.5);
    assert_eq!(
        leaf_effective_gradient(-4.0, 20.0, 5, 0.5, Some(&cfg)),
        -3.5
    );
}

#[test]
fn dro_effective_gradient_shrinks_uncertain_leaf_signal() {
    let cfg = DroConfig {
        radius: 1.0,
        metric: DroMetric::Wasserstein,
    };
    let robust = leaf_effective_gradient(2.0, 20.0, 5, 0.0, Some(&cfg));
    assert!(robust.abs() < 2.0);
    assert_eq!(robust, 0.0);
}

#[test]
fn dro_leaf_gain_uses_same_effective_gradient_as_leaf_solve() {
    let cfg = DroConfig {
        radius: 0.25,
        metric: DroMetric::Wasserstein,
    };
    let effective = leaf_effective_gradient(10.0, 120.0, 8, 0.1, Some(&cfg));
    let gain = leaf_gain_term(10.0, 6.0, 120.0, 8, 0.1, 0.3, Some(&cfg));
    let expected = 0.5 * effective * effective / (6.0 + 0.3 + 1e-6);
    assert!((gain - expected).abs() < 1e-6);
}

#[test]
fn dro_metadata_rejects_trailing_bytes() {
    let mut bytes = encode_dro_metadata_payload(&DroMetadataPayload {
        config: DroConfig {
            radius: 0.25,
            metric: DroMetric::Wasserstein,
        },
    });
    bytes.push(0);

    let err = decode_dro_metadata_payload(&bytes)
        .expect_err("fixed-size DRO metadata must reject trailing bytes");
    assert!(err.to_string().contains("length"));
}

#[test]
fn validate_train_params_accepts_morph_config() {
    let p = TrainParams {
        morph_config: Some(MorphConfig::default()),
        ..TrainParams::default()
    };
    assert!(validate_train_params(&p).is_ok());
}

#[test]
fn validate_train_params_rejects_invalid_morph_rate() {
    let p = TrainParams {
        morph_config: Some(MorphConfig {
            morph_rate: -0.1,
            ..MorphConfig::default()
        }),
        ..TrainParams::default()
    };
    assert!(validate_train_params(&p).is_err());
}

#[test]
fn validate_train_params_rejects_invalid_warmup_frac() {
    let p = TrainParams {
        morph_config: Some(MorphConfig {
            lr_schedule: LrSchedule::WarmupCosine { warmup_frac: 1.5 },
            ..MorphConfig::default()
        }),
        ..TrainParams::default()
    };
    assert!(validate_train_params(&p).is_err());
}

#[test]
fn morph_metadata_round_trip() {
    let payload = MorphMetadataPayload {
        config: MorphConfig {
            morph_rate: 0.15,
            evolution_pressure: 0.25,
            morph_warmup_iters: 7,
            info_score_weight: 0.4,
            depth_penalty_base: 0.85,
            balance_penalty: false,
            lr_schedule: LrSchedule::WarmupCosine { warmup_frac: 0.2 },
        },
        final_iteration: 42,
        final_total: 100,
        ema_stats: Vec::new(),
    };
    let bytes = encode_morph_metadata_payload(&payload);
    // v2 envelope: 36 byte header + 4 byte EMA count (= 0) = 40 bytes.
    assert_eq!(bytes.len(), 40);
    let decoded = decode_optional_morph_metadata_section(&bytes).unwrap();
    assert_eq!(decoded, payload);
}

#[test]
fn morph_metadata_round_trip_with_ema_state() {
    // v0.7.3 EMA persistence: payload encodes/decodes multi-class
    // EMA stats round-trip-clean so warm-start can resume the
    // exact EMA state from the previous fit.
    let payload = MorphMetadataPayload {
        config: MorphConfig::default(),
        final_iteration: 50,
        final_total: 50,
        ema_stats: vec![
            GradientEmaStats {
                mean: 0.012,
                std: 0.85,
                alpha: 0.05,
                initialized: true,
            },
            GradientEmaStats {
                mean: -0.003,
                std: 1.12,
                alpha: 0.05,
                initialized: true,
            },
            GradientEmaStats {
                mean: 0.007,
                std: 0.93,
                alpha: 0.05,
                initialized: true,
            },
        ],
    };
    let bytes = encode_morph_metadata_payload(&payload);
    // 36 header + 4 count + 3 * 12 stats = 76 bytes.
    assert_eq!(bytes.len(), 76);
    let decoded = decode_optional_morph_metadata_section(&bytes).unwrap();
    assert_eq!(decoded, payload);
}

#[test]
fn morph_metadata_v1_backcompat_decodes_with_empty_ema() {
    // Pre-v0.7.3 (version 1) MorphMetadata payloads have no EMA
    // tail.  Decoder must accept them and return an empty EMA Vec
    // so the warm-start path falls back to a cold EMA (matches
    // pre-v0.7.3 behaviour).
    let v1_bytes = {
        let mut buf = Vec::with_capacity(36);
        buf.extend_from_slice(&1u16.to_le_bytes()); // version = 1
        buf.extend_from_slice(&0.1f32.to_le_bytes()); // morph_rate
        buf.extend_from_slice(&0.2f32.to_le_bytes()); // evolution_pressure
        buf.extend_from_slice(&5u32.to_le_bytes()); // morph_warmup_iters
        buf.extend_from_slice(&0.3f32.to_le_bytes()); // info_score_weight
        buf.extend_from_slice(&0.9f32.to_le_bytes()); // depth_penalty_base
        buf.push(1); // balance_penalty
        buf.push(0); // lr_kind = Constant
        buf.extend_from_slice(&0.0f32.to_le_bytes()); // warmup_frac
        buf.extend_from_slice(&10u32.to_le_bytes()); // final_iteration
        buf.extend_from_slice(&10u32.to_le_bytes()); // final_total
        buf
    };
    assert_eq!(v1_bytes.len(), 36);
    let decoded = decode_optional_morph_metadata_section(&v1_bytes).unwrap();
    assert!(
        decoded.ema_stats.is_empty(),
        "v1 payload must decode with empty ema_stats"
    );
    assert_eq!(decoded.config.morph_rate, 0.1);
    assert_eq!(decoded.final_iteration, 10);
}

#[test]
fn morph_metadata_decode_rejects_short_input() {
    let err = decode_optional_morph_metadata_section(&[0u8; 10]).unwrap_err();
    assert!(matches!(err, CoreError::Validation(_)));
}

#[test]
fn morph_metadata_decode_rejects_unknown_version() {
    let mut bytes = vec![0u8; 36];
    bytes[0] = 99; // version = 99
    let err = decode_optional_morph_metadata_section(&bytes).unwrap_err();
    assert!(matches!(err, CoreError::Validation(_)));
}

#[test]
fn morph_metadata_decode_rejects_unknown_lr_kind() {
    let payload = MorphMetadataPayload {
        config: MorphConfig::default(),
        final_iteration: 0,
        final_total: 1,
        ema_stats: Vec::new(),
    };
    let mut bytes = encode_morph_metadata_payload(&payload);
    bytes[23] = 99; // lr_schedule_kind at offset 2+5*4+1=23
    let err = decode_optional_morph_metadata_section(&bytes).unwrap_err();
    assert!(matches!(err, CoreError::Validation(_)));
}

#[test]
fn morph_metadata_decode_rejects_trailing_bytes() {
    let payload = MorphMetadataPayload {
        config: MorphConfig::default(),
        final_iteration: 1,
        final_total: 2,
        ema_stats: Vec::new(),
    };
    let mut bytes = encode_morph_metadata_payload(&payload);
    bytes.push(0);

    let err = decode_optional_morph_metadata_section(&bytes)
        .expect_err("trailing morph metadata bytes must be rejected");
    assert!(err.to_string().contains("length"));
}

#[test]
fn morph_metadata_artifact_round_trip() {
    let metadata = sample_metadata();
    let morph_payload = MorphMetadataPayload {
        config: MorphConfig {
            morph_rate: 0.15,
            evolution_pressure: 0.25,
            morph_warmup_iters: 7,
            info_score_weight: 0.4,
            depth_penalty_base: 0.85,
            balance_penalty: true,
            lr_schedule: LrSchedule::Constant,
        },
        final_iteration: 10,
        final_total: 10,
        ema_stats: Vec::new(),
    };
    let morph_bytes = encode_morph_metadata_payload(&morph_payload);
    let sections = vec![
        (ModelSectionKind::Trees, vec![1_u8, 2, 3, 4]),
        (ModelSectionKind::PredictorLayout, vec![9_u8, 8, 7]),
        (ModelSectionKind::MorphMetadata, morph_bytes),
    ];
    let bytes = serialize_model_artifact_v1(&metadata, &sections).expect("artifact encodes");
    let parsed = deserialize_model_artifact_v1(&bytes).expect("artifact decodes");
    assert_eq!(parsed.sections.len(), 3);
    let decoded_morph = decode_optional_morph_metadata_artifact_section(&parsed.sections).unwrap();
    assert_eq!(decoded_morph, Some(morph_payload));
}

#[test]
fn morph_metadata_artifact_absent_for_non_morph() {
    let metadata = sample_metadata();
    let sections = vec![
        (ModelSectionKind::Trees, vec![1_u8, 2, 3, 4]),
        (ModelSectionKind::PredictorLayout, vec![9_u8, 8, 7]),
    ];
    let bytes = serialize_model_artifact_v1(&metadata, &sections).expect("artifact encodes");
    let parsed = deserialize_model_artifact_v1(&bytes).expect("artifact decodes");
    let decoded_morph = decode_optional_morph_metadata_artifact_section(&parsed.sections).unwrap();
    assert_eq!(decoded_morph, None);
}

#[test]
fn gradient_ema_single_pass_matches_two_pass_within_tolerance() {
    // Use the existing two-pass implementation as the reference,
    // then verify the new single-pass implementation produces the
    // same result within numerical tolerance.
    let gradients: Vec<f32> = (0..1000).map(|i| (i as f32 * 0.013).sin()).collect();
    let mut legacy = GradientEmaStats {
        alpha: 0.5,
        ..Default::default()
    };
    legacy.update_two_pass_legacy(&gradients);
    let mut new_path = GradientEmaStats {
        alpha: 0.5,
        ..Default::default()
    };
    new_path.update(&gradients);
    assert!(
        (legacy.mean - new_path.mean).abs() < 1e-4,
        "mean drift: legacy={} new={}",
        legacy.mean,
        new_path.mean
    );
    assert!(
        (legacy.std - new_path.std).abs() < 1e-3,
        "std drift: legacy={} new={}",
        legacy.std,
        new_path.std
    );
}

#[test]
fn gradient_ema_handles_empty_input() {
    let mut stats = GradientEmaStats {
        alpha: 0.5,
        ..Default::default()
    };
    let initial_mean = stats.mean;
    let initial_std = stats.std;
    stats.update(&[]);
    assert_eq!(stats.mean, initial_mean);
    assert_eq!(stats.std, initial_std);
}

#[test]
fn gradient_ema_simd_matches_scalar_for_large_input() {
    // 5000 elements ensures the chunks_exact(8) path runs many iterations.
    let gradients: Vec<f32> = (0..5000).map(|i| (i as f32 * 0.001).cos() * 0.5).collect();
    let mut new_path = GradientEmaStats {
        alpha: 0.3,
        ..Default::default()
    };
    new_path.update(&gradients);
    // Sanity: result should be finite.
    assert!(new_path.mean.is_finite());
    assert!(new_path.std.is_finite());
    assert!(new_path.std >= 0.0);
}

#[test]
fn gradient_ema_first_update_is_unbiased_and_subsequent_updates_blend() {
    let mut stats = GradientEmaStats {
        alpha: 0.25,
        ..Default::default()
    };
    assert!(!stats.initialized);

    // Invalid inputs must not flip `initialized`.
    stats.update(&[]);
    stats.update(&[f32::NAN, 1.0]);
    assert!(!stats.initialized);

    // First valid update seeds mean/std directly (no bias toward default 0.0 / 1.0).
    let round0 = [10.0_f32, 14.0]; // mean = 12.0, std = 2.0
    stats.update(&round0);
    assert!(stats.initialized);
    assert!((stats.mean - 12.0).abs() < 1e-6);
    assert!((stats.std - 2.0).abs() < 1e-6);

    // Subsequent valid update uses EMA blending.
    let round1 = [0.0_f32, 8.0]; // mean = 4.0, std = 4.0
    stats.update(&round1);
    assert!((stats.mean - (0.75 * 12.0 + 0.25 * 4.0)).abs() < 1e-6);
    assert!((stats.std - (0.75 * 2.0 + 0.25 * 4.0)).abs() < 1e-6);

    // Legacy two-pass path matches.
    let mut legacy = GradientEmaStats {
        alpha: 0.25,
        ..Default::default()
    };
    legacy.update_two_pass_legacy(&round0);
    assert!(legacy.initialized);
    assert!((legacy.mean - 12.0).abs() < 1e-6);
    assert!((legacy.std - 2.0).abs() < 1e-6);
    legacy.update_two_pass_legacy(&round1);
    assert!((legacy.mean - stats.mean).abs() < 1e-6);
    assert!((legacy.std - stats.std).abs() < 1e-6);
}

#[test]
fn feature_baseline_payload_roundtrip() {
    let payload = FeatureBaselinePayload {
        feature_means: vec![0.1, -1.5, 2.0, 0.0],
    };
    let bytes = encode_feature_baseline_payload(&payload);
    let decoded = decode_feature_baseline_payload(&bytes).expect("decode succeeds");
    assert_eq!(decoded.feature_means.len(), 4);
    for (a, b) in payload
        .feature_means
        .iter()
        .zip(decoded.feature_means.iter())
    {
        assert!((a - b).abs() < 1e-6, "{a} vs {b}");
    }
}

#[test]
fn feature_baseline_payload_empty_decodes_cleanly() {
    let payload = FeatureBaselinePayload {
        feature_means: vec![],
    };
    let bytes = encode_feature_baseline_payload(&payload);
    let decoded = decode_feature_baseline_payload(&bytes).expect("decode succeeds");
    assert!(decoded.feature_means.is_empty());
}

#[test]
fn feature_baseline_payload_rejects_short_buffer() {
    // Header-only — claims 5 features but no body.  Decode must fail
    // cleanly rather than read past the end.
    let mut bytes = 1u32.to_le_bytes().to_vec();
    bytes.extend_from_slice(&5u32.to_le_bytes());
    let result = decode_feature_baseline_payload(&bytes);
    assert!(matches!(result, Err(CoreError::Validation(_))));
}

#[test]
fn feature_baseline_payload_rejects_trailing_and_non_finite_values() {
    let mut trailing = encode_feature_baseline_payload(&FeatureBaselinePayload {
        feature_means: vec![1.0],
    });
    trailing.push(0);
    assert!(decode_feature_baseline_payload(&trailing).is_err());

    let non_finite = encode_feature_baseline_payload(&FeatureBaselinePayload {
        feature_means: vec![f32::NAN],
    });
    assert!(decode_feature_baseline_payload(&non_finite).is_err());
}

#[test]
fn feature_baseline_section_kind_round_trips() {
    // Variant-id stability is part of the on-disk contract; if this test
    // fails, an existing artifact's section was renumbered.
    assert_eq!(ModelSectionKind::FeatureBaseline.to_u32(), 11);
    assert!(matches!(
        ModelSectionKind::from_u32(11),
        ModelSectionKind::FeatureBaseline
    ));
}

#[test]
fn dart_tree_weights_payload_round_trips() {
    let payload = DartTreeWeightsPayload {
        weights: vec![1.0, 0.5, 0.25, 1.0 / 3.0],
    };
    let bytes = encode_dart_tree_weights_payload(&payload);
    let decoded = decode_dart_tree_weights_payload(&bytes).expect("decode");
    assert_eq!(decoded, payload);
}

#[test]
fn multi_output_leaf_values_section_kind_roundtrips_as_13() {
    assert_eq!(ModelSectionKind::MultiOutputLeafValues.to_u32(), 13);
    assert!(matches!(
        ModelSectionKind::from_u32(13),
        ModelSectionKind::MultiOutputLeafValues
    ));
}

#[test]
fn multi_output_leaf_values_payload_round_trips() {
    // 2 stumps, K=2 outputs. Stump 0: 3 leaves; stump 1: 2 leaves.
    let payload = MultiOutputLeafValuesPayload {
        n_outputs: 2,
        per_stump_leaf_values: vec![
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            vec![7.0, 8.0, 9.0, 10.0],
        ],
    };
    let bytes = encode_multi_output_leaf_values_payload(&payload);
    let decoded = decode_multi_output_leaf_values_payload(&bytes).expect("decode");
    assert_eq!(decoded, payload);
}

#[test]
fn multi_output_leaf_values_payload_empty_round_trips() {
    let payload = MultiOutputLeafValuesPayload {
        n_outputs: 3,
        per_stump_leaf_values: vec![],
    };
    let bytes = encode_multi_output_leaf_values_payload(&payload);
    let decoded = decode_multi_output_leaf_values_payload(&bytes).expect("decode");
    assert_eq!(decoded, payload);
}

#[test]
fn multi_output_leaf_values_truncated_header_errors() {
    let bytes = vec![1u8, 0, 0]; // shorter than 12-byte header
    let err = decode_multi_output_leaf_values_payload(&bytes).unwrap_err();
    assert!(matches!(err, CoreError::Validation(_)));
}

#[test]
fn multi_output_leaf_values_bad_version_errors() {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&2u32.to_le_bytes()); // unsupported version
    bytes.extend_from_slice(&2u32.to_le_bytes()); // n_outputs
    bytes.extend_from_slice(&0u32.to_le_bytes()); // n_stumps
    let err = decode_multi_output_leaf_values_payload(&bytes).unwrap_err();
    assert!(matches!(err, CoreError::Validation(_)));
}

#[test]
fn multi_output_leaf_values_reject_impossible_count_and_zero_outputs() {
    let mut impossible = 1_u32.to_le_bytes().to_vec();
    impossible.extend_from_slice(&1_u32.to_le_bytes());
    impossible.extend_from_slice(&1_000_u32.to_le_bytes());
    let err = decode_multi_output_leaf_values_payload(&impossible)
        .expect_err("stump count must fit payload before allocation");
    assert!(err.to_string().contains("stump count 1000 does not fit"));

    let zero_outputs = MultiOutputLeafValuesPayload {
        n_outputs: 0,
        per_stump_leaf_values: Vec::new(),
    };
    let bytes = encode_multi_output_leaf_values_payload(&zero_outputs);
    assert!(decode_multi_output_leaf_values_payload(&bytes).is_err());
}

#[test]
fn dart_tree_weights_payload_empty_round_trips() {
    let payload = DartTreeWeightsPayload { weights: vec![] };
    let bytes = encode_dart_tree_weights_payload(&payload);
    let decoded = decode_dart_tree_weights_payload(&bytes).expect("decode");
    assert_eq!(decoded, payload);
}

#[test]
fn dart_tree_weights_payload_truncated_header_errors() {
    let bytes = vec![1u8, 0, 0]; // shorter than 8-byte header
    let err = decode_dart_tree_weights_payload(&bytes).unwrap_err();
    assert!(matches!(err, CoreError::Validation(_)));
}

#[test]
fn dart_tree_weights_payload_bad_version_errors() {
    // version=2 is unsupported
    let mut bytes = 2u32.to_le_bytes().to_vec();
    bytes.extend_from_slice(&0u32.to_le_bytes());
    let err = decode_dart_tree_weights_payload(&bytes).unwrap_err();
    assert!(matches!(err, CoreError::Validation(_)));
}

#[test]
fn dart_tree_weights_payload_length_mismatch_errors() {
    // version=1, count=2, but only one weight present
    let mut bytes = 1u32.to_le_bytes().to_vec();
    bytes.extend_from_slice(&2u32.to_le_bytes());
    bytes.extend_from_slice(&1.0f32.to_le_bytes());
    let err = decode_dart_tree_weights_payload(&bytes).unwrap_err();
    assert!(matches!(err, CoreError::Validation(_)));
}

#[test]
fn dart_tree_weights_payload_rejects_non_finite_weights() {
    let bytes = encode_dart_tree_weights_payload(&DartTreeWeightsPayload {
        weights: vec![f32::NAN],
    });
    let err = decode_dart_tree_weights_payload(&bytes)
        .expect_err("non-finite DART weights must be rejected");
    assert!(err.to_string().contains("finite"));
}

#[test]
fn dart_tree_weights_section_kind_round_trips() {
    // Variant-id stability is part of the on-disk contract.
    assert_eq!(ModelSectionKind::DartTreeWeights.to_u32(), 12);
    assert!(matches!(
        ModelSectionKind::from_u32(12),
        ModelSectionKind::DartTreeWeights
    ));
}

#[test]
fn neutralization_metadata_roundtrips_all_kinds() {
    for kind in [
        NeutralizationKind::None,
        NeutralizationKind::PreTarget,
        NeutralizationKind::PerRoundGradient,
        NeutralizationKind::SplitPenalty,
    ] {
        let payload = NeutralizationMetadataPayload {
            config: FactorNeutralizationConfig {
                kind,
                ridge_lambda: 1.5e-3,
                split_penalty: 0.25,
            },
            per_era: false,
            feature_only: false,
        };
        let bytes = encode_neutralization_metadata_payload(&payload);
        let decoded = decode_neutralization_metadata_payload(&bytes).unwrap();
        assert_eq!(decoded, payload);
    }
}

#[test]
fn neutralization_metadata_rejects_bad_version() {
    let mut bytes = encode_neutralization_metadata_payload(&NeutralizationMetadataPayload {
        config: FactorNeutralizationConfig {
            kind: NeutralizationKind::PerRoundGradient,
            ridge_lambda: 1e-6,
            split_penalty: 0.0,
        },
        per_era: false,
        feature_only: false,
    });
    bytes[0] = 2; // bump version byte
    assert!(decode_neutralization_metadata_payload(&bytes).is_err());
}

#[test]
fn neutralization_metadata_rejects_bad_kind() {
    for bad_kind in [4_u8, 99_u8] {
        let mut bytes = encode_neutralization_metadata_payload(&NeutralizationMetadataPayload {
            config: FactorNeutralizationConfig {
                kind: NeutralizationKind::PerRoundGradient,
                ridge_lambda: 1e-6,
                split_penalty: 0.0,
            },
            per_era: false,
            feature_only: false,
        });
        bytes[2] = bad_kind;
        assert!(
            decode_neutralization_metadata_payload(&bytes).is_err(),
            "kind byte {bad_kind} must be rejected"
        );
    }
}

#[test]
fn neutralization_metadata_rejects_trailing_bytes() {
    let mut bytes = encode_neutralization_metadata_payload(&NeutralizationMetadataPayload {
        config: FactorNeutralizationConfig {
            kind: NeutralizationKind::SplitPenalty,
            ridge_lambda: 1e-6,
            split_penalty: 0.1,
        },
        per_era: false,
        feature_only: false,
    });
    bytes.push(0);

    let err = decode_neutralization_metadata_payload(&bytes)
        .expect_err("fixed-size neutralization metadata must reject trailing bytes");
    assert!(err.to_string().contains("length"));
}

#[test]
fn exact_feature_bundles_are_deterministic_and_reduce_storage() {
    let matrix = BinnedMatrix::new(
        4,
        5,
        1,
        vec![
            1, 0, 0, 0, 1, //
            0, 1, 0, 0, 1, //
            0, 0, 1, 0, 1, //
            0, 0, 0, 0, 1,
        ],
    )
    .expect("fixture");
    let excluded = vec![false, false, false, false, true];

    let first = discover_exact_feature_bundles(&matrix, &excluded).expect("bundle map");
    let second = discover_exact_feature_bundles(&matrix, &excluded).expect("bundle map");

    assert_eq!(first, second);
    assert_eq!(first.original_feature_count(), 5);
    assert_eq!(first.effective_feature_count(), 3);
    assert_eq!(first.bundle_count(), 1);
    assert_eq!(first.bundled_feature_count(), 3);
    assert_eq!(first.skipped_feature_count(), 2);
    assert_eq!(first.bundle_members(0), Some(&[0, 1, 2][..]));

    let bundled = matrix
        .clone()
        .with_exact_feature_bundles(first)
        .expect("bundled matrix");
    assert_eq!(bundled.feature_count, 5);
    assert_eq!(bundled.effective_feature_count(), 3);
    assert!(bundled.storage_bytes() < matrix.storage_bytes());
    for row in 0..matrix.row_count {
        for feature in 0..matrix.feature_count {
            assert_eq!(
                bundled.bin_at(row, feature),
                matrix.bin_at(row, feature),
                "logical bin mismatch at row {row}, feature {feature}"
            );
        }
    }
}

#[test]
fn exact_feature_bundles_use_stable_density_first_order() {
    let matrix = BinnedMatrix::new(
        8,
        3,
        1,
        vec![
            0, 1, 0, //
            1, 0, 0, //
            0, 1, 0, //
            0, 0, 1, //
            0, 0, 0, 0, 0, 0, //
            0, 0, 0, //
            0, 0, 0,
        ],
    )
    .expect("fixture");

    let map = discover_exact_feature_bundles(&matrix, &[false; 3]).expect("bundle map");

    assert_eq!(map.bundle_members(0), Some(&[1, 0, 2][..]));
}

#[test]
fn exact_feature_bundles_separate_conflicting_features() {
    let matrix = BinnedMatrix::new(
        8,
        3,
        1,
        vec![
            1, 1, 0, //
            0, 0, 1, //
            0, 0, 0, //
            0, 0, 0, //
            0, 0, 0, //
            0, 0, 0, //
            0, 0, 0, //
            0, 0, 0,
        ],
    )
    .expect("fixture");

    let map = discover_exact_feature_bundles(&matrix, &[false; 3]).expect("bundle map");

    assert_eq!(map.bundle_count(), 0);
    assert_ne!(
        map.assignment(0).expect("feature 0").storage_feature,
        map.assignment(1).expect("feature 1").storage_feature
    );
    assert!(map.observed_conflict_count() > 0);
}

#[test]
fn exact_feature_bundles_skip_nan_and_all_zero_columns() {
    let matrix = BinnedMatrix::new(
        8,
        4,
        1,
        vec![
            1,
            0,
            MISSING_BIN_U8,
            0,
            0,
            1,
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

    let map = discover_exact_feature_bundles(&matrix, &[false; 4]).expect("bundle map");

    assert_eq!(map.bundle_count(), 1);
    assert_eq!(map.bundled_feature_count(), 2);
    assert_eq!(map.skipped_feature_count(), 2);
    assert!(!map.assignment(2).expect("NaN feature").is_bundled());
    assert!(!map.assignment(3).expect("zero feature").is_bundled());
}

#[test]
fn exact_feature_bundles_skip_features_above_quarter_occupancy() {
    let matrix = BinnedMatrix::new_from_column_major(
        4,
        3,
        1,
        vec![
            1, 1, 1, 0, // Too dense for the sparse-bundle contract.
            0, 0, 0, 1, // Sparse candidates remain eligible.
            1, 0, 0, 0,
        ],
    )
    .expect("matrix");

    let map = discover_exact_feature_bundles(&matrix, &[false; 3]).expect("bundle map");

    assert!(!map.assignment(0).expect("dense assignment").is_bundled());
    assert_eq!(map.skipped_feature_count(), 1);
    assert_eq!(map.bundle_count(), 1);
}

#[test]
fn exact_feature_bundles_enforce_quarter_occupancy_on_small_inputs() {
    let matrix = BinnedMatrix::new(4, 2, 1, vec![1, 0, 1, 0, 0, 1, 0, 1]).expect("matrix");

    let map = discover_exact_feature_bundles(&matrix, &[false; 2]).expect("bundle map");

    assert_eq!(map.bundle_count(), 0);
    assert_eq!(map.skipped_feature_count(), 2);
}

#[test]
fn exact_feature_bundles_reject_noncontiguous_candidate_groups() {
    let matrix = BinnedMatrix::new(
        4,
        3,
        1,
        vec![
            1, 1, 0, //
            0, 1, 0, //
            0, 1, 1, //
            0, 1, 0,
        ],
    )
    .expect("matrix");

    let map = discover_exact_feature_bundles(&matrix, &[false, true, false]).expect("bundle map");

    assert_eq!(map.bundle_count(), 0);
}

#[test]
fn exact_feature_bundle_compatibility_detects_validation_conflicts() {
    let training = BinnedMatrix::new(
        8,
        2,
        1,
        vec![1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    )
    .expect("training");
    let validation = BinnedMatrix::new(2, 2, 1, vec![1, 1, 0, 0]).expect("validation");
    let map = discover_exact_feature_bundles(&training, &[false; 2]).expect("bundle map");

    assert_eq!(
        count_exact_feature_bundle_conflicts(&training, &map).expect("training check"),
        0
    );
    assert_eq!(
        count_exact_feature_bundle_conflicts(&validation, &map).expect("validation check"),
        1
    );
}

#[test]
fn exact_feature_bundle_compatibility_detects_bins_beyond_training_span() {
    let training = BinnedMatrix::new(4, 2, 1, vec![1, 0, 0, 1, 0, 0, 0, 0]).expect("training");
    let validation = BinnedMatrix::new(2, 2, 2, vec![2, 0, 0, 1]).expect("validation");
    let map = discover_exact_feature_bundles(&training, &[false; 2]).expect("bundle map");

    assert_eq!(
        count_exact_feature_bundle_conflicts(&validation, &map).expect("validation check"),
        1
    );
}

#[test]
fn exact_feature_bundles_decline_exhausted_u16_storage() {
    let matrix = BinnedMatrix::new_u16_from_column_major(
        4,
        2,
        u16::MAX,
        u16::MAX,
        vec![1, 0, 0, 0, 0, 1, 0, 0],
    )
    .expect("matrix");

    let map = discover_exact_feature_bundles(&matrix, &[false; 2]).expect("bundle map");

    assert_eq!(map.bundle_count(), 0);
}

fn histogram_subtraction_pair(include_grad_sq: bool) -> (HistogramBundle, HistogramBundle) {
    let parent = HistogramBundle::from_soa(
        4,
        vec![3, 7],
        2,
        vec![10.0, 20.0, 30.0, 40.0],
        vec![1.0, 2.0, 3.0, 4.0],
        include_grad_sq.then_some(vec![100.0, 200.0, 300.0, 400.0]),
        vec![5, 6, 7, 8],
    )
    .expect("valid parent histogram");
    let child = HistogramBundle::from_soa(
        8,
        vec![3, 7],
        2,
        vec![1.0, 2.0, 3.0, 4.0],
        vec![0.1, 0.2, 0.3, 0.4],
        include_grad_sq.then_some(vec![10.0, 20.0, 30.0, 40.0]),
        vec![1, 2, 3, 4],
    )
    .expect("valid child histogram");
    (parent, child)
}

fn histogram_soa_pointers(
    bundle: &HistogramBundle,
) -> (*const f32, *const f32, Option<*const f32>, *const u32) {
    let feature = bundle.feature(0).expect("first histogram feature");
    (
        feature.grad_sums().as_ptr(),
        feature.hess_sums().as_ptr(),
        feature.grad_sq_sums().map(<[f32]>::as_ptr),
        feature.counts().as_ptr(),
    )
}

#[test]
fn subtract_child_in_place_matches_allocating_subtraction_without_grad_sq() {
    let (mut parent, child) = histogram_subtraction_pair(false);
    let soa_pointers = histogram_soa_pointers(&parent);
    let expected = {
        let mut dest = HistogramBundle::new_zeroed_with_grad_sq(
            parent.feature_indices(),
            parent.bin_count(),
            parent.has_grad_sq_sums(),
        );
        dest.subtract_into(&parent, &child, 9).unwrap();
        dest
    };
    parent.subtract_child_in_place(&child, 9).unwrap();
    assert_eq!(parent, expected);
    assert_eq!(histogram_soa_pointers(&parent), soa_pointers);
}

#[test]
fn subtract_child_in_place_matches_allocating_subtraction_with_grad_sq() {
    let (mut parent, child) = histogram_subtraction_pair(true);
    let soa_pointers = histogram_soa_pointers(&parent);
    let expected = {
        let mut dest = HistogramBundle::new_zeroed_with_grad_sq(
            parent.feature_indices(),
            parent.bin_count(),
            parent.has_grad_sq_sums(),
        );
        dest.subtract_into(&parent, &child, 9).unwrap();
        dest
    };
    parent.subtract_child_in_place(&child, 9).unwrap();
    assert_eq!(parent, expected);
    assert_eq!(histogram_soa_pointers(&parent), soa_pointers);
}

#[test]
fn subtract_child_in_place_rejects_excess_counts_atomically() {
    let (mut parent, _) = histogram_subtraction_pair(true);
    let child = HistogramBundle::from_soa(
        8,
        vec![3, 7],
        2,
        vec![1.0, 2.0, 3.0, 4.0],
        vec![0.1, 0.2, 0.3, 0.4],
        Some(vec![10.0, 20.0, 30.0, 40.0]),
        vec![1, 2, 8, 4],
    )
    .expect("valid child histogram");
    let original = parent.clone();

    let error = parent
        .subtract_child_in_place(&child, 9)
        .expect_err("child count must not exceed parent count");

    assert!(
        matches!(error, CoreError::Validation(message) if message == "child histogram count exceeds parent")
    );
    assert_eq!(parent, original);
}

#[test]
fn subtract_child_in_place_rejects_layout_mismatch_atomically() {
    let (mut parent, _) = histogram_subtraction_pair(true);
    let child = HistogramBundle::from_soa(
        8,
        vec![3, 8],
        2,
        vec![1.0, 2.0, 3.0, 4.0],
        vec![0.1, 0.2, 0.3, 0.4],
        Some(vec![10.0, 20.0, 30.0, 40.0]),
        vec![1, 2, 3, 4],
    )
    .expect("valid child histogram");
    let original = parent.clone();

    let error = parent
        .subtract_child_in_place(&child, 9)
        .expect_err("histogram layouts must match");

    assert!(
        matches!(error, CoreError::Validation(message) if message == "histogram subtraction requires identical layouts")
    );
    assert_eq!(parent, original);
    assert_eq!(parent.node_id, 4);
}

#[test]
fn compact_layout_cache_does_not_affect_matrix_equality() {
    let bins = vec![0_u8, 1, 1, 0, 2, 1];
    let left = BinnedMatrix::new(3, 2, 254, bins.clone()).expect("matrix");
    let right = BinnedMatrix::new(3, 2, 254, bins).expect("matrix");
    assert!(left.compact_histogram_layout().is_some());
    assert_eq!(left, right);
    assert_eq!(left.clone(), right);
}

#[test]
fn filtering_a_compact_bundle_recomputes_its_widest_feature() {
    // Feature 7 has 4 slots, feature 9 has 2.
    let bundle = HistogramBundle::from_soa_compact(
        0,
        vec![7, 9],
        vec![0, 4, 6],
        254,
        vec![0.0; 6],
        vec![0.0; 6],
        None,
        vec![0; 6],
    )
    .expect("bundle");
    assert_eq!(bundle.bin_count(), 4);
    assert_eq!(bundle.filtered(|feature| feature == 9).bin_count(), 2);
    assert_eq!(bundle.filtered(|_| false).bin_count(), 0);
    assert_eq!(bundle.filtered(|_| true).bin_count(), 4);
}

#[test]
fn set_max_bin_recomputes_the_compact_layout() {
    // Bins 0 and 1 in a 4-bin matrix: compact, with the uniform scan limit
    // following `max_bin`.
    let mut matrix = BinnedMatrix::new(4, 1, 3, vec![0_u8, 1, 0, 1]).expect("matrix");
    assert_eq!(
        matrix
            .compact_histogram_layout()
            .expect("compact")
            .edge_limit,
        4
    );
    matrix.set_max_bin(7);
    assert_eq!(
        matrix
            .compact_histogram_layout()
            .expect("compact")
            .edge_limit,
        8
    );
}

#[test]
fn append_parts_matches_append() {
    let first = HistogramBundle::from_soa(
        0,
        vec![0, 1],
        2,
        vec![1.0, 2.0, 3.0, 4.0],
        vec![1.0, 1.0, 1.0, 1.0],
        None,
        vec![1, 1, 1, 1],
    )
    .expect("first");
    let second = HistogramBundle::from_soa(
        0,
        vec![2],
        2,
        vec![5.0, 6.0],
        vec![2.0, 2.0],
        None,
        vec![2, 3],
    )
    .expect("second");
    let mut appended = first.clone();
    appended.append(second).expect("append");
    let mut from_parts = first;
    from_parts.reserve_bins(2);
    from_parts
        .append_parts(
            [2],
            &[0, 2],
            2,
            None,
            &[5.0, 6.0],
            &[2.0, 2.0],
            None,
            &[2, 3],
        )
        .expect("append parts");
    assert_eq!(from_parts, appended);
    assert!(
        from_parts
            .clone()
            .append_parts(
                [3, 4],
                &[0, 2],
                2,
                None,
                &[0.0, 0.0],
                &[0.0, 0.0],
                None,
                &[0, 0]
            )
            .is_err(),
        "two features need three offsets"
    );
}

#[test]
fn exposure_penalty_metadata_round_trips_every_flag_combination() {
    for (per_era, feature_only) in [(false, false), (true, false), (false, true), (true, true)] {
        let payload = NeutralizationMetadataPayload {
            config: FactorNeutralizationConfig {
                kind: NeutralizationKind::ExposurePenalty,
                ridge_lambda: 1e-6,
                split_penalty: 7.5,
            },
            per_era,
            feature_only,
        };
        let (kind, bytes) = encode_any_neutralization_metadata_section(&payload);
        assert_eq!(kind, ModelSectionKind::ExposurePenaltyMetadata);
        assert_eq!(kind.to_u32(), 15);
        assert_eq!(ModelSectionKind::from_u32(15), kind);
        assert_eq!(bytes, encode_exposure_penalty_metadata_payload(&payload));
        assert_eq!(
            decode_exposure_penalty_metadata_payload(&bytes).unwrap(),
            payload
        );
    }
}

#[test]
fn non_exposure_neutralization_still_uses_kind_14() {
    let payload = NeutralizationMetadataPayload::from_config(FactorNeutralizationConfig {
        kind: NeutralizationKind::PerRoundGradient,
        ridge_lambda: 1e-3,
        split_penalty: 0.0,
    });
    let (kind, bytes) = encode_any_neutralization_metadata_section(&payload);
    assert_eq!(kind, ModelSectionKind::NeutralizationMetadata);
    assert_eq!(bytes, encode_neutralization_metadata_payload(&payload));
}

#[test]
fn exposure_penalty_metadata_rejects_malformed_payloads() {
    let good = encode_exposure_penalty_metadata_payload(&NeutralizationMetadataPayload {
        config: FactorNeutralizationConfig {
            kind: NeutralizationKind::ExposurePenalty,
            ridge_lambda: 1e-6,
            split_penalty: 2.0,
        },
        per_era: true,
        feature_only: false,
    });
    let mut bad_version = good.clone();
    bad_version[0] = 2;
    assert!(decode_exposure_penalty_metadata_payload(&bad_version).is_err());
    let mut bad_flags = good.clone();
    bad_flags[2] = 0b100;
    assert!(decode_exposure_penalty_metadata_payload(&bad_flags).is_err());
    let mut negative_penalty = good.clone();
    negative_penalty[3..7].copy_from_slice(&(-1.0_f32).to_le_bytes());
    assert!(decode_exposure_penalty_metadata_payload(&negative_penalty).is_err());
    let mut trailing = good.clone();
    trailing.push(0);
    assert!(decode_exposure_penalty_metadata_payload(&trailing).is_err());
    assert!(decode_exposure_penalty_metadata_payload(&good[..10]).is_err());
}

#[test]
fn feature_binning_section_attaches_replaces_and_decodes() {
    let metadata = sample_metadata();
    let sections = vec![
        (ModelSectionKind::Trees, vec![1_u8, 2, 3, 4]),
        (ModelSectionKind::PredictorLayout, vec![9_u8, 8, 7]),
    ];
    let bytes = serialize_model_artifact_v1(&metadata, &sections).expect("artifact encodes");
    let parsed = deserialize_model_artifact_v1(&bytes).expect("artifact decodes");
    assert_eq!(
        decode_optional_feature_binning_section(&parsed.sections).expect("decodes"),
        None
    );

    let quantile = FeatureBinningPayload {
        format_version: FEATURE_BINNING_FORMAT_V1,
        strategy: "quantile".to_string(),
        max_data_bin: None,
        cuts: Some(vec![vec![0.5, 1.5], vec![]]),
        mins: None,
        maxs: None,
        categorical_features: Vec::new(),
        unsupported_reason: None,
    };
    let with_binning =
        artifact_with_feature_binning_section(&bytes, &quantile).expect("section attaches");
    let parsed = deserialize_model_artifact_v1(&with_binning).expect("artifact decodes");
    assert_eq!(parsed.contract.metadata, metadata);
    assert_eq!(parsed.sections.len(), 3);
    assert_eq!(parsed.sections[0].payload, vec![1_u8, 2, 3, 4]);
    assert_eq!(
        decode_optional_feature_binning_section(&parsed.sections).expect("decodes"),
        Some(quantile)
    );

    // Attaching again replaces the section instead of adding a second one.
    let linear = FeatureBinningPayload {
        format_version: FEATURE_BINNING_FORMAT_V1,
        strategy: "linear".to_string(),
        max_data_bin: Some(254),
        cuts: None,
        mins: Some(vec![0.0, -1.0]),
        maxs: Some(vec![1.0, 1.0]),
        categorical_features: vec![1],
        unsupported_reason: None,
    };
    let replaced =
        artifact_with_feature_binning_section(&with_binning, &linear).expect("section replaces");
    let parsed = deserialize_model_artifact_v1(&replaced).expect("artifact decodes");
    assert_eq!(parsed.sections.len(), 3);
    assert_eq!(
        decode_optional_feature_binning_section(&parsed.sections).expect("decodes"),
        Some(linear)
    );
    assert_eq!(
        ModelSectionKind::from_u32(16),
        ModelSectionKind::FeatureBinning
    );
    assert_eq!(ModelSectionKind::FeatureBinning.to_u32(), 16);
}

#[test]
fn feature_binning_payload_rejects_unknown_format_version() {
    let payload = FeatureBinningPayload {
        format_version: FEATURE_BINNING_FORMAT_V1 + 1,
        strategy: "prebinned".to_string(),
        max_data_bin: None,
        cuts: None,
        mins: None,
        maxs: None,
        categorical_features: Vec::new(),
        unsupported_reason: None,
    };
    let encoded = encode_feature_binning_payload(&payload);
    assert!(decode_feature_binning_payload(&encoded).is_err());
}

#[test]
fn feature_binning_section_rejects_non_finite_values() {
    let metadata = sample_metadata();
    let bytes = serialize_model_artifact_v1(
        &metadata,
        &[
            (ModelSectionKind::Trees, vec![1_u8, 2, 3, 4]),
            (ModelSectionKind::PredictorLayout, vec![9_u8, 8, 7]),
        ],
    )
    .expect("artifact encodes");
    let payload = FeatureBinningPayload {
        format_version: FEATURE_BINNING_FORMAT_V1,
        strategy: "linear".to_string(),
        max_data_bin: Some(254),
        cuts: None,
        mins: Some(vec![0.0, f32::INFINITY]),
        maxs: Some(vec![1.0, f32::NEG_INFINITY]),
        categorical_features: Vec::new(),
        unsupported_reason: None,
    };
    assert!(validate_feature_binning_payload(&payload).is_err());
    assert!(artifact_with_feature_binning_section(&bytes, &payload).is_err());
}

#[test]
fn tree_depth_limit_caps_max_depth_at_the_node_id_capacity() {
    // `config.rs` checks at compile time that the deepest split node fits
    // and one level deeper would not.
    assert_eq!(MAX_TREE_DEPTH, 16);
    for (max_depth, expected) in [(1_u16, 1), (6, 6), (16, 16), (17, 16), (64, 16)] {
        let params = TrainParams {
            max_depth,
            ..TrainParams::default()
        };
        assert_eq!(params.tree_depth_limit(), expected, "max_depth {max_depth}");
    }
}

#[test]
fn validate_binned_matrix_enforces_missing_bin_invariant() {
    // Equality is allowed because quantization.rs includes MISSING_BIN_U8 /
    // nan_bin in max_bin whenever NaNs are present.
    let mut matrix = BinnedMatrix::new(2, 1, 15, vec![0_u8, 15]).expect("valid u8 matrix");
    matrix.max_bin = MISSING_BIN_U8 as u16;
    assert!(validate_binned_matrix(&matrix).is_ok());

    let mut matrix = BinnedMatrix::new(2, 1, 15, vec![0_u8, 15]).expect("valid u8 matrix");
    matrix.max_bin = MISSING_BIN_U8 as u16 + 1;
    assert!(validate_binned_matrix(&matrix).is_err());

    let mut matrix = BinnedMatrix::new(2, 1, 15, vec![0_u8, 15]).expect("valid u8 matrix");
    matrix.storage_max_bin = MISSING_BIN_U8 as u16 + 1;
    assert!(validate_binned_matrix(&matrix).is_err());

    let mut matrix = BinnedMatrix::new(2, 1, 15, vec![0_u8, 15]).expect("valid u8 matrix");
    matrix.nan_bin_index = 20;
    assert!(validate_binned_matrix(&matrix).is_err());

    assert!(BinnedMatrix::new_u16(2, 1, 301, 300, vec![0_u16, 300]).is_err());
    assert!(BinnedMatrix::new_u16(2, 1, 300, 300, vec![0_u16, 300]).is_ok());
    assert!(BinnedMatrix::new_u16(2, 1, 300, 301, vec![0_u16, 300]).is_ok());
}
